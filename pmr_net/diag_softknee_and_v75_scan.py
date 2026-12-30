"""Zero-Retrain Diagnostic (exp33):
1. 30 Full-Resolution 4K UHDM Train Images Calibration (vs 768x768 crop calibration comparison)
   on PMRNet-v8.2 (Ep 60) under strict IEEE fp32 (TF32=False, autocast=False, _pad_official).
2. Hard Clamp vs Thresholded C1 Soft-Knee comparison on:
   - FHDMi-Explode-8 (all 8 FHDMi-2019 images with Ep60 ending_max_abs > 1.4)
   - LCDMoire-Explode-4 (all 4 LCDMoire-100 images with Ep60 ending_max_abs > 1.4)
   - UHDM-Spikes-5 (5 clean high-contrast 4K UHDM images where 768-cal both_1.5x lost -0.153 dB)
   - Plus full LCDMoire-100 & UHDM-Val50 checks for the key configs.
   Exports honest per-image CSVs and high-res zoomed visual comparisons.
3. Full Activation-Spike Scan of PMRNet-v7.5 (15ep) across ALL 2,019 Official FHDMi-2019 images
   and ALL 100 LCDMoire-100 images (plus PMRNet-v8.2 15ep reference on LCDMoire-100 & FHDMi-Explode-8).
"""

from __future__ import annotations

import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from pmr_net.audit_rigorous_paper import _discover_fhdmi_official_test  # noqa: E402
from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.eval_lcdmoire import discover_lcdmoire_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr, _pad_official, _unpad_official  # noqa: E402
from pmr_net.model_v7 import _FastLocalSCA, _HybridSpatialSCA, _LinearLKA, build_pmrnet_v75  # noqa: E402
from pmr_net.model_v8 import (  # noqa: E402
    FastLocalWindowSCA,
    HybridLocalGlobalSCA,
    HybridLocalGlobalSCAv2,
    build_pmrnet_v82,
)

OUT_DIR = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp33_4k_softknee_and_v75_scan")
EP60_CKPT = REPO_ROOT / "outputs" / "long_v82_100ep" / "milestone_ep060.pth"
V82_15_CKPT = REPO_ROOT / "outputs" / "shootout_v7_15ep" / "pmrnet_v82_15ep.pth"
V75_15_CKPT = REPO_ROOT / "outputs" / "shootout_v7_15ep" / "pmrnet_v75_15ep.pth"

FHDMI_EXPLODE_8 = [
    "src_09852.png",
    "src_11030.png",
    "src_03552.png",
    "src_05244.png",
    "src_02406.png",
    "src_10948.png",
    "src_12403.png",
    "src_09278.png",
]
LCD_EXPLODE_4 = [
    "000096.png",
    "000049.png",
    "000023.png",
    "000020.png",
]
UHDM_SPIKES_5 = [
    "0135_moire.jpg",
    "0211_moire.jpg",
    "0192_moire.jpg",
    "0080_moire.jpg",
    "0286_moire.jpg",
]

V82_SCA_TYPES = (FastLocalWindowSCA, HybridLocalGlobalSCA, HybridLocalGlobalSCAv2)
V75_SCA_TYPES = (_FastLocalSCA, _HybridSpatialSCA)


def _load_v82(p: Path, device: torch.device) -> nn.Module:
    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    m = build_pmrnet_v82(**ck.get("model_cfg", {})).to(device).eval()
    m.load_state_dict(ck["ema"])
    return m


def _load_v75(p: Path, device: torch.device) -> nn.Module:
    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    m = build_pmrnet_v75(**ck.get("model_cfg", {})).to(device).eval()
    m.load_state_dict(ck["ema"])
    return m


def _load_rgb_np(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _np_to_tensor(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device, non_blocking=True)


def _tensor_to_u8(t: torch.Tensor) -> np.ndarray:
    return (t.detach().squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)


def thresholded_soft_knee(x: torch.Tensor, t: float, m: float) -> torch.Tensor:
    """Strictly identity for |x| <= t; C1 smooth hyperbola bounded by (t + m) for |x| > t."""
    ab = x.abs()
    excess = F.relu(ab - t)
    clipped = torch.sign(x) * (t + (m * excess) / (m + excess))
    return torch.where(ab <= t, x, clipped)


def _verify_soft_knee_math() -> None:
    xs = torch.tensor([-1e5, -20.0, -10.001, -10.0, -9.999, -3.5, 0.0, 3.5, 9.999, 10.0, 10.001, 20.0, 1e5], dtype=torch.float64)
    t, m = 10.0, 5.0
    ys = thresholded_soft_knee(xs, t, m)
    inside = xs.abs() <= t
    assert torch.max(torch.abs(ys[inside] - xs[inside])).item() == 0.0, "Soft-knee failed strict identity!"
    # Right derivative at t+
    eps = 1e-5
    y_tp = thresholded_soft_knee(torch.tensor([t + eps], dtype=torch.float64), t, m).item()
    slope = (y_tp - t) / eps
    assert abs(slope - 1.0) < 1e-4, f"Soft-knee C1 slope mismatch: {slope}"
    assert ys.abs().max().item() < t + m, "Soft-knee exceeded upper asymptote!"


@torch.inference_mode()
def calibrate_quantiles(
    model: nn.Module,
    uhdm_train: list[tuple[Path, Path]],
    device: torch.device,
    full_4k: bool = True,
    n_imgs: int = 30,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    """Calibrate per-module p99.99 and 100% abs max across 30 deterministic UHDM training images."""
    q_out: dict[str, list[float]] = {}
    q_mul: dict[str, list[float]] = {}
    m_out: dict[str, list[float]] = {}
    m_mul: dict[str, list[float]] = {}
    handles = []

    def _rec(q_store: dict[str, list[float]], m_store: dict[str, list[float]], nm: str):
        def _fn(_m, _inp, out):
            ab = out.detach().float().abs().flatten()
            m_store.setdefault(nm, []).append(float(ab.max().item()))
            step = max(1, ab.numel() // 1_500_000)
            q_store.setdefault(nm, []).append(float(ab[::step].quantile(0.9999).item()))
        return _fn

    for nm, mod in model.named_modules():
        if isinstance(mod, (_LinearLKA, *V82_SCA_TYPES)):
            handles.append(mod.register_forward_hook(_rec(q_out, m_out, nm)))
            if isinstance(mod, _LinearLKA):
                handles.append(mod.conv1.register_forward_hook(_rec(q_mul, m_mul, f"{nm}.conv1")))
            else:
                handles.append(mod.proj.register_forward_hook(_rec(q_mul, m_mul, f"{nm}.proj")))

    cal_pairs = uhdm_train[:: max(1, len(uhdm_train) // n_imgs)][:n_imgs]
    t0 = time.perf_counter()
    try:
        for idx, (mp, _) in enumerate(cal_pairs, 1):
            arr = _load_rgb_np(mp)
            if not full_4k:
                h, w = arr.shape[:2]
                y0, x0 = (h - 768) // 2, (w - 768) // 2
                arr = arr[y0 : y0 + 768, x0 : x0 + 768]
            x = _np_to_tensor(arr, device)
            xp, _ = _pad_official(x, mult=32) if full_4k else (x, None)
            with torch.amp.autocast("cuda", enabled=False):
                _ = model(xp)[0]
            if idx % 10 == 0 or idx == len(cal_pairs):
                tag = "4K-Full" if full_4k else "768-Crop"
                print(f"  [Calibrate {tag}] {idx:2d}/{len(cal_pairs)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()

    return (
        {k: max(v) for k, v in q_out.items()},
        {k: max(v) for k, v in q_mul.items()},
        {k: max(v) for k, v in m_out.items()},
        {k: max(v) for k, v in m_mul.items()},
    )


def _register_limiter_hooks(
    model: nn.Module,
    kind: str,  # "none", "hard", "softknee"
    scope: str,  # "out", "both"
    ref_out: dict[str, float],
    ref_mul: dict[str, float],
    t_mult: float,
    m_mult: float,
    probe: dict,
) -> list:
    handles = []

    def _hk_end(_m, _inp, out):
        mx = float(out.detach().float().abs().max().item())
        if mx > probe["ending_max"]:
            probe["ending_max"] = mx

    def _hk_lka_raw(_m, _inp, out):
        mx = float(out.detach().float().abs().max().item())
        if mx > probe["all_lka_max"]:
            probe["all_lka_max"] = mx

    def _hk_limit(t_val: float, m_val: float, is_lka: bool):
        def _fn(_m, _inp, out):
            ab = out.detach().float().abs()
            probe["total_elems"] += ab.numel()
            probe["exceed_elems"] += int((ab > t_val).sum().item())
            if kind == "hard":
                res = out.clamp(-t_val, t_val)
            else:
                res = thresholded_soft_knee(out, t_val, m_val)
            if is_lka:
                mx = float(res.detach().float().abs().max().item())
                if mx > probe["all_lka_max"]:
                    probe["all_lka_max"] = mx
            return res
        return _fn

    for nm, mod in model.named_modules():
        if nm == "ending":
            handles.append(mod.register_forward_hook(_hk_end))
        if kind == "none":
            if isinstance(mod, _LinearLKA):
                handles.append(mod.register_forward_hook(_hk_lka_raw))
            continue
        is_lka = isinstance(mod, _LinearLKA)
        if scope == "both" and nm in ref_mul:
            handles.append(mod.register_forward_hook(_hk_limit(ref_mul[nm] * t_mult, ref_mul[nm] * m_mult, False)))
        if nm in ref_out:
            handles.append(mod.register_forward_hook(_hk_limit(ref_out[nm] * t_mult, ref_out[nm] * m_mult, is_lka)))
    return handles


@torch.inference_mode()
def eval_subset_config(
    model: nn.Module,
    pairs: list[tuple[Path, Path]],
    cfg_spec: dict,
    device: torch.device,
    ssim_fn: OfficialUHDMSSIM,
    lpips_fn,
    return_imgs: bool = False,
) -> tuple[list[dict], dict[str, np.ndarray]]:
    probe = {"ending_max": 0.0, "all_lka_max": 0.0, "total_elems": 0, "exceed_elems": 0}
    handles = _register_limiter_hooks(
        model,
        kind=cfg_spec["kind"],
        scope=cfg_spec["scope"],
        ref_out=cfg_spec["ref_out"],
        ref_mul=cfg_spec["ref_mul"],
        t_mult=cfg_spec["t_mult"],
        m_mult=cfg_spec["m_mult"],
        probe=probe,
    )
    rows = []
    imgs: dict[str, np.ndarray] = {}
    try:
        for mp, gp in pairs:
            probe["ending_max"] = 0.0
            probe["all_lka_max"] = 0.0
            probe["total_elems"] = 0
            probe["exceed_elems"] = 0

            x = _np_to_tensor(_load_rgb_np(mp), device)
            g = _np_to_tensor(_load_rgb_np(gp), device)
            xp, pad = _pad_official(x, mult=32)
            with torch.amp.autocast("cuda", enabled=False):
                out = model(xp)[0]
            y = _unpad_official(out.float(), pad).clamp(0.0, 1.0)

            psnr = _official_psnr(y, g)
            y_al = (y - (y - g).mean(dim=(0, 2, 3), keepdim=True)).clamp(0.0, 1.0)
            psnr_al = _official_psnr(y_al, g)
            ssim = float(ssim_fn(y, g).item())
            lp = float(lpips_fn.forward(y, g, normalize=True).item()) if lpips_fn is not None else -1.0
            pct_exc = (probe["exceed_elems"] / max(1, probe["total_elems"])) * 100.0 if probe["total_elems"] > 0 else 0.0

            rows.append(
                {
                    "image": mp.name,
                    "psnr": round(psnr, 4),
                    "psnr_mean_aligned": round(psnr_al, 4),
                    "ssim": round(ssim, 4),
                    "lpips": round(lp, 4),
                    "ending_max_abs": round(probe["ending_max"], 3),
                    "all_lka_max": round(probe["all_lka_max"], 2),
                    "pct_exceed_T": round(pct_exc, 5),
                }
            )
            if return_imgs:
                imgs[mp.name] = _tensor_to_u8(y)
    finally:
        for h in handles:
            h.remove()
    return rows, imgs


def _agg_rows(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "psnr": round(float(np.mean([r["psnr"] for r in rows])), 4),
        "psnr_mean_aligned": round(float(np.mean([r["psnr_mean_aligned"] for r in rows])), 4),
        "ssim": round(float(np.mean([r["ssim"] for r in rows])), 4),
        "lpips": round(float(np.mean([r["lpips"] for r in rows])), 4),
        "max_ending_abs": round(max(r["ending_max_abs"] for r in rows), 3),
        "n_ending_gt1p4": sum(1 for r in rows if r["ending_max_abs"] > 1.4),
        "n_ending_gt2p5": sum(1 for r in rows if r["ending_max_abs"] > 2.5),
        "max_lka_abs": round(max(r["all_lka_max"] for r in rows), 2),
        "mean_pct_exceed_T": round(float(np.mean([r["pct_exceed_T"] for r in rows])), 5),
    }


def _find_peak_error_box(unclamped_u8: np.ndarray, gt_u8: np.ndarray, crop_w: int = 384, crop_h: int = 256) -> tuple[int, int, int, int]:
    """Locate the worst explosion/error patch center automatically via smoothed |unclamped - gt|."""
    err = np.abs(unclamped_u8.astype(np.float32) - gt_u8.astype(np.float32)).mean(axis=2)
    h, w = err.shape
    # Coarse 32x32 block mean to find concentrated explosion patch rather than single pixel
    bh, bw = max(1, h // 32), max(1, w // 32)
    trimmed = err[: bh * 32, : bw * 32].reshape(bh, 32, bw, 32).mean(axis=(1, 3))
    by, bx = np.unravel_index(int(np.argmax(trimmed)), trimmed.shape)
    cy, cx = int((by + 0.5) * 32), int((bx + 0.5) * 32)
    cw = min(crop_w, w)
    ch = min(crop_h, h)
    x0 = max(0, min(w - cw, cx - cw // 2))
    y0 = max(0, min(h - ch, cy - ch // 2))
    return x0, y0, x0 + cw, y0 + ch


def _draw_labeled_tile(arr: np.ndarray, label: str, size: tuple[int, int], box: tuple[int, int, int, int] | None = None) -> Image.Image:
    im = Image.fromarray(arr)
    if box is not None:
        d0 = ImageDraw.Draw(im)
        d0.rectangle(list(box), outline=(255, 50, 50), width=max(3, arr.shape[1] // 400))
    im = im.resize(size, Image.Resampling.BILINEAR)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, size[0], 26], fill=(15, 18, 25))
    d.text((8, 6), label, fill=(245, 245, 245))
    return im


def _save_multi_col_grid(rows_of_tiles: list[list[Image.Image]], out_path: Path) -> None:
    if not rows_of_tiles:
        return
    tw, th = rows_of_tiles[0][0].size
    ncols = len(rows_of_tiles[0])
    nrows = len(rows_of_tiles)
    canvas = Image.new("RGB", (tw * ncols, th * nrows), (10, 10, 14))
    for r_idx, row in enumerate(rows_of_tiles):
        for c_idx, tile in enumerate(row):
            canvas.paste(tile, (c_idx * tw, r_idx * th))
    canvas.save(str(out_path), quality=93)


@torch.inference_mode()
def scan_model_spikes(
    model: nn.Module,
    sca_types: tuple[type, ...],
    pairs: list[tuple[Path, Path]],
    ds_name: str,
    model_tag: str,
    device: torch.device,
    ssim_fn: OfficialUHDMSSIM,
    csv_path: Path,
) -> list[dict]:
    """Fast IEEE fp32 scan of ending, LKA, and SCA activation spikes with 2-thread PNG prefetch."""
    probe = {"ending_max": 0.0, "ending_gt1p5": 0.0, "all_lka_max": 0.0, "dec04_lka_max": 0.0, "all_sca_max": 0.0}
    handles = []

    def _hk_ending(_m, _inp, out):
        ab = out.detach().float().abs()
        probe["ending_max"] = float(ab.max().item())
        probe["ending_gt1p5"] = float((ab > 1.5).float().mean().item() * 100.0)

    def _hk_lka(is_dec04: bool):
        def _fn(_m, _inp, out):
            mx = float(out.detach().float().abs().max().item())
            if mx > probe["all_lka_max"]:
                probe["all_lka_max"] = mx
            if is_dec04:
                probe["dec04_lka_max"] = mx
        return _fn

    def _hk_sca(_m, _inp, out):
        mx = float(out.detach().float().abs().max().item())
        if mx > probe["all_sca_max"]:
            probe["all_sca_max"] = mx

    for nm, mod in model.named_modules():
        if nm == "ending":
            handles.append(mod.register_forward_hook(_hk_ending))
        elif isinstance(mod, _LinearLKA):
            handles.append(mod.register_forward_hook(_hk_lka(nm == "decoders.0.4.lka")))
        elif isinstance(mod, sca_types):
            handles.append(mod.register_forward_hook(_hk_sca))

    def _load_pair(pair: tuple[Path, Path]):
        mp, gp = pair
        return mp.name, _load_rgb_np(mp), _load_rgb_np(gp)

    rows = []
    t0 = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for i, (name, x_u8, g_u8) in enumerate(pool.map(_load_pair, pairs), 1):
                probe["ending_max"] = probe["ending_gt1p5"] = probe["all_lka_max"] = probe["dec04_lka_max"] = probe["all_sca_max"] = 0.0
                x = _np_to_tensor(x_u8, device)
                g = _np_to_tensor(g_u8, device)
                xp, pad = _pad_official(x, mult=32)
                with torch.amp.autocast("cuda", enabled=False):
                    out = model(xp)[0]
                y = _unpad_official(out.float(), pad).clamp(0.0, 1.0)

                psnr = _official_psnr(y, g)
                y_al = (y - (y - g).mean(dim=(0, 2, 3), keepdim=True)).clamp(0.0, 1.0)
                psnr_al = _official_psnr(y_al, g)
                ssim = float(ssim_fn(y, g).item())
                sat_pred = float(((y <= 0.5 / 255.0) | (y >= 254.5 / 255.0)).float().mean().item() * 100.0)
                sat_gt = float(((g <= 0.5 / 255.0) | (g >= 254.5 / 255.0)).float().mean().item() * 100.0)

                rows.append(
                    {
                        "image": name,
                        "psnr": round(psnr, 4),
                        "psnr_mean_aligned": round(psnr_al, 4),
                        "ssim": round(ssim, 4),
                        "excess_sat_pct": round(sat_pred - sat_gt, 3),
                        "ending_max_abs": round(probe["ending_max"], 3),
                        "ending_gt1p5_pct": round(probe["ending_gt1p5"], 4),
                        "all_lka_max": round(probe["all_lka_max"], 2),
                        "dec04_lka_max": round(probe["dec04_lka_max"], 2),
                        "all_sca_max": round(probe["all_sca_max"], 2),
                    }
                )
                step_log = 500 if len(pairs) > 500 else 100
                if i % step_log == 0 or i == len(pairs):
                    n14 = sum(1 for r in rows if r["ending_max_abs"] > 1.4)
                    n25 = sum(1 for r in rows if r["ending_max_abs"] > 2.5)
                    nl1k = sum(1 for r in rows if r["all_lka_max"] > 1000.0)
                    print(
                        f"  [{model_tag} | {ds_name}] {i:4d}/{len(pairs)} | PSNR={np.mean([r['psnr'] for r in rows]):.3f} "
                        f"SSIM={np.mean([r['ssim'] for r in rows]):.4f} | end>1.4:{n14} end>2.5:{n25} lka>1k:{nl1k} "
                        f"max_end={max(r['ending_max_abs'] for r in rows):.2f} max_lka={max(r['all_lka_max'] for r in rows):.1f} ({time.perf_counter()-t0:.0f}s)",
                        flush=True,
                    )
    finally:
        for h in handles:
            h.remove()

    tmp = csv_path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(csv_path)
    return rows


def _summarize_scan(rows: list[dict]) -> dict:
    by_end = sorted(rows, key=lambda r: r["ending_max_abs"], reverse=True)
    by_lka = sorted(rows, key=lambda r: r["all_lka_max"], reverse=True)
    return {
        "n": len(rows),
        "psnr": round(float(np.mean([r["psnr"] for r in rows])), 4),
        "psnr_mean_aligned": round(float(np.mean([r["psnr_mean_aligned"] for r in rows])), 4),
        "ssim": round(float(np.mean([r["ssim"] for r in rows])), 4),
        "n_ending_gt1p0": sum(1 for r in rows if r["ending_max_abs"] > 1.0),
        "n_ending_gt1p4": sum(1 for r in rows if r["ending_max_abs"] > 1.4),
        "n_ending_gt2p5": sum(1 for r in rows if r["ending_max_abs"] > 2.5),
        "n_ending_gt5p0": sum(1 for r in rows if r["ending_max_abs"] > 5.0),
        "n_lka_gt500": sum(1 for r in rows if r["all_lka_max"] > 500.0),
        "n_lka_gt1000": sum(1 for r in rows if r["all_lka_max"] > 1000.0),
        "n_sca_gt500": sum(1 for r in rows if r["all_sca_max"] > 500.0),
        "n_sca_gt1000": sum(1 for r in rows if r["all_sca_max"] > 1000.0),
        "max_ending_abs": by_end[0]["ending_max_abs"],
        "max_lka_abs": by_lka[0]["all_lka_max"],
        "max_sca_abs": max(r["all_sca_max"] for r in rows),
        "top10_by_ending": by_end[:10],
        "top10_by_lka": by_lka[:10],
    }


def main():
    _verify_soft_knee_math()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True

    uhdm_train = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/train/train"))
    uhdm_val = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))
    val50_pairs = uhdm_val[::10][:50]
    fhdmi_pairs = _discover_fhdmi_official_test(Path("/home/abyss/datasets/fhdmi_data/official_test"))
    lcd_pairs = discover_lcdmoire_pairs(Path("/home/abyss/datasets/lcdmoire"))

    uhdm_map = {mp.name: (mp, gp) for mp, gp in uhdm_val}
    fhdmi_map = {mp.name: (mp, gp) for mp, gp in fhdmi_pairs}
    lcd_map = {mp.name: (mp, gp) for mp, gp in lcd_pairs}

    fhdmi_8_pairs = [fhdmi_map[nm] for nm in FHDMI_EXPLODE_8]
    lcd_4_pairs = [lcd_map[nm] for nm in LCD_EXPLODE_4]
    uhdm_5_pairs = [uhdm_map[nm] for nm in UHDM_SPIKES_5]

    ssim_fn = OfficialUHDMSSIM().to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    # =========================================================================
    # PART 1: 30 FULL-4K TRAIN CALIBRATION (vs 768-CROP COMPARISON)
    # =========================================================================
    print("\n=== PART 1: 30 FULL-4K TRAIN CALIBRATION ON PMRNet-v8.2 (Ep 60) ===", flush=True)
    m60 = _load_v82(EP60_CKPT, device)
    q_out_4k, q_mul_4k, m_out_4k, m_mul_4k = calibrate_quantiles(m60, uhdm_train, device, full_4k=True, n_imgs=30)
    q_out_768, q_mul_768, _, _ = calibrate_quantiles(m60, uhdm_train, device, full_4k=False, n_imgs=30)

    ratios_out = [q_out_4k[k] / max(1e-6, q_out_768[k]) for k in q_out_4k]
    ratios_mul = [q_mul_4k[k] / max(1e-6, q_mul_768[k]) for k in q_mul_4k]
    cal_compare = {
        "n_train_imgs": 30,
        "n_out_modules": len(q_out_4k),
        "n_mul_modules": len(q_mul_4k),
        "out_4k_over_768_ratio": {
            "min": round(float(np.min(ratios_out)), 3),
            "median": round(float(np.median(ratios_out)), 3),
            "mean": round(float(np.mean(ratios_out)), 3),
            "max": round(float(np.max(ratios_out)), 3),
        },
        "mul_4k_over_768_ratio": {
            "min": round(float(np.min(ratios_mul)), 3),
            "median": round(float(np.median(ratios_mul)), 3),
            "mean": round(float(np.mean(ratios_mul)), 3),
            "max": round(float(np.max(ratios_mul)), 3),
        },
        "key_layers": {
            k: {
                "q768": round(q_out_768[k], 2),
                "q4k": round(q_out_4k[k], 2),
                "max4k": round(m_out_4k[k], 2),
                "ratio_q4k_q768": round(q_out_4k[k] / max(1e-6, q_out_768[k]), 3),
            }
            for k in ["encoders.0.1.lka", "encoders.1.1.lka", "decoders.0.4.lka", "decoders.2.1.lka", "decoders.3.1.lka"]
            if k in q_out_4k
        },
    }
    print(f"  4K/768 p99.99 ratio (out): {cal_compare['out_4k_over_768_ratio']}", flush=True)
    print(f"  4K/768 p99.99 ratio (mul): {cal_compare['mul_4k_over_768_ratio']}", flush=True)
    for k, v in cal_compare["key_layers"].items():
        print(f"    {k:22s}: q768={v['q768']:7.2f} -> q4k={v['q4k']:7.2f} (x{v['ratio_q4k_q768']:.2f}), max4k={v['max4k']:7.2f}", flush=True)

    # =========================================================================
    # PART 2: HARD CLAMP VS THRESHOLDED C1 SOFT-KNEE ON 3 SUBSETS (+ FULL LCD & VAL50)
    # =========================================================================
    print("\n=== PART 2: HARD CLAMP vs THRESHOLDED C1 SOFT-KNEE (4K-Calibrated) ===", flush=True)
    configs = [
        {"name": "unclamped", "kind": "none", "scope": "both", "ref_out": q_out_4k, "ref_mul": q_mul_4k, "t_mult": 0.0, "m_mult": 0.0},
        {"name": "hard768_both_1.5x", "kind": "hard", "scope": "both", "ref_out": q_out_768, "ref_mul": q_mul_768, "t_mult": 1.5, "m_mult": 0.0},
        {"name": "hard4k_out_1.0x", "kind": "hard", "scope": "out", "ref_out": q_out_4k, "ref_mul": q_mul_4k, "t_mult": 1.0, "m_mult": 0.0},
        {"name": "hard4k_out_1.5x", "kind": "hard", "scope": "out", "ref_out": q_out_4k, "ref_mul": q_mul_4k, "t_mult": 1.5, "m_mult": 0.0},
        {"name": "hard4k_both_1.5x", "kind": "hard", "scope": "both", "ref_out": q_out_4k, "ref_mul": q_mul_4k, "t_mult": 1.5, "m_mult": 0.0},
        {"name": "hard4k_both_2.0x", "kind": "hard", "scope": "both", "ref_out": q_out_4k, "ref_mul": q_mul_4k, "t_mult": 2.0, "m_mult": 0.0},
        {"name": "sk4k_out_T1.0_m0.5", "kind": "softknee", "scope": "out", "ref_out": q_out_4k, "ref_mul": q_mul_4k, "t_mult": 1.0, "m_mult": 0.5},
        {"name": "sk4k_both_T1.0_m0.5", "kind": "softknee", "scope": "both", "ref_out": q_out_4k, "ref_mul": q_mul_4k, "t_mult": 1.0, "m_mult": 0.5},
        {"name": "sk4k_both_T1.2_m0.8", "kind": "softknee", "scope": "both", "ref_out": q_out_4k, "ref_mul": q_mul_4k, "t_mult": 1.2, "m_mult": 0.8},
        {"name": "sk4k_both_T1.5_m0.5", "kind": "softknee", "scope": "both", "ref_out": q_out_4k, "ref_mul": q_mul_4k, "t_mult": 1.5, "m_mult": 0.5},
        {"name": "sk4k_both_Tmax_m0.5", "kind": "softknee", "scope": "both", "ref_out": m_out_4k, "ref_mul": m_mul_4k, "t_mult": 1.0, "m_mult": 0.5},
    ]

    vis_keep_cfgs = {"unclamped", "hard4k_both_1.5x", "sk4k_both_T1.0_m0.5", "sk4k_both_T1.5_m0.5"}
    saved_fhdmi_imgs: dict[str, dict[str, np.ndarray]] = {}
    saved_lcd_imgs: dict[str, dict[str, np.ndarray]] = {}

    part2_res = {"fhdmi_explode_8": {}, "lcdmoire_explode_4": {}, "uhdm_spikes_5": {}, "per_image": {}}
    for cfg in configs:
        nm = cfg["name"]
        keep = nm in vis_keep_cfgs
        r_f, im_f = eval_subset_config(m60, fhdmi_8_pairs, cfg, device, ssim_fn, lpips_fn, return_imgs=keep)
        r_l, im_l = eval_subset_config(m60, lcd_4_pairs, cfg, device, ssim_fn, lpips_fn, return_imgs=keep)
        r_u, _ = eval_subset_config(m60, uhdm_5_pairs, cfg, device, ssim_fn, lpips_fn, return_imgs=False)
        if keep:
            saved_fhdmi_imgs[nm] = im_f
            saved_lcd_imgs[nm] = im_l

        af, al, au = _agg_rows(r_f), _agg_rows(r_l), _agg_rows(r_u)
        part2_res["fhdmi_explode_8"][nm] = af
        part2_res["lcdmoire_explode_4"][nm] = al
        part2_res["uhdm_spikes_5"][nm] = au
        part2_res["per_image"][nm] = {"fhdmi_8": r_f, "lcd_4": r_l, "uhdm_5": r_u}
        print(
            f"  {nm:20s} | FHDMi-8: {af['psnr']:6.3f}dB (SSIM={af['ssim']:.4f} end={af['max_ending_abs']:5.2f} >1.4:{af['n_ending_gt1p4']}) "
            f"| LCD-4: {al['psnr']:6.3f}dB (end={al['max_ending_abs']:5.2f} >1.4:{al['n_ending_gt1p4']}) "
            f"| UHDM-5: {au['psnr']:6.3f}dB (end={au['max_ending_abs']:4.2f} exc={au['mean_pct_exceed_T']:.4f}%)",
            flush=True,
        )

    # Full LCDMoire-100 and UHDM-Val50 check on 4 key configs
    print("\n  [Full LCDMoire-100 & UHDM-Val50 sanity check on 4 key configs]", flush=True)
    part2_res["lcdmoire_100"] = {}
    part2_res["uhdm_val50"] = {}
    cfg_by_name = {c["name"]: c for c in configs}
    for nm in ["unclamped", "hard4k_both_1.5x", "sk4k_both_T1.0_m0.5", "sk4k_both_T1.5_m0.5"]:
        r_l100, _ = eval_subset_config(m60, lcd_pairs, cfg_by_name[nm], device, ssim_fn, lpips_fn, return_imgs=False)
        part2_res["lcdmoire_100"][nm] = _agg_rows(r_l100)
        print(f"    [LCDMoire-100 | {nm:20s}] {part2_res['lcdmoire_100'][nm]}", flush=True)
    for nm in ["unclamped", "hard4k_both_1.5x", "sk4k_both_T1.0_m0.5", "sk4k_both_T1.5_m0.5"]:
        r_v50, _ = eval_subset_config(m60, val50_pairs, cfg_by_name[nm], device, ssim_fn, lpips_fn, return_imgs=False)
        part2_res["uhdm_val50"][nm] = _agg_rows(r_v50)
        print(f"    [UHDM-Val50   | {nm:20s}] {part2_res['uhdm_val50'][nm]}", flush=True)

    # Render Visual Comparisons
    col_specs = [
        ("unclamped", "Ep60 Unclamped"),
        ("hard4k_both_1.5x", "Hard4K both_1.5x"),
        ("sk4k_both_T1.0_m0.5", "SoftKnee T1.0 m0.5"),
        ("sk4k_both_T1.5_m0.5", "SoftKnee T1.5 m0.5"),
    ]
    # 1. All 8 FHDMi full-frame grid (6 cols: Input | GT | 4 configs)
    f_full_rows = []
    f_zoom_rows = []
    per_img_lookup = {
        nm: {r["image"]: r for r in part2_res["per_image"][nm]["fhdmi_8"]}
        for nm in vis_keep_cfgs
    }
    for img_name in FHDMI_EXPLODE_8:
        mp, gp = fhdmi_map[img_name]
        x_u8, g_u8 = _load_rgb_np(mp), _load_rgb_np(gp)
        box = _find_peak_error_box(saved_fhdmi_imgs["unclamped"][img_name], g_u8, crop_w=480, crop_h=320)
        row_full = [
            _draw_labeled_tile(x_u8, f"{img_name} Input", (480, 270), box=box),
            _draw_labeled_tile(g_u8, "GT", (480, 270), box=box),
        ]
        for ck, clbl in col_specs:
            r = per_img_lookup[ck][img_name]
            row_full.append(
                _draw_labeled_tile(
                    saved_fhdmi_imgs[ck][img_name],
                    f"{clbl} | {r['psnr']:.2f}dB end={r['ending_max_abs']:.2f}",
                    (480, 270),
                    box=box,
                )
            )
        f_full_rows.append(row_full)

        # 1:1 crop zoom for ALL 8 FHDMi images!
        x0, y0, x1, y1 = box
        row_zoom = [
            _draw_labeled_tile(x_u8[y0:y1, x0:x1], f"{img_name} 1:1 Crop Input", (480, 320)),
            _draw_labeled_tile(g_u8[y0:y1, x0:x1], "1:1 Crop GT", (480, 320)),
        ]
        for ck, clbl in col_specs:
            r = per_img_lookup[ck][img_name]
            row_zoom.append(
                _draw_labeled_tile(
                    saved_fhdmi_imgs[ck][img_name][y0:y1, x0:x1],
                    f"{clbl} | {r['psnr']:.2f}dB end={r['ending_max_abs']:.2f}",
                    (480, 320),
                )
            )
        f_zoom_rows.append(row_zoom)

    _save_multi_col_grid(f_full_rows, OUT_DIR / "fhdmi_8_explode_fullframe.jpg")
    _save_multi_col_grid(f_zoom_rows, OUT_DIR / "fhdmi_8_explode_1to1_zoom.jpg")

    # 2. All 4 LCDMoire exploding images (both full-frame with box AND 1:1 crop rows interleaved)
    l_rows = []
    l_lookup = {
        nm: {r["image"]: r for r in part2_res["per_image"][nm]["lcd_4"]}
        for nm in vis_keep_cfgs
    }
    for img_name in LCD_EXPLODE_4:
        mp, gp = lcd_map[img_name]
        x_u8, g_u8 = _load_rgb_np(mp), _load_rgb_np(gp)
        box = _find_peak_error_box(saved_lcd_imgs["unclamped"][img_name], g_u8, crop_w=384, crop_h=384)
        x0, y0, x1, y1 = box
        row_f = [
            _draw_labeled_tile(x_u8, f"LCD {img_name} Input", (384, 384), box=box),
            _draw_labeled_tile(g_u8, "GT", (384, 384), box=box),
        ]
        row_z = [
            _draw_labeled_tile(x_u8[y0:y1, x0:x1], f"LCD {img_name} 1:1 Crop", (384, 384)),
            _draw_labeled_tile(g_u8[y0:y1, x0:x1], "1:1 GT", (384, 384)),
        ]
        for ck, clbl in col_specs:
            r = l_lookup[ck][img_name]
            row_f.append(
                _draw_labeled_tile(
                    saved_lcd_imgs[ck][img_name],
                    f"{clbl} | {r['psnr']:.2f}dB end={r['ending_max_abs']:.2f}",
                    (384, 384),
                    box=box,
                )
            )
            row_z.append(
                _draw_labeled_tile(
                    saved_lcd_imgs[ck][img_name][y0:y1, x0:x1],
                    f"1:1 {clbl}",
                    (384, 384),
                )
            )
        l_rows.append(row_f)
        l_rows.append(row_z)
    _save_multi_col_grid(l_rows, OUT_DIR / "lcdmoire_4_explode_clamp_vs_softknee.jpg")
    print(f"  Saved visual grids to {OUT_DIR}", flush=True)

    # Flush Part 1 + Part 2 before unloading m60
    summary = {"part1_4k_calibration": cal_compare, "part2_hard_vs_softknee": part2_res}
    (OUT_DIR / "exp33_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    del m60
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 3: PMRNet-v7.5 (15ep) FULL SPIKE SCAN ON FHDMi-2019 & LCDMoire-100
    #         (+ PMRNet-v8.2 15ep reference on LCDMoire-100 & FHDMi-Explode-8)
    # =========================================================================
    print("\n=== PART 3: PMRNet-v7.5 (15ep) SPIKE SCAN ON FHDMi-2019 (2,019) & LCDMoire-100 (100) ===", flush=True)
    m75 = _load_v75(V75_15_CKPT, device)
    r_v75_lcd = scan_model_spikes(
        m75, V75_SCA_TYPES, lcd_pairs, "LCDMoire-100", "v7.5-15ep", device, ssim_fn, OUT_DIR / "per_image_lcdmoire100_v75_15ep.csv"
    )
    r_v75_fhdmi = scan_model_spikes(
        m75, V75_SCA_TYPES, fhdmi_pairs, "FHDMi-2019", "v7.5-15ep", device, ssim_fn, OUT_DIR / "per_image_fhdmi2019_v75_15ep.csv"
    )
    s_v75_lcd = _summarize_scan(r_v75_lcd)
    s_v75_fhdmi = _summarize_scan(r_v75_fhdmi)

    # Render top-4 worst FHDMi & top-2 worst LCDMoire images of v7.5 (15ep) by ending_max_abs
    v75_vis_rows = []
    for ds_tag, top_list, ds_map in [
        ("FHDMi", s_v75_fhdmi["top10_by_ending"][:4], fhdmi_map),
        ("LCD", s_v75_lcd["top10_by_ending"][:2], lcd_map),
    ]:
        for r in top_list:
            mp, gp = ds_map[r["image"]]
            x_u8, g_u8 = _load_rgb_np(mp), _load_rgb_np(gp)
            xp, pad = _pad_official(_np_to_tensor(x_u8, device), mult=32)
            with torch.amp.autocast("cuda", enabled=False):
                y_u8 = _tensor_to_u8(_unpad_official(m75(xp)[0].float(), pad))
            v75_vis_rows.append(
                [
                    _draw_labeled_tile(x_u8, f"{ds_tag} {r['image']} Input", (540, 320)),
                    _draw_labeled_tile(g_u8, "GT", (540, 320)),
                    _draw_labeled_tile(
                        y_u8,
                        f"v7.5-15ep | {r['psnr']:.2f}dB end={r['ending_max_abs']:.2f} lka={r['all_lka_max']:.0f} sca={r['all_sca_max']:.0f}",
                        (540, 320),
                    ),
                ]
            )
    _save_multi_col_grid(v75_vis_rows, OUT_DIR / "v75_15ep_top_spikes.jpg")
    del m75
    torch.cuda.empty_cache()

    # Reference: v8.2 (15ep) on LCDMoire-100 & FHDMi-Explode-8 (same 15-epoch stage!)
    print("\n=== PART 3b: PMRNet-v8.2 (15ep) REFERENCE SCAN ON LCDMoire-100 & FHDMi-Explode-8 ===", flush=True)
    m82_15 = _load_v82(V82_15_CKPT, device)
    r_v82_15_lcd = scan_model_spikes(
        m82_15, V82_SCA_TYPES, lcd_pairs, "LCDMoire-100", "v8.2-15ep", device, ssim_fn, OUT_DIR / "per_image_lcdmoire100_v82_15ep.csv"
    )
    r_v82_15_f8 = scan_model_spikes(
        m82_15, V82_SCA_TYPES, fhdmi_8_pairs, "FHDMi-Explode-8", "v8.2-15ep", device, ssim_fn, OUT_DIR / "per_image_fhdmi8_v82_15ep.csv"
    )
    del m82_15
    torch.cuda.empty_cache()

    # Also extract v7.5 (15ep) stats specifically on the exact 8 FHDMi images where v8.2 Ep60 exploded
    v75_fhdmi_by_name = {r["image"]: r for r in r_v75_fhdmi}
    v75_on_fhdmi8 = [v75_fhdmi_by_name[nm] for nm in FHDMI_EXPLODE_8]

    summary["part3_v75_15ep_spike_scan"] = {
        "v75_15ep_fhdmi_2019": s_v75_fhdmi,
        "v75_15ep_lcdmoire_100": s_v75_lcd,
        "v75_15ep_on_ep60_fhdmi_explode_8": v75_on_fhdmi8,
        "v82_15ep_lcdmoire_100": _summarize_scan(r_v82_15_lcd),
        "v82_15ep_on_ep60_fhdmi_explode_8": r_v82_15_f8,
    }
    (OUT_DIR / "exp33_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[EXP33 COMPLETE] Saved to {OUT_DIR / 'exp33_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
