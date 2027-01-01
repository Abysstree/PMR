"""Read-Only Diagnostic Scans for ACM MM 2027 Preparation (exp45).

Part 1 (`fhdmi`):
  Strict IEEE fp32 (`TF32=False, autocast=False`, `_pad_official`) evaluation of official
  700ep `MZNet-M` (`MZNet_M_UHDM.pth`, both `TLC=Off` and `TLC=On`) on all 2,019 unseen
  official `FHDMi-2019` test pairs, recording per-image PSNR, Mean-Aligned PSNR, SSIM,
  LPIPS, and activation maxima (`ending_max_abs`, `all_lka_max`, `raw_attn_max`, `all_sca_max`),
  completing the official `MZNet-S/M` stability motivation table alongside `exp43`.

Part 2 (`gamemoire`):
  Strictly read-only zero-shot baseline evaluation on the LOCKED `GameMoire-Dark-Aligned`
  `test_samples` split (`N = 119` pairs, 30 scenes, 4 devices: Canon 100D, HONOR Play 50,
  DJI Action 5 Pro, iPhone 17 Pro Max) under Protocol A (`camera_space_pairs/`, 1:1 native
  uninterpolated resolution, uniform `2048x2048` tile / `256px` overlap Hann-blended strict
  IEEE `fp32` across all neural models so 20.6 MP iPhone images never OOM on 16 GB VRAM).
  NEVER tune architectures or hyperparameters on this locked test split.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path

import cv2
import lpips
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from demo_test import build_model as build_esdnet, load_checkpoint as load_esdnet  # noqa: E402
from pmr_net.audit_rigorous_paper import _discover_fhdmi_official_test  # noqa: E402
from pmr_net.bench_mznet import load_mznet_model  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _pad_official, _unpad_official  # noqa: E402
from pmr_net.model_v7 import _LinearLKA  # noqa: E402
from pmr_net.model_v8 import build_pmrnet_v82  # noqa: E402
from pmr_net.run_mznet_variants_15ep import (  # noqa: E402
    _eval_dataset_strict_fp32,
    load_variant_ckpt,
)
from pmr_net.shootout_v76_v83_15ep import (  # noqa: E402
    _paired_stats_by_image,
    _summarize_activation,
)


def _load_numeric_csv_by_image(csv_path: Path) -> dict[str, dict]:
    out = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = {"image": r["image"]}
            for k, v in r.items():
                if k == "image":
                    continue
                if k == "is_val50":
                    d[k] = v == "1"
                else:
                    try:
                        d[k] = float(v)
                    except (ValueError, TypeError):
                        d[k] = v
            out[r["image"]] = d
    return out
from pmr_net.soft_knee import attach_soft_knee, load_soft_knee_spec  # noqa: E402

EXPS_ROOT = Path("/mnt/d/abyss/Projects/PMoireR/experiments")
EXP45_DIR = EXPS_ROOT / "exp45_mznet_m_fhdmi_and_gamemoire_baselines"
GAMEMOIRE_ROOT = Path("/mnt/d/abyss/Projects/PMoireR/datasets_selfbuild/GameMoire-Dark-Aligned")

CKPTS = {
    "esdnet_base": REPO_ROOT / "baselines" / "UHDM" / "pretrain_model" / "uhdm_checkpoint.pth",
    "mznet_s_700ep": REPO_ROOT / "baselines" / "MZNet" / "checkpoints" / "MZNet_S_UHDM.pth",
    "mznet_m_700ep": REPO_ROOT / "baselines" / "MZNet" / "checkpoints" / "MZNet_M_UHDM.pth",
    "v82_ep100_orig": REPO_ROOT / "outputs" / "long_v82_100ep" / "milestone_ep100.pth",
    "v82_ep100_softknee": REPO_ROOT / "outputs" / "long_v82_softknee_ep59to100" / "milestone_ep100.pth",
    "v82_softknee_spec": REPO_ROOT / "outputs" / "long_v82_softknee_ep59to100" / "softknee_thresholds_4k.json",
}


def _set_strict_ieee_fp32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _extract_fullres_output(out, target_hw: tuple[int, int]) -> torch.Tensor:
    if isinstance(out, (tuple, list)):
        for t in out:
            if isinstance(t, torch.Tensor) and tuple(t.shape[-2:]) == target_hw:
                return t
        raise RuntimeError(f"No output tensor matched shape {target_hw}: {[tuple(t.shape) for t in out]}")
    if tuple(out.shape[-2:]) != target_hw:
        raise RuntimeError(f"Output shape {tuple(out.shape[-2:])} != target {target_hw}")
    return out


class _UniversalActivationProbe:
    """Tracks ending, LKA output, raw LKA attn (conv1), and SCA maxima for MZNet & PMRNet."""

    def __init__(self, model: nn.Module):
        self.handles: list = []
        self.reset()
        for nm, mod in model.named_modules():
            if nm == "ending" or nm.endswith(".ending") or nm == "out_1" or nm.endswith(".out_1"):
                self.handles.append(mod.register_forward_hook(self._make_hook("ending")))
            elif isinstance(mod, _LinearLKA) or nm.endswith(".LKA") or nm.endswith(".lka"):
                self.handles.append(mod.register_forward_hook(self._make_hook("lka")))
                if hasattr(mod, "conv1"):
                    self.handles.append(mod.conv1.register_forward_hook(self._make_hook("raw_attn")))
            elif nm.endswith(".SCA") or nm.endswith(".sca") or nm.endswith(".lsca"):
                self.handles.append(mod.register_forward_hook(self._make_hook("sca")))

    def reset(self):
        self.max_vals = {"ending": 0.0, "lka": 0.0, "raw_attn": 0.0, "sca": 0.0}

    def _make_hook(self, key: str):
        def _hook(_mod, _inp, out):
            if isinstance(out, torch.Tensor):
                v = float(out.detach().abs().max().item())
                if v > self.max_vals[key]:
                    self.max_vals[key] = v
        return _hook

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


def _load_v82_ep100(softknee: bool, device: torch.device) -> nn.Module:
    model = build_pmrnet_v82().to(device)
    if softknee:
        spec = load_soft_knee_spec(CKPTS["v82_softknee_spec"])
        stats = attach_soft_knee(
            model,
            spec["q_out"],
            spec["q_mul"],
            t_mult=spec["t_mult"],
            m_mult=spec["m_mult"],
            scope=spec.get("scope", "both"),
            target=spec.get("target", "lka"),
        )
        print(f"  [Soft-Knee] Attached: {stats}", flush=True)
        ckpt_path = CKPTS["v82_ep100_softknee"]
    else:
        ckpt_path = CKPTS["v82_ep100_orig"]
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = raw["ema"] if isinstance(raw, dict) and "ema" in raw else raw
    missing, unexpected = model.load_state_dict(sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"v8.2 state_dict mismatch: missing={missing}, unexpected={unexpected}")
    return model.to(device).eval()


def _make_hann_window_2d(h: int, w: int, device: torch.device) -> torch.Tensor:
    wy = torch.hann_window(h, periodic=False, dtype=torch.float32, device=device).clamp_min(1e-3)
    wx = torch.hann_window(w, periodic=False, dtype=torch.float32, device=device).clamp_min(1e-3)
    return (wy[:, None] * wx[None, :]).unsqueeze(0).unsqueeze(0)


def _tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    stride = tile - overlap
    starts = list(range(0, length - tile, stride))
    if not starts or starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


@torch.inference_mode()
def infer_tiled_strict_fp32(
    model: nn.Module,
    img_rgb_u8: np.ndarray,
    probe: _UniversalActivationProbe,
    device: torch.device,
    tile: int = 2048,
    overlap: int = 256,
) -> tuple[np.ndarray, dict]:
    """Uniform strict IEEE fp32 tiled inference with 2D Hann feather blending."""
    h, w, _ = img_rgb_u8.shape
    ys = _tile_starts(h, tile, overlap)
    xs = _tile_starts(w, tile, overlap)

    acc = torch.zeros((1, 3, h, w), dtype=torch.float32, device="cpu")
    wgt = torch.zeros((1, 1, h, w), dtype=torch.float32, device="cpu")
    win_cache: dict[tuple[int, int], torch.Tensor] = {}

    probe.reset()
    for y0 in ys:
        y1 = min(y0 + tile, h)
        th = y1 - y0
        for x0 in xs:
            x1 = min(x0 + tile, w)
            tw = x1 - x0
            patch = img_rgb_u8[y0:y1, x0:x1]
            t_in = (
                torch.from_numpy(np.ascontiguousarray(patch))
                .to(device=device, dtype=torch.float32)
                .permute(2, 0, 1)
                .unsqueeze(0)
                / 255.0
            )
            xp, pad_info = _pad_official(t_in)
            with torch.amp.autocast("cuda", enabled=False):
                raw_out = model(xp)
            out_full = _extract_fullres_output(raw_out, tuple(xp.shape[-2:])).float()
            y_tile = _unpad_official(out_full, pad_info).clamp(0.0, 1.0)

            key = (th, tw)
            if key not in win_cache:
                win_cache[key] = _make_hann_window_2d(th, tw, device=torch.device("cpu"))
            ww = win_cache[key]
            acc[:, :, y0:y1, x0:x1] += y_tile.cpu() * ww
            wgt[:, :, y0:y1, x0:x1] += ww

    out_rgb = (acc / wgt.clamp_min(1e-6)).squeeze(0).permute(1, 2, 0).numpy()
    out_u8 = np.clip(np.round(out_rgb * 255.0), 0.0, 255.0).astype(np.uint8)
    return out_u8, dict(probe.max_vals)


@torch.inference_mode()
def compute_gamemoire_metrics_gpu(
    pred_rgb_u8: np.ndarray,
    gt_rgb_u8: np.ndarray,
    lpips_spatial_fn,
    device: torch.device,
) -> dict[str, float]:
    """GPU float64 exact match to `GameMoire-Dark-Aligned/align_utils.py` (camera_cropped full mask)."""
    p = torch.from_numpy(np.ascontiguousarray(pred_rgb_u8)).to(device=device, dtype=torch.float64)
    g = torch.from_numpy(np.ascontiguousarray(gt_rgb_u8)).to(device=device, dtype=torch.float64)

    # 1. Standard RGB PSNR
    mse = ((p - g) ** 2).mean().item()
    psnr = float("inf") if mse <= 1e-12 else float(10.0 * np.log10((255.0**2) / mse))

    # 2. Per-channel affine white-balance / exposure-aligned PSNR-WB
    err2_sum = 0.0
    for c in range(3):
        x = p[..., c].reshape(-1)
        y = g[..., c].reshape(-1)
        xm = x.mean()
        ym = y.mean()
        dx = x - xm
        var_x = (dx * dx).mean()
        if var_x.item() > 1e-8:
            a = (dx * (y - ym)).mean() / var_x
            b = ym - a * xm
            x_corr = (a * x + b).clamp(0.0, 255.0)
        else:
            x_corr = torch.full_like(x, ym)
        err2_sum += ((x_corr - y) ** 2).mean().item()
    mse_wb = err2_sum / 3.0
    psnr_wb = float("inf") if mse_wb <= 1e-12 else float(10.0 * np.log10((255.0**2) / mse_wb))

    # 3. skimage-equivalent uniform 7x7 box SSIM (verified diff < 1e-6 vs scipy uniform_filter)
    x4 = p.permute(2, 0, 1).unsqueeze(0)
    y4 = g.permute(2, 0, 1).unsqueeze(0)

    def _box7(t: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(F.pad(t, (3, 3, 3, 3), mode="reflect"), kernel_size=7, stride=1)

    cov_norm = 49.0 / 48.0
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ux = _box7(x4)
    uy = _box7(y4)
    vx = cov_norm * (_box7(x4 * x4) - ux * ux)
    vy = cov_norm * (_box7(y4 * y4) - uy * uy)
    vxy = cov_norm * (_box7(x4 * y4) - ux * uy)
    s_map = ((2.0 * ux * uy + c1) * (2.0 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))
    ssim_val = float(s_map.mean().item())

    # 4. Exact spatial=True AlexNet LPIPS
    t_p = (x4.float() / 127.5) - 1.0
    t_g = (y4.float() / 127.5) - 1.0
    with torch.amp.autocast("cuda", enabled=False):
        lp_val = float(lpips_spatial_fn(t_p, t_g).mean().item())

    return {
        "psnr": round(psnr, 5),
        "psnr_wb": round(psnr_wb, 5),
        "ssim": round(ssim_val, 5),
        "lpips": round(lp_val, 5),
    }


def run_part1_mznet_m_fhdmi2019(device: torch.device):
    print("\n" + "=" * 88)
    print("[Part 1] Official 700ep MZNet-M Strict IEEE fp32 Scan on FHDMi-2019 (2,019 imgs, TLC=Off/On)")
    print("=" * 88, flush=True)
    EXP45_DIR.mkdir(parents=True, exist_ok=True)
    fhdmi_pairs = _discover_fhdmi_official_test(Path("/home/abyss/datasets/fhdmi_data/official_test"))
    print(f"Discovered FHDMi-2019 official test pairs: {len(fhdmi_pairs)}", flush=True)

    ssim_fn = OfficialUHDMSSIM().to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    modes_out = {}
    csv_paths = {}
    for mode_key, use_tlc in (("notlc", False), ("tlc", True)):
        csv_path = EXP45_DIR / f"mznet_m_official_700ep_{mode_key}_fhdmi2019.csv"
        csv_paths[mode_key] = csv_path
        model = load_mznet_model("UHDM_m.yml", CKPTS["mznet_m_700ep"], device, use_tlc=use_tlc)
        rows = _eval_dataset_strict_fp32(
            model,
            fhdmi_pairs,
            f"MZNet-M 700ep ({mode_key}) FHDMi-2019",
            device,
            ssim_fn,
            lpips_fn,
            csv_path,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

        summary = {
            "n": len(rows),
            "psnr": round(float(np.mean([r["psnr"] for r in rows])), 4),
            "psnr_mean_aligned": round(float(np.mean([r["psnr_mean_aligned"] for r in rows])), 4),
            "ssim": round(float(np.mean([r["ssim"] for r in rows])), 4),
            "lpips": round(float(np.mean([r["lpips"] for r in rows])), 4),
            **_summarize_activation(rows),
        }
        top_spikes = sorted(rows, key=lambda r: r["ending_max_abs"], reverse=True)[:15]
        modes_out[mode_key] = {
            "summary": summary,
            "top15_by_ending": top_spikes,
        }
        print(
            f"  >> MZNet-M 700ep [{mode_key}] FHDMi-2019: "
            f"PSNR={summary['psnr']:.4f} (Aln {summary['psnr_mean_aligned']:.4f}) "
            f"SSIM={summary['ssim']:.4f} LPIPS={summary['lpips']:.4f} | "
            f"end>1.4={summary['n_ending_gt1p4']} (>2.5={summary['n_ending_gt2p5']}) "
            f"max_end={summary['max_ending_abs']:.3f} max_lka={summary['max_lka_abs']:.1f} "
            f"max_raw_attn={summary['max_raw_attn_abs']:.1f} max_sca={summary['max_sca_abs']:.2f}",
            flush=True,
        )

    # Paired comparison vs key anchors on FHDMi-2019
    anchors = {
        "mznet_s_700ep_notlc": EXPS_ROOT / "exp43_mznet_s_repro_15ep" / "mznet_s_official_700ep_notlc_fhdmi2019.csv",
        "mznet_s_700ep_tlc": EXPS_ROOT / "exp43_mznet_s_repro_15ep" / "mznet_s_official_700ep_tlc_fhdmi2019.csv",
        "v82_ep100_orig": EXPS_ROOT / "exp31_v82_long_100ep" / "milestone_ep100" / "per_image_fhdmi2019_ep100.csv",
        "v82_ep100_softknee": EXPS_ROOT / "exp34_v82_softknee_ep59to100" / "milestone_ep100" / "per_image_fhdmi2019_ep100.csv",
        "v76_g12_15ep": EXPS_ROOT / "exp42_v76_g12_15ep" / "pmrnet_v76_g12_fhdmi2019.csv",
        "v83a_15ep": EXPS_ROOT / "exp37_v83a_bounded_lka_15ep" / "pmrnet_v83a_fhdmi2019.csv",
    }
    fhdmi_metrics = [("psnr", True), ("psnr_mean_aligned", True), ("ssim", True), ("lpips", False)]
    paired = {}
    for mk in ("notlc", "tlc"):
        cand_map = _load_numeric_csv_by_image(csv_paths[mk])
        paired[f"{mk}_minus_anchors"] = {}
        for aname, apath in anchors.items():
            if apath.is_file():
                ref_map = _load_numeric_csv_by_image(apath)
                paired[f"{mk}_minus_anchors"][aname] = _paired_stats_by_image(
                    cand_map, ref_map, fhdmi_metrics
                )

    report = {
        "protocol": "Exact IEEE fp32 (TF32=False, autocast=False) + Official ECCV22 Centered Mean Pad (_pad_official)",
        "ckpt": str(CKPTS["mznet_m_700ep"]),
        "dataset": "FHDMi-2019 official test (2,019 pairs)",
        "modes": modes_out,
        "paired_bootstrap_10k": paired,
    }
    out_json = EXP45_DIR / "mznet_m_official_700ep_fhdmi2019_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Part 1 report -> {out_json}", flush=True)


def run_part2_gamemoire_test119(device: torch.device, tile: int = 2048, overlap: int = 256):
    print("\n" + "=" * 88)
    print(f"[Part 2] Locked GameMoire-Dark-Aligned test_samples (N=119) Read-Only Zero-Shot Eval (tile={tile}, ov={overlap})")
    print("=" * 88, flush=True)
    EXP45_DIR.mkdir(parents=True, exist_ok=True)

    index_df = pd.read_csv(GAMEMOIRE_ROOT / "aligned_index.csv")
    index_map = {row["sample_id"]: row for row in index_df.to_dict(orient="records")}
    sample_ids = [
        line.strip()
        for line in (GAMEMOIRE_ROOT / "splits" / "test_samples.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(sample_ids) == 119, f"Expected 119 locked test samples, got {len(sample_ids)}"

    lpips_spatial = lpips.LPIPS(net="alex", spatial=True).to(device).eval()

    model_specs = [
        ("input_raw", "Input (No-Demoiré Raw)"),
        ("esdnet_base_150ep", "ESDNet-Base (Official 150ep)"),
        ("mznet_s_700ep_tlc", "MZNet-S (Official 700ep, TLC=On)"),
        ("mznet_m_700ep_tlc", "MZNet-M (Official 700ep, TLC=On)"),
        ("pmrnet_v82_ep100_orig", "PMRNet-v8.2 (Ep 100 Orig, 1/7 budget)"),
        ("pmrnet_v82_ep100_softknee", "PMRNet-v8.2 (Ep 100 Soft-Knee, Studio v0.3)"),
    ]

    all_summaries = {}
    csv_map = {}

    for mkey, mlabel in model_specs:
        csv_path = EXP45_DIR / f"gamemoire_test119_{mkey}.csv"
        csv_map[mkey] = csv_path
        if csv_path.is_file():
            df = pd.read_csv(csv_path)
            if len(df) == len(sample_ids) and "psnr_wb" in df.columns:
                print(f"  [Cached] {csv_path.name} ({len(df)} imgs)", flush=True)
                all_summaries[mkey] = _summarize_gamemoire_df(mlabel, df)
                continue

        print(f"\n  >>> Evaluating [{mkey}] {mlabel} ...", flush=True)
        model = None
        probe = None
        if mkey == "esdnet_base_150ep":
            model = build_esdnet("base").to(device)
            load_esdnet(model, CKPTS["esdnet_base"], device)
            model.eval()
            probe = _UniversalActivationProbe(model)
        elif mkey == "mznet_s_700ep_tlc":
            model = load_variant_ckpt("mznet_s", use_tlc=True, ckpt_path=CKPTS["mznet_s_700ep"], device=device)
            probe = _UniversalActivationProbe(model)
        elif mkey == "mznet_m_700ep_tlc":
            model = load_mznet_model("UHDM_m.yml", CKPTS["mznet_m_700ep"], device, use_tlc=True)
            probe = _UniversalActivationProbe(model)
        elif mkey == "pmrnet_v82_ep100_orig":
            model = _load_v82_ep100(softknee=False, device=device)
            probe = _UniversalActivationProbe(model)
        elif mkey == "pmrnet_v82_ep100_softknee":
            model = _load_v82_ep100(softknee=True, device=device)
            probe = _UniversalActivationProbe(model)

        rows = []
        t0 = time.perf_counter()
        for idx, sid in enumerate(sample_ids, 1):
            meta = index_map[sid]
            mo_bgr = cv2.imread(str(GAMEMOIRE_ROOT / meta["cam_moire_path"]))
            gt_bgr = cv2.imread(str(GAMEMOIRE_ROOT / meta["cam_gt_path"]))
            mo_rgb = cv2.cvtColor(mo_bgr, cv2.COLOR_BGR2RGB)
            gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)

            if model is None:
                pred_rgb = mo_rgb
                act = {"ending": 0.0, "lka": 0.0, "raw_attn": 0.0, "sca": 0.0}
            else:
                pred_rgb, act = infer_tiled_strict_fp32(model, mo_rgb, probe, device, tile=tile, overlap=overlap)

            met = compute_gamemoire_metrics_gpu(pred_rgb, gt_rgb, lpips_spatial, device)
            rows.append(
                {
                    "image": sid,
                    "scene_id": meta["scene_id"],
                    "category": meta["category"],
                    "device_tag": meta["device_tag"],
                    "width": int(gt_rgb.shape[1]),
                    "height": int(gt_rgb.shape[0]),
                    **met,
                    "ending_max_abs": round(act["ending"], 4),
                    "all_lka_max": round(act["lka"], 3),
                    "raw_attn_max": round(act["raw_attn"], 3),
                    "all_sca_max": round(act["sca"], 3),
                }
            )
            if idx % 30 == 0 or idx == len(sample_ids):
                print(
                    f"    {idx:3d}/{len(sample_ids)} | PSNR={np.mean([r['psnr'] for r in rows]):.3f} "
                    f"PSNR-WB={np.mean([r['psnr_wb'] for r in rows]):.3f} "
                    f"SSIM={np.mean([r['ssim'] for r in rows]):.4f} LPIPS={np.mean([r['lpips'] for r in rows]):.4f} | "
                    f"max_end={max(r['ending_max_abs'] for r in rows):.2f} ({time.perf_counter() - t0:.0f}s)",
                    flush=True,
                )

        if probe is not None:
            probe.close()
        if model is not None:
            del model
        gc.collect()
        torch.cuda.empty_cache()

        df = pd.DataFrame(rows)
        tmp = csv_path.with_suffix(".csv.tmp")
        df.to_csv(tmp, index=False)
        tmp.replace(csv_path)
        all_summaries[mkey] = _summarize_gamemoire_df(mlabel, df)

    # Paired Bootstrap/Wilcoxon tests (10,000 iter) across key pairs
    paired_pairs = [
        ("pmrnet_v82_ep100_softknee", "mznet_m_700ep_tlc"),
        ("pmrnet_v82_ep100_softknee", "mznet_s_700ep_tlc"),
        ("pmrnet_v82_ep100_softknee", "esdnet_base_150ep"),
        ("pmrnet_v82_ep100_softknee", "pmrnet_v82_ep100_orig"),
        ("pmrnet_v82_ep100_softknee", "input_raw"),
        ("pmrnet_v82_ep100_orig", "mznet_m_700ep_tlc"),
        ("mznet_m_700ep_tlc", "mznet_s_700ep_tlc"),
        ("mznet_m_700ep_tlc", "esdnet_base_150ep"),
        ("mznet_m_700ep_tlc", "input_raw"),
    ]
    paired_out = {}
    gm_metrics = [("psnr", True), ("psnr_wb", True), ("ssim", True), ("lpips", False)]
    loaded = {k: _load_numeric_csv_by_image(v) for k, v in csv_map.items()}
    for a, b in paired_pairs:
        paired_out[f"{a}_minus_{b}"] = _paired_stats_by_image(
            loaded[a], loaded[b], gm_metrics
        )

    summary_json = {
        "protocol": (
            f"Locked GameMoire-Dark-Aligned test_samples (N=119, 30 scenes, 4 devices) · "
            f"Protocol A camera_space_pairs (1:1 uninterpolated) · Strict IEEE fp32 · "
            f"Uniform tiled inference (tile={tile}, overlap={overlap}, 2D Hann blend) · READ-ONLY"
        ),
        "models": all_summaries,
        "paired_bootstrap_10k": paired_out,
    }
    out_json = EXP45_DIR / "gamemoire_test119_summary.json"
    out_json.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print(f"\nSaved Part 2 summary -> {out_json}", flush=True)


def _summarize_gamemoire_act(df: pd.DataFrame) -> dict:
    return {
        "n_ending_gt1p4": int((df["ending_max_abs"] > 1.4).sum()),
        "n_ending_gt2p5": int((df["ending_max_abs"] > 2.5).sum()),
        "max_ending_abs": round(float(df["ending_max_abs"].max()), 4),
        "max_lka_abs": round(float(df["all_lka_max"].max()), 3),
        "p99_lka_abs": round(float(np.percentile(df["all_lka_max"].to_numpy(), 99)), 3),
        "max_raw_attn_abs": round(float(df["raw_attn_max"].max()), 3),
        "max_sca_abs": round(float(df["all_sca_max"].max()), 3),
    }


def _summarize_gamemoire_df(label: str, df: pd.DataFrame) -> dict:
    rows_dict = df.to_dict(orient="records")
    top_end = sorted(rows_dict, key=lambda r: float(r["ending_max_abs"]), reverse=True)[:5]
    return {
        "label": label,
        "n": int(len(df)),
        "overall": {
            "psnr": round(float(df["psnr"].mean()), 4),
            "psnr_wb": round(float(df["psnr_wb"].mean()), 4),
            "ssim": round(float(df["ssim"].mean()), 4),
            "lpips": round(float(df["lpips"].mean()), 4),
            **_summarize_gamemoire_act(df),
        },
        "per_device": {
            dev: {
                "n": int(len(g)),
                "psnr": round(float(g["psnr"].mean()), 4),
                "psnr_wb": round(float(g["psnr_wb"].mean()), 4),
                "ssim": round(float(g["ssim"].mean()), 4),
                "lpips": round(float(g["lpips"].mean()), 4),
                "n_end_gt1p4": int((g["ending_max_abs"] > 1.4).sum()),
                "max_end": round(float(g["ending_max_abs"].max()), 3),
            }
            for dev, g in df.groupby("device_tag")
        },
        "per_game": {
            cat: {
                "n": int(len(g)),
                "psnr": round(float(g["psnr"].mean()), 4),
                "psnr_wb": round(float(g["psnr_wb"].mean()), 4),
                "ssim": round(float(g["ssim"].mean()), 4),
                "lpips": round(float(g["lpips"].mean()), 4),
            }
            for cat, g in df.groupby("category")
        },
        "top5_by_ending": [
            {
                "image": r["image"],
                "device_tag": r["device_tag"],
                "psnr": r["psnr"],
                "psnr_wb": r["psnr_wb"],
                "ending_max_abs": r["ending_max_abs"],
                "all_lka_max": r["all_lka_max"],
                "all_sca_max": r["all_sca_max"],
            }
            for r in top_end
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["all", "fhdmi", "gamemoire"], default="all")
    parser.add_argument("--tile", type=int, default=2048)
    parser.add_argument("--overlap", type=int, default=256)
    args = parser.parse_args()

    _set_strict_ieee_fp32()
    device = torch.device("cuda")
    t0 = time.perf_counter()
    if args.part in ("all", "fhdmi"):
        run_part1_mznet_m_fhdmi2019(device)
    if args.part in ("all", "gamemoire"):
        run_part2_gamemoire_test119(device, tile=args.tile, overlap=args.overlap)
    print(f"\nALL DONE in {(time.perf_counter() - t0) / 60.0:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
