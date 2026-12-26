"""Official Paper-Grade Benchmark + 18MP Canon OOD Probe for 2025 SOTA MZNet (Moire-Zero).

Evaluates official pretrained `MZNet_M_UHDM.pth` (and optionally `MZNet_S_UHDM.pth`) on:
1. Full 500-image 4K UHDM official fp32 benchmark (PSNR, SSIM, LPIPS, latency, Clean-ID-50)
   using our verified bit-exact ECCV 2022 UHDM ruler + MZNet's official reflect-pad/32 protocol.
2. Exact TLC ablation on Val50-4K (`MZNetLocal` with TLC=2.0 vs raw `MZNet` without TLC).
3. Exact 5-image high-grid forensic table (`0030, 0070, 0080, 0110, 0120`) to check `x + inp` behavior.
4. Real-world 18MP Canon DSLR OOD photos (`ui_02_02`, `game_02_02`, `text_04_01`, `photo_03_02`)
   with calibrated pure-background `stripe_probe` & 1:1 high-res visual comparisons against
   Official 150-ep ESDNet-Base -> saved to `D:/abyss/Projects/PMoireR/experiments/exp17_mznet_baseline/`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image, ImageOps
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr, _pad_official, _unpad_official  # noqa: E402
from pmr_net.shootout_2ep import save_strip  # noqa: E402
from pmr_net.stripe_probe import CLEAN_ROIS, measure_roi_moire  # noqa: E402
from pmr_net.train_g4_sota import VISUAL_TARGETS, _ensure_esdnet_refs  # noqa: E402

MZNET_DIR = REPO_ROOT / "baselines" / "MZNet"
OUT_EXP = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp17_mznet_baseline")
REF_CACHE_DIR = REPO_ROOT / "outputs" / "esdnet_g4_uhdm_100ep" / "esd150_refs"


def _load_mznet_module():
    spec = importlib.util.spec_from_file_location("mznet_mod", str(MZNET_DIR / "models" / "mznet.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _d2n(d):
    ns = argparse.Namespace()
    for k, v in d.items():
        setattr(ns, k, _d2n(v) if isinstance(v, dict) else v)
    return ns


def load_mznet_model(cfg_name: str, ckpt_path: Path, device: torch.device, use_tlc: bool = True):
    mod = _load_mznet_module()
    cfg = _d2n(yaml.safe_load((MZNET_DIR / "configs" / cfg_name).read_text(encoding="utf-8")))
    model = (mod.MZNetLocal(cfg) if use_tlc else mod.MZNet(cfg)).to(device).eval()

    raw_ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = raw_ck["state_dict"] if isinstance(raw_ck, dict) and "state_dict" in raw_ck else raw_ck
    clean_sd = {}
    for k, v in sd.items():
        nk = k
        if nk.startswith("module."):
            nk = nk[len("module.") :]
        if nk.startswith("mznet."):
            nk = nk[len("mznet.") :]
        clean_sd[nk] = v
    missing, unexpected = model.load_state_dict(clean_sd, strict=False)
    print(f"[Load {cfg_name} TLC={use_tlc}] ckpt={ckpt_path.name} | missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    if missing:
        print("  missing sample:", missing[:5], flush=True)
    if unexpected:
        print("  unexpected sample:", unexpected[:5], flush=True)
    return model


@torch.inference_mode()
def run_mznet_pad32(model, x: torch.Tensor) -> torch.Tensor:
    """Official MZNet evaluate.py reflect-pad to multiple of 32."""
    _, _, h, w = x.shape
    h32 = int(32 * math.ceil(h / 32.0))
    w32 = int(32 * math.ceil(w / 32.0))
    xp = F.pad(x, (0, w32 - w, 0, h32 - h), mode="reflect")
    out = model(xp)[2]  # returns (out2, out3, pred_x)
    return out[:, :, :h, :w].float().clamp(0.0, 1.0)


@torch.inference_mode()
def infer_mznet_tiled(model, rgb_u8: np.ndarray, device: torch.device, tile: int = 2048, overlap: int = 128) -> np.ndarray:
    h, w = rgb_u8.shape[:2]
    if max(h, w) <= 2560:
        x = torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        y = run_mznet_pad32(model, x)[0].permute(1, 2, 0).cpu().numpy()
        return (y * 255.0 + 0.5).astype(np.uint8)

    acc = np.zeros((h, w, 3), dtype=np.float32)
    wacc = np.zeros((h, w, 1), dtype=np.float32)
    step = tile - overlap
    ys = list(range(0, max(1, h - tile + 1), step))
    if ys[-1] + tile < h:
        ys.append(max(0, h - tile))
    xs = list(range(0, max(1, w - tile + 1), step))
    if xs[-1] + tile < w:
        xs.append(max(0, w - tile))
    for y0 in ys:
        y1 = min(h, y0 + tile)
        for x0 in xs:
            x1 = min(w, x0 + tile)
            patch = rgb_u8[y0:y1, x0:x1]
            ph, pw = patch.shape[:2]
            t = torch.from_numpy(patch.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            yp = run_mznet_pad32(model, t)[0].permute(1, 2, 0).cpu().numpy()
            wy = np.ones((ph, 1), dtype=np.float32)
            wx = np.ones((1, pw), dtype=np.float32)
            if y0 > 0:
                wy[:overlap, 0] = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
            if y1 < h:
                wy[-overlap:, 0] = np.linspace(1.0, 0.0, overlap, dtype=np.float32)
            if x0 > 0:
                wx[0, :overlap] = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
            if x1 < w:
                wx[0, -overlap:] = np.linspace(1.0, 0.0, overlap, dtype=np.float32)
            wt = (wy * wx)[:, :, None]
            acc[y0:y1, x0:x1] += yp * wt
            wacc[y0:y1, x0:x1] += wt
    return (np.clip(acc / np.maximum(wacc, 1e-6), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def main():
    OUT_EXP.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    pairs = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))
    val50 = pairs[::10][:50]

    ssim_fn = OfficialUHDMSSIM().to(dev)
    lpips_fn = lpips.LPIPS(net="alex").to(dev).eval()

    ckpt_m = MZNET_DIR / "checkpoints" / "MZNet_M_UHDM.pth"
    model_m = load_mznet_model("UHDM_m.yml", ckpt_m, dev, use_tlc=True)
    n_params = sum(p.numel() for p in model_m.parameters()) / 1e6

    # 1. Official Full-500 4K UHDM fp32 benchmark (+ Clean-ID-50)
    psnrs, ssims, lpipss, times = [], [], [], []
    t_wall = time.perf_counter()
    with torch.inference_mode():
        for idx, (mp, gp) in enumerate(tqdm(pairs, desc="Official UHDM-500 [MZNet-M]")):
            with Image.open(mp) as im:
                x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
            with Image.open(gp) as im:
                g = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            y = run_mznet_pad32(model_m, x)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            psnrs.append(_official_psnr(y, g))
            ssims.append(float(ssim_fn(y, g).item()))
            lpipss.append(float(lpips_fn.forward(y, g, normalize=True).item()))
            if idx >= 5:
                times.append(dt)

        # Clean-ID-50
        id_p, id_s, id_l = [], [], []
        for _, gp in tqdm(pairs[:50], desc="Clean-ID (50) [MZNet-M]"):
            with Image.open(gp) as im:
                g = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
            y = run_mznet_pad32(model_m, g)
            id_p.append(_official_psnr(y, g))
            id_s.append(float(ssim_fn(y, g).item()))
            id_l.append(float(lpips_fn.forward(y, g, normalize=True).item()))

    full500_res = {
        "model": "MZNet-M (Official Pretrained, TLC=2.0)",
        "ckpt": str(ckpt_m),
        "n_images": len(pairs),
        "amp": "fp32",
        "params_M": round(n_params, 3),
        "psnr": round(float(np.mean(psnrs)), 4),
        "ssim": round(float(np.mean(ssims)), 4),
        "lpips": round(float(np.mean(lpipss)), 4),
        "avg_infer_ms": round(float(np.mean(times) * 1000.0), 2),
        "wall_s": round(time.perf_counter() - t_wall, 1),
        "clean_identity_50": {
            "psnr": round(float(np.mean(id_p)), 4),
            "ssim": round(float(np.mean(id_s)), 4),
            "lpips": round(float(np.mean(id_l)), 4),
        },
    }
    print("\n[Official Full-500 4K UHDM — MZNet-M]", json.dumps(full500_res, indent=2), flush=True)

    # 2. Exact TLC Ablation on Val50-4K + 5-image high-grid forensic probe
    model_no_tlc = load_mznet_model("UHDM_m.yml", ckpt_m, dev, use_tlc=False)
    p_tlc, s_tlc, l_tlc = [], [], []
    p_no, s_no, l_no = [], [], []
    grid_5 = {}
    with torch.inference_mode():
        for idx, (mp, gp) in enumerate(val50):
            with Image.open(mp) as im:
                x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
            with Image.open(gp) as im:
                g = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
            yt = run_mznet_pad32(model_m, x)
            yn = run_mznet_pad32(model_no_tlc, x)
            p_tlc.append(_official_psnr(yt, g))
            s_tlc.append(float(ssim_fn(yt, g).item()))
            l_tlc.append(float(lpips_fn.forward(yt, g, normalize=True).item()))
            p_no.append(_official_psnr(yn, g))
            s_no.append(float(ssim_fn(yn, g).item()))
            l_no.append(float(lpips_fn.forward(yn, g, normalize=True).item()))
            if idx in (3, 7, 8, 11, 12):
                def _dx(t):
                    return round(float((t[:, :, :, 1:] - t[:, :, :, :-1]).pow(2).mean().sqrt().item()), 4)
                grid_5[mp.name] = {
                    "dx_in": _dx(x),
                    "dx_gt": _dx(g),
                    "mznet_m_tlc": {"psnr": round(p_tlc[-1], 3), "ssim": round(s_tlc[-1], 4), "dx": _dx(yt)},
                }
    del model_no_tlc
    torch.cuda.empty_cache()

    tlc_ablation = {
        "val50_with_tlc": {"psnr": round(float(np.mean(p_tlc)), 4), "ssim": round(float(np.mean(s_tlc)), 4), "lpips": round(float(np.mean(l_tlc)), 4)},
        "val50_without_tlc": {"psnr": round(float(np.mean(p_no)), 4), "ssim": round(float(np.mean(s_no)), 4), "lpips": round(float(np.mean(l_no)), 4)},
        "delta_tlc_gain": round(float(np.mean(p_tlc) - np.mean(p_no)), 4),
    }

    # 3. Real-world 18MP Canon OOD Probe + High-res 1:1 visual strips vs Official 150-ep ESDNet-Base
    refs = _ensure_esdnet_refs(REF_CACHE_DIR, dev)
    probe_out = {}
    for nm, p, roi_k, crop_cfg in VISUAL_TARGETS:
        if nm not in refs:
            continue
        raw = refs[nm]["raw_18mp"]
        y_mz = infer_mznet_tiled(model_m, raw, dev)
        panels = [(raw, "1:1 Input")]
        if "esd_18mp" in refs[nm]:
            panels.append((refs[nm]["esd_18mp"], "1:1 Official ESDNet-Base (150ep)"))
        panels.append((y_mz, "1:1 Official MZNet-M (UHDM)"))
        save_strip(panels, OUT_EXP / f"{nm}_1to1_crop.jpg", crop_box=crop_cfg)

        if roi_k is not None:
            raw_1920 = refs[nm]["raw_1920"]
            y_mz_1920 = infer_mznet_tiled(model_m, raw_1920, dev)
            probe_out[f"{nm}_native18mp"] = {
                "input": measure_roi_moire(raw, CLEAN_ROIS[roi_k]),
                "esdnet_150ep": measure_roi_moire(refs[nm]["esd_18mp"], CLEAN_ROIS[roi_k]) if "esd_18mp" in refs[nm] else None,
                "mznet_m": measure_roi_moire(y_mz, CLEAN_ROIS[roi_k]),
            }
            probe_out[f"{nm}_1920p"] = {
                "input": measure_roi_moire(raw_1920, CLEAN_ROIS[roi_k]),
                "esdnet_150ep": measure_roi_moire(refs[nm]["esd_1920"], CLEAN_ROIS[roi_k]) if "esd_1920" in refs[nm] else None,
                "mznet_m": measure_roi_moire(y_mz_1920, CLEAN_ROIS[roi_k]),
            }
            if nm == "ui_02_02":
                p1920 = [(raw_1920, "ui_02_02 1920p Input")]
                if "esd_1920" in refs[nm]:
                    p1920.append((refs[nm]["esd_1920"], "Official ESDNet-Base (150ep)"))
                p1920.append((y_mz_1920, "Official MZNet-M (UHDM)"))
                save_strip(p1920, OUT_EXP / "ui_02_02_1920p_compare.jpg", resize_w=960)

    # Also test MZNet-S if downloaded (quick Val50 check)
    ckpt_s = MZNET_DIR / "checkpoints" / "MZNet_S_UHDM.pth"
    mznet_s_val50 = None
    if ckpt_s.exists() and ckpt_s.stat().st_size > 1_000_000:
        del model_m
        torch.cuda.empty_cache()
        model_s = load_mznet_model("UHDM_s.yml", ckpt_s, dev, use_tlc=True)
        ps, ss, ls = [], [], []
        with torch.inference_mode():
            for mp, gp in val50:
                with Image.open(mp) as im:
                    x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
                with Image.open(gp) as im:
                    g = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
                y = run_mznet_pad32(model_s, x)
                ps.append(_official_psnr(y, g))
                ss.append(float(ssim_fn(y, g).item()))
                ls.append(float(lpips_fn.forward(y, g, normalize=True).item()))
        mznet_s_val50 = {"psnr": round(float(np.mean(ps)), 4), "ssim": round(float(np.mean(ss)), 4), "lpips": round(float(np.mean(ls)), 4)}

    summary = {
        "official_uhdm500_mznet_m": full500_res,
        "tlc_ablation_val50": tlc_ablation,
        "mznet_s_val50": mznet_s_val50,
        "grid_forensic_5img": grid_5,
        "stripe_probe": probe_out,
    }
    (OUT_EXP / "mznet_baseline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ MZNet BASELINE FULL SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
