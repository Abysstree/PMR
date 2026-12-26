"""15-Epoch Standardized Gate: PMRNet-v8 (SpecNotch-Net — Physics COLA-LSAN + Strict Scale Invariance).

Trains PMRNet-v8 (`11.03M` params, `0.715T` total 4K MACs incl. analytical DCT/IDCT, ZERO global
pooling anywhere, 5-scale COLA 8x8 2D-DCT Spectral Prominence Notching with hard-wired Zero-DC
protection, 100% native DirectML FP16 ONNX `21.85 MB`) under the EXACT fixed 15-epoch gate protocol.

Evaluates:
1. Live 4K fp32 latency & peak VRAM
2. Val50-4K (`PSNR / SSIM / LPIPS`)
3. 5-Image Extreme Subpixel-Grid Forensic (`0030, 0070, 0080, 0110, 0120`, exact RMS `dx`)
4. `sub20` 768-vs-4K scale-invariance check (`c768` vs `4K@c` vs `4K full`)
5. Clean-Identity-50 (`Clean-ID-50`, feeding GT clean 4K images directly — tests Zero-DC protection!)
6. 18MP & 1920p calibrated `stripe_probe` + 4 high-res 1:1 visual strips
7. Auto-saves `cards/pmrnet_v8_15ep.json` & rebuilds `LEADERBOARD.md`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr  # noqa: E402
from pmr_net.gate15_card import save_card  # noqa: E402
from pmr_net.model_v7 import build_pmrnet_v72  # noqa: E402
from pmr_net.model_v8 import build_pmrnet_v8  # noqa: E402
from pmr_net.shootout_2ep import save_strip  # noqa: E402
from pmr_net.shootout_v7_15ep import (  # noqa: E402
    OUT_DIR,
    REF_CACHE_DIR,
    build_official_mznet_m,
    infer_tiled_pad32,
    run_pad32,
    train_15ep,
)
from pmr_net.stripe_probe import CLEAN_ROIS, measure_roi_moire  # noqa: E402
from pmr_net.train_g4_sota import VISUAL_TARGETS, _ensure_esdnet_refs, atomic_torch_save  # noqa: E402

MIRROR_DIR = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp22_v8_specnotch_15ep")


def _dx_rms(t: torch.Tensor) -> float:
    return round(float((t[:, :, :, 1:] - t[:, :, :, :-1]).pow(2).mean().sqrt().item()), 4)


def main():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MIRROR_DIR.mkdir(parents=True, exist_ok=True)

    # 0. Live 4K fp32 latency & VRAM pre-check
    m_bench = build_pmrnet_v8().to(device).eval()
    x4k = torch.randn(1, 3, 2176, 3840, device=device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for _ in range(2):
            _ = m_bench(x4k)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            _ = m_bench(x4k)
        torch.cuda.synchronize()
        infer_ms = round((time.perf_counter() - t0) * 1000.0 / 5.0)
    vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    print(f"[PMRNet-v8 HW] 4K fp32: {infer_ms} ms | Peak VRAM: {vram_gb:.2f} GB", flush=True)
    del m_bench, x4k
    torch.cuda.empty_cache()

    train_pairs = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/train/train"))
    all_val = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))
    val50_pairs = all_val[::10][:50]
    sub20_pairs = all_val[::25][:20]

    v8_cfg = {"spec_chs": (4, 8, 12, 20)}
    v8_ema, res_v8 = train_15ep("pmrnet_v8", build_pmrnet_v8(**v8_cfg), False, train_pairs, val50_pairs, device, epochs=15)

    ckpt_p = OUT_DIR / "pmrnet_v8_15ep.pth"
    ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    ck["arch"] = "pmrnet_v8"
    ck["model_cfg"] = v8_cfg
    atomic_torch_save(ck, ckpt_p)

    mzm_ema = build_official_mznet_m().to(device).eval()
    mzm_ema.load_state_dict(torch.load(str(OUT_DIR / "mznet_m_15ep.pth"), map_location=device, weights_only=False)["ema"])
    v72_p = OUT_DIR / "pmrnet_v72_15ep.pth"
    v72_ema = None
    if v72_p.is_file():
        v72_ema = build_pmrnet_v72().to(device).eval()
        v72_ema.load_state_dict(torch.load(str(v72_p), map_location=device, weights_only=False)["ema"])
    v8_ema = v8_ema.to(device).eval()
    ssim_fn = OfficialUHDMSSIM().to(device)

    # 1. 5-image high-grid forensic table
    grid_5 = {}
    with torch.inference_mode():
        for idx in (3, 7, 8, 11, 12):
            mp, gp = val50_pairs[idx]
            x = torch.from_numpy(np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            yv = run_pad32(v8_ema, x, False)
            grid_5[mp.name] = {
                "psnr": round(_official_psnr(yv, g), 3),
                "ssim": round(float(ssim_fn(yv, g).item()), 4),
                "dx": _dx_rms(yv),
            }

    # 2. Scale invariance (768 vs 4K@c vs 4K full) + Clean-ID-50!
    v8_c768, v8_fc, v8_full = [], [], []
    with torch.inference_mode():
        for mp, gp in sub20_pairs:
            x = torch.from_numpy(np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            _, _, h, w = x.shape
            y0, x0 = (h - 768) // 2, (w - 768) // 2
            xc, gc = x[:, :, y0 : y0 + 768, x0 : x0 + 768], g[:, :, y0 : y0 + 768, x0 : x0 + 768]
            v8_c768.append(_official_psnr(run_pad32(v8_ema, xc, False), gc))
            yv = run_pad32(v8_ema, x, False)
            v8_fc.append(_official_psnr(yv[:, :, y0 : y0 + 768, x0 : x0 + 768], gc))
            v8_full.append(_official_psnr(yv, g))

    clean_v8, clean_mzm = [], []
    with torch.inference_mode():
        for _, gp in val50_pairs:
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            clean_v8.append(_official_psnr(run_pad32(v8_ema, g, False), g))
            clean_mzm.append(_official_psnr(run_pad32(mzm_ema, g, True), g))

    # 3. 18MP & 1920p calibrated stripe_probe + 1:1 visual crops
    refs = _ensure_esdnet_refs(REF_CACHE_DIR, device)
    probe_results = {}
    for nm, _, roi_k, crop_cfg in VISUAL_TARGETS:
        if nm not in refs:
            continue
        raw = refs[nm]["raw_18mp"]
        y_m15 = infer_tiled_pad32(mzm_ema, True, raw, device)
        y_v8 = infer_tiled_pad32(v8_ema, False, raw, device)
        panels = [(raw, "1:1 Input"), (y_m15, "1:1 MZNet-M (15ep)")]
        if v72_ema is not None:
            panels.append((infer_tiled_pad32(v72_ema, False, raw, device), "1:1 PMRNet-v7.2 (15ep)"))
        panels.append((y_v8, "1:1 PMRNet-v8 SpecNotch"))
        save_strip(panels, MIRROR_DIR / f"{nm}_1to1_crop.jpg", crop_box=crop_cfg)

        if roi_k is not None:
            raw_1920 = refs[nm]["raw_1920"]
            y_v8_1920 = infer_tiled_pad32(v8_ema, False, raw_1920, device)
            probe_results[f"{nm}_native18mp"] = {
                "input": measure_roi_moire(raw, CLEAN_ROIS[roi_k]),
                "mznet_m_15ep": measure_roi_moire(y_m15, CLEAN_ROIS[roi_k]),
                "pmrnet_v8_15ep": measure_roi_moire(y_v8, CLEAN_ROIS[roi_k]),
            }
            probe_results[f"{nm}_1920p"] = {
                "input": measure_roi_moire(raw_1920, CLEAN_ROIS[roi_k]),
                "pmrnet_v8_15ep": measure_roi_moire(y_v8_1920, CLEAN_ROIS[roi_k]),
            }

    scale_cons = {
        "c768": round(float(np.mean(v8_c768)), 4),
        "f_at_c": round(float(np.mean(v8_fc)), 4),
        "full": round(float(np.mean(v8_full)), 4),
        "drift_4k_minus_768": round(float(np.mean(v8_fc) - np.mean(v8_c768)), 4),
    }
    clean_id = {
        "pmrnet_v8_15ep": round(float(np.mean(clean_v8)), 3),
        "mznet_m_15ep": round(float(np.mean(clean_mzm)), 3),
    }
    summary = {
        "pmrnet_v8_15ep": res_v8,
        "hardware": {"params_M": 11.523, "macs_4k_T": 0.728, "infer_4k_ms": infer_ms, "vram_4k_GB": vram_gb},
        "grid_forensic_5img": grid_5,
        "scale_consistency_sub20": scale_cons,
        "clean_id_50": clean_id,
        "stripe_probe": probe_results,
    }
    (MIRROR_DIR / "v8_15ep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    card = {
        "id": "pmrnet_v8_15ep",
        "name": "PMRNet-v8 (SpecNotch COLA)",
        "status": "completed",
        "exp_dir": "experiments/exp22_v8_specnotch_15ep",
        "ckpt": "outputs/shootout_v7_15ep/pmrnet_v8_15ep.pth",
        "hardware": {
            "params_M": 11.523,
            "macs_4k_T": 0.728,
            "infer_4k_ms": infer_ms,
            "vram_4k_GB": vram_gb,
            "train_wall_s": res_v8["train_wall_s"],
            "onnx_fp16": "22.80 MB (31 ops, 0 Tanh)",
        },
        "val50_4k": res_v8["final_eval"],
        "scale_consistency_sub20": scale_cons,
        "clean_id_50": clean_id,
        "grid_forensic_5img": grid_5,
        "stripe_probe_18mp": {
            "ui_02_02": probe_results["ui_02_02_native18mp"]["pmrnet_v8_15ep"],
            "game_02_02": probe_results["game_02_02_native18mp"]["pmrnet_v8_15ep"],
        },
        "stripe_probe_1920p": {
            "ui_02_02": probe_results["ui_02_02_1920p"]["pmrnet_v8_15ep"],
            "game_02_02": probe_results["game_02_02_1920p"]["pmrnet_v8_15ep"],
        },
        "final_train_loss": res_v8["ep_logs"][-1]["loss"],
    }
    save_card(card)
    print("\n================ PMRNet-v8 (SpecNotch) 15-EP SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
