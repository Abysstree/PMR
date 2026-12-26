"""10-Epoch Controlled Ablation Gate: PMRNet-v6.1 (Direct Synthesis, Zero Raw-Grid Bypass).

Trains ONLY PMRNet-v6.1 (`residual_output=False, use_green_prior=False`) under the EXACT same
10-epoch (22,500-step, BS=2, seed=2026) official UHDM protocol as `exp15_v6_vs_esdnet_10ep`,
then compares directly against the ALREADY-SAVED:
- `ESDNet-Base (10ep)` (`20.596 dB / 0.7701 / 0.3146`)
- `PMRNet-v6 (10ep, Residual Skip)` (`20.318 dB / 0.7257 / 0.2993`)
including the exact 5-image high-grid forensic table (`0030, 0070, 0080, 0110, 0120`),
calibrated `stripe_probe`, and 4-way 1:1 high-res crops.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from demo_test import build_model as build_esdnet  # noqa: E402
from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr, _pad_official, _unpad_official  # noqa: E402
from pmr_net.model_v6 import build_pmrnet_v6  # noqa: E402
from pmr_net.shootout_2ep import infer_full_or_tiled, save_strip  # noqa: E402
from pmr_net.shootout_v6_10ep import OUT_DIR, REF_CACHE_DIR, train_10ep  # noqa: E402
from pmr_net.stripe_probe import CLEAN_ROIS, measure_roi_moire  # noqa: E402
from pmr_net.train_g4_sota import VISUAL_TARGETS, _ensure_esdnet_refs, atomic_torch_save  # noqa: E402

MIRROR_DIR = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp16_v61_direct_10ep")
PREV_SUMMARY = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp15_v6_vs_esdnet_10ep/shootout_v6_10ep_summary.json")


def main():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MIRROR_DIR.mkdir(parents=True, exist_ok=True)

    train_pairs = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/train/train"))
    all_val = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))
    val50_pairs = all_val[::10][:50]
    sub20_pairs = all_val[::25][:20]

    prev = json.loads(PREV_SUMMARY.read_text(encoding="utf-8"))
    res_esd = prev["esdnet_base_10ep"]
    res_v6 = prev["pmrnet_v6_10ep"]
    print(
        f"[Anchor] Saved ESDNet-Base (10ep): PSNR={res_esd['final_eval']['psnr']:.3f} | "
        f"SSIM={res_esd['final_eval']['ssim']:.4f} | LPIPS={res_esd['final_eval']['lpips']:.4f}",
        flush=True,
    )
    print(
        f"[Anchor] Saved PMRNet-v6   (10ep): PSNR={res_v6['final_eval']['psnr']:.3f} | "
        f"SSIM={res_v6['final_eval']['ssim']:.4f} | LPIPS={res_v6['final_eval']['lpips']:.4f}",
        flush=True,
    )

    v61_cfg = {"use_green_prior": False, "residual_output": False}
    v61_ema, res_v61 = train_10ep(
        "pmrnet_v61",
        build_pmrnet_v6(**v61_cfg),
        train_pairs,
        val50_pairs,
        sub20_pairs,
        device,
        epochs=10,
    )

    # Stamp exact model_cfg into saved checkpoint for eval_official_uhdm.py compatibility
    ckpt_p = OUT_DIR / "pmrnet_v61_10ep.pth"
    ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    ck["arch"] = "pmrnet_v6"
    ck["model_cfg"] = v61_cfg
    atomic_torch_save(ck, ckpt_p)

    # Load saved 10-ep ESDNet-Base & PMRNet-v6 for direct 3-way forensic + visual comparison
    esd_ema = build_esdnet("base").to(device).eval()
    esd_ema.load_state_dict(torch.load(str(OUT_DIR / "esdnet_10ep.pth"), map_location=device, weights_only=False)["ema"])
    v6_ema = build_pmrnet_v6(use_green_prior=True, residual_output=True).to(device).eval()
    v6_ema.load_state_dict(torch.load(str(OUT_DIR / "pmrnet_v6_10ep.pth"), map_location=device, weights_only=False)["ema"])
    v61_ema = v61_ema.to(device).eval()

    # 1. Exact 5-image high-grid forensic verification (0030, 0070, 0080, 0110, 0120)
    ssim_fn = OfficialUHDMSSIM().to(device)
    grid_forensic = {}
    with torch.inference_mode():
        for idx in [3, 7, 8, 11, 12]:
            mp, gp = val50_pairs[idx]
            x = torch.from_numpy(np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            xp, pad = _pad_official(x, 32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ye = _unpad_official(esd_ema(xp)[0].float(), pad).clamp(0, 1)
                yv6 = _unpad_official(v6_ema(xp)[0].float(), pad).clamp(0, 1)
                yv61 = _unpad_official(v61_ema(xp)[0].float(), pad).clamp(0, 1)

            def _dx(t):
                return round(float((t[:, :, :, 1:] - t[:, :, :, :-1]).pow(2).mean().sqrt().item()), 4)

            grid_forensic[mp.name] = {
                "dx_in": _dx(x),
                "dx_gt": _dx(g),
                "esd_10ep": {"psnr": round(_official_psnr(ye, g), 3), "ssim": round(float(ssim_fn(ye, g).item()), 4), "dx": _dx(ye)},
                "v6_10ep": {"psnr": round(_official_psnr(yv6, g), 3), "ssim": round(float(ssim_fn(yv6, g).item()), 4), "dx": _dx(yv6)},
                "v61_10ep": {"psnr": round(_official_psnr(yv61, g), 3), "ssim": round(float(ssim_fn(yv61, g).item()), 4), "dx": _dx(yv61)},
            }

    # 2. High-res 1:1 visual comparison & calibrated pure-background stripe probe
    refs = _ensure_esdnet_refs(REF_CACHE_DIR, device)
    probe_results = {}
    for nm, p, roi_k, crop_cfg in VISUAL_TARGETS:
        if nm not in refs:
            continue
        raw = refs[nm]["raw_18mp"]
        y_esd10 = infer_full_or_tiled(esd_ema, True, raw, device)
        y_v6_10 = infer_full_or_tiled(v6_ema, True, raw, device)
        y_v61_10 = infer_full_or_tiled(v61_ema, True, raw, device)

        save_strip(
            [
                (raw, "1:1 Input"),
                (y_esd10, "1:1 ESDNet-Base (10ep)"),
                (y_v6_10, "1:1 PMRNet-v6 (10ep, Res)"),
                (y_v61_10, "1:1 PMRNet-v6.1 (10ep, Direct)"),
            ],
            MIRROR_DIR / f"{nm}_1to1_crop.jpg",
            crop_box=crop_cfg,
        )

        if roi_k is not None:
            raw_1920 = refs[nm]["raw_1920"]
            e10_1920 = infer_full_or_tiled(esd_ema, True, raw_1920, device)
            v6_1920 = infer_full_or_tiled(v6_ema, True, raw_1920, device)
            v61_1920 = infer_full_or_tiled(v61_ema, True, raw_1920, device)
            probe_results[f"{nm}_native18mp"] = {
                "input": measure_roi_moire(raw, CLEAN_ROIS[roi_k]),
                "esdnet_10ep": measure_roi_moire(y_esd10, CLEAN_ROIS[roi_k]),
                "pmrnet_v6_10ep": measure_roi_moire(y_v6_10, CLEAN_ROIS[roi_k]),
                "pmrnet_v61_10ep": measure_roi_moire(y_v61_10, CLEAN_ROIS[roi_k]),
                "esdnet_150ep": measure_roi_moire(refs[nm]["esd_18mp"], CLEAN_ROIS[roi_k]) if "esd_18mp" in refs[nm] else None,
            }
            probe_results[f"{nm}_1920p"] = {
                "input": measure_roi_moire(raw_1920, CLEAN_ROIS[roi_k]),
                "esdnet_10ep": measure_roi_moire(e10_1920, CLEAN_ROIS[roi_k]),
                "pmrnet_v6_10ep": measure_roi_moire(v6_1920, CLEAN_ROIS[roi_k]),
                "pmrnet_v61_10ep": measure_roi_moire(v61_1920, CLEAN_ROIS[roi_k]),
                "esdnet_150ep": measure_roi_moire(refs[nm]["esd_1920"], CLEAN_ROIS[roi_k]) if "esd_1920" in refs[nm] else None,
            }
            if nm == "ui_02_02":
                save_strip(
                    [
                        (raw_1920, "ui_02_02 1920p Input"),
                        (e10_1920, "ESDNet-Base (10ep)"),
                        (v6_1920, "PMRNet-v6 (10ep, Res)"),
                        (v61_1920, "PMRNet-v6.1 (10ep, Direct)"),
                    ],
                    MIRROR_DIR / "ui_02_02_1920p_compare.jpg",
                    resize_w=760,
                )

    summary = {
        "esdnet_base_10ep": res_esd,
        "pmrnet_v6_10ep": res_v6,
        "pmrnet_v61_10ep": res_v61,
        "delta_v61_minus_esd": {
            "psnr": round(res_v61["final_eval"]["psnr"] - res_esd["final_eval"]["psnr"], 4),
            "ssim": round(res_v61["final_eval"]["ssim"] - res_esd["final_eval"]["ssim"], 4),
            "lpips": round(res_v61["final_eval"]["lpips"] - res_esd["final_eval"]["lpips"], 4),
        },
        "delta_v61_minus_v6": {
            "psnr": round(res_v61["final_eval"]["psnr"] - res_v6["final_eval"]["psnr"], 4),
            "ssim": round(res_v61["final_eval"]["ssim"] - res_v6["final_eval"]["ssim"], 4),
            "lpips": round(res_v61["final_eval"]["lpips"] - res_v6["final_eval"]["lpips"], 4),
        },
        "grid_forensic_5img": grid_forensic,
        "stripe_probe": probe_results,
    }
    (MIRROR_DIR / "v61_10ep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ PMRNet-v6.1 (DIRECT) 10-EP SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
