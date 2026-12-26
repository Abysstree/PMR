"""Double Arena 2-epoch (4,500-step, BS=2) Shootout: ESDNet-G4 vs NAFNet-Pyr vs saved ESDNet-Base.

Uses the EXACT same dataset, seed (2026), step count (4,500), composite loss, 50-img full-4K
UHDM test split, calibrated pure-background 2D FFT stripe probe, and high-res 1:1 crops.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from demo_test import build_model as build_esdnet  # noqa: E402
from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.model_esd_g4 import build_esdnet_g4  # noqa: E402
from pmr_net.model_naf_pyr import build_nafnet_pyr  # noqa: E402
from pmr_net.shootout_2ep import CKPT_DIR, infer_full_or_tiled, save_strip, train_candidate  # noqa: E402
from pmr_net.stripe_probe import CLEAN_ROIS, measure_roi_moire  # noqa: E402

OUT_EXP = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp11_double_arena")
OUT_EXP.mkdir(parents=True, exist_ok=True)


def main():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    train_pairs = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/train/train"))
    val_pairs = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))[::10][:50]

    # Load saved ESDNet-Base (2ep) anchor results & EMA weights
    prev_json = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp10_v52_shootout/shootout_summary.json")
    prev = json.loads(prev_json.read_text(encoding="utf-8"))
    res_esd = prev["esdnet_2ep"]
    print(
        f"[Anchor] Saved ESDNet-Base (2ep): PSNR={res_esd['uhdm50_4k']['psnr']:.3f} | "
        f"SSIM={res_esd['uhdm50_4k']['ssim']:.4f} | LPIPS={res_esd['uhdm50_4k']['lpips']:.4f}",
        flush=True,
    )

    # Arena 1: ESDNet-G4 (lr=3e-4, identical to ESDNet)
    g4_ema, res_g4 = train_candidate("esdnet_g4", build_esdnet_g4(), train_pairs, val_pairs, device, epochs=2, lr=3e-4)

    # Arena 2: NAFNet-Pyr (lr=8e-4, standard NAFNet LR for zero-init beta/gamma)
    naf_ema, res_naf = train_candidate("nafnet_pyr", build_nafnet_pyr(), train_pairs, val_pairs, device, epochs=2, lr=8e-4)

    # Load saved ESDNet-Base 2ep checkpoint for 4-way side-by-side 1:1 visual comparison & probe
    esd_ck = torch.load(str(CKPT_DIR / "esdnet_2ep.pth"), map_location=device, weights_only=False)
    esd_ema = build_esdnet("base").to(device).eval()
    esd_ema.load_state_dict(esd_ck["ema"])
    g4_ema = g4_ema.to(device).eval()
    naf_ema = naf_ema.to(device).eval()

    probe_results = {}
    visual_targets = [
        ("ui_02_02", Path("/mnt/d/abyss/Projects/PMoireR/photos/paired/moire/ui_02_02.jpg"), "ui_02_02_red", (0.45, 0.78, 640)),
        ("game_02_02", Path("/mnt/d/abyss/Projects/PMoireR/photos/paired/moire/game_02_02.jpg"), "game_02_02_bg", (0.36, 0.45, 640)),
        ("text_04_01", Path("/mnt/d/abyss/Projects/PMoireR/photos/paired/moire/text_04_01.jpg"), None, (0.46, 0.50, 640)),
    ]

    for nm, p, roi_k, crop_cfg in visual_targets:
        with Image.open(p) as im:
            raw = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
        y_esd = infer_full_or_tiled(esd_ema, True, raw, device)
        y_g4 = infer_full_or_tiled(g4_ema, False, raw, device)
        y_naf = infer_full_or_tiled(naf_ema, False, raw, device)

        save_strip(
            [
                (raw, f"{nm} Input"),
                (y_esd, "ESDNet-Base (2ep)"),
                (y_g4, "Arena1: ESDNet-G4 (2ep)"),
                (y_naf, "Arena2: NAFNet-Pyr (2ep)"),
            ],
            OUT_EXP / f"{nm}_full_compare.jpg",
            resize_w=760,
        )
        save_strip(
            [
                (raw, "1:1 Input"),
                (y_esd, "1:1 ESDNet (2ep)"),
                (y_g4, "1:1 ESDNet-G4 (2ep)"),
                (y_naf, "1:1 NAFNet-Pyr (2ep)"),
            ],
            OUT_EXP / f"{nm}_1to1_crop.jpg",
            crop_box=crop_cfg,
        )

        if roi_k is not None:
            probe_results[f"{nm}_native18mp"] = {
                "input": measure_roi_moire(raw, CLEAN_ROIS[roi_k]),
                "esdnet_2ep": measure_roi_moire(y_esd, CLEAN_ROIS[roi_k]),
                "esdnet_g4_2ep": measure_roi_moire(y_g4, CLEAN_ROIS[roi_k]),
                "nafnet_pyr_2ep": measure_roi_moire(y_naf, CLEAN_ROIS[roi_k]),
            }
            s = 1920.0 / max(raw.shape[:2])
            raw_1920 = cv2.resize(raw, (int(round(raw.shape[1] * s)), int(round(raw.shape[0] * s))), interpolation=cv2.INTER_AREA)
            e_1920 = infer_full_or_tiled(esd_ema, True, raw_1920, device)
            g_1920 = infer_full_or_tiled(g4_ema, False, raw_1920, device)
            n_1920 = infer_full_or_tiled(naf_ema, False, raw_1920, device)
            probe_results[f"{nm}_1920p"] = {
                "input": measure_roi_moire(raw_1920, CLEAN_ROIS[roi_k]),
                "esdnet_2ep": measure_roi_moire(e_1920, CLEAN_ROIS[roi_k]),
                "esdnet_g4_2ep": measure_roi_moire(g_1920, CLEAN_ROIS[roi_k]),
                "nafnet_pyr_2ep": measure_roi_moire(n_1920, CLEAN_ROIS[roi_k]),
            }
            # Also save 1920p full strip of ui_02_02 so we can visually inspect 1920p wide-stripe erasure
            if nm == "ui_02_02":
                save_strip(
                    [
                        (raw_1920, "ui_02_02 1920p Input"),
                        (e_1920, "ESDNet (2ep)"),
                        (g_1920, "ESDNet-G4 (2ep)"),
                        (n_1920, "NAFNet-Pyr (2ep)"),
                    ],
                    OUT_EXP / "ui_02_02_1920p_compare.jpg",
                    resize_w=760,
                )

    summary = {
        "esdnet_base_2ep": res_esd,
        "arena1_esdnet_g4_2ep": res_g4,
        "arena2_nafnet_pyr_2ep": res_naf,
        "stripe_probe": probe_results,
    }
    (OUT_EXP / "double_arena_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ DOUBLE ARENA 2-EPOCH SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
