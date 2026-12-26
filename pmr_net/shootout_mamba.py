"""Controlled 2-epoch (4,500-step) Ablation: ESDNet-G4-Mamba (Triton SS2D) vs ESDNet-G4 (MDTA-Axial) vs ESDNet-Base."""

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
from pmr_net.shootout_2ep import CKPT_DIR, infer_full_or_tiled, save_strip, train_candidate  # noqa: E402
from pmr_net.stripe_probe import CLEAN_ROIS, measure_roi_moire  # noqa: E402

OUT_EXP = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp12_mamba_ablation")
OUT_EXP.mkdir(parents=True, exist_ok=True)


def main():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    train_pairs = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/train/train"))
    val_pairs = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))[::10][:50]

    prev = json.loads(
        Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp11_double_arena/double_arena_summary.json").read_text(encoding="utf-8")
    )
    res_esd = prev["esdnet_base_2ep"]
    res_mdta = prev["arena1_esdnet_g4_2ep"]
    print(
        f"[Anchors] ESDNet-Base={res_esd['uhdm50_4k']['psnr']:.3f} dB | "
        f"ESDNet-G4(MDTA)={res_mdta['uhdm50_4k']['psnr']:.3f} dB (SSIM {res_mdta['uhdm50_4k']['ssim']:.4f})",
        flush=True,
    )

    # Train ESDNet-G4-Mamba (exact same backbone, ONLY bottleneck_type='ss2d'!)
    mamba_ema, res_mamba = train_candidate(
        "esdnet_g4_mamba",
        build_esdnet_g4(bottleneck_type="ss2d"),
        train_pairs,
        val_pairs,
        device,
        epochs=2,
        lr=3e-4,
    )

    # Load saved anchor checkpoints for 4-way side-by-side 1:1 inspection & stripe probe
    esd_ema = build_esdnet("base").to(device).eval()
    esd_ema.load_state_dict(torch.load(str(CKPT_DIR / "esdnet_2ep.pth"), map_location=device, weights_only=False)["ema"])

    mdta_ema = build_esdnet_g4(bottleneck_type="mdta").to(device).eval()
    mdta_ema.load_state_dict(torch.load(str(CKPT_DIR / "esdnet_g4_2ep.pth"), map_location=device, weights_only=False)["ema"])

    mamba_ema = mamba_ema.to(device).eval()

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
        y_mdta = infer_full_or_tiled(mdta_ema, False, raw, device)
        y_mamba = infer_full_or_tiled(mamba_ema, False, raw, device)

        save_strip(
            [
                (raw, f"{nm} Input"),
                (y_esd, "ESDNet-Base (2ep)"),
                (y_mdta, "ESDNet-G4 MDTA (2ep)"),
                (y_mamba, "ESDNet-G4 Mamba-SS2D (2ep)"),
            ],
            OUT_EXP / f"{nm}_full_compare.jpg",
            resize_w=760,
        )
        save_strip(
            [
                (raw, "1:1 Input"),
                (y_esd, "1:1 ESDNet (2ep)"),
                (y_mdta, "1:1 G4-MDTA (2ep)"),
                (y_mamba, "1:1 G4-Mamba (2ep)"),
            ],
            OUT_EXP / f"{nm}_1to1_crop.jpg",
            crop_box=crop_cfg,
        )

        if roi_k is not None:
            probe_results[f"{nm}_native18mp"] = {
                "input": measure_roi_moire(raw, CLEAN_ROIS[roi_k]),
                "esdnet_2ep": measure_roi_moire(y_esd, CLEAN_ROIS[roi_k]),
                "g4_mdta_2ep": measure_roi_moire(y_mdta, CLEAN_ROIS[roi_k]),
                "g4_mamba_2ep": measure_roi_moire(y_mamba, CLEAN_ROIS[roi_k]),
            }
            s = 1920.0 / max(raw.shape[:2])
            raw_1920 = cv2.resize(raw, (int(round(raw.shape[1] * s)), int(round(raw.shape[0] * s))), interpolation=cv2.INTER_AREA)
            e_1920 = infer_full_or_tiled(esd_ema, True, raw_1920, device)
            m_1920 = infer_full_or_tiled(mdta_ema, False, raw_1920, device)
            s_1920 = infer_full_or_tiled(mamba_ema, False, raw_1920, device)
            probe_results[f"{nm}_1920p"] = {
                "input": measure_roi_moire(raw_1920, CLEAN_ROIS[roi_k]),
                "esdnet_2ep": measure_roi_moire(e_1920, CLEAN_ROIS[roi_k]),
                "g4_mdta_2ep": measure_roi_moire(m_1920, CLEAN_ROIS[roi_k]),
                "g4_mamba_2ep": measure_roi_moire(s_1920, CLEAN_ROIS[roi_k]),
            }
            if nm == "ui_02_02":
                save_strip(
                    [
                        (raw_1920, "ui_02_02 1920p Input"),
                        (e_1920, "ESDNet (2ep)"),
                        (m_1920, "G4-MDTA (2ep)"),
                        (s_1920, "G4-Mamba-SS2D (2ep)"),
                    ],
                    OUT_EXP / "ui_02_02_1920p_compare.jpg",
                    resize_w=760,
                )

    summary = {
        "esdnet_base_2ep": res_esd,
        "g4_mdta_2ep": res_mdta,
        "g4_mamba_ss2d_2ep": res_mamba,
        "stripe_probe": probe_results,
    }
    (OUT_EXP / "mamba_ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ MAMBA SS2D vs MDTA ABLATION SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
