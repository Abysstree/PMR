"""15-Epoch Single-Run Verification Gate: PMRNet-v7.1 (Zero Extra Global Pooling) vs Saved MZNet-M.

Trains ONLY PMRNet-v7.1 (`local_only=True`: pure linear FactorizedFFSC, per-pixel spatial-gated
anti-aliasing pyramid, no GlobalRMSMDTA) for 15 epochs (33,750 steps, BS=2, seed=2026) under the
EXACT same protocol as `exp18_v7_vs_mzm_15ep`, then directly evaluates against our saved:
- `MZNet-M (15ep)` (`21.936 dB / 0.7501 / 0.2986`)
- `PMRNet-v7 (15ep, Global Gates)` (`21.657 dB / 0.7494 / 0.3167`)
checking:
1. Full `Val50-4K` (`PSNR`, `SSIM`, `LPIPS`)
2. Exact `768px crop` vs `4K@center768` vs `4K full` consistency on `sub20`
3. The exact 6 worst `v7` outlier images (`0440, 0160, 0430, 0200, 0270, 0220`)
4. Calibrated `stripe_probe` (`ui_02_02`, `game_02_02` @ 1920p & 18MP) + 4-way 1:1 high-res crops
   saved to `D:/abyss/Projects/PMoireR/experiments/exp19_v71_local_15ep/`.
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

from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr  # noqa: E402
from pmr_net.model_v7 import build_pmrnet_v7  # noqa: E402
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

MIRROR_DIR = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp19_v71_local_15ep")
PREV_SUMMARY = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp18_v7_vs_mzm_15ep/shootout_v7_15ep_summary.json")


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
    res_mzm = prev["mznet_m_15ep"]
    res_v7 = prev["pmrnet_v7_15ep"]
    print(
        f"[Anchor] Saved MZNet-M   (15ep): PSNR={res_mzm['final_eval']['psnr']:.3f} | "
        f"SSIM={res_mzm['final_eval']['ssim']:.4f} | LPIPS={res_mzm['final_eval']['lpips']:.4f}",
        flush=True,
    )
    print(
        f"[Anchor] Saved PMRNet-v7 (15ep): PSNR={res_v7['final_eval']['psnr']:.3f} | "
        f"SSIM={res_v7['final_eval']['ssim']:.4f} | LPIPS={res_v7['final_eval']['lpips']:.4f}",
        flush=True,
    )

    v71_cfg = {"local_only": True}
    v71_ema, res_v71 = train_15ep("pmrnet_v71", build_pmrnet_v7(**v71_cfg), False, train_pairs, val50_pairs, device, epochs=15)

    # Stamp exact arch & model_cfg into saved checkpoint for eval_official_uhdm.py & SOTA resume
    ckpt_p = OUT_DIR / "pmrnet_v71_15ep.pth"
    ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    ck["arch"] = "pmrnet_v7"
    ck["model_cfg"] = v71_cfg
    atomic_torch_save(ck, ckpt_p)

    # Load saved 15-ep MZNet-M & PMRNet-v7 for exact 3-way forensic + visual comparison
    mzm_ema = build_official_mznet_m().to(device).eval()
    mzm_ema.load_state_dict(torch.load(str(OUT_DIR / "mznet_m_15ep.pth"), map_location=device, weights_only=False)["ema"])
    v7_ema = build_pmrnet_v7(local_only=False).to(device).eval()
    v7_ema.load_state_dict(torch.load(str(OUT_DIR / "pmrnet_v7_15ep.pth"), map_location=device, weights_only=False)["ema"])
    v71_ema = v71_ema.to(device).eval()

    # 1. Exact 768-crop vs 4K@center vs 4K-full check on sub20
    scale_check = {k: [] for k in ["mzm_c768", "v71_c768", "mzm_f_at_c", "v71_f_at_c", "mzm_full", "v71_full"]}
    with torch.inference_mode():
        for mp, gp in sub20_pairs:
            x = torch.from_numpy(np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            _, _, h, w = x.shape
            y0, x0 = (h - 768) // 2, (w - 768) // 2
            xc, gc = x[:, :, y0 : y0 + 768, x0 : x0 + 768], g[:, :, y0 : y0 + 768, x0 : x0 + 768]
            ym_f, yv_f = run_pad32(mzm_ema, x, True), run_pad32(v71_ema, x, False)
            ym_c, yv_c = run_pad32(mzm_ema, xc, True), run_pad32(v71_ema, xc, False)
            scale_check["mzm_c768"].append(_official_psnr(ym_c, gc))
            scale_check["v71_c768"].append(_official_psnr(yv_c, gc))
            scale_check["mzm_f_at_c"].append(_official_psnr(ym_f[:, :, y0 : y0 + 768, x0 : x0 + 768], gc))
            scale_check["v71_f_at_c"].append(_official_psnr(yv_f[:, :, y0 : y0 + 768, x0 : x0 + 768], gc))
            scale_check["mzm_full"].append(_official_psnr(ym_f, g))
            scale_check["v71_full"].append(_official_psnr(yv_f, g))

    scale_summary = {k: round(float(np.mean(v)), 4) for k, v in scale_check.items()}
    scale_summary["delta_c768"] = round(scale_summary["v71_c768"] - scale_summary["mzm_c768"], 4)
    scale_summary["delta_f_at_c"] = round(scale_summary["v71_f_at_c"] - scale_summary["mzm_f_at_c"], 4)
    scale_summary["delta_full"] = round(scale_summary["v71_full"] - scale_summary["mzm_full"], 4)

    # 2. Check the exact 6 worst v7 outlier images (indices 44, 16, 43, 20, 27, 22 in val50)
    outliers = {}
    with torch.inference_mode():
        for idx in (44, 16, 43, 20, 27, 22):
            mp, gp = val50_pairs[idx]
            x = torch.from_numpy(np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            pm = round(_official_psnr(run_pad32(mzm_ema, x, True), g), 3)
            pv7 = round(_official_psnr(run_pad32(v7_ema, x, False), g), 3)
            pv71 = round(_official_psnr(run_pad32(v71_ema, x, False), g), 3)
            outliers[mp.name] = {"mzm": pm, "v7": pv7, "v71": pv71, "v71_minus_mzm": round(pv71 - pm, 3)}

    # 3. High-res 1:1 visual comparison & calibrated pure-background stripe probe
    refs = _ensure_esdnet_refs(REF_CACHE_DIR, device)
    probe_results = {}
    for nm, p, roi_k, crop_cfg in VISUAL_TARGETS:
        if nm not in refs:
            continue
        raw = refs[nm]["raw_18mp"]
        y_m15 = infer_tiled_pad32(mzm_ema, True, raw, device)
        y_v7 = infer_tiled_pad32(v7_ema, False, raw, device)
        y_v71 = infer_tiled_pad32(v71_ema, False, raw, device)

        save_strip(
            [
                (raw, "1:1 Input"),
                (y_m15, "1:1 MZNet-M (15ep)"),
                (y_v7, "1:1 PMRNet-v7 (15ep, Global)"),
                (y_v71, "1:1 PMRNet-v7.1 (15ep, Local)"),
            ],
            MIRROR_DIR / f"{nm}_1to1_crop.jpg",
            crop_box=crop_cfg,
        )

        if roi_k is not None:
            raw_1920 = refs[nm]["raw_1920"]
            m15_1920 = infer_tiled_pad32(mzm_ema, True, raw_1920, device)
            v7_1920 = infer_tiled_pad32(v7_ema, False, raw_1920, device)
            v71_1920 = infer_tiled_pad32(v71_ema, False, raw_1920, device)
            probe_results[f"{nm}_native18mp"] = {
                "input": measure_roi_moire(raw, CLEAN_ROIS[roi_k]),
                "mznet_m_15ep": measure_roi_moire(y_m15, CLEAN_ROIS[roi_k]),
                "pmrnet_v7_15ep": measure_roi_moire(y_v7, CLEAN_ROIS[roi_k]),
                "pmrnet_v71_15ep": measure_roi_moire(y_v71, CLEAN_ROIS[roi_k]),
            }
            probe_results[f"{nm}_1920p"] = {
                "input": measure_roi_moire(raw_1920, CLEAN_ROIS[roi_k]),
                "mznet_m_15ep": measure_roi_moire(m15_1920, CLEAN_ROIS[roi_k]),
                "pmrnet_v7_15ep": measure_roi_moire(v7_1920, CLEAN_ROIS[roi_k]),
                "pmrnet_v71_15ep": measure_roi_moire(v71_1920, CLEAN_ROIS[roi_k]),
            }
            if nm == "ui_02_02":
                save_strip(
                    [
                        (raw_1920, "ui_02_02 1920p Input"),
                        (m15_1920, "MZNet-M (15ep)"),
                        (v7_1920, "PMRNet-v7 (15ep, Global)"),
                        (v71_1920, "PMRNet-v7.1 (15ep, Local)"),
                    ],
                    MIRROR_DIR / "ui_02_02_1920p_compare.jpg",
                    resize_w=760,
                )

    summary = {
        "mznet_m_15ep": res_mzm,
        "pmrnet_v7_15ep": res_v7,
        "pmrnet_v71_15ep": res_v71,
        "delta_v71_minus_mzm": {
            "psnr": round(res_v71["final_eval"]["psnr"] - res_mzm["final_eval"]["psnr"], 4),
            "ssim": round(res_v71["final_eval"]["ssim"] - res_mzm["final_eval"]["ssim"], 4),
            "lpips": round(res_v71["final_eval"]["lpips"] - res_mzm["final_eval"]["lpips"], 4),
        },
        "delta_v71_minus_v7": {
            "psnr": round(res_v71["final_eval"]["psnr"] - res_v7["final_eval"]["psnr"], 4),
            "ssim": round(res_v71["final_eval"]["ssim"] - res_v7["final_eval"]["ssim"], 4),
            "lpips": round(res_v71["final_eval"]["lpips"] - res_v7["final_eval"]["lpips"], 4),
        },
        "scale_consistency_sub20": scale_summary,
        "v7_worst6_recovery": outliers,
        "stripe_probe": probe_results,
    }
    (MIRROR_DIR / "v71_15ep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ PMRNet-v7.1 (LOCAL) 15-EP SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
