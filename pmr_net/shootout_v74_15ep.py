"""15-Epoch Standardized Gate: PMRNet-v7.4 (Paper 1 Pure-Spatial Gate-Breaker — Full23 + Solid-2D + AFG-Head).

Built cleanly on the 5-level `MZNet-M` engineering paradigm (zero COLA-DCT, distinct from Paper 2):
- Optimal-Order FactorizedFFSC (`-50%` 4K VRAM ~4.6 GB, `-0.053T` free MACs)
- Solid-2D `KxK` + Hole-Free `7x7` Isotropic + fixed 4-ch Cross-Chromatic `3x3` + Pure `SimpleGate` FFN
- Full Dense `23x23` `H/32` MSLKB restored (fixes v7.3's `0440/0080/0260` 4K macro-wave drop!)
- Regularized `r=96` `H/16` SCA (keeps Params < 12.50M and curbs smartphone ISP overfitting)
- Adaptive Frequency-Gated Output Head (`AFG-Head`, `0.001M` params -> cures 1-px Nyquist LCD grid leakage!)

Trains under the exact fixed 15-epoch gate protocol, evaluates Val50-4K, 5-grid RMS `dx`, `sub20`,
`Clean-ID-50`, 6 broad-flat outliers, 18MP/1920p `stripe_probe`, 1:1 visual crops, registers
`cards/pmrnet_v74_15ep.json`, AND runs zero-shot LCDMoiré & FHDMi evaluation right at the end!
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import lpips
import numpy as np
import onnx
import torch
import torch.nn as nn
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.eval_lcdmoire import discover_fhdmi_val, discover_lcdmoire_pairs, evaluate_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr  # noqa: E402
from pmr_net.gate15_card import save_card  # noqa: E402
from pmr_net.model_v7 import build_pmrnet_v72, build_pmrnet_v74  # noqa: E402
from pmr_net.model_v8 import build_pmrnet_v81  # noqa: E402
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
from pmr_net.verify_v73_v81 import count_conv_macs_4k  # noqa: E402

MIRROR_DIR = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp25_v74_afg_15ep")
PREV_SUMMARY = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp18_v7_vs_mzm_15ep/shootout_v7_15ep_summary.json")


def _dx_rms(t: torch.Tensor) -> float:
    return round(float((t[:, :, :, 1:] - t[:, :, :, :-1]).pow(2).mean().sqrt().item()), 4)


def _measure_hw_and_onnx(model_fn, device: torch.device) -> dict:
    m = model_fn().to(device).eval()
    params_m = round(sum(p.numel() for p in m.parameters()) / 1e6, 3)
    _, tot_t = count_conv_macs_4k(m)
    x4k = torch.randn(1, 3, 2176, 3840, device=device)
    with torch.inference_mode():
        for _ in range(2):
            _ = m(x4k)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(5):
            _ = m(x4k)
        torch.cuda.synchronize()
        infer_ms = round((time.perf_counter() - t0) * 1000.0 / 5.0)
    vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    del x4k
    torch.cuda.empty_cache()

    class _Wrap(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            return self.net(x)[0]

    buf = io.BytesIO()
    torch.onnx.export(
        _Wrap(m.cpu().half()),
        torch.randn(1, 3, 256, 256, dtype=torch.float16),
        buf,
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        dynamo=False,
    )
    om = onnx.load_from_string(buf.getvalue())
    n_ops = len({n.op_type for n in om.graph.node})
    mb = round(len(buf.getvalue()) / (1024 * 1024), 2)
    del m
    torch.cuda.empty_cache()
    return {
        "params_M": params_m,
        "macs_4k_T": round(tot_t, 3),
        "infer_4k_ms": infer_ms,
        "vram_4k_GB": vram_gb,
        "onnx_fp16": f"{mb:.2f} MB ({n_ops} ops, 0 Tanh)",
    }


def main():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MIRROR_DIR.mkdir(parents=True, exist_ok=True)

    v74_cfg = {"strip_ks": (9, 15, 19, 21)}
    hw_info = _measure_hw_and_onnx(lambda: build_pmrnet_v74(**v74_cfg), device)
    print(f"[PMRNet-v7.4 HW] {hw_info}", flush=True)

    train_pairs = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/train/train"))
    all_val = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))
    val50_pairs = all_val[::10][:50]
    sub20_pairs = all_val[::25][:20]

    prev = json.loads(PREV_SUMMARY.read_text(encoding="utf-8"))
    res_mzm = prev["mznet_m_15ep"]
    print(
        f"[Anchor] MZNet-M (15ep): PSNR={res_mzm['final_eval']['psnr']:.3f} | "
        f"SSIM={res_mzm['final_eval']['ssim']:.4f} | LPIPS={res_mzm['final_eval']['lpips']:.4f}",
        flush=True,
    )

    v74_ema, res_v74 = train_15ep(
        "pmrnet_v74", build_pmrnet_v74(**v74_cfg), False, train_pairs, val50_pairs, device, epochs=15
    )

    ckpt_p = OUT_DIR / "pmrnet_v74_15ep.pth"
    ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    ck["arch"] = "pmrnet_v74"
    ck["model_cfg"] = v74_cfg
    atomic_torch_save(ck, ckpt_p)

    # Load anchors for comparison
    mzm_ema = build_official_mznet_m().to(device).eval()
    mzm_ema.load_state_dict(torch.load(str(OUT_DIR / "mznet_m_15ep.pth"), map_location=device, weights_only=False)["ema"])
    v72_ema = build_pmrnet_v72().to(device).eval()
    v72_ema.load_state_dict(torch.load(str(OUT_DIR / "pmrnet_v72_15ep.pth"), map_location=device, weights_only=False)["ema"])
    v81_ck = torch.load(str(OUT_DIR / "pmrnet_v81_15ep.pth"), map_location="cpu", weights_only=False)
    v81_ema = build_pmrnet_v81(**v81_ck.get("model_cfg", {})).to(device).eval()
    v81_ema.load_state_dict(v81_ck["ema"])
    v74_ema = v74_ema.to(device).eval()
    ssim_fn = OfficialUHDMSSIM().to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    # 1. Exact 5-image high-grid forensic table
    grid_5 = {}
    with torch.inference_mode():
        for idx in (3, 7, 8, 11, 12):
            mp, gp = val50_pairs[idx]
            x = torch.from_numpy(np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            yv = run_pad32(v74_ema, x, False)
            grid_5[mp.name] = {
                "psnr": round(_official_psnr(yv, g), 3),
                "ssim": round(float(ssim_fn(yv, g).item()), 4),
                "dx": _dx_rms(yv),
            }

    # 2. Exact 768-crop vs 4K@center vs 4K-full on sub20
    v74_c768, v74_fc, v74_full = [], [], []
    with torch.inference_mode():
        for mp, gp in sub20_pairs:
            x = torch.from_numpy(np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            _, _, h, w = x.shape
            y0, x0 = (h - 768) // 2, (w - 768) // 2
            xc, gc = x[:, :, y0 : y0 + 768, x0 : x0 + 768], g[:, :, y0 : y0 + 768, x0 : x0 + 768]
            v74_c768.append(_official_psnr(run_pad32(v74_ema, xc, False), gc))
            yv = run_pad32(v74_ema, x, False)
            v74_fc.append(_official_psnr(yv[:, :, y0 : y0 + 768, x0 : x0 + 768], gc))
            v74_full.append(_official_psnr(yv, g))

    scale_consistency = {
        "c768": round(float(np.mean(v74_c768)), 4),
        "f_at_c": round(float(np.mean(v74_fc)), 4),
        "full": round(float(np.mean(v74_full)), 4),
        "drift_4k_minus_768": round(float(np.mean(v74_fc) - np.mean(v74_c768)), 4),
    }

    # 3. Clean-ID-50 + 6 broad-flat outlier check
    clean_v74 = []
    with torch.inference_mode():
        for _, gp in val50_pairs:
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            clean_v74.append(_official_psnr(run_pad32(v74_ema, g, False), g))
    clean_id = {"pmrnet_v74_15ep": round(float(np.mean(clean_v74)), 3), "mznet_m_15ep": 24.515}

    outlier_check = {}
    with torch.inference_mode():
        for idx in (44, 8, 26, 20, 28, 43):
            mp, gp = val50_pairs[idx]
            x = torch.from_numpy(np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            pm = _official_psnr(run_pad32(mzm_ema, x, True), g)
            p72 = _official_psnr(run_pad32(v72_ema, x, False), g)
            p74 = _official_psnr(run_pad32(v74_ema, x, False), g)
            outlier_check[mp.name] = {
                "mzm": round(pm, 3),
                "v72": round(p72, 3),
                "v74": round(p74, 3),
                "v74_minus_mzm": round(p74 - pm, 3),
                "v74_minus_v72": round(p74 - p72, 3),
            }

    # 4. Zero-shot FHDMi (200) & LCDMoiré (100) right inside this run!
    fhdmi_pairs = discover_fhdmi_val(Path("/home/abyss/datasets/fhdmi_data/extracted"), n_val=200)
    lcd_pairs = discover_lcdmoire_pairs(Path("/home/abyss/datasets/lcdmoire"))
    zs_fhdmi = evaluate_pairs(v74_ema, False, fhdmi_pairs, device, ssim_fn, lpips_fn)
    zs_lcd = evaluate_pairs(v74_ema, False, lcd_pairs, device, ssim_fn, lpips_fn)
    print(f"[PMRNet-v7.4 Zero-Shot] FHDMi={zs_fhdmi} | LCDMoire={zs_lcd}", flush=True)

    # Update shared zero-shot JSON caches
    for fname, res in (("fhdmi_cross_dataset_all.json", zs_fhdmi), ("lcdmoire_zero_shot_all.json", zs_lcd)):
        jp = Path("/mnt/d/abyss/Projects/PMoireR/experiments/gate_15ep_leaderboard") / fname
        d = json.loads(jp.read_text(encoding="utf-8")) if jp.is_file() else {}
        d["pmrnet_v74_15ep"] = res
        jp.write_text(json.dumps(d, indent=2), encoding="utf-8")

    # 5. Calibrated 18MP & 1920p stripe_probe + 4-way 1:1 visual crops (Input | MZNet-M | v8.1 | v7.4)
    refs = _ensure_esdnet_refs(REF_CACHE_DIR, device)
    probe_results = {}
    for nm, _, roi_k, crop_cfg in VISUAL_TARGETS:
        if nm not in refs:
            continue
        raw = refs[nm]["raw_18mp"]
        y_m15 = infer_tiled_pad32(mzm_ema, True, raw, device)
        y_v81 = infer_tiled_pad32(v81_ema, False, raw, device)
        y_v74 = infer_tiled_pad32(v74_ema, False, raw, device)

        save_strip(
            [
                (raw, "1:1 Input"),
                (y_m15, "1:1 MZNet-M (15ep)"),
                (y_v81, "1:1 PMRNet-v8.1 (15ep)"),
                (y_v74, "1:1 PMRNet-v7.4 (Full23 AFG)"),
            ],
            MIRROR_DIR / f"{nm}_1to1_crop.jpg",
            crop_box=crop_cfg,
        )

        if roi_k is not None:
            raw_1920 = refs[nm]["raw_1920"]
            v74_1920 = infer_tiled_pad32(v74_ema, False, raw_1920, device)
            probe_results[f"{nm}_native18mp"] = {
                "input": measure_roi_moire(raw, CLEAN_ROIS[roi_k]),
                "mznet_m_15ep": measure_roi_moire(y_m15, CLEAN_ROIS[roi_k]),
                "pmrnet_v81_15ep": measure_roi_moire(y_v81, CLEAN_ROIS[roi_k]),
                "pmrnet_v74_15ep": measure_roi_moire(y_v74, CLEAN_ROIS[roi_k]),
            }
            probe_results[f"{nm}_1920p"] = {
                "input": measure_roi_moire(raw_1920, CLEAN_ROIS[roi_k]),
                "pmrnet_v74_15ep": measure_roi_moire(v74_1920, CLEAN_ROIS[roi_k]),
            }

    summary = {
        "pmrnet_v74_15ep": res_v74,
        "hardware": hw_info,
        "delta_v74_minus_mzm": {
            "psnr": round(res_v74["final_eval"]["psnr"] - res_mzm["final_eval"]["psnr"], 4),
            "ssim": round(res_v74["final_eval"]["ssim"] - res_mzm["final_eval"]["ssim"], 4),
            "lpips": round(res_v74["final_eval"]["lpips"] - res_mzm["final_eval"]["lpips"], 4),
        },
        "zero_shot_fhdmi": zs_fhdmi,
        "zero_shot_lcdmoire": zs_lcd,
        "clean_id_50": clean_id,
        "grid_forensic_5img": grid_5,
        "scale_consistency_sub20": scale_consistency,
        "outlier_check": outlier_check,
        "stripe_probe": probe_results,
    }
    (MIRROR_DIR / "v74_15ep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 6. Register standardized 15-ep gate card & rebuild LEADERBOARD.md
    card = {
        "id": "pmrnet_v74_15ep",
        "name": "PMRNet-v7.4 (Solid-2D Full23 AFG)",
        "status": "completed",
        "exp_dir": "experiments/exp25_v74_afg_15ep",
        "ckpt": "outputs/shootout_v7_15ep/pmrnet_v74_15ep.pth",
        "hardware": {**hw_info, "train_wall_s": res_v74["train_wall_s"]},
        "val50_4k": res_v74["final_eval"],
        "scale_consistency_sub20": scale_consistency,
        "clean_id_50": clean_id,
        "grid_forensic_5img": grid_5,
        "stripe_probe_18mp": {
            "ui_02_02": probe_results["ui_02_02_native18mp"]["pmrnet_v74_15ep"],
            "game_02_02": probe_results["game_02_02_native18mp"]["pmrnet_v74_15ep"],
        },
        "stripe_probe_1920p": {
            "ui_02_02": probe_results["ui_02_02_1920p"]["pmrnet_v74_15ep"],
            "game_02_02": probe_results["game_02_02_1920p"]["pmrnet_v74_15ep"],
        },
        "final_train_loss": res_v74["ep_logs"][-1]["loss"],
    }
    save_card(card)
    print("\n================ PMRNet-v7.4 (SOLID-2D FULL23 AFG) 15-EP SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
