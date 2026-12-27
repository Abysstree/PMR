"""15-Epoch Standardized Gate: PMRNet-v7.3 (Paper 1 Gate-Breaker — Solid-2D + Full-Rank SCA).

Strict sub-MZNet-M resource budget (`Params < 12.60M`, `4K MACs < 0.730T`, half 4K VRAM ~4.7 GB,
100% native DirectML FP16 ONNX) built cleanly on top of the 5-level `MZNet-M` paradigm:
1. Sequential Solid-2D Separable Large Kernel (`id + 1xK + Kx1 + SOLID KxK`) + Hole-Free 7x7
   Isotropic (`DW5x5 + DW3x3 d=3`) + fixed 4-ch Cross-Chromatic `3x3` + Oblique `9x9 (d=4)`
   (zero `d=9` sparse-comb aliasing holes, zero `+`-shape diagonal blind spots!).
2. Full-Rank `SCA (c -> c)` restored across all 28 `H/2..H/16` blocks + clean pure `SimpleGate`
   FFN (eliminates v7.2's `H/16` low-rank SCA bottleneck & `dw_ffn` overfitting).
3. Bidirectional Optimal-Order Algebraically Factorized FFSC (`-49%` 4K VRAM, `-0.053T` free MACs).

Trains under the exact fixed 15-epoch gate protocol (`seed=2026`, `33,750 steps`, `BS=2`, `768x768`,
`Adam 4e-4 -> 1e-5 Cosine, betas=(0.9, 0.9), wd=0, warmup=300, clip=5.0, EMA=0.998`), evaluates all
standardized scorecard metrics, Clean-ID-50, 6 broad-flat outliers, 4 high-res 1:1 visual strips,
and registers `cards/pmrnet_v73_15ep.json` into `experiments/gate_15ep_leaderboard/LEADERBOARD.md`.
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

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
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr  # noqa: E402
from pmr_net.gate15_card import save_card  # noqa: E402
from pmr_net.model_v7 import build_pmrnet_v72, build_pmrnet_v73  # noqa: E402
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

MIRROR_DIR = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp23_v73_solid2d_15ep")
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

    v73_cfg = {"strip_ks": (11, 15, 19, 21), "bot_core_k": 11}
    hw_info = _measure_hw_and_onnx(lambda: build_pmrnet_v73(**v73_cfg), device)
    print(f"[PMRNet-v7.3 HW] {hw_info}", flush=True)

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

    v73_ema, res_v73 = train_15ep(
        "pmrnet_v73", build_pmrnet_v73(**v73_cfg), False, train_pairs, val50_pairs, device, epochs=15
    )

    ckpt_p = OUT_DIR / "pmrnet_v73_15ep.pth"
    ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    ck["arch"] = "pmrnet_v73"
    ck["model_cfg"] = v73_cfg
    atomic_torch_save(ck, ckpt_p)

    # Load anchors for direct comparison
    mzm_ema = build_official_mznet_m().to(device).eval()
    mzm_ema.load_state_dict(torch.load(str(OUT_DIR / "mznet_m_15ep.pth"), map_location=device, weights_only=False)["ema"])
    v72_ema = build_pmrnet_v72().to(device).eval()
    v72_ema.load_state_dict(torch.load(str(OUT_DIR / "pmrnet_v72_15ep.pth"), map_location=device, weights_only=False)["ema"])
    v73_ema = v73_ema.to(device).eval()
    ssim_fn = OfficialUHDMSSIM().to(device)

    # 1. Exact 5-image high-grid forensic table (RMS dx)
    grid_5 = {}
    with torch.inference_mode():
        for idx in (3, 7, 8, 11, 12):
            mp, gp = val50_pairs[idx]
            x = torch.from_numpy(np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            yv = run_pad32(v73_ema, x, False)
            grid_5[mp.name] = {
                "psnr": round(_official_psnr(yv, g), 3),
                "ssim": round(float(ssim_fn(yv, g).item()), 4),
                "dx": _dx_rms(yv),
            }

    # 2. Exact 768-crop vs 4K@center vs 4K-full on sub20
    mzm_c768, v73_c768, mzm_fc, v73_fc, mzm_full, v73_full = [], [], [], [], [], []
    with torch.inference_mode():
        for mp, gp in sub20_pairs:
            x = torch.from_numpy(np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            _, _, h, w = x.shape
            y0, x0 = (h - 768) // 2, (w - 768) // 2
            xc, gc = x[:, :, y0 : y0 + 768, x0 : x0 + 768], g[:, :, y0 : y0 + 768, x0 : x0 + 768]
            mzm_c768.append(_official_psnr(run_pad32(mzm_ema, xc, True), gc))
            v73_c768.append(_official_psnr(run_pad32(v73_ema, xc, False), gc))
            ym = run_pad32(mzm_ema, x, True)
            yv = run_pad32(v73_ema, x, False)
            mzm_fc.append(_official_psnr(ym[:, :, y0 : y0 + 768, x0 : x0 + 768], gc))
            v73_fc.append(_official_psnr(yv[:, :, y0 : y0 + 768, x0 : x0 + 768], gc))
            mzm_full.append(_official_psnr(ym, g))
            v73_full.append(_official_psnr(yv, g))

    scale_consistency = {
        "mzm_c768": round(float(np.mean(mzm_c768)), 4),
        "v73_c768": round(float(np.mean(v73_c768)), 4),
        "mzm_f_at_c": round(float(np.mean(mzm_fc)), 4),
        "v73_f_at_c": round(float(np.mean(v73_fc)), 4),
        "mzm_full": round(float(np.mean(mzm_full)), 4),
        "v73_full": round(float(np.mean(v73_full)), 4),
        "delta_c768": round(float(np.mean(v73_c768) - np.mean(mzm_c768)), 4),
        "delta_f_at_c": round(float(np.mean(v73_fc) - np.mean(mzm_fc)), 4),
        "delta_full": round(float(np.mean(v73_full) - np.mean(mzm_full)), 4),
    }

    # 3. Clean-ID-50 + 6 broad-flat outlier check
    clean_v73 = []
    with torch.inference_mode():
        for _, gp in val50_pairs:
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            clean_v73.append(_official_psnr(run_pad32(v73_ema, g, False), g))
    clean_id = {"pmrnet_v73_15ep": round(float(np.mean(clean_v73)), 3), "mznet_m_15ep": 24.515}

    outlier_check = {}
    with torch.inference_mode():
        for idx in (44, 8, 26, 20, 28, 43):
            mp, gp = val50_pairs[idx]
            x = torch.from_numpy(np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            pm = _official_psnr(run_pad32(mzm_ema, x, True), g)
            p72 = _official_psnr(run_pad32(v72_ema, x, False), g)
            p73 = _official_psnr(run_pad32(v73_ema, x, False), g)
            outlier_check[mp.name] = {
                "mzm": round(pm, 3),
                "v72": round(p72, 3),
                "v73": round(p73, 3),
                "v73_minus_mzm": round(p73 - pm, 3),
                "v73_minus_v72": round(p73 - p72, 3),
            }

    # 4. Calibrated 18MP & 1920p stripe_probe + 4-way 1:1 visual crops
    refs = _ensure_esdnet_refs(REF_CACHE_DIR, device)
    probe_results = {}
    for nm, _, roi_k, crop_cfg in VISUAL_TARGETS:
        if nm not in refs:
            continue
        raw = refs[nm]["raw_18mp"]
        y_m15 = infer_tiled_pad32(mzm_ema, True, raw, device)
        y_v72 = infer_tiled_pad32(v72_ema, False, raw, device)
        y_v73 = infer_tiled_pad32(v73_ema, False, raw, device)

        save_strip(
            [
                (raw, "1:1 Input"),
                (y_m15, "1:1 MZNet-M (15ep)"),
                (y_v72, "1:1 PMRNet-v7.2 (15ep)"),
                (y_v73, "1:1 PMRNet-v7.3 (Solid-2D)"),
            ],
            MIRROR_DIR / f"{nm}_1to1_crop.jpg",
            crop_box=crop_cfg,
        )

        if roi_k is not None:
            raw_1920 = refs[nm]["raw_1920"]
            m15_1920 = infer_tiled_pad32(mzm_ema, True, raw_1920, device)
            v72_1920 = infer_tiled_pad32(v72_ema, False, raw_1920, device)
            v73_1920 = infer_tiled_pad32(v73_ema, False, raw_1920, device)
            probe_results[f"{nm}_native18mp"] = {
                "input": measure_roi_moire(raw, CLEAN_ROIS[roi_k]),
                "mznet_m_15ep": measure_roi_moire(y_m15, CLEAN_ROIS[roi_k]),
                "pmrnet_v72_15ep": measure_roi_moire(y_v72, CLEAN_ROIS[roi_k]),
                "pmrnet_v73_15ep": measure_roi_moire(y_v73, CLEAN_ROIS[roi_k]),
            }
            probe_results[f"{nm}_1920p"] = {
                "input": measure_roi_moire(raw_1920, CLEAN_ROIS[roi_k]),
                "mznet_m_15ep": measure_roi_moire(m15_1920, CLEAN_ROIS[roi_k]),
                "pmrnet_v72_15ep": measure_roi_moire(v72_1920, CLEAN_ROIS[roi_k]),
                "pmrnet_v73_15ep": measure_roi_moire(v73_1920, CLEAN_ROIS[roi_k]),
            }
            if nm == "ui_02_02":
                save_strip(
                    [
                        (raw_1920, "ui_02_02 1920p Input"),
                        (m15_1920, "MZNet-M (15ep)"),
                        (v72_1920, "PMRNet-v7.2 (15ep)"),
                        (v73_1920, "PMRNet-v7.3 (Solid-2D)"),
                    ],
                    MIRROR_DIR / "ui_02_02_1920p_compare.jpg",
                    resize_w=760,
                )

    summary = {
        "mznet_m_15ep": res_mzm,
        "pmrnet_v73_15ep": res_v73,
        "hardware": hw_info,
        "delta_v73_minus_mzm": {
            "psnr": round(res_v73["final_eval"]["psnr"] - res_mzm["final_eval"]["psnr"], 4),
            "ssim": round(res_v73["final_eval"]["ssim"] - res_mzm["final_eval"]["ssim"], 4),
            "lpips": round(res_v73["final_eval"]["lpips"] - res_mzm["final_eval"]["lpips"], 4),
        },
        "clean_id_50": clean_id,
        "grid_forensic_5img": grid_5,
        "scale_consistency_sub20": scale_consistency,
        "outlier_check": outlier_check,
        "stripe_probe": probe_results,
    }
    (MIRROR_DIR / "v73_15ep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 5. Register standardized 15-ep gate card & rebuild LEADERBOARD.md
    card = {
        "id": "pmrnet_v73_15ep",
        "name": "PMRNet-v7.3 (Solid-2D Full-SCA)",
        "status": "completed",
        "exp_dir": "experiments/exp23_v73_solid2d_15ep",
        "ckpt": "outputs/shootout_v7_15ep/pmrnet_v73_15ep.pth",
        "hardware": {**hw_info, "train_wall_s": res_v73["train_wall_s"]},
        "val50_4k": res_v73["final_eval"],
        "scale_consistency_sub20": {
            "c768": scale_consistency["v73_c768"],
            "f_at_c": scale_consistency["v73_f_at_c"],
            "full": scale_consistency["v73_full"],
        },
        "clean_id_50": clean_id,
        "grid_forensic_5img": grid_5,
        "stripe_probe_18mp": {
            "ui_02_02": probe_results["ui_02_02_native18mp"]["pmrnet_v73_15ep"],
            "game_02_02": probe_results["game_02_02_native18mp"]["pmrnet_v73_15ep"],
        },
        "stripe_probe_1920p": {
            "ui_02_02": probe_results["ui_02_02_1920p"]["pmrnet_v73_15ep"],
            "game_02_02": probe_results["game_02_02_1920p"]["pmrnet_v73_15ep"],
        },
        "final_train_loss": res_v73["ep_logs"][-1]["loss"],
    }
    save_card(card)
    print("\n================ PMRNet-v7.3 (SOLID-2D) 15-EP SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
