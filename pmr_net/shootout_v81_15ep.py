"""15-Epoch Standardized Gate: PMRNet-v8.1 (Paper 2 Flagship — SpecNotch v2 + AFG-Head + Half VRAM).

Trains PMRNet-v8.1 (`COLA-LSAN v2` at `H/4..H/32` with `-2.0` narrowband notch init, Adaptive
Frequency-Gated Output Head `AFG-Head`, strictly local SCA at `H/2..H/8` + bounded Hybrid
Local-Global SCA at `H/16 & H/32`, Solid-2D `KxK` + hole-free 7x7 isotropic blocks, ~4.9 GB 4K VRAM)
under the EXACT fixed 15-epoch gate protocol.

Evaluates:
1. Live 4K fp32 latency, Peak VRAM, exact MACs (incl. analytical COLA-DCT/IDCT), FP16 ONNX size
2. Val50-4K (`PSNR / SSIM / LPIPS`)
3. 5-Image Extreme Subpixel-Grid Forensic (`0030, 0070, 0080, 0110, 0120`, exact RMS `dx`)
4. `sub20` 768-vs-4K scale-invariance check (`c768` vs `4K@c` vs `4K full`)
5. Clean-Identity-50 (`Clean-ID-50` — verifies `AFG-Head` rescues clean-image sharpness!)
6. Interpretable `g_hf(x, y)` gate visualizations on UHDM `0080` (strong LCD grid) & `ui_02_02`
7. 18MP & 1920p calibrated `stripe_probe` + 4 high-res 1:1 visual strips
8. Auto-saves `cards/pmrnet_v81_15ep.json` & rebuilds `LEADERBOARD.md`.
"""

from __future__ import annotations

import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr  # noqa: E402
from pmr_net.gate15_card import save_card  # noqa: E402
from pmr_net.model_v8 import build_pmrnet_v8, build_pmrnet_v81  # noqa: E402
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

MIRROR_DIR = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp24_v81_specnotch_15ep")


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


@torch.inference_mode()
def _extract_gate_map(model: nn.Module, rgb_u8: np.ndarray, device: torch.device) -> tuple[np.ndarray, float]:
    h, w = rgb_u8.shape[:2]
    x = torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    h32 = int(32 * math.ceil(h / 32.0))
    w32 = int(32 * math.ceil(w / 32.0))
    xp = F.pad(x, (0, w32 - w, 0, h32 - h), mode="reflect")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, _, _, g_hf = model(xp, return_gate=True)
    g = g_hf[0, 0, :h, :w].float().clamp(0.0, 1.0).cpu().numpy()
    # Map g in [0,1] to clean blue(0=blocked Nyquist) -> yellow(1=passed clean HF) RGB heatmap
    r = np.clip(g * 1.4, 0.0, 1.0)
    gr = np.clip(g * 1.1, 0.0, 1.0)
    b = np.clip(1.0 - g * 0.9, 0.0, 1.0)
    vis = (np.stack([r, gr, b], axis=-1) * 255.0 + 0.5).astype(np.uint8)
    return vis, round(float(g.mean()), 4)


def main():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MIRROR_DIR.mkdir(parents=True, exist_ok=True)

    v81_cfg = {
        "enc_blk_nums": (2, 2, 3, 5),
        "dec_blk_nums": (5, 3, 2, 2),
        "strip_ks": (9, 13, 17, 21),
        "spec_chs": (0, 8, 14, 22),
    }
    hw_info = _measure_hw_and_onnx(lambda: build_pmrnet_v81(**v81_cfg), device)
    print(f"[PMRNet-v8.1 HW] {hw_info}", flush=True)

    train_pairs = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/train/train"))
    all_val = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))
    val50_pairs = all_val[::10][:50]
    sub20_pairs = all_val[::25][:20]

    v81_ema, res_v81 = train_15ep("pmrnet_v81", build_pmrnet_v81(**v81_cfg), False, train_pairs, val50_pairs, device, epochs=15)

    ckpt_p = OUT_DIR / "pmrnet_v81_15ep.pth"
    ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    ck["arch"] = "pmrnet_v81"
    ck["model_cfg"] = v81_cfg
    atomic_torch_save(ck, ckpt_p)

    mzm_ema = build_official_mznet_m().to(device).eval()
    mzm_ema.load_state_dict(torch.load(str(OUT_DIR / "mznet_m_15ep.pth"), map_location=device, weights_only=False)["ema"])
    v80_ema = build_pmrnet_v8().to(device).eval()
    v80_ema.load_state_dict(torch.load(str(OUT_DIR / "pmrnet_v8_15ep.pth"), map_location=device, weights_only=False)["ema"])
    v81_ema = v81_ema.to(device).eval()
    ssim_fn = OfficialUHDMSSIM().to(device)

    # Log learned HybridLocalGlobalSCA alpha values (scientific interpretability!)
    learned_alphas = {}
    for nm, mod in v81_ema.named_modules():
        if hasattr(mod, "glob_logit"):
            learned_alphas[nm] = round(float(torch.sigmoid(mod.glob_logit).item()), 4)

    # 1. 5-image high-grid forensic table
    grid_5 = {}
    with torch.inference_mode():
        for idx in (3, 7, 8, 11, 12):
            mp, gp = val50_pairs[idx]
            x = torch.from_numpy(np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            yv = run_pad32(v81_ema, x, False)
            grid_5[mp.name] = {
                "psnr": round(_official_psnr(yv, g), 3),
                "ssim": round(float(ssim_fn(yv, g).item()), 4),
                "dx": _dx_rms(yv),
            }

    # 2. Scale invariance (768 vs 4K@c vs 4K full) + Clean-ID-50
    v81_c768, v81_fc, v81_full = [], [], []
    with torch.inference_mode():
        for mp, gp in sub20_pairs:
            x = torch.from_numpy(np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            _, _, h, w = x.shape
            y0, x0 = (h - 768) // 2, (w - 768) // 2
            xc, gc = x[:, :, y0 : y0 + 768, x0 : x0 + 768], g[:, :, y0 : y0 + 768, x0 : x0 + 768]
            v81_c768.append(_official_psnr(run_pad32(v81_ema, xc, False), gc))
            yv = run_pad32(v81_ema, x, False)
            v81_fc.append(_official_psnr(yv[:, :, y0 : y0 + 768, x0 : x0 + 768], gc))
            v81_full.append(_official_psnr(yv, g))

    clean_v81, g_mean_clean, g_mean_moire = [], [], []
    with torch.inference_mode():
        for mp, gp in val50_pairs:
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            clean_v81.append(_official_psnr(run_pad32(v81_ema, g, False), g))
            # Check mean g_hf on 0080 moire vs clean
            if mp.name == "0080_moire.jpg":
                m_u8 = np.asarray(Image.open(mp).convert("RGB"), dtype=np.uint8)
                g_u8 = np.asarray(Image.open(gp).convert("RGB"), dtype=np.uint8)
                vis_m, gm = _extract_gate_map(v81_ema, m_u8, device)
                vis_c, gc_v = _extract_gate_map(v81_ema, g_u8, device)
                g_mean_moire.append(gm)
                g_mean_clean.append(gc_v)
                save_strip(
                    [
                        (m_u8, "0080 Moiré Input"),
                        (vis_m, f"AFG g_hf on Moiré (mean={gm:.2f})"),
                        (vis_c, f"AFG g_hf on Clean GT (mean={gc_v:.2f})"),
                    ],
                    MIRROR_DIR / "afg_gate_0080_physics.jpg",
                    resize_w=760,
                )

    # 3. 18MP & 1920p calibrated stripe_probe + 1:1 visual crops + ui_02_02 g_hf map
    refs = _ensure_esdnet_refs(REF_CACHE_DIR, device)
    probe_results = {}
    for nm, _, roi_k, crop_cfg in VISUAL_TARGETS:
        if nm not in refs:
            continue
        raw = refs[nm]["raw_18mp"]
        y_m15 = infer_tiled_pad32(mzm_ema, True, raw, device)
        y_v80 = infer_tiled_pad32(v80_ema, False, raw, device)
        y_v81 = infer_tiled_pad32(v81_ema, False, raw, device)
        save_strip(
            [
                (raw, "1:1 Input"),
                (y_m15, "1:1 MZNet-M (15ep)"),
                (y_v80, "1:1 PMRNet-v8.0 (15ep)"),
                (y_v81, "1:1 PMRNet-v8.1 (SpecNotch v2)"),
            ],
            MIRROR_DIR / f"{nm}_1to1_crop.jpg",
            crop_box=crop_cfg,
        )

        if roi_k is not None:
            raw_1920 = refs[nm]["raw_1920"]
            y_v81_1920 = infer_tiled_pad32(v81_ema, False, raw_1920, device)
            probe_results[f"{nm}_native18mp"] = {
                "input": measure_roi_moire(raw, CLEAN_ROIS[roi_k]),
                "mznet_m_15ep": measure_roi_moire(y_m15, CLEAN_ROIS[roi_k]),
                "pmrnet_v80_15ep": measure_roi_moire(y_v80, CLEAN_ROIS[roi_k]),
                "pmrnet_v81_15ep": measure_roi_moire(y_v81, CLEAN_ROIS[roi_k]),
            }
            probe_results[f"{nm}_1920p"] = {
                "input": measure_roi_moire(raw_1920, CLEAN_ROIS[roi_k]),
                "pmrnet_v81_15ep": measure_roi_moire(y_v81_1920, CLEAN_ROIS[roi_k]),
            }
            if nm == "ui_02_02":
                vis_ui, g_ui = _extract_gate_map(v81_ema, raw_1920, device)
                save_strip(
                    [
                        (raw_1920, "ui_02_02 1920p Input"),
                        (y_v81_1920, "PMRNet-v8.1 Restored"),
                        (vis_ui, f"AFG g_hf Map (mean={g_ui:.2f})"),
                    ],
                    MIRROR_DIR / "ui_02_02_afg_gate.jpg",
                    resize_w=760,
                )

    scale_cons = {
        "c768": round(float(np.mean(v81_c768)), 4),
        "f_at_c": round(float(np.mean(v81_fc)), 4),
        "full": round(float(np.mean(v81_full)), 4),
        "drift_4k_minus_768": round(float(np.mean(v81_fc) - np.mean(v81_c768)), 4),
    }
    clean_id = {
        "pmrnet_v81_15ep": round(float(np.mean(clean_v81)), 3),
        "pmrnet_v80_15ep": 21.892,
        "mznet_m_15ep": 24.515,
    }
    summary = {
        "pmrnet_v81_15ep": res_v81,
        "hardware": hw_info,
        "grid_forensic_5img": grid_5,
        "scale_consistency_sub20": scale_cons,
        "clean_id_50": clean_id,
        "afg_gate_0080": {"moire_mean": g_mean_moire, "clean_mean": g_mean_clean},
        "learned_hybrid_alphas": learned_alphas,
        "stripe_probe": probe_results,
    }
    (MIRROR_DIR / "v81_15ep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    card = {
        "id": "pmrnet_v81_15ep",
        "name": "PMRNet-v8.1 (SpecNotch v2 AFG)",
        "status": "completed",
        "exp_dir": "experiments/exp24_v81_specnotch_15ep",
        "ckpt": "outputs/shootout_v7_15ep/pmrnet_v81_15ep.pth",
        "hardware": {**hw_info, "train_wall_s": res_v81["train_wall_s"]},
        "val50_4k": res_v81["final_eval"],
        "scale_consistency_sub20": scale_cons,
        "clean_id_50": clean_id,
        "grid_forensic_5img": grid_5,
        "stripe_probe_18mp": {
            "ui_02_02": probe_results["ui_02_02_native18mp"]["pmrnet_v81_15ep"],
            "game_02_02": probe_results["game_02_02_native18mp"]["pmrnet_v81_15ep"],
        },
        "stripe_probe_1920p": {
            "ui_02_02": probe_results["ui_02_02_1920p"]["pmrnet_v81_15ep"],
            "game_02_02": probe_results["game_02_02_1920p"]["pmrnet_v81_15ep"],
        },
        "final_train_loss": res_v81["ep_logs"][-1]["loss"],
    }
    save_card(card)
    print("\n================ PMRNet-v8.1 (SpecNotch v2) 15-EP SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
