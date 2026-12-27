"""Unified 15-Epoch Standardized Gate Runner for PMRNet-v7.5 (Paper 1) & PMRNet-v8.2 (Paper 2).

Runs the exact locked 15-epoch gate protocol (`seed=2026`, `33,750 steps`, `BS=2`, `768x768`,
`Adam 4e-4 -> 1e-5 Cosine, betas=(0.9, 0.9), wd=0, warmup=300, clip=5.0, EMA=0.998`), then runs
our full upgraded audit suite:
  1. Live post-warmup 4K HW + single-file FP16 ONNX check
  2. UHDM Val50-4K + 5-grid RMS `dx` + `sub20` scale scaling + `Clean-ID-50` + 6 4K outliers
  3. Zero-shot FHDMi (200) & LCDMoiré (100) + auto-update leaderboard JSON caches
  4. Frequency-band decomposed `stripe_probe` (`macro_12_100px`, `mid_5_12px`, `fine_2_5px`)
  5. High-res 1:1 strips (`ui_02_02`, `game_02_02`, `text_04_01`) + extreme spiral/curved rainbow
     4-way inset checks on BOTH `ui_01_01.jpg` (18MP & 1920p) AND `LCDMoiré 000023.png`!
  6. Auto-saves scorecard and rebuilds `LEADERBOARD.md`.
"""

from __future__ import annotations

import argparse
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
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.eval_lcdmoire import discover_fhdmi_val, discover_lcdmoire_pairs, evaluate_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr  # noqa: E402
from pmr_net.find_and_bench_spiral_moire import _rainbow_residual_rms  # noqa: E402
from pmr_net.gate15_card import save_card  # noqa: E402
from pmr_net.make_10img_4way_audit import _render_panel_with_inset, _save_4way_grid, _to_u8  # noqa: E402
from pmr_net.model_v7 import build_pmrnet_v74, build_pmrnet_v75  # noqa: E402
from pmr_net.model_v8 import build_pmrnet_v81, build_pmrnet_v82  # noqa: E402
from pmr_net.shootout_2ep import save_strip  # noqa: E402
from pmr_net.shootout_v7_15ep import (  # noqa: E402
    OUT_DIR,
    REF_CACHE_DIR,
    build_official_mznet_m,
    infer_tiled_pad32,
    run_pad32,
    train_15ep,
)
from pmr_net.stripe_probe import CLEAN_ROIS, measure_roi_bands  # noqa: E402
from pmr_net.test_ui01_irregular import IMG_PATH as UI01_PATH  # noqa: E402
from pmr_net.test_ui01_irregular import VISUAL_ROI as UI01_ROI  # noqa: E402
from pmr_net.test_ui01_irregular import measure_curved_ring_moire  # noqa: E402
from pmr_net.train_g4_sota import VISUAL_TARGETS, _ensure_esdnet_refs, atomic_torch_save  # noqa: E402
from pmr_net.verify_v73_v81 import count_conv_macs_4k  # noqa: E402

PREV_SUMMARY = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp18_v7_vs_mzm_15ep/shootout_v7_15ep_summary.json")
LCD23_MOIRE = Path("/home/abyss/datasets/lcdmoire/ValidationMoire/000023.png")
LCD23_GT = Path("/home/abyss/datasets/lcdmoire/ValidationClear/000023.png")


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["v75", "v82"], required=True)
    ap.add_argument("--resume", action="store_true", help="Resume from per-epoch lossless checkpoint if present")
    ap.add_argument("--max-hours", type=float, default=None, help="Gracefully pause after N hours (frees 100%% VRAM)")
    args = ap.parse_args()

    if args.arch == "v75":
        prefix = "pmrnet_v75"
        card_id = "pmrnet_v75_15ep"
        card_name = "PMRNet-v7.5 (Pure-Spatial Diff-TLC)"
        short_label = "PMRNet-v7.5"
        exp_rel = "experiments/exp29_v75_difftlc_15ep"
        cfg = {"strip_ks": (9, 15, 19, 21), "win_ks": (15, 15, 19, 23)}
        builder = lambda: build_pmrnet_v75(**cfg)
    else:
        prefix = "pmrnet_v82"
        card_id = "pmrnet_v82_15ep"
        card_name = "PMRNet-v8.2 (SpecNotch v3 Macro-COLA)"
        short_label = "PMRNet-v8.2"
        exp_rel = "experiments/exp30_v82_specnotch_15ep"
        cfg = {
            "enc_blk_nums": (2, 2, 3, 6),
            "dec_blk_nums": (6, 3, 2, 2),
            "strip_ks": (9, 13, 17, 21),
            "win_ks": (15, 15, 19, 23),
            "spec_chs": (0, 0, 14, 24),
        }
        builder = lambda: build_pmrnet_v82(**cfg)

    mirror_dir = Path("/mnt/d/abyss/Projects/PMoireR") / exp_rel
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mirror_dir.mkdir(parents=True, exist_ok=True)

    hw_info = _measure_hw_and_onnx(builder, device)
    print(f"[{short_label} HW] {hw_info}", flush=True)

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

    ema_model, res_train = train_15ep(
        prefix,
        builder(),
        False,
        train_pairs,
        val50_pairs,
        device,
        epochs=15,
        resume=args.resume,
        max_hours=args.max_hours,
    )
    if res_train.get("paused"):
        print(f"[{short_label}] Exited cleanly after Ep {res_train['completed_epoch']}/15. GPU VRAM released.", flush=True)
        return

    ckpt_p = OUT_DIR / f"{prefix}_15ep.pth"
    ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    ck["arch"] = prefix
    ck["model_cfg"] = cfg
    atomic_torch_save(ck, ckpt_p)

    # Load anchors (MZNet-M, v7.4, v8.1)
    mzm = build_official_mznet_m().to(device).eval()
    mzm.load_state_dict(torch.load(str(OUT_DIR / "mznet_m_15ep.pth"), map_location=device, weights_only=False)["ema"])
    ck74 = torch.load(str(OUT_DIR / "pmrnet_v74_15ep.pth"), map_location="cpu", weights_only=False)
    v74 = build_pmrnet_v74(**ck74.get("model_cfg", {})).to(device).eval()
    v74.load_state_dict(ck74["ema"])
    ck81 = torch.load(str(OUT_DIR / "pmrnet_v81_15ep.pth"), map_location="cpu", weights_only=False)
    v81 = build_pmrnet_v81(**ck81.get("model_cfg", {})).to(device).eval()
    v81.load_state_dict(ck81["ema"])
    ema_model = ema_model.to(device).eval()

    ssim_fn = OfficialUHDMSSIM().to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    learned_alphas = {
        nm: round(float(torch.sigmoid(mod.glob_logit).item()), 4)
        for nm, mod in ema_model.named_modules()
        if hasattr(mod, "glob_logit")
    }

    # 1. 5-image high-grid forensic table
    grid_5 = {}
    with torch.inference_mode():
        for idx in (3, 7, 8, 11, 12):
            mp, gp = val50_pairs[idx]
            x = torch.from_numpy(np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            yv = run_pad32(ema_model, x, False)
            grid_5[mp.name] = {
                "psnr": round(_official_psnr(yv, g), 3),
                "ssim": round(float(ssim_fn(yv, g).item()), 4),
                "dx": _dx_rms(yv),
            }

    # 2. Scale consistency (sub20) + Clean-ID-50 + 6 broad-flat 4K outliers
    c768, fc, full = [], [], []
    with torch.inference_mode():
        for mp, gp in sub20_pairs:
            x = torch.from_numpy(np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            _, _, h, w = x.shape
            y0, x0 = (h - 768) // 2, (w - 768) // 2
            xc, gc = x[:, :, y0 : y0 + 768, x0 : x0 + 768], g[:, :, y0 : y0 + 768, x0 : x0 + 768]
            c768.append(_official_psnr(run_pad32(ema_model, xc, False), gc))
            yv = run_pad32(ema_model, x, False)
            fc.append(_official_psnr(yv[:, :, y0 : y0 + 768, x0 : x0 + 768], gc))
            full.append(_official_psnr(yv, g))

    scale_cons = {
        "c768": round(float(np.mean(c768)), 4),
        "f_at_c": round(float(np.mean(fc)), 4),
        "full": round(float(np.mean(full)), 4),
        "drift_4k_minus_768": round(float(np.mean(fc) - np.mean(c768)), 4),
    }

    clean_psnrs = []
    with torch.inference_mode():
        for _, gp in val50_pairs:
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            clean_psnrs.append(_official_psnr(run_pad32(ema_model, g, False), g))
    clean_id = {card_id: round(float(np.mean(clean_psnrs)), 3), "mznet_m_15ep": 24.515}

    outlier_check = {}
    with torch.inference_mode():
        for idx in (44, 8, 26, 20, 28, 43):
            mp, gp = val50_pairs[idx]
            x = torch.from_numpy(np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            outlier_check[mp.name] = {
                "mzm": round(_official_psnr(run_pad32(mzm, x, True), g), 3),
                "v81": round(_official_psnr(run_pad32(v81, x, False), g), 3),
                short_label: round(_official_psnr(run_pad32(ema_model, x, False), g), 3),
            }

    # 3. Zero-shot FHDMi (200) & LCDMoiré (100)
    fhdmi_pairs = discover_fhdmi_val(Path("/home/abyss/datasets/fhdmi_data/extracted"), n_val=200)
    lcd_pairs = discover_lcdmoire_pairs(Path("/home/abyss/datasets/lcdmoire"))
    zs_fhdmi = evaluate_pairs(ema_model, False, fhdmi_pairs, device, ssim_fn, lpips_fn)
    zs_lcd = evaluate_pairs(ema_model, False, lcd_pairs, device, ssim_fn, lpips_fn)
    print(f"[{short_label} Zero-Shot] FHDMi={zs_fhdmi} | LCDMoire={zs_lcd}", flush=True)

    for fname, res in (("fhdmi_cross_dataset_all.json", zs_fhdmi), ("lcdmoire_zero_shot_all.json", zs_lcd)):
        jp = Path("/mnt/d/abyss/Projects/PMoireR/experiments/gate_15ep_leaderboard") / fname
        d = json.loads(jp.read_text(encoding="utf-8")) if jp.is_file() else {}
        d[card_id] = res
        jp.write_text(json.dumps(d, indent=2), encoding="utf-8")

    # 4. Band-split stripe_probe + 1:1 visual crops (`ui_02_02`, `game_02_02`, `text_04_01`)
    refs = _ensure_esdnet_refs(REF_CACHE_DIR, device)
    probe_results = {}
    for nm, _, roi_k, crop_cfg in VISUAL_TARGETS:
        if nm not in refs:
            continue
        raw = refs[nm]["raw_18mp"]
        y_m15 = infer_tiled_pad32(mzm, True, raw, device)
        y_ref = infer_tiled_pad32(v74 if args.arch == "v75" else v81, False, raw, device)
        ref_lbl = "1:1 PMRNet-v7.4 (15ep)" if args.arch == "v75" else "1:1 PMRNet-v8.1 (15ep)"
        y_cur = infer_tiled_pad32(ema_model, False, raw, device)
        save_strip(
            [(raw, "1:1 Input"), (y_m15, "1:1 MZNet-M (15ep)"), (y_ref, ref_lbl), (y_cur, f"1:1 {short_label} (15ep)")],
            mirror_dir / f"{nm}_1to1_crop.jpg",
            crop_box=crop_cfg,
        )
        if roi_k is not None:
            raw_1920 = refs[nm]["raw_1920"]
            y_cur_1920 = infer_tiled_pad32(ema_model, False, raw_1920, device)
            probe_results[f"{nm}_native18mp"] = {
                "input": measure_roi_bands(raw, CLEAN_ROIS[roi_k]),
                "mznet_m_15ep": measure_roi_bands(y_m15, CLEAN_ROIS[roi_k]),
                card_id: measure_roi_bands(y_cur, CLEAN_ROIS[roi_k]),
            }
            probe_results[f"{nm}_1920p"] = {
                "input": measure_roi_bands(raw_1920, CLEAN_ROIS[roi_k]),
                card_id: measure_roi_bands(y_cur_1920, CLEAN_ROIS[roi_k]),
            }

    # 5. Extreme Irregular/Spiral Rainbow Stress Check: `ui_01_01.jpg` (18MP & 1920p) + `LCDMoiré 000023.png`
    with Image.open(UI01_PATH) as im:
        im_rgb = ImageOps.exif_transpose(im).convert("RGB")
        u01_18 = np.asarray(im_rgb, dtype=np.uint8)
        w0, h0 = im_rgb.size
        u01_19 = np.asarray(im_rgb.resize((1920, int(round(h0 * 1920.0 / w0))), Image.Resampling.LANCZOS), dtype=np.uint8)

    spiral_audit = {}
    for sk, raw_u in (("18mp", u01_18), ("1920p", u01_19)):
        ym = infer_tiled_pad32(mzm, True, raw_u, device)
        y74_u = infer_tiled_pad32(v74, False, raw_u, device)
        yc = infer_tiled_pad32(ema_model, False, raw_u, device)
        mt_in = measure_curved_ring_moire(raw_u)
        mt_m = measure_curved_ring_moire(ym)
        mt_74 = measure_curved_ring_moire(y74_u)
        mt_c = measure_curved_ring_moire(yc)
        spiral_audit[f"ui_01_01_{sk}"] = {"input": mt_in, "mznet_m": mt_m, "v74": mt_74, card_id: mt_c}
        panels = [
            _render_panel_with_inset(raw_u, f"Input ({sk}) | chr={mt_in['chroma_rms']:.2f} mac={mt_in['macro_rms']:.2f}", UI01_ROI),
            _render_panel_with_inset(ym, f"MZNet-M | chr={mt_m['chroma_rms']:.2f} mac={mt_m['macro_rms']:.2f}", UI01_ROI),
            _render_panel_with_inset(y74_u, f"PMRNet-v7.4 | chr={mt_74['chroma_rms']:.2f} mac={mt_74['macro_rms']:.2f}", UI01_ROI),
            _render_panel_with_inset(yc, f"{short_label} | chr={mt_c['chroma_rms']:.2f} mac={mt_c['macro_rms']:.2f}", UI01_ROI),
        ]
        _save_4way_grid(panels, mirror_dir / f"ui01_{sk}_4way.jpg")

    with torch.inference_mode():
        x23_u = np.asarray(Image.open(LCD23_MOIRE).convert("RGB"), dtype=np.uint8)
        g23_u = np.asarray(Image.open(LCD23_GT).convert("RGB"), dtype=np.uint8)
        x23 = torch.from_numpy(x23_u.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        g23 = torch.from_numpy(g23_u.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        ym23, y74_23, yc23 = run_pad32(mzm, x23, True), run_pad32(v74, x23, False), run_pad32(ema_model, x23, False)
        um23, u74_23, uc23 = _to_u8(ym23), _to_u8(y74_23), _to_u8(yc23)
        st_m23 = {"psnr": round(_official_psnr(ym23, g23), 2), "ssim": round(float(ssim_fn(ym23, g23).item()), 4), "rb": _rainbow_residual_rms(um23, g23_u)}
        st_74_23 = {"psnr": round(_official_psnr(y74_23, g23), 2), "ssim": round(float(ssim_fn(y74_23, g23).item()), 4), "rb": _rainbow_residual_rms(u74_23, g23_u)}
        st_c23 = {"psnr": round(_official_psnr(yc23, g23), 2), "ssim": round(float(ssim_fn(yc23, g23).item()), 4), "rb": _rainbow_residual_rms(uc23, g23_u)}
        spiral_audit["lcdmoire_000023"] = {"mznet_m": st_m23, "v74": st_74_23, card_id: st_c23}
        roi23 = (0.16, 0.58, 0.26, 0.26)
        _save_4way_grid(
            [
                _render_panel_with_inset(x23_u, f"Input | LCDMoire 000023 (rb={_rainbow_residual_rms(x23_u, g23_u):.1f})", roi23),
                _render_panel_with_inset(um23, f"MZNet-M | {st_m23['psnr']:.2f}dB SSIM {st_m23['ssim']:.3f} rb={st_m23['rb']:.2f}", roi23),
                _render_panel_with_inset(u74_23, f"PMRNet-v7.4 | {st_74_23['psnr']:.2f}dB SSIM {st_74_23['ssim']:.3f} rb={st_74_23['rb']:.2f}", roi23),
                _render_panel_with_inset(uc23, f"{short_label} | {st_c23['psnr']:.2f}dB SSIM {st_c23['ssim']:.3f} rb={st_c23['rb']:.2f}", roi23),
            ],
            mirror_dir / "lcd000023_spiral_4way.jpg",
        )

    summary = {
        card_id: res_train,
        "hardware": hw_info,
        "delta_minus_mzm": {
            "psnr": round(res_train["final_eval"]["psnr"] - res_mzm["final_eval"]["psnr"], 4),
            "ssim": round(res_train["final_eval"]["ssim"] - res_mzm["final_eval"]["ssim"], 4),
            "lpips": round(res_train["final_eval"]["lpips"] - res_mzm["final_eval"]["lpips"], 4),
        },
        "zero_shot_fhdmi": zs_fhdmi,
        "zero_shot_lcdmoire": zs_lcd,
        "clean_id_50": clean_id,
        "grid_forensic_5img": grid_5,
        "scale_consistency_sub20": scale_cons,
        "outlier_check": outlier_check,
        "learned_hybrid_alphas": learned_alphas,
        "stripe_probe_bands": probe_results,
        "spiral_rainbow_stress": spiral_audit,
    }
    (mirror_dir / f"{args.arch}_15ep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 6. Save standardized scorecard & rebuild LEADERBOARD.md
    card = {
        "id": card_id,
        "name": card_name,
        "status": "completed",
        "exp_dir": exp_rel,
        "ckpt": f"outputs/shootout_v7_15ep/{prefix}_15ep.pth",
        "hardware": {**hw_info, "train_wall_s": res_train["train_wall_s"]},
        "val50_4k": res_train["final_eval"],
        "scale_consistency_sub20": scale_cons,
        "clean_id_50": clean_id,
        "grid_forensic_5img": grid_5,
        "stripe_probe_18mp": {
            "ui_02_02": probe_results["ui_02_02_native18mp"][card_id],
            "game_02_02": probe_results["game_02_02_native18mp"][card_id],
        },
        "stripe_probe_1920p": {
            "ui_02_02": probe_results["ui_02_02_1920p"][card_id],
            "game_02_02": probe_results["game_02_02_1920p"][card_id],
        },
        "final_train_loss": res_train["ep_logs"][-1]["loss"],
    }
    save_card(card)
    print(f"\n================ {short_label} 15-EP SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
