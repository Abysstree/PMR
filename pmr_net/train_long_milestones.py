"""Lossless Resumable Long-Training Runner with Fixed Milestones (Ep 30 / 60 / 100).

Strictly separated from the 15-epoch standardized gate. Supports both Paper 2 flagship
(`PMRNet-v8.2`) and Paper 1 pure-spatial flagship (`PMRNet-v7.5`) from scratch (`seed=2026`):
  - Dataset: Official UHDM 4K (4,500 pairs), 768x768 random crop, ZERO rot90/flip
  - Loss: Exact official `OfficialMultiScaleVGG(lam=1.0, lam_p=1.0)` on `(out1, out2, out3)`
  - Optimizer: `Adam(lr=4e-4 -> 1e-6 Cosine, betas=(0.9, 0.9), wd=0.0, warmup=500, clip=5.0)`
  - EMA: `0.999` (with warmup ramp), `bf16` autocast + `torch.compile`
  - Lossless Pause/Resume:
      * Atomic per-epoch `resume_latest.pth` (`model`, `ema`, `opt`, `step`, `epoch`, `wall_s`,
        `best_val50_psnr`, `ep_logs`, `rng_py/np/torch/cuda`).
      * Graceful exit releasing 100% GPU VRAM when `--max-hours` is reached OR a `PAUSE` file
        exists in either the WSL checkpoint dir or the Windows mirror experiment dir.
  - Periodic Val50-4K check every 5 epochs + `best_val50.pth`.
  - Full Paper-Grade Milestone Audit at **Ep 30 / 60 / 100**:
      1. Official Full-500 UHDM 4K fp32 (`PSNR / SSIM / LPIPS`, reflect-pad /32)
      2. Zero-Shot FHDMi (200) & Zero-Shot LCDMoiré (100)
      3. `Clean-ID-50`, `sub20` 768->4K scaling, 5-image high-grid RMS `dx`
      4. Frequency-band decomposed `stripe_probe` (`macro 12-100px`, `mid 5-12px`, `fine 2-5px`)
      5. High-res 1:1 visual crops (`Input | MZNet-M 700ep Official | v8.2 15ep | Current Milestone`)
         plus extreme irregular spiral checks (`ui_01_01` 1920p & `LCDMoiré 000023`)
      6. DirectML-ready single-file FP16 ONNX export (`<arch>_epXXX_fp16.onnx`).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

import lpips
import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from pmr_net.bench_mznet import load_mznet_model  # noqa: E402
from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.eval_lcdmoire import discover_lcdmoire_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr, _pad_official, _unpad_official  # noqa: E402
from pmr_net.find_and_bench_spiral_moire import _rainbow_residual_rms  # noqa: E402
from pmr_net.make_10img_4way_audit import _render_panel_with_inset, _save_4way_grid, _to_u8  # noqa: E402
from pmr_net.model_v7 import _LinearLKA, build_pmrnet_v75  # noqa: E402
from pmr_net.model_v8 import (  # noqa: E402
    FastLocalWindowSCA,
    HybridLocalGlobalSCA,
    HybridLocalGlobalSCAv2,
    build_pmrnet_v82,
)
from pmr_net.soft_knee import attach_soft_knee, load_soft_knee_spec, save_soft_knee_spec  # noqa: E402
from pmr_net.shootout_2ep import save_strip  # noqa: E402
from pmr_net.shootout_v7_15ep import (  # noqa: E402
    OUT_DIR as GATE15_DIR,
    REF_CACHE_DIR,
    eval_val50,
    infer_tiled_pad32,
    run_pad32,
)
from pmr_net.stripe_probe import CLEAN_ROIS, measure_roi_bands  # noqa: E402
from pmr_net.test_ui01_irregular import IMG_PATH as UI01_PATH  # noqa: E402
from pmr_net.test_ui01_irregular import VISUAL_ROI as UI01_ROI  # noqa: E402
from pmr_net.test_ui01_irregular import measure_curved_ring_moire  # noqa: E402
from pmr_net.train_g4_ft20 import OfficialMultiScaleVGG, OfficialUHDMCropNoAug  # noqa: E402
from pmr_net.train_g4_sota import VISUAL_TARGETS, _ensure_esdnet_refs, append_jsonl, atomic_torch_save, seed_all  # noqa: E402
from pmr_net.train_v5 import ModelEMA  # noqa: E402

MZNET_OFFICIAL_CKPT = REPO_ROOT / "baselines" / "MZNet" / "checkpoints" / "MZNet_M_UHDM.pth"
LCD23_MOIRE = Path("/home/abyss/datasets/lcdmoire/ValidationMoire/000023.png")
LCD23_GT = Path("/home/abyss/datasets/lcdmoire/ValidationClear/000023.png")


def _resolve_selfbuild_photo(fname: str) -> Path | None:
    for root in (
        Path("/mnt/d/abyss/Projects/PMoireR/datasets_selfbuild/photos/paired/moire"),
        Path("/mnt/d/abyss/Projects/PMoireR/photos/paired/moire"),
    ):
        p = root / fname
        if p.is_file():
            return p
    return None

ARCH_SPECS = {
    "v82": {
        "prefix": "pmrnet_v82",
        "label": "PMRNet-v8.2",
        "out_dir": REPO_ROOT / "outputs" / "long_v82_100ep",
        "mirror_dir": Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp31_v82_long_100ep"),
        "gate15_ckpt": GATE15_DIR / "pmrnet_v82_15ep.pth",
        "cfg": {
            "enc_blk_nums": (2, 2, 3, 6),
            "dec_blk_nums": (6, 3, 2, 2),
            "strip_ks": (9, 13, 17, 21),
            "win_ks": (15, 15, 19, 23),
            "spec_chs": (0, 0, 14, 24),
        },
        "builder": build_pmrnet_v82,
    },
    "v75": {
        "prefix": "pmrnet_v75",
        "label": "PMRNet-v7.5",
        "out_dir": REPO_ROOT / "outputs" / "long_v75_100ep",
        "mirror_dir": Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp32_v75_long_100ep"),
        "gate15_ckpt": GATE15_DIR / "pmrnet_v75_15ep.pth",
        "cfg": {
            "strip_ks": (9, 15, 19, 21),
            "win_ks": (15, 15, 19, 23),
        },
        "builder": build_pmrnet_v75,
    },
}


@torch.inference_mode()
def run_pad32_fp32(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Bit-exact official paper-grade IEEE fp32 centered-mean-pad/32 inference (matches audit_rigorous_paper.py)."""
    xp, pad = _pad_official(x, mult=32)
    with torch.amp.autocast("cuda", enabled=False):
        out = model(xp)[0]
    return _unpad_official(out.float(), pad).clamp(0.0, 1.0)


def _discover_fhdmi_official_test(root: Path) -> list[tuple[Path, Path]]:
    src_dir, tar_dir = root / "source", root / "target"
    return [
        (sp, tar_dir / sp.name.replace("src_", "tar_", 1))
        for sp in sorted(src_dir.glob("src_*.png"))
        if (tar_dir / sp.name.replace("src_", "tar_", 1)).is_file()
    ]


@torch.inference_mode()
def eval_uhdm_full_fp32(
    model: nn.Module,
    pairs: list[tuple[Path, Path]],
    device: torch.device,
    ssim_fn: OfficialUHDMSSIM,
    lpips_fn,
    val50_names: set[str] | None = None,
    tag: str = "Full-UHDM fp32",
    csv_path: Path | None = None,
) -> dict:
    model.eval()
    prev_mm, prev_cu = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    probe = {"ending_max": 0.0, "all_lka_max": 0.0}
    handles = []

    def _hk_end(_m, _inp, out):
        mx = float(out.detach().float().abs().max().item())
        if mx > probe["ending_max"]:
            probe["ending_max"] = mx

    def _hk_lka(_m, _inp, out):
        mx = float(out.detach().float().abs().max().item())
        if mx > probe["all_lka_max"]:
            probe["all_lka_max"] = mx

    for nm, mod in model.named_modules():
        if nm == "ending":
            handles.append(mod.register_forward_hook(_hk_end))
        elif isinstance(mod, _LinearLKA):
            handles.append(mod.register_forward_hook(_hk_lka))

    psnrs, psnrs_al, ssims, lpipss = [], [], [], []
    u_psnrs, u_ssims, u_lpipss = [], [], []
    rows = []
    t0 = time.perf_counter()
    try:
        for i, (mp, gp) in enumerate(pairs, 1):
            probe["ending_max"] = 0.0
            probe["all_lka_max"] = 0.0
            with Image.open(mp) as im:
                x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            with Image.open(gp) as im:
                g = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            y = run_pad32_fp32(model, x)
            p_v = _official_psnr(y, g)
            y_al = (y - (y - g).mean(dim=(0, 2, 3), keepdim=True)).clamp(0.0, 1.0)
            p_al = _official_psnr(y_al, g)
            s_v = float(ssim_fn(y, g).item())
            l_v = float(lpips_fn.forward(y, g, normalize=True).item())
            psnrs.append(p_v)
            psnrs_al.append(p_al)
            ssims.append(s_v)
            lpipss.append(l_v)
            is_v = (mp.name in val50_names) if val50_names is not None else False
            if val50_names is not None and not is_v:
                u_psnrs.append(p_v)
                u_ssims.append(s_v)
                u_lpipss.append(l_v)
            row = {
                "image": mp.name,
                "psnr": round(p_v, 4),
                "psnr_mean_aligned": round(p_al, 4),
                "ssim": round(s_v, 4),
                "lpips": round(l_v, 4),
                "ending_max_abs": round(probe["ending_max"], 3),
                "all_lka_max": round(probe["all_lka_max"], 2),
            }
            if val50_names is not None:
                row["is_val50"] = 1 if is_v else 0
            rows.append(row)
            step_log = 400 if len(pairs) > 500 else 100
            if i % step_log == 0 or i == len(pairs):
                n14 = sum(1 for r in rows if r["ending_max_abs"] > 1.4)
                print(
                    f"    [{tag}] {i}/{len(pairs)} | running PSNR={np.mean(psnrs):.3f} dB "
                    f"SSIM={np.mean(ssims):.4f} LPIPS={np.mean(lpipss):.4f} | end>1.4:{n14} ({time.perf_counter() - t0:.0f}s)",
                    flush=True,
                )
    finally:
        for h in handles:
            h.remove()
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cu

    if csv_path is not None and rows:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = csv_path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        tmp.replace(csv_path)

    out = {
        "n": len(pairs),
        "precision": "ieee_fp32_official_pad",
        "psnr": round(float(np.mean(psnrs)), 4),
        "psnr_mean_aligned": round(float(np.mean(psnrs_al)), 4),
        "ssim": round(float(np.mean(ssims)), 4),
        "lpips": round(float(np.mean(lpipss)), 4),
        "n_ending_gt1p4": sum(1 for r in rows if r["ending_max_abs"] > 1.4),
        "n_ending_gt2p5": sum(1 for r in rows if r["ending_max_abs"] > 2.5),
        "max_ending_abs": round(max(r["ending_max_abs"] for r in rows), 3) if rows else 0.0,
        "max_lka_abs": round(max(r["all_lka_max"] for r in rows), 2) if rows else 0.0,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    if u_psnrs:
        out["unseen450"] = {
            "n": len(u_psnrs),
            "psnr": round(float(np.mean(u_psnrs)), 4),
            "ssim": round(float(np.mean(u_ssims)), 4),
            "lpips": round(float(np.mean(u_lpipss)), 4),
        }
    return out


def export_single_fp16_onnx(model_cpu: nn.Module, out_path: Path) -> dict:
    class _Wrap(nn.Module):
        def __init__(self, net: nn.Module):
            super().__init__()
            self.net = net

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)[0]

    net_half = _Wrap(model_cpu).eval().half()
    buf = io.BytesIO()
    with torch.inference_mode():
        torch.onnx.export(
            net_half,
            torch.randn(1, 3, 256, 256, dtype=torch.float16),
            buf,
            opset_version=17,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {2: "height", 3: "width"}, "output": {2: "height", 3: "width"}},
            dynamo=False,
        )
    raw = buf.getvalue()
    om = onnx.load_from_string(raw)
    ops = sorted({n.op_type for n in om.graph.node})
    forbidden = [op for op in ("Tanh", "Erf", "CumSum", "Loop") if op in ops]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_path.with_suffix(".onnx.tmp")
    tmp_p.write_bytes(raw)
    tmp_p.replace(out_path)
    return {
        "path": str(out_path),
        "size_MB": round(len(raw) / (1024 * 1024), 2),
        "n_ops": len(ops),
        "forbidden_ops": forbidden,
    }


def _dx_rms(t: torch.Tensor) -> float:
    return round(float((t[:, :, :, 1:] - t[:, :, :, :-1]).pow(2).mean().sqrt().item()), 4)


def run_milestone_audit(
    spec: dict,
    ema_state: dict,
    epoch: int,
    step: int,
    wall_s: float,
    all_val: list[tuple[Path, Path]],
    val50_pairs: list[tuple[Path, Path]],
    sub20_pairs: list[tuple[Path, Path]],
    device: torch.device,
    out_dir: Path,
    mirror_dir: Path,
    softknee_spec: dict | None = None,
) -> dict:
    """Paper-grade audit at Ep 30 / 60 / 100 without touching training model state."""
    t_audit = time.perf_counter()
    label = spec["label"]
    prefix = spec["prefix"]
    ms_dir = mirror_dir / f"milestone_ep{epoch:03d}"
    ms_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n================ MILESTONE AUDIT: {label} @ Ep {epoch:03d} (step={step}) ================", flush=True)

    eval_m = spec["builder"](**spec["cfg"]).to(device).eval()
    if softknee_spec is not None:
        attach_soft_knee(
            eval_m,
            softknee_spec["q_out"],
            softknee_spec["q_mul"],
            t_mult=softknee_spec["t_mult"],
            m_mult=softknee_spec["m_mult"],
            scope=softknee_spec.get("scope", "both"),
            target=softknee_spec.get("target", "lka"),
        )
    eval_m.load_state_dict(ema_state)

    ssim_fn = OfficialUHDMSSIM().to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    # 1. Official Full-500 (+ Unseen-450) UHDM 4K pure IEEE fp32
    val50_names = {mp.name for mp, _ in val50_pairs}
    full500 = eval_uhdm_full_fp32(
        eval_m,
        all_val,
        device,
        ssim_fn,
        lpips_fn,
        val50_names=val50_names,
        tag="Full-UHDM fp32",
        csv_path=ms_dir / f"per_image_uhdm500_ep{epoch:03d}.csv",
    )
    print(
        f"  [{label} Ep{epoch:03d}] FULL-500 UHDM IEEE-fp32: PSNR={full500['psnr']:.3f} dB "
        f"(Unseen450={full500['unseen450']['psnr']:.3f}) | SSIM={full500['ssim']:.4f} | LPIPS={full500['lpips']:.4f} | "
        f"end>1.4:{full500['n_ending_gt1p4']} max_end={full500['max_ending_abs']:.2f}",
        flush=True,
    )

    # 2. Official Zero-Shot FHDMi-2019 & LCDMoiré-100 (pure IEEE fp32, identical to audit_rigorous_paper.py!)
    fhdmi_pairs = _discover_fhdmi_official_test(Path("/home/abyss/datasets/fhdmi_data/official_test"))
    lcd_pairs = discover_lcdmoire_pairs(Path("/home/abyss/datasets/lcdmoire"))
    zs_fhdmi = eval_uhdm_full_fp32(
        eval_m,
        fhdmi_pairs,
        device,
        ssim_fn,
        lpips_fn,
        tag="FHDMi-2019 fp32",
        csv_path=ms_dir / f"per_image_fhdmi2019_ep{epoch:03d}.csv",
    )
    zs_lcd = eval_uhdm_full_fp32(
        eval_m,
        lcd_pairs,
        device,
        ssim_fn,
        lpips_fn,
        tag="LCDMoire-100 fp32",
        csv_path=ms_dir / f"per_image_lcdmoire100_ep{epoch:03d}.csv",
    )
    print(
        f"  [{label} Ep{epoch:03d}] Official FHDMi-2019={zs_fhdmi['psnr']:.3f} dB (end>1.4:{zs_fhdmi['n_ending_gt1p4']} max_end={zs_fhdmi['max_ending_abs']:.2f}) | "
        f"LCDMoire-100={zs_lcd['psnr']:.3f} dB (end>1.4:{zs_lcd['n_ending_gt1p4']} max_end={zs_lcd['max_ending_abs']:.2f})",
        flush=True,
    )

    # 3. 5-grid forensic + sub20 scale consistency + Clean-ID-50
    grid_5 = {}
    with torch.inference_mode():
        for idx in (3, 7, 8, 11, 12):
            mp, gp = val50_pairs[idx]
            x = torch.from_numpy(np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            yv = run_pad32_fp32(eval_m, x)
            grid_5[mp.name] = {
                "psnr": round(_official_psnr(yv, g), 3),
                "ssim": round(float(ssim_fn(yv, g).item()), 4),
                "dx": _dx_rms(yv),
            }

        c768, fc, full_s = [], [], []
        for mp, gp in sub20_pairs:
            x = torch.from_numpy(np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            _, _, h, w = x.shape
            y0, x0 = (h - 768) // 2, (w - 768) // 2
            xc, gc = x[:, :, y0 : y0 + 768, x0 : x0 + 768], g[:, :, y0 : y0 + 768, x0 : x0 + 768]
            c768.append(_official_psnr(run_pad32_fp32(eval_m, xc), gc))
            yv = run_pad32_fp32(eval_m, x)
            fc.append(_official_psnr(yv[:, :, y0 : y0 + 768, x0 : x0 + 768], gc))
            full_s.append(_official_psnr(yv, g))
        scale_cons = {
            "c768": round(float(np.mean(c768)), 4),
            "f_at_c": round(float(np.mean(fc)), 4),
            "full": round(float(np.mean(full_s)), 4),
            "drift_4k_minus_768": round(float(np.mean(fc) - np.mean(c768)), 4),
        }

        prev_mm, prev_cu = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            clean_psnrs = []
            for _, gp in val50_pairs:
                g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
                clean_psnrs.append(_official_psnr(run_pad32_fp32(eval_m, g), g))
            clean_id = round(float(np.mean(clean_psnrs)), 3)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_mm
            torch.backends.cudnn.allow_tf32 = prev_cu

    # 4. 18MP Band-split stripe_probe + 1:1 visual crops vs MZNet-M (700ep Official) & 15ep gate
    mzm700 = load_mznet_model("UHDM_m.yml", MZNET_OFFICIAL_CKPT, device, use_tlc=False)
    gate15_m = spec["builder"](**spec["cfg"]).to(device).eval()
    ck15 = torch.load(str(spec["gate15_ckpt"]), map_location="cpu", weights_only=False)
    gate15_m.load_state_dict(ck15["ema"])

    probe_bands = {}
    for nm, rel_or_name, roi_k, crop_cfg in VISUAL_TARGETS:
        photo_p = _resolve_selfbuild_photo(Path(rel_or_name).name)
        if photo_p is None:
            print(f"  [Skip visual] {nm} not found on disk.", flush=True)
            continue
        with Image.open(photo_p) as im:
            im_rgb = ImageOps.exif_transpose(im).convert("RGB")
            raw = np.asarray(im_rgb, dtype=np.uint8)
            w0, h0 = im_rgb.size
            raw_1920 = np.asarray(im_rgb.resize((1920, int(round(h0 * 1920.0 / w0))), Image.Resampling.LANCZOS), dtype=np.uint8)
        y_m700 = infer_tiled_pad32(mzm700, True, raw, device)
        y_15 = infer_tiled_pad32(gate15_m, False, raw, device)
        y_cur = infer_tiled_pad32(eval_m, False, raw, device)
        save_strip(
            [
                (raw, "1:1 Input"),
                (y_m700, "1:1 MZNet-M (700ep Off.)"),
                (y_15, f"1:1 {label} (15ep)"),
                (y_cur, f"1:1 {label} (Ep {epoch:03d})"),
            ],
            ms_dir / f"{nm}_1to1_crop.jpg",
            crop_box=crop_cfg,
        )
        if roi_k is not None:
            y_cur_1920 = infer_tiled_pad32(eval_m, False, raw_1920, device)
            probe_bands[f"{nm}_native18mp"] = {
                "mznet_m_700ep": measure_roi_bands(y_m700, CLEAN_ROIS[roi_k]),
                f"{prefix}_15ep": measure_roi_bands(y_15, CLEAN_ROIS[roi_k]),
                f"{prefix}_ep{epoch:03d}": measure_roi_bands(y_cur, CLEAN_ROIS[roi_k]),
            }
            probe_bands[f"{nm}_1920p"] = {
                f"{prefix}_ep{epoch:03d}": measure_roi_bands(y_cur_1920, CLEAN_ROIS[roi_k]),
            }

    # 5. Extreme spiral stress checks (`ui_01_01` 1920p + `LCDMoiré 000023`)
    spiral_audit = {}
    ui01_p = _resolve_selfbuild_photo("ui_01_01.jpg")
    if ui01_p is not None:
        with Image.open(ui01_p) as im:
            im_rgb = ImageOps.exif_transpose(im).convert("RGB")
            w0, h0 = im_rgb.size
            u01_19 = np.asarray(im_rgb.resize((1920, int(round(h0 * 1920.0 / w0))), Image.Resampling.LANCZOS), dtype=np.uint8)
        ym_u = infer_tiled_pad32(mzm700, True, u01_19, device)
        y15_u = infer_tiled_pad32(gate15_m, False, u01_19, device)
        yc_u = infer_tiled_pad32(eval_m, False, u01_19, device)
        mt_in, mt_m, mt_15, mt_c = (
            measure_curved_ring_moire(u01_19),
            measure_curved_ring_moire(ym_u),
            measure_curved_ring_moire(y15_u),
            measure_curved_ring_moire(yc_u),
        )
        spiral_audit["ui_01_01_1920p"] = {"input": mt_in, "mznet_m_700ep": mt_m, f"{prefix}_15ep": mt_15, f"{prefix}_ep{epoch:03d}": mt_c}
        _save_4way_grid(
            [
                _render_panel_with_inset(u01_19, f"Input (1920p) | chr={mt_in['chroma_rms']:.2f} mac={mt_in['macro_rms']:.2f}", UI01_ROI),
                _render_panel_with_inset(ym_u, f"MZNet-M 700ep | chr={mt_m['chroma_rms']:.2f} mac={mt_m['macro_rms']:.2f}", UI01_ROI),
                _render_panel_with_inset(y15_u, f"{label} 15ep | chr={mt_15['chroma_rms']:.2f} mac={mt_15['macro_rms']:.2f}", UI01_ROI),
                _render_panel_with_inset(yc_u, f"{label} Ep{epoch:03d} | chr={mt_c['chroma_rms']:.2f} mac={mt_c['macro_rms']:.2f}", UI01_ROI),
            ],
            ms_dir / "ui01_1920p_4way.jpg",
        )

    with torch.inference_mode():
        x23_u = np.asarray(Image.open(LCD23_MOIRE).convert("RGB"), dtype=np.uint8)
        g23_u = np.asarray(Image.open(LCD23_GT).convert("RGB"), dtype=np.uint8)
        x23 = torch.from_numpy(x23_u.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        g23 = torch.from_numpy(g23_u.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        ym23 = run_pad32(mzm700, x23, True)
        y15_23 = run_pad32_fp32(gate15_m, x23)
        yc23 = run_pad32_fp32(eval_m, x23)
        st_m23 = {"psnr": round(_official_psnr(ym23, g23), 2), "ssim": round(float(ssim_fn(ym23, g23).item()), 4), "rb": _rainbow_residual_rms(_to_u8(ym23), g23_u)}
        st_15_23 = {"psnr": round(_official_psnr(y15_23, g23), 2), "ssim": round(float(ssim_fn(y15_23, g23).item()), 4), "rb": _rainbow_residual_rms(_to_u8(y15_23), g23_u)}
        st_c23 = {"psnr": round(_official_psnr(yc23, g23), 2), "ssim": round(float(ssim_fn(yc23, g23).item()), 4), "rb": _rainbow_residual_rms(_to_u8(yc23), g23_u)}
        spiral_audit["lcdmoire_000023"] = {"mznet_m_700ep": st_m23, f"{prefix}_15ep": st_15_23, f"{prefix}_ep{epoch:03d}": st_c23}
        roi23 = (0.16, 0.58, 0.26, 0.26)
        _save_4way_grid(
            [
                _render_panel_with_inset(x23_u, "LCDMoire 000023 Input", roi23),
                _render_panel_with_inset(_to_u8(ym23), f"MZNet-M 700ep | {st_m23['psnr']:.2f}dB rb={st_m23['rb']:.2f}", roi23),
                _render_panel_with_inset(_to_u8(y15_23), f"{label} 15ep | {st_15_23['psnr']:.2f}dB rb={st_15_23['rb']:.2f}", roi23),
                _render_panel_with_inset(_to_u8(yc23), f"{label} Ep{epoch:03d} | {st_c23['psnr']:.2f}dB rb={st_c23['rb']:.2f}", roi23),
            ],
            ms_dir / "lcd000023_spiral_4way.jpg",
        )

    # 6. Single-file DirectML FP16 ONNX export
    onnx_cpu = spec["builder"](**spec["cfg"]).cpu().eval()
    if softknee_spec is not None:
        attach_soft_knee(
            onnx_cpu,
            softknee_spec["q_out"],
            softknee_spec["q_mul"],
            t_mult=softknee_spec["t_mult"],
            m_mult=softknee_spec["m_mult"],
            scope=softknee_spec.get("scope", "both"),
            target=softknee_spec.get("target", "lka"),
        )
    onnx_cpu.load_state_dict(ema_state)
    onnx_tag = "_softknee" if softknee_spec is not None else ""
    onnx_info = export_single_fp16_onnx(onnx_cpu, out_dir / f"{prefix}{onnx_tag}_ep{epoch:03d}_fp16.onnx")
    del eval_m, mzm700, gate15_m, onnx_cpu, ssim_fn, lpips_fn
    torch.cuda.empty_cache()

    report = {
        "arch": prefix,
        "label": label,
        "epoch": epoch,
        "step": step,
        "train_wall_s": round(wall_s, 1),
        "audit_wall_s": round(time.perf_counter() - t_audit, 1),
        "uhdm_full500_fp32": full500,
        "zero_shot_fhdmi_official_2019": zs_fhdmi,
        "zero_shot_fhdmi_200": zs_fhdmi,
        "zero_shot_lcdmoire_100": zs_lcd,
        "clean_id_50_fp32": clean_id,
        "scale_consistency_sub20": scale_cons,
        "grid_forensic_5img": grid_5,
        "stripe_probe_bands": probe_bands,
        "spiral_rainbow_stress": spiral_audit,
        "onnx_fp16": onnx_info,
    }
    (ms_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / f"milestone_ep{epoch:03d}_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"  [MILESTONE SAVED] {ms_dir / 'report.json'} | ONNX={onnx_info['size_MB']} MB ({onnx_info['n_ops']} ops) | "
        f"audit={report['audit_wall_s']:.0f}s\n",
        flush=True,
    )
    return report


def _check_pause(pause_files: list[Path], session_start: float, max_hours: float | None) -> str | None:
    for pf in pause_files:
        if pf.is_file():
            return f"PAUSE file detected ({pf})"
    if max_hours is not None and ((time.perf_counter() - session_start) / 3600.0) >= max_hours:
        return f"max_hours={max_hours:.2f}h reached"
    return None


def _run_smoke_test(spec: dict, device: torch.device) -> None:
    """Fast end-to-end verification (3 steps + atomic resume save/reload + fp32 eval + FP16 ONNX)."""
    print(f"[SMOKE TEST] Verifying {spec['label']} training, lossless resume, fp32 eval, and FP16 ONNX...", flush=True)
    tmp = Path(tempfile.mkdtemp(prefix="pmr_long_smoke_"))
    try:
        seed_all(2026)
        m = spec["builder"](**spec["cfg"]).to(device).train()
        n_params = sum(p.numel() for p in m.parameters()) / 1e6
        ema = ModelEMA(m, decay=0.999)
        opt = torch.optim.Adam(m.parameters(), lr=4e-4, betas=(0.9, 0.9), weight_decay=0.0)
        loss_fn = OfficialMultiScaleVGG(lam=1.0, lam_p=1.0).to(device)
        train_pairs = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/train/train"))[:4]
        val_pairs = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))[:1]
        ds = OfficialUHDMCropNoAug(train_pairs, crop_size=768)
        loader = DataLoader(ds, batch_size=2, shuffle=True, num_workers=0, drop_last=True)

        step = 0
        for batch in loader:
            x_in, x_gt = batch["in_img"].to(device), batch["gt_img"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o1, o2, o3 = m(x_in)
                loss, _, _ = loss_fn(o1, o2, o3, x_gt)
            assert torch.isfinite(loss), f"Non-finite smoke loss: {loss}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step()
            step += 1
            ema.update(m, step)

        ckpt = tmp / "resume_latest.pth"
        atomic_torch_save(
            {
                "arch": spec["prefix"],
                "model_cfg": spec["cfg"],
                "epoch": 1,
                "step": step,
                "model": m.state_dict(),
                "ema": ema.ema.state_dict(),
                "opt": opt.state_dict(),
                "rng_py": random.getstate(),
                "rng_np": np.random.get_state(),
                "rng_torch": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all(),
            },
            ckpt,
        )

        # Reload into fresh model/opt/EMA & verify exact resume step
        m2 = spec["builder"](**spec["cfg"]).to(device).train()
        ema2 = ModelEMA(m2, decay=0.999)
        opt2 = torch.optim.Adam(m2.parameters(), lr=4e-4, betas=(0.9, 0.9), weight_decay=0.0)
        ck = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        m2.load_state_dict(ck["model"])
        ema2.ema.load_state_dict(ck["ema"])
        opt2.load_state_dict(ck["opt"])
        for st in opt2.state.values():
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    st[k] = v.to(device)
        random.setstate(ck["rng_py"])
        np.random.set_state(ck["rng_np"])
        torch.set_rng_state(ck["rng_torch"])
        torch.cuda.set_rng_state_all(ck["rng_cuda"])

        ssim_fn = OfficialUHDMSSIM().to(device)
        lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
        ev = eval_uhdm_full_fp32(ema2.ema, val_pairs, device, ssim_fn, lpips_fn)
        onnx_info = export_single_fp16_onnx(ema2.ema.cpu(), tmp / "smoke_fp16.onnx")
        assert len(onnx_info["forbidden_ops"]) == 0, f"Forbidden ONNX ops: {onnx_info['forbidden_ops']}"
        print(
            f"[SMOKE PASS] {spec['label']} params={n_params:.3f}M | steps={step} | "
            f"val1_fp32={ev['psnr']:.2f}dB | ONNX={onnx_info['size_MB']}MB ({onnx_info['n_ops']} ops, 0 forbidden)",
            flush=True,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(ARCH_SPECS.keys()), default="v82")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--milestones", type=str, default="30,60,100")
    ap.add_argument("--out-dir", type=str, default=None, help="Optional forked WSL checkpoint output dir")
    ap.add_argument("--mirror-dir", type=str, default=None, help="Optional forked Windows experiment mirror dir")
    ap.add_argument("--overwrite-milestones", action="store_true", help="Allow overwriting existing milestone_epXXX.pth")
    ap.add_argument("--softknee-auto-calib", action="store_true", help="Calibrate 30 full-4K train p99.99 & attach C1 Soft-Knee")
    ap.add_argument("--softknee-calib-json", type=str, default=None, help="Path to pre-calibrated softknee_thresholds_4k.json")
    ap.add_argument("--softknee-t-mult", type=float, default=1.5, help="Threshold T = t_mult * Q_4k")
    ap.add_argument("--softknee-m-mult", type=float, default=0.5, help="Margin m = m_mult * Q_4k (ceiling = (t_mult + m_mult) * Q_4k)")
    ap.add_argument("--softknee-scope", choices=("out", "both"), default="both")
    ap.add_argument("--softknee-target", choices=("lka", "all"), default="lka", help="Attach Soft-Knee to _LinearLKA only (27) or LKA+SCA (59)")
    ap.add_argument("--resume", action="store_true", help="Resume bit-for-bit from resume_latest.pth if present")
    ap.add_argument("--max-hours", type=float, default=None, help="Gracefully pause after N hours")
    ap.add_argument("--stop-at-epoch", type=int, default=None, help="Optional early stop after completing epoch K")
    ap.add_argument("--smoke-test", action="store_true", help="Run fast preflight smoke test and exit")
    args = ap.parse_args()

    spec = ARCH_SPECS[args.arch]
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    if args.smoke_test:
        _run_smoke_test(spec, device)
        return

    out_dir: Path = Path(args.out_dir) if args.out_dir else spec["out_dir"]
    mirror_dir: Path = Path(args.mirror_dir) if args.mirror_dir else spec["mirror_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    mirror_dir.mkdir(parents=True, exist_ok=True)

    milestones = tuple(sorted({int(x) for x in args.milestones.split(",") if x.strip()}))
    resume_path = out_dir / "resume_latest.pth"
    best_path = out_dir / "best_val50.pth"
    pause_files = [out_dir / "PAUSE", mirror_dir / "PAUSE"]

    # Clean stale PAUSE markers ONLY when explicitly starting/resuming a new session
    for pf in pause_files:
        if pf.is_file():
            pf.unlink()
            print(f"[Clean] Removed stale pause flag: {pf}", flush=True)

    train_pairs = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/train/train"))
    all_val = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))
    val50_pairs = all_val[::10][:50]
    sub20_pairs = all_val[::25][:20]

    seed_all(2026)
    model = spec["builder"](**spec["cfg"]).to(device).train()
    ema = ModelEMA(model, decay=args.ema_decay)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    ds = OfficialUHDMCropNoAug(train_pairs, crop_size=768)
    loader = DataLoader(ds, batch_size=2, shuffle=True, num_workers=8, pin_memory=True, drop_last=True, persistent_workers=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.9), weight_decay=0.0)
    loss_fn = OfficialMultiScaleVGG(lam=1.0, lam_p=1.0).to(device)
    ssim_fn = OfficialUHDMSSIM().to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    total_steps = args.epochs * len(loader)
    step = 0
    start_ep = 1
    prior_wall_s = 0.0
    best_val50 = -1.0
    ep_logs: list[dict] = []
    milestone_reports: dict[str, dict] = {}

    softknee_spec: dict | None = None
    sk_json_path = Path(args.softknee_calib_json) if args.softknee_calib_json else (out_dir / "softknee_thresholds_4k.json")

    if args.resume and resume_path.is_file():
        rck = torch.load(str(resume_path), map_location="cpu", weights_only=False)
        if rck.get("softknee_spec") is not None:
            softknee_spec = rck["softknee_spec"]
            attach_soft_knee(
                model,
                softknee_spec["q_out"],
                softknee_spec["q_mul"],
                t_mult=softknee_spec["t_mult"],
                m_mult=softknee_spec["m_mult"],
                scope=softknee_spec.get("scope", "both"),
                target=softknee_spec.get("target", "lka"),
            )
            attach_soft_knee(
                ema.ema,
                softknee_spec["q_out"],
                softknee_spec["q_mul"],
                t_mult=softknee_spec["t_mult"],
                m_mult=softknee_spec["m_mult"],
                scope=softknee_spec.get("scope", "both"),
                target=softknee_spec.get("target", "lka"),
            )
        model.load_state_dict(rck["model"], strict=True)
        ema.ema.load_state_dict(rck["ema"], strict=True)
        opt.load_state_dict(rck["opt"])
        for st in opt.state.values():
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    st[k] = v.to(device)
        step = int(rck["step"])
        start_ep = int(rck["epoch"]) + 1
        prior_wall_s = float(rck.get("wall_s", 0.0))
        best_val50 = float(rck.get("best_val50_psnr", -1.0))
        ep_logs = list(rck.get("ep_logs", []))
        milestone_reports = dict(rck.get("milestone_reports", {}))
        if "rng_py" in rck:
            random.setstate(rck["rng_py"])
            np.random.set_state(rck["rng_np"])
            torch.set_rng_state(rck["rng_torch"])
            if torch.cuda.is_available() and "rng_cuda" in rck:
                torch.cuda.set_rng_state_all(rck["rng_cuda"])
        print(
            f"[Resume] Loaded {resume_path} -> Ep {start_ep:03d}/{args.epochs} "
            f"(step={step}/{total_steps}, best_val50={best_val50:.3f} dB, prior_wall={prior_wall_s/3600:.2f}h)",
            flush=True,
        )

    # First-time Soft-Knee attachment (e.g., forking from unmodified Ep 59 checkpoint)
    if softknee_spec is None and (args.softknee_auto_calib or args.softknee_calib_json):
        if sk_json_path.is_file():
            softknee_spec = load_soft_knee_spec(sk_json_path)
            softknee_spec["target"] = args.softknee_target
            softknee_spec["t_mult"] = float(args.softknee_t_mult)
            softknee_spec["m_mult"] = float(args.softknee_m_mult)
            softknee_spec["scope"] = args.softknee_scope
            print(f"[Soft-Knee] Loaded calibration from {sk_json_path}", flush=True)
        else:
            print("[Soft-Knee] Calibrating per-module p99.99 on 30 full-4K UHDM train images (IEEE fp32)...", flush=True)
            prev_mm, prev_cu = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            sca_types = (FastLocalWindowSCA, HybridLocalGlobalSCA, HybridLocalGlobalSCAv2)
            q_out: dict[str, list[float]] = {}
            q_mul: dict[str, list[float]] = {}
            hs = []

            def _rec_q(store: dict[str, list[float]], nm: str):
                def _fn(_m, _inp, out):
                    ab = out.detach().float().abs().flatten()
                    st = max(1, ab.numel() // 1_500_000)
                    store.setdefault(nm, []).append(float(ab[::st].quantile(0.9999).item()))
                return _fn

            ema.ema.eval()
            for nm, mod in ema.ema.named_modules():
                if isinstance(mod, (_LinearLKA, *sca_types)):
                    hs.append(mod.register_forward_hook(_rec_q(q_out, nm)))
                    if isinstance(mod, _LinearLKA):
                        hs.append(mod.conv1.register_forward_hook(_rec_q(q_mul, f"{nm}.conv1")))
                    else:
                        hs.append(mod.proj.register_forward_hook(_rec_q(q_mul, f"{nm}.proj")))
            cal_pairs = train_pairs[:: max(1, len(train_pairs) // 30)][:30]
            try:
                with torch.inference_mode():
                    for idx, (mp, _) in enumerate(cal_pairs, 1):
                        with Image.open(mp) as im:
                            x4 = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
                        xp, _ = _pad_official(x4, mult=32)
                        with torch.amp.autocast("cuda", enabled=False):
                            _ = ema.ema(xp)[0]
                        if idx % 10 == 0 or idx == len(cal_pairs):
                            print(f"  [Soft-Knee 4K Calib] {idx:2d}/{len(cal_pairs)}", flush=True)
            finally:
                for h in hs:
                    h.remove()
                torch.backends.cuda.matmul.allow_tf32 = prev_mm
                torch.backends.cudnn.allow_tf32 = prev_cu
                torch.cuda.empty_cache()

            q_out_ref = {k: max(v) for k, v in q_out.items()}
            q_mul_ref = {k: max(v) for k, v in q_mul.items()}
            softknee_spec = save_soft_knee_spec(
                sk_json_path,
                q_out_ref,
                q_mul_ref,
                t_mult=args.softknee_t_mult,
                m_mult=args.softknee_m_mult,
                scope=args.softknee_scope,
                target=args.softknee_target,
                meta={"n_train_4k_imgs": len(cal_pairs), "calibrated_at_start_ep": start_ep},
            )
            save_soft_knee_spec(
                mirror_dir / "softknee_thresholds_4k.json",
                q_out_ref,
                q_mul_ref,
                t_mult=args.softknee_t_mult,
                m_mult=args.softknee_m_mult,
                scope=args.softknee_scope,
                target=args.softknee_target,
                meta={"n_train_4k_imgs": len(cal_pairs), "calibrated_at_start_ep": start_ep},
            )
        c_m = attach_soft_knee(
            model,
            softknee_spec["q_out"],
            softknee_spec["q_mul"],
            t_mult=softknee_spec["t_mult"],
            m_mult=softknee_spec["m_mult"],
            scope=softknee_spec.get("scope", "both"),
            target=softknee_spec.get("target", "lka"),
        )
        c_e = attach_soft_knee(
            ema.ema,
            softknee_spec["q_out"],
            softknee_spec["q_mul"],
            t_mult=softknee_spec["t_mult"],
            m_mult=softknee_spec["m_mult"],
            scope=softknee_spec.get("scope", "both"),
            target=softknee_spec.get("target", "lka"),
        )
        print(
            f"[Soft-Knee Attached] target={softknee_spec.get('target','lka')} T={softknee_spec['t_mult']}xQ "
            f"m={softknee_spec['m_mult']}xQ (scope={softknee_spec.get('scope','both')}) | model={c_m} ema={c_e} | wd=0.0 unchanged",
            flush=True,
        )

    if start_ep > args.epochs:
        print(f"[Done] {spec['label']} already finished {args.epochs} epochs.", flush=True)
        return

    train_m = torch.compile(model)
    t_session = time.perf_counter()

    print(
        f"\n================ LONG RUN: {spec['label']} ({args.epochs}ep, {total_steps} steps) | "
        f"Params={n_params:.3f}M | Milestones={milestones} | EMA={args.ema_decay} | "
        f"LR={args.lr:.1e}->{args.min_lr:.1e} ================",
        flush=True,
    )

    def _write_progress(status: str, last_ep: int) -> None:
        summary = {
            "arch": spec["prefix"],
            "label": spec["label"],
            "model_cfg": spec["cfg"],
            "params_M": round(n_params, 3),
            "target_epochs": args.epochs,
            "completed_epoch": last_ep,
            "step": step,
            "total_steps": total_steps,
            "status": status,
            "best_val50_psnr": round(best_val50, 4),
            "train_wall_h": round((prior_wall_s + (time.perf_counter() - t_session)) / 3600.0, 2),
            "milestones": list(milestones),
            "milestone_summary": {
                k: {
                    "uhdm_full500_fp32": v["uhdm_full500_fp32"],
                    "zero_shot_fhdmi_200": v["zero_shot_fhdmi_200"],
                    "zero_shot_lcdmoire_100": v["zero_shot_lcdmoire_100"],
                    "clean_id_50_fp32": v["clean_id_50_fp32"],
                    "onnx_fp16": v["onnx_fp16"],
                }
                for k, v in milestone_reports.items()
            },
            "recent_epochs": ep_logs[-10:],
        }
        txt = json.dumps(summary, indent=2)
        (out_dir / "progress_summary.json").write_text(txt, encoding="utf-8")
        (mirror_dir / "progress_summary.json").write_text(txt, encoding="utf-8")

    for ep in range(start_ep, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        sum_loss = sum_l1 = sum_vgg = 0.0
        n_ok = n_skip = 0
        cur_lr = args.lr

        for batch in loader:
            x_in = batch["in_img"].to(device, non_blocking=True)
            x_gt = batch["gt_img"].to(device, non_blocking=True)

            if step < args.warmup_steps:
                cur_lr = args.lr * float(step + 1) / float(max(1, args.warmup_steps))
            else:
                prog = min(1.0, float(step - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps)))
                cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o1, o2, o3 = train_m(x_in)
                loss, l1_t, vgg_t = loss_fn(o1, o2, o3, x_gt)

            if not torch.isfinite(loss):
                n_skip += 1
                opt.zero_grad(set_to_none=True)
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            step += 1
            ema.update(model, step)
            n_ok += 1
            sum_loss += float(loss.detach().item())
            sum_l1 += float(l1_t.detach().item())
            sum_vgg += float(vgg_t.detach().item())

        ep_s = time.perf_counter() - t_ep
        denom = max(1, n_ok)
        row = {
            "epoch": ep,
            "step": step,
            "lr": round(cur_lr, 7),
            "loss": round(sum_loss / denom, 5),
            "l1_3s": round(sum_l1 / denom, 5),
            "vgg_3s": round(sum_vgg / denom, 5),
            "nan_skip": n_skip,
            "ep_s": round(ep_s, 1),
        }

        is_milestone = ep in milestones
        if ep == 1 or (ep % args.eval_every == 0) or is_milestone or ep == args.epochs:
            ev = eval_val50(ema.ema, False, val50_pairs, device, ssim_fn, lpips_fn)
            row["val50"] = ev
            is_best = ev["psnr"] > best_val50
            if is_best:
                best_val50 = ev["psnr"]
                atomic_torch_save(
                    {
                        "arch": spec["prefix"],
                        "model_cfg": spec["cfg"],
                        "softknee_spec": softknee_spec,
                        "epoch": ep,
                        "step": step,
                        "val50": ev,
                        "model": model.state_dict(),
                        "ema": ema.ema.state_dict(),
                    },
                    best_path,
                )
            tag = " *BEST*" if is_best else ""
            print(
                f"  [{spec['label']}] Ep {ep:03d}/{args.epochs} ({ep_s:.1f}s) lr={cur_lr:.2e} loss={row['loss']:.4f} | "
                f"Val50-4K: PSNR={ev['psnr']:.3f} dB SSIM={ev['ssim']:.4f} LPIPS={ev['lpips']:.4f}{tag}",
                flush=True,
            )
            torch.cuda.empty_cache()
        else:
            print(
                f"  [{spec['label']}] Ep {ep:03d}/{args.epochs} ({ep_s:.1f}s) lr={cur_lr:.2e} "
                f"loss={row['loss']:.4f} (l1={row['l1_3s']:.4f} vgg={row['vgg_3s']:.4f})",
                flush=True,
            )

        ep_logs.append(row)
        append_jsonl(out_dir / "train_log.jsonl", row)
        append_jsonl(mirror_dir / "train_log.jsonl", row)

        total_wall_s = prior_wall_s + (time.perf_counter() - t_session)

        def _save_resume() -> None:
            atomic_torch_save(
                {
                    "arch": spec["prefix"],
                    "model_cfg": spec["cfg"],
                    "softknee_spec": softknee_spec,
                    "epochs": args.epochs,
                    "epoch": ep,
                    "step": step,
                    "wall_s": round(total_wall_s, 1),
                    "best_val50_psnr": best_val50,
                    "model": model.state_dict(),
                    "ema": ema.ema.state_dict(),
                    "opt": opt.state_dict(),
                    "ep_logs": ep_logs,
                    "milestone_reports": milestone_reports,
                    "rng_py": random.getstate(),
                    "rng_np": np.random.get_state(),
                    "rng_torch": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                },
                resume_path,
            )

        # Save atomic resume checkpoint BEFORE milestone audit so audit I/O can never lose an epoch!
        _save_resume()

        # Save milestone weights & run full paper-grade milestone audit (Ep 30 / 60 / 100)
        if is_milestone:
            ms_ckpt_path = out_dir / f"milestone_ep{ep:03d}.pth"
            if ms_ckpt_path.is_file() and not args.overwrite_milestones:
                print(
                    f"  [PROTECTED] {ms_ckpt_path} already exists; skipping overwrite (pass --overwrite-milestones to force).",
                    flush=True,
                )
            else:
                ema_cpu_sd = {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}
                atomic_torch_save(
                    {
                        "arch": spec["prefix"],
                        "model_cfg": spec["cfg"],
                        "softknee_spec": softknee_spec,
                        "epochs": args.epochs,
                        "epoch": ep,
                        "step": step,
                        "wall_s": round(total_wall_s, 1),
                        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "ema": ema_cpu_sd,
                        "ep_logs": ep_logs,
                    },
                    ms_ckpt_path,
                )
                ms_rep = run_milestone_audit(
                    spec=spec,
                    ema_state=ema_cpu_sd,
                    epoch=ep,
                    step=step,
                    wall_s=total_wall_s,
                    all_val=all_val,
                    val50_pairs=val50_pairs,
                    sub20_pairs=sub20_pairs,
                    device=device,
                    out_dir=out_dir,
                    mirror_dir=mirror_dir,
                    softknee_spec=softknee_spec,
                )
                milestone_reports[f"ep{ep:03d}"] = ms_rep
                _save_resume()

        # Check graceful pause conditions
        pause_reason = _check_pause(pause_files, t_session, args.max_hours)
        if args.stop_at_epoch is not None and ep >= args.stop_at_epoch and ep < args.epochs:
            pause_reason = f"stop_at_epoch={args.stop_at_epoch} reached"

        if pause_reason is not None and ep < args.epochs:
            _write_progress("paused", ep)
            print(
                f"[PAUSED LOSSLESSLY] {spec['label']} stopped cleanly after Ep {ep:03d}/{args.epochs} ({pause_reason}). "
                f"GPU VRAM released. Resume with: --arch {args.arch} --resume",
                flush=True,
            )
            return

        _write_progress("completed" if ep == args.epochs else "running", ep)

    print(
        f"\n[COMPLETE] {spec['label']} finished all {args.epochs} epochs! "
        f"Best Val50={best_val50:.3f} dB | Reports in {mirror_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
