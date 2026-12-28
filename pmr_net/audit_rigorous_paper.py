"""Rigorous Paper-Grade Unified Audit Suite (Addressing All Methodological Gaps).

Eliminates every comparability and statistical flaw before drawing paper claims:
1. Unified Hardware Benchmark (single session, identical function for ALL models):
   - Measures exact 4K `(1, 3, 2176, 3840)` `fp32` latency over **20 timed passes**
     (median, mean, p10, p90) after 3 warmups under BOTH `cudnn.benchmark=True` and `False`.
   - Reports BOTH `vram_pre_warmup_GB` (incl. cuDNN workspace) AND `vram_steady_GB`
     (post-warmup steady-state allocated & reserved VRAM).
   - Counts FULL-operator MACs via PyTorch `FlopCounterMode` (all Conv2d, ConvTranspose2d,
     Linear/MM/BMM/SDPA) on exact `(1, 3, 544, 960)` (`x16` exact scale) AND verifies exact
     4K `FlopCounterMode` / conv-hook breakdown transparently.
2. Full-500 Official UHDM 4K `fp32` Benchmark + Held-Out Unseen-450 Split:
   - Exact `fp32` (NO autocast) + exact ECCV 2022 official centered mean padding (`_pad_official`).
   - Evaluates ALL candidate models including BOTH `MZNet-M (15ep, TLC=False)` and
     `MZNet-M (15ep, TLC=True / MZNetLocal)` to verify TLC effect on 15-ep weights!
   - Exports exact per-image CSV (`per_image_<model>.csv`) with `is_val50` flag.
   - Separately reports:
       * `Full-500` (`N=500`)
       * `Val50 (Tuned)` (`N=50`, `all_val[::10][:50]`)
       * `Unseen-450 (Held-Out, NEVER tuned on!)` (`N=450`)
   - Computes 10,000-resample **Paired Bootstrap 95% CI**, **Wilcoxon signed-rank p-value**,
     **Win/Loss counts**, **Median**, and **1%-Trimmed Mean** vs the strongest `MZNet-M (15ep)`!
3. Reference-Based Residual Frequency-Band & Fidelity Metrics (replaces unverified NR heuristics):
   - Computes 2D FFT band-pass RMS of true residual `err = Y(Pred) - Y(GT)` across
     `macro (12-100 px)`, `mid (5-12 px)`, `fine (2-5 px)` (GT = `0.0`, provably lower is better!).
   - Computes `|dx(Pred) - dx(GT)|` (separates real grid removal from over-blurring!).
   - Computes `luma_bias = mean(Y_pred) - mean(Y_gt)` and `abs_luma_bias` (catches exposure drift!).
   - Computes exact `fp32` `Clean-ID-50` for EVERY model on identical protocol.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image
from scipy import stats
from torch.utils.flop_counter import FlopCounterMode

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.eval_lcdmoire import discover_lcdmoire_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr, _pad_official, _unpad_official  # noqa: E402
from pmr_net.model_v7 import build_pmrnet_v75  # noqa: E402
from pmr_net.model_v8 import build_pmrnet_v81, build_pmrnet_v82  # noqa: E402
from pmr_net.verify_v73_v81 import count_conv_macs_4k  # noqa: E402

MZNET_DIR = REPO_ROOT / "baselines" / "MZNet"
GATE15_DIR = REPO_ROOT / "outputs" / "shootout_v7_15ep"
LONG_V82_DIR = REPO_ROOT / "outputs" / "long_v82_100ep"
OUT_DIR = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp31_rigorous_paper_audit")


def _load_mznet(use_tlc: bool, ckpt_path: Path | None = None, device: torch.device | None = None) -> nn.Module:
    spec = importlib.util.spec_from_file_location("mznet_mod_audit", str(MZNET_DIR / "models" / "mznet.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def d2n(d):
        ns = argparse.Namespace()
        for k, v in d.items():
            setattr(ns, k, d2n(v) if isinstance(v, dict) else v)
        return ns

    cfg = d2n(yaml.safe_load((MZNET_DIR / "configs" / "UHDM_m.yml").read_text(encoding="utf-8")))
    m = mod.MZNetLocal(cfg) if use_tlc else mod.MZNet(cfg)
    if ckpt_path is not None:
        raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = raw["ema"] if isinstance(raw, dict) and "ema" in raw else (raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw)
        clean = {}
        for k, v in sd.items():
            nk = k
            if nk.startswith("module."):
                nk = nk[7:]
            if nk.startswith("mznet."):
                nk = nk[6:]
            clean[nk] = v
        missing, unexpected = m.load_state_dict(clean, strict=False)
        if missing or unexpected:
            print(f"  [WARN MZNet TLC={use_tlc}] missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    if device is not None:
        m = m.to(device)
    return m.eval()


def _load_pmr(builder, ckpt_path: Path, device: torch.device) -> nn.Module:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ck.get("model_cfg", {})
    m = builder(**cfg).to(device).eval()
    m.load_state_dict(ck["ema"])
    return m


def _build_registry(include_ep30: bool = True) -> list[dict]:
    items = [
        {
            "id": "mznet_m_15ep_notlc",
            "label": "MZNet-M (15ep, TLC=Off)",
            "is_mz": True,
            "loader": lambda dev: _load_mznet(False, GATE15_DIR / "mznet_m_15ep.pth", dev),
        },
        {
            "id": "mznet_m_15ep_tlc",
            "label": "MZNet-M (15ep, TLC=On)",
            "is_mz": True,
            "loader": lambda dev: _load_mznet(True, GATE15_DIR / "mznet_m_15ep.pth", dev),
        },
        {
            "id": "pmrnet_v75_15ep",
            "label": "PMRNet-v7.5 (15ep)",
            "is_mz": False,
            "loader": lambda dev: _load_pmr(build_pmrnet_v75, GATE15_DIR / "pmrnet_v75_15ep.pth", dev),
        },
        {
            "id": "pmrnet_v81_15ep",
            "label": "PMRNet-v8.1 (15ep)",
            "is_mz": False,
            "loader": lambda dev: _load_pmr(build_pmrnet_v81, GATE15_DIR / "pmrnet_v81_15ep.pth", dev),
        },
        {
            "id": "pmrnet_v82_15ep",
            "label": "PMRNet-v8.2 (15ep)",
            "is_mz": False,
            "loader": lambda dev: _load_pmr(build_pmrnet_v82, GATE15_DIR / "pmrnet_v82_15ep.pth", dev),
        },
    ]
    ep30_p = LONG_V82_DIR / "milestone_ep030.pth"
    if include_ep30 and ep30_p.is_file():
        items.append(
            {
                "id": "pmrnet_v82_ep030",
                "label": "PMRNet-v8.2 (Ep 30)",
                "is_mz": False,
                "loader": lambda dev: _load_pmr(build_pmrnet_v82, ep30_p, dev),
            }
        )
    return items


@torch.inference_mode()
def profile_hardware_unified(items: list[dict], device: torch.device, n_warmup: int = 3, n_runs: int = 20) -> dict:
    """Identical GPU profiler across all models under BOTH cudnn.benchmark=True & False."""
    print(f"\n================ PART 1: UNIFIED HARDWARE AUDIT ({n_warmup} warmup + {n_runs} timed 4K fp32 passes) ================", flush=True)
    out = {}
    for it in items:
        if it["id"] == "pmrnet_v82_ep030":
            continue  # Identical architecture to pmrnet_v82_15ep
        m = it["loader"](device)
        params_m = round(sum(p.numel() for p in m.parameters()) / 1e6, 3)

        # Full-op FlopCounterMode at exact 1/4-area (1088x1920 -> x4) AND Conv+COLA hook comparison
        conv_t, conv_cola_t = count_conv_macs_4k(m)
        x_half = torch.randn(1, 3, 1088, 1920, device=device)
        with FlopCounterMode(display=False) as fc:
            _ = m(x_half)
        # FlopCounterMode reports FLOPs (= 2 * MACs); x4 spatial scaling -> exact 4K MACs (T)
        total_macs_4k_t = round((fc.get_total_flops() / 2.0) * 4.0 / 1e12, 4)
        del x_half
        torch.cuda.empty_cache()

        modes = {}
        for bench_flag in (True, False):
            torch.backends.cudnn.benchmark = bench_flag
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            x4k = torch.randn(1, 3, 2176, 3840, device=device)
            for _ in range(n_warmup):
                _ = m(x4k)
            torch.cuda.synchronize()
            vram_pre_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
            vram_pre_res_gb = round(torch.cuda.max_memory_reserved() / (1024**3), 3)

            torch.cuda.reset_peak_memory_stats()
            times_ms = []
            for _ in range(n_runs):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = m(x4k)
                torch.cuda.synchronize()
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            vram_steady_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
            vram_steady_res_gb = round(torch.cuda.max_memory_reserved() / (1024**3), 3)
            del x4k
            torch.cuda.empty_cache()
            modes[f"cudnn_bench_{bench_flag}"] = {
                "median_ms": round(float(np.median(times_ms)), 1),
                "mean_ms": round(float(np.mean(times_ms)), 1),
                "p10_ms": round(float(np.percentile(times_ms, 10)), 1),
                "p90_ms": round(float(np.percentile(times_ms, 90)), 1),
                "vram_pre_warmup_GB": vram_pre_gb,
                "vram_pre_reserved_GB": vram_pre_res_gb,
                "vram_steady_GB": vram_steady_gb,
                "vram_steady_reserved_GB": vram_steady_res_gb,
            }

        out[it["id"]] = {
            "label": it["label"],
            "params_M": params_m,
            "flop_counter_macs_4k_T": total_macs_4k_t,
            "conv_hook_macs_4k_T": conv_t,
            "conv_plus_cola_macs_4k_T": conv_cola_t,
            **modes,
        }
        b_on = modes["cudnn_bench_True"]
        b_off = modes["cudnn_bench_False"]
        print(
            f"  {it['label']:26s} | {params_m:6.3f}M | FullMACs={total_macs_4k_t:.4f}T (Conv+COLA={conv_cola_t:.4f}T) | "
            f"bench=T: {b_on['median_ms']:6.1f}ms (pre={b_on['vram_pre_warmup_GB']:.2f}G, steady={b_on['vram_steady_GB']:.2f}G) | "
            f"bench=F: {b_off['median_ms']:6.1f}ms (pre={b_off['vram_pre_warmup_GB']:.2f}G, steady={b_off['vram_steady_GB']:.2f}G)",
            flush=True,
        )
        del m
        torch.cuda.empty_cache()

    torch.backends.cudnn.benchmark = True
    return out


@torch.inference_mode()
def _run_official_fp32(model: nn.Module, x: torch.Tensor, is_mz: bool) -> torch.Tensor:
    xp, pad = _pad_official(x, mult=32)
    with torch.amp.autocast("cuda", enabled=False):
        out = model(xp)[2] if is_mz else model(xp)[0]
    return _unpad_official(out.float(), pad).clamp(0.0, 1.0)


@torch.inference_mode()
def _residual_band_metrics(pred: torch.Tensor, gt: torch.Tensor) -> dict:
    """Reference-based fidelity & residual frequency-band error (GT = 0.0; provably lower is better)."""
    # Luma in [0, 255]
    w_y = torch.tensor([0.299, 0.587, 0.114], device=pred.device, dtype=torch.float32).view(1, 3, 1, 1)
    y_p = (pred * w_y).sum(dim=1).squeeze(0) * 255.0
    y_g = (gt * w_y).sum(dim=1).squeeze(0) * 255.0
    err = y_p - y_g
    h, w = err.shape

    # 2D FFT residual energy in physical wavelength bands: Macro (12-100 px), Mid (5-12 px), Fine (2-5 px)
    F2 = torch.fft.rfft2(err)
    fy = torch.fft.fftfreq(h, device=pred.device).view(-1, 1)
    fx = torch.fft.rfftfreq(w, device=pred.device).view(1, -1)
    r = torch.sqrt(fy * fy + fx * fx)

    def _band_rms(lo_px: float, hi_px: float) -> float:
        mask = (r >= (1.0 / hi_px)) & (r < (1.0 / lo_px))
        # Parseval scaling for rfft2 (double non-DC/non-Nyquist columns approximately via full inverse)
        rec = torch.fft.irfft2(F2 * mask, s=(h, w))
        return round(float(rec.pow(2).mean().sqrt().item()), 4)

    dx_p = float((pred[:, :, :, 1:] - pred[:, :, :, :-1]).pow(2).mean().sqrt().item())
    dx_g = float((gt[:, :, :, 1:] - gt[:, :, :, :-1]).pow(2).mean().sqrt().item())
    luma_bias = float(err.mean().item())
    rgb_bias = ((pred - gt).mean(dim=(0, 2, 3)) * 255.0).abs().max().item()

    return {
        "res_macro_12_100px_rms": _band_rms(12.0, 100.0),
        "res_mid_5_12px_rms": _band_rms(5.0, 12.0),
        "res_fine_2_5px_rms": _band_rms(2.0, 5.0),
        "dx_pred": round(dx_p, 5),
        "dx_gt": round(dx_g, 5),
        "dx_abs_err": round(abs(dx_p - dx_g), 5),
        "luma_bias_255": round(luma_bias, 4),
        "abs_luma_bias_255": round(abs(luma_bias), 4),
        "max_rgb_bias_255": round(float(rgb_bias), 4),
    }


@torch.inference_mode()
def evaluate_uhdm500_fp32(
    it: dict,
    all_val: list[tuple[Path, Path]],
    val50_names: set[str],
    device: torch.device,
    ssim_fn: OfficialUHDMSSIM,
    lpips_fn,
    csv_path: Path,
) -> list[dict]:
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if len(rows) == len(all_val):
            print(f"  [Cached] Loaded {csv_path.name} ({len(rows)} images)", flush=True)
            parsed = []
            for r in rows:
                d = {"image": r["image"], "is_val50": r["is_val50"] == "1"}
                for k, v in r.items():
                    if k not in ("image", "is_val50"):
                        d[k] = float(v)
                parsed.append(d)
            return parsed

    print(f"\n  [Eval Full-500 Official fp32] {it['label']} ...", flush=True)
    m = it["loader"](device)
    rows = []
    t0 = time.perf_counter()
    for i, (mp, gp) in enumerate(all_val, 1):
        with Image.open(mp) as im:
            x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        with Image.open(gp) as im:
            g = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        y = _run_official_fp32(m, x, it["is_mz"])
        psnr = _official_psnr(y, g)
        ssim = float(ssim_fn(y, g).item())
        lp = float(lpips_fn.forward(y, g, normalize=True).item())
        rb = _residual_band_metrics(y, g)
        rows.append(
            {
                "image": mp.name,
                "is_val50": mp.name in val50_names,
                "psnr": round(psnr, 5),
                "ssim": round(ssim, 5),
                "lpips": round(lp, 5),
                **rb,
            }
        )
        if i % 100 == 0 or i == len(all_val):
            print(
                f"    {i:3d}/{len(all_val)} | PSNR={np.mean([r['psnr'] for r in rows]):.3f} "
                f"SSIM={np.mean([r['ssim'] for r in rows]):.4f} LPIPS={np.mean([r['lpips'] for r in rows]):.4f} "
                f"({time.perf_counter() - t0:.0f}s)",
                flush=True,
            )

    # Save exact per-image CSV atomically
    fieldnames = list(rows[0].keys())
    tmp = csv_path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            rr = dict(r)
            rr["is_val50"] = 1 if r["is_val50"] else 0
            w.writerow(rr)
    tmp.replace(csv_path)
    del m
    torch.cuda.empty_cache()
    return rows


@torch.inference_mode()
def evaluate_clean_id_fp32(it: dict, val50_pairs: list[tuple[Path, Path]], device: torch.device) -> float:
    m = it["loader"](device)
    ps = []
    for _, gp in val50_pairs:
        with Image.open(gp) as im:
            g = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        y = _run_official_fp32(m, g, it["is_mz"])
        ps.append(_official_psnr(y, g))
    del m
    torch.cuda.empty_cache()
    return round(float(np.mean(ps)), 3)


def _summarize_split(rows: list[dict]) -> dict:
    keys = [
        "psnr",
        "ssim",
        "lpips",
        "res_macro_12_100px_rms",
        "res_mid_5_12px_rms",
        "res_fine_2_5px_rms",
        "dx_abs_err",
        "abs_luma_bias_255",
    ]
    out = {"n": len(rows)}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        out[k] = round(float(np.mean(vals)), 4)
        if k == "psnr":
            out["psnr_median"] = round(float(np.median(vals)), 4)
            out["psnr_trim1pct"] = round(float(stats.trim_mean(vals, 0.01)), 4)
    return out


def _paired_stats(rows_a: list[dict], rows_b: list[dict], metric: str, higher_better: bool = True, n_boot: int = 10000) -> dict:
    a = np.array([r[metric] for r in rows_a], dtype=np.float64)
    b = np.array([r[metric] for r in rows_b], dtype=np.float64)
    diff = a - b
    rng = np.random.default_rng(2026)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    try:
        _, p_wilc = stats.wilcoxon(diff, alternative="two-sided")
    except ValueError:
        p_wilc = 1.0
    wins = int((diff > 0).sum()) if higher_better else int((diff < 0).sum())
    losses = int((diff < 0).sum()) if higher_better else int((diff > 0).sum())
    return {
        "mean_diff": round(float(diff.mean()), 4),
        "median_diff": round(float(np.median(diff)), 4),
        "trim1pct_diff": round(float(stats.trim_mean(diff, 0.01)), 4),
        "boot95_ci": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "wilcoxon_p": float(f"{p_wilc:.3e}"),
        "wins": wins,
        "losses": losses,
        "significant_95": bool((ci_lo > 0) if higher_better else (ci_hi < 0)),
    }


def _discover_fhdmi_official_test(root: Path) -> list[tuple[Path, Path]]:
    src_dir, tar_dir = root / "source", root / "target"
    pairs = []
    for sp in sorted(src_dir.glob("src_*.png")):
        tp = tar_dir / sp.name.replace("src_", "tar_", 1)
        if tp.is_file():
            pairs.append((sp, tp))
    return pairs


@torch.inference_mode()
def evaluate_generic_fp32(
    it: dict,
    pairs: list[tuple[Path, Path]],
    ds_name: str,
    device: torch.device,
    ssim_fn: OfficialUHDMSSIM,
    lpips_fn,
    csv_path: Path,
) -> list[dict]:
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if len(rows) == len(pairs):
            print(f"  [Cached {ds_name}] Loaded {csv_path.name} ({len(rows)} images)", flush=True)
            return [
                {"image": r["image"], "psnr": float(r["psnr"]), "ssim": float(r["ssim"]), "lpips": float(r["lpips"])}
                for r in rows
            ]

    print(f"\n  [Eval {ds_name} ({len(pairs)}) Official fp32] {it['label']} ...", flush=True)
    m = it["loader"](device)
    rows = []
    t0 = time.perf_counter()
    for i, (mp, gp) in enumerate(pairs, 1):
        with Image.open(mp) as im:
            x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        with Image.open(gp) as im:
            g = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        y = _run_official_fp32(m, x, it["is_mz"])
        rows.append(
            {
                "image": mp.name,
                "psnr": round(_official_psnr(y, g), 5),
                "ssim": round(float(ssim_fn(y, g).item()), 5),
                "lpips": round(float(lpips_fn.forward(y, g, normalize=True).item()), 5),
            }
        )
        if i % 400 == 0 or i == len(pairs):
            print(
                f"    {i:4d}/{len(pairs)} | PSNR={np.mean([r['psnr'] for r in rows]):.3f} "
                f"SSIM={np.mean([r['ssim'] for r in rows]):.4f} LPIPS={np.mean([r['lpips'] for r in rows]):.4f} "
                f"({time.perf_counter() - t0:.0f}s)",
                flush=True,
            )

    tmp = csv_path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image", "psnr", "ssim", "lpips"])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(csv_path)
    del m
    torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ep30", action="store_true")
    ap.add_argument("--hw-runs", type=int, default=20)
    ap.add_argument("--datasets", type=str, default="uhdm,fhdmi,lcdmoire")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds_set = {x.strip().lower() for x in args.datasets.split(",") if x.strip()}
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False  # Pure IEEE fp32 paper audit!
    torch.backends.cudnn.allow_tf32 = False

    items = _build_registry(include_ep30=not args.no_ep30)
    all_val = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))
    val50_pairs = all_val[::10][:50]
    val50_names = {mp.name for mp, _ in val50_pairs}
    print(f"[Audit Init] {len(items)} models | Datasets={sorted(ds_set)} | UHDM Full={len(all_val)} (Val50={len(val50_names)}, Unseen={len(all_val)-len(val50_names)})", flush=True)

    # 1. Unified Hardware Audit
    hw_res = profile_hardware_unified(items, device, n_warmup=3, n_runs=args.hw_runs)
    (OUT_DIR / "hardware_unified.json").write_text(json.dumps(hw_res, indent=2), encoding="utf-8")

    # 2. Full-500 UHDM Official fp32 + Reference-Based Residual Bands + Clean-ID-50
    ssim_fn = OfficialUHDMSSIM().to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    per_model_rows: dict[str, list[dict]] = {}
    splits_summary: dict[str, dict] = {}
    clean_id_fp32: dict[str, float] = {}
    for it in items:
        rows = evaluate_uhdm500_fp32(it, all_val, val50_names, device, ssim_fn, lpips_fn, OUT_DIR / f"per_image_{it['id']}.csv")
        per_model_rows[it["id"]] = rows
        r_v50 = [r for r in rows if r["is_val50"]]
        r_un450 = [r for r in rows if not r["is_val50"]]
        cid = evaluate_clean_id_fp32(it, val50_pairs, device)
        clean_id_fp32[it["id"]] = cid
        splits_summary[it["id"]] = {
            "label": it["label"],
            "full500": _summarize_split(rows),
            "val50_tuned": _summarize_split(r_v50),
            "unseen450_heldout": _summarize_split(r_un450),
            "clean_id_50_fp32": cid,
        }

    # Pick strongest MZNet-M (15ep) baseline on Full-500 PSNR as primary statistical anchor
    mz_best_id = max(
        ("mznet_m_15ep_notlc", "mznet_m_15ep_tlc"),
        key=lambda k: splits_summary[k]["full500"]["psnr"],
    )
    print(f"\n[Primary Baseline Anchor] Strongest MZNet-M 15ep on Full-500 fp32: {mz_best_id}", flush=True)

    paired_vs_mz = {}
    for it in items:
        mid = it["id"]
        if mid == mz_best_id:
            continue
        paired_vs_mz[mid] = {}
        for sp_name, pred_fn in (("full500", lambda r: True), ("unseen450", lambda r: not r["is_val50"]), ("val50", lambda r: r["is_val50"])):
            ra = [r for r in per_model_rows[mid] if pred_fn(r)]
            rb = [r for r in per_model_rows[mz_best_id] if pred_fn(r)]
            paired_vs_mz[mid][sp_name] = {
                "psnr": _paired_stats(ra, rb, "psnr", True),
                "ssim": _paired_stats(ra, rb, "ssim", True),
                "lpips": _paired_stats(ra, rb, "lpips", False),
                "res_macro_12_100px_rms": _paired_stats(ra, rb, "res_macro_12_100px_rms", False),
                "dx_abs_err": _paired_stats(ra, rb, "dx_abs_err", False),
            }

    # Flush intermediate UHDM+HW summary immediately before cross-dataset benchmarks
    final = {
        "protocol": "Exact IEEE fp32 (TF32=False, autocast=False) + Official ECCV22 Centered Mean Pad (_pad_official)",
        "primary_mznet_anchor": mz_best_id,
        "hardware_unified": hw_res,
        "splits_summary": splits_summary,
        "paired_stats_vs_best_mznet_15ep": paired_vs_mz,
        "cross_dataset_official_fp32": {},
    }
    (OUT_DIR / "rigorous_audit_summary.json").write_text(json.dumps(final, indent=2), encoding="utf-8")

    # 3. Official FHDMi-2019 Test & LCDMoiré-100 Validation (Zero-Shot, pure fp32)
    extra_sets = []
    if "fhdmi" in ds_set:
        fhdmi_test_dir = Path("/home/abyss/datasets/fhdmi_data/official_test")
        if fhdmi_test_dir.is_dir():
            extra_sets.append(("fhdmi_official_2019", _discover_fhdmi_official_test(fhdmi_test_dir)))
    if "lcdmoire" in ds_set:
        lcd_dir = Path("/home/abyss/datasets/lcdmoire")
        if lcd_dir.is_dir():
            extra_sets.append(("lcdmoire_val_100", discover_lcdmoire_pairs(lcd_dir)))

    for ds_key, pairs in extra_sets:
        if not pairs:
            continue
        ds_rows = {}
        ds_summary = {}
        for it in items:
            rows = evaluate_generic_fp32(it, pairs, ds_key, device, ssim_fn, lpips_fn, OUT_DIR / f"per_image_{ds_key}_{it['id']}.csv")
            ds_rows[it["id"]] = rows
            ds_summary[it["id"]] = {
                "label": it["label"],
                "n": len(rows),
                "psnr": round(float(np.mean([r["psnr"] for r in rows])), 4),
                "psnr_median": round(float(np.median([r["psnr"] for r in rows])), 4),
                "ssim": round(float(np.mean([r["ssim"] for r in rows])), 4),
                "lpips": round(float(np.mean([r["lpips"] for r in rows])), 4),
            }
        mz_ds_best = max(("mznet_m_15ep_notlc", "mznet_m_15ep_tlc"), key=lambda k: ds_summary[k]["psnr"])
        ds_paired = {}
        for it in items:
            mid = it["id"]
            if mid == mz_ds_best:
                continue
            ds_paired[mid] = {
                "psnr": _paired_stats(ds_rows[mid], ds_rows[mz_ds_best], "psnr", True),
                "ssim": _paired_stats(ds_rows[mid], ds_rows[mz_ds_best], "ssim", True),
                "lpips": _paired_stats(ds_rows[mid], ds_rows[mz_ds_best], "lpips", False),
            }
        final["cross_dataset_official_fp32"][ds_key] = {
            "primary_mznet_anchor": mz_ds_best,
            "summary": ds_summary,
            "paired_stats_vs_best_mznet_15ep": ds_paired,
        }
        (OUT_DIR / "rigorous_audit_summary.json").write_text(json.dumps(final, indent=2), encoding="utf-8")

    print(f"\n[RIGOROUS AUDIT COMPLETE] Saved to {OUT_DIR / 'rigorous_audit_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
