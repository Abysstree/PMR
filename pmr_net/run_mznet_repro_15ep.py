"""P1 Reproducible 15-Epoch Gate Anchor: Official MZNet-M under Exact exp35-38 Deterministic RNG.

Eliminates the cross-RNG-batch confounder between legacy `exp18` (`mznet_m_15ep.pth`, unseeded init
+ persistent_workers=True) and `exp35-38` (`v7.6 / v8.3-Spatial / v8.3-A / v8.3-B`, seed_all(2026)
BEFORE model build + data_seed=2026 + deterministic_loader=True).

Outputs (forked, never overwrites legacy `mznet_m_15ep.pth`):
  - Checkpoint : `outputs/shootout_v7_15ep/mznet_m_repro_15ep.pth`
  - Resume ckpt: `outputs/shootout_v7_15ep/mznet_m_repro_15ep_resume.pth`
  - Audit dir  : `D:/abyss/Projects/PMoireR/experiments/exp39_mznet_m_repro_15ep/`
  - Card       : `D:/abyss/Projects/PMoireR/experiments/gate_15ep_leaderboard/cards/mznet_m_15ep_repro.json`
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.flop_counter import FlopCounterMode

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from pmr_net.audit_rigorous_paper import (  # noqa: E402
    OUT_DIR as EXP31_AUDIT_DIR,
    _discover_fhdmi_official_test,
    _load_mznet,
    _residual_band_metrics,
    _summarize_split,
)
from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.eval_lcdmoire import discover_lcdmoire_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr, _pad_official, _unpad_official  # noqa: E402
from pmr_net.gate15_card import save_card  # noqa: E402
from pmr_net.shootout_v7_15ep import OUT_DIR as GATE15_CKPT_DIR, build_official_mznet_m, train_15ep  # noqa: E402
from pmr_net.shootout_v76_v83_15ep import (  # noqa: E402
    ARCH_SPECS,
    _load_csv_by_image,
    _paired_stats_by_image,
    _psnr_mean_aligned,
    _state_dict_sha256,
    _summarize_activation,
)
from pmr_net.train_g4_sota import atomic_torch_save, seed_all  # noqa: E402
from pmr_net.verify_v73_v81 import count_conv_macs_4k  # noqa: E402

EXP39_DIR = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp39_mznet_m_repro_15ep")


class _MZNetActivationProbe:
    """Zero-overhead hook capturing ending, LKA output, raw LKA conv1 attn, and SCA output maxima."""

    def __init__(self, model: nn.Module):
        self.handles: list = []
        self.reset()
        for nm, mod in model.named_modules():
            if nm == "ending":
                self.handles.append(mod.register_forward_hook(self._make_hook("ending")))
            elif nm.endswith(".LKA"):
                self.handles.append(mod.register_forward_hook(self._make_hook("lka")))
                if hasattr(mod, "conv1"):
                    self.handles.append(mod.conv1.register_forward_hook(self._make_hook("raw_attn")))
            elif nm.endswith(".SCA") or nm.endswith(".sca"):
                self.handles.append(mod.register_forward_hook(self._make_hook("sca")))

    def reset(self):
        self.max_vals = {"ending": 0.0, "lka": 0.0, "raw_attn": 0.0, "sca": 0.0}

    def _make_hook(self, key: str):
        def _hook(_mod, _inp, out):
            if isinstance(out, torch.Tensor):
                v = float(out.detach().abs().max().item())
                if v > self.max_vals[key]:
                    self.max_vals[key] = v
        return _hook

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


@torch.inference_mode()
def _run_mznet_fp32_with_probe(model: nn.Module, x: torch.Tensor, probe: _MZNetActivationProbe) -> tuple[torch.Tensor, dict]:
    xp, pad_info = _pad_official(x)
    probe.reset()
    with torch.amp.autocast("cuda", enabled=False):
        out = model(xp)[2]  # MZNet returns (out2=H/4, out3=H/2, pred=H)
    y = _unpad_official(out.float(), pad_info).clamp(0.0, 1.0)
    return y, dict(probe.max_vals)


@torch.inference_mode()
def _eval_mznet_dataset_strict_fp32(
    model: nn.Module,
    pairs: list[tuple[Path, Path]],
    split_name: str,
    device: torch.device,
    ssim_fn: OfficialUHDMSSIM,
    lpips_fn,
    csv_path: Path,
    val50_names: set[str] | None = None,
    with_bands: bool = False,
) -> list[dict]:
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8") as f:
            raw_rows = list(csv.DictReader(f))
        if len(raw_rows) == len(pairs) and "ending_max_abs" in raw_rows[0]:
            print(f"  [Cached] {csv_path.name} ({len(raw_rows)} imgs)", flush=True)
            parsed = []
            for r in raw_rows:
                d = {"image": r["image"]}
                for k, v in r.items():
                    if k == "image":
                        continue
                    d[k] = (v == "1") if k == "is_val50" else float(v)
                parsed.append(d)
            return parsed

    print(f"  [Strict IEEE fp32 Eval] {split_name} ({len(pairs)} imgs) -> {csv_path.name}", flush=True)
    probe = _MZNetActivationProbe(model)
    rows = []
    t0 = time.perf_counter()
    for i, (mp, gp) in enumerate(pairs, 1):
        with Image.open(mp) as im:
            x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        with Image.open(gp) as im:
            g = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        y, act = _run_mznet_fp32_with_probe(model, x, probe)
        row = {"image": mp.name}
        if val50_names is not None:
            row["is_val50"] = mp.name in val50_names
        row.update(
            {
                "psnr": round(_official_psnr(y, g), 5),
                "psnr_mean_aligned": round(_psnr_mean_aligned(y, g), 5),
                "ssim": round(float(ssim_fn(y, g).item()), 5),
                "lpips": round(float(lpips_fn.forward(y, g, normalize=True).item()), 5),
                "ending_max_abs": round(act["ending"], 4),
                "all_lka_max": round(act["lka"], 3),
                "raw_attn_max": round(act["raw_attn"], 3),
                "all_sca_max": round(act["sca"], 3),
            }
        )
        if with_bands:
            row.update(_residual_band_metrics(y, g))
        rows.append(row)
        if i % 200 == 0 or i == len(pairs):
            print(
                f"    {i:4d}/{len(pairs)} | PSNR={np.mean([r['psnr'] for r in rows]):.3f} "
                f"SSIM={np.mean([r['ssim'] for r in rows]):.4f} LPIPS={np.mean([r['lpips'] for r in rows]):.4f} | "
                f"max_end={max(r['ending_max_abs'] for r in rows):.2f} max_lka={max(r['all_lka_max'] for r in rows):.1f} "
                f"({time.perf_counter() - t0:.0f}s)",
                flush=True,
            )
    probe.close()

    fieldnames = list(rows[0].keys())
    tmp = csv_path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            rr = dict(r)
            if "is_val50" in rr:
                rr["is_val50"] = 1 if rr["is_val50"] else 0
            w.writerow(rr)
    tmp.replace(csv_path)
    return rows


@torch.inference_mode()
def _bench_mznet_4k_worker(use_tlc: bool, bench_flag: bool, n_warmup: int = 3, n_runs: int = 20) -> dict:
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = bench_flag

    m = _load_mznet(use_tlc, None, device)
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
    return {
        "median_ms": round(float(np.median(times_ms)), 1),
        "mean_ms": round(float(np.mean(times_ms)), 1),
        "p10_ms": round(float(np.percentile(times_ms, 10)), 1),
        "p90_ms": round(float(np.percentile(times_ms, 90)), 1),
        "vram_pre_warmup_GB": vram_pre_gb,
        "vram_pre_reserved_GB": vram_pre_res_gb,
        "vram_steady_GB": vram_steady_gb,
        "vram_steady_reserved_GB": vram_steady_res_gb,
    }


@torch.inference_mode()
def _profile_mznet_isolated(use_tlc: bool, device: torch.device, n_runs: int = 20) -> dict:
    torch.cuda.empty_cache()
    modes = {}
    py = sys.executable
    for bench_flag in (True, False):
        raw = subprocess.check_output(
            [
                py,
                "-m",
                "pmr_net.run_mznet_repro_15ep",
                "--hw-worker",
                "tlc" if use_tlc else "notlc",
                "--hw-bench",
                "1" if bench_flag else "0",
                "--hw-runs",
                str(n_runs),
            ],
            cwd=str(REPO_ROOT),
            text=True,
        )
        jline = [ln for ln in raw.strip().splitlines() if ln.strip().startswith("{")][-1]
        modes[f"cudnn_bench_{bench_flag}"] = json.loads(jline)

    m = _load_mznet(use_tlc, None, device)
    params_exact = sum(p.numel() for p in m.parameters())
    conv_t, conv_cola_t = count_conv_macs_4k(m)
    x_half = torch.randn(1, 3, 1088, 1920, device=device)
    with FlopCounterMode(display=False) as fcm:
        _ = m(x_half)
    fc_macs_4k_t = round((fcm.get_total_flops() / 2.0) * 4.0 / 1e12, 4)
    del m, x_half
    torch.cuda.empty_cache()
    return {
        "label": "MZNet-M (Repro 15ep, TLC=On)" if use_tlc else "MZNet-M (Repro 15ep, TLC=Off)",
        "params_exact": params_exact,
        "params_M": round(params_exact / 1e6, 3),
        "flop_counter_macs_4k_T": fc_macs_4k_t,
        "conv_hook_macs_4k_T": round(conv_t, 4),
        "conv_plus_cola_macs_4k_T": round(conv_cola_t, 4),
        **modes,
    }


def evaluate_mznet_repro_strict(ckpt_p: Path, device: torch.device, seed_suffix: str = "") -> dict:
    mirror_dir = Path(f"{EXP39_DIR}{seed_suffix}")
    mirror_dir.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    repro_meta = ck.get("repro_meta", {})

    all_val = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))
    val50_pairs = all_val[::10][:50]
    val50_names = {mp.name for mp, _ in val50_pairs}
    fhdmi_pairs = _discover_fhdmi_official_test(Path("/home/abyss/datasets/fhdmi_data/official_test"))
    lcd_pairs = discover_lcdmoire_pairs(Path("/home/abyss/datasets/lcdmoire"))

    ssim_fn = OfficialUHDMSSIM().to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    modes_out = {}
    csv_maps = {}

    for mode_key, use_tlc in (("notlc", False), ("tlc", True)):
        tag = f"mznet_m_repro{seed_suffix}_15ep_{mode_key}"
        hw_info = _profile_mznet_isolated(use_tlc, device, n_runs=20)
        m = _load_mznet(use_tlc, ckpt_p, device)

        rows_uhdm = _eval_mznet_dataset_strict_fp32(
            m, all_val, f"UHDM-500 (TLC={use_tlc})", device, ssim_fn, lpips_fn,
            mirror_dir / f"per_image_uhdm500_{tag}.csv",
            val50_names=val50_names, with_bands=True,
        )
        rows_fhdmi = _eval_mznet_dataset_strict_fp32(
            m, fhdmi_pairs, f"FHDMi-2019 (TLC={use_tlc})", device, ssim_fn, lpips_fn,
            mirror_dir / f"per_image_fhdmi_official_2019_{tag}.csv",
        )
        rows_lcd = _eval_mznet_dataset_strict_fp32(
            m, lcd_pairs, f"LCDMoire-100 (TLC={use_tlc})", device, ssim_fn, lpips_fn,
            mirror_dir / f"per_image_lcdmoire_val_100_{tag}.csv",
        )

        # Clean-ID-50 strict IEEE fp32
        probe = _MZNetActivationProbe(m)
        cid_psnrs = []
        with torch.inference_mode():
            for _, gp in val50_pairs:
                with Image.open(gp) as im:
                    g = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
                y, _ = _run_mznet_fp32_with_probe(m, g, probe)
                cid_psnrs.append(_official_psnr(y, g))
        probe.close()
        clean_id_50 = round(float(np.mean(cid_psnrs)), 3)

        r_v50 = [r for r in rows_uhdm if r["is_val50"]]
        r_un450 = [r for r in rows_uhdm if not r["is_val50"]]
        modes_out[mode_key] = {
            "hardware": hw_info,
            "uhdm_splits": {
                "full500": {**_summarize_split(rows_uhdm), **_summarize_activation(rows_uhdm)},
                "unseen450": {**_summarize_split(r_un450), **_summarize_activation(r_un450)},
                "val50": {**_summarize_split(r_v50), **_summarize_activation(r_v50)},
            },
            "fhdmi_official_2019": _summarize_activation(rows_fhdmi),
            "lcdmoire_val_100": _summarize_activation(rows_lcd),
            "clean_id_50_fp32": clean_id_50,
        }
        csv_maps[mode_key] = {
            "uhdm": {r["image"]: r for r in rows_uhdm},
            "fhdmi": {r["image"]: r for r in rows_fhdmi},
            "lcd": {r["image"]: r for r in rows_lcd},
        }
        del m
        gc.collect()
        torch.cuda.empty_cache()

    # Exact same-RNG paired Bootstrap + Wilcoxon: (PMRNet_new - MZNet_repro) AND (MZNet_repro - MZNet_legacy)
    metrics_uhdm = [
        ("psnr", True),
        ("psnr_mean_aligned", True),
        ("ssim", True),
        ("lpips", False),
        ("res_macro_12_100px_rms", False),
        ("dx_abs_err", False),
    ]
    metrics_cross = [("psnr", True), ("psnr_mean_aligned", True), ("ssim", True), ("lpips", False)]

    same_rng_pmr_vs_mznet = {}
    for arch_k in ("v76", "v83s", "v83a", "v83b"):
        sp = ARCH_SPECS[arch_k]
        p_id = f"{sp['prefix']}{seed_suffix}_15ep"
        p_dir = Path("/mnt/d/abyss/Projects/PMoireR") / f"{sp['exp_rel']}{seed_suffix}"
        pu = p_dir / f"per_image_uhdm500_{p_id}.csv"
        pf = p_dir / f"per_image_fhdmi_official_2019_{p_id}.csv"
        pl = p_dir / f"per_image_lcdmoire_val_100_{p_id}.csv"
        if not (pu.is_file() and pf.is_file() and pl.is_file()):
            continue
        mu, mf, ml = _load_csv_by_image(pu), _load_csv_by_image(pf), _load_csv_by_image(pl)
        same_rng_pmr_vs_mznet[p_id] = {}
        for mode_key in ("notlc", "tlc"):
            bm = csv_maps[mode_key]
            same_rng_pmr_vs_mznet[p_id][f"vs_mznet_repro_{mode_key}"] = {
                "uhdm_full500": _paired_stats_by_image(mu, bm["uhdm"], metrics_uhdm),
                "uhdm_unseen450": _paired_stats_by_image(mu, bm["uhdm"], metrics_uhdm, key_filter=lambda r: not r["is_val50"]),
                "uhdm_val50": _paired_stats_by_image(mu, bm["uhdm"], metrics_uhdm, key_filter=lambda r: r["is_val50"]),
                "fhdmi_official_2019": _paired_stats_by_image(mf, bm["fhdmi"], metrics_cross),
                "lcdmoire_val_100": _paired_stats_by_image(ml, bm["lcd"], metrics_cross),
            }

    # Also quantify the RNG shift itself: MZNet-M (Repro) minus MZNet-M (Legacy exp18)
    rng_shift_vs_legacy = {}
    for mode_key in ("notlc", "tlc"):
        lu = EXP31_AUDIT_DIR / f"per_image_mznet_m_15ep_{mode_key}.csv"
        lf = EXP31_AUDIT_DIR / f"per_image_fhdmi_official_2019_mznet_m_15ep_{mode_key}.csv"
        ll = EXP31_AUDIT_DIR / f"per_image_lcdmoire_val_100_mznet_m_15ep_{mode_key}.csv"
        if lu.is_file() and lf.is_file() and ll.is_file():
            bm = csv_maps[mode_key]
            rng_shift_vs_legacy[f"repro_minus_legacy_{mode_key}"] = {
                "uhdm_full500": _paired_stats_by_image(bm["uhdm"], _load_csv_by_image(lu), metrics_uhdm),
                "uhdm_unseen450": _paired_stats_by_image(bm["uhdm"], _load_csv_by_image(lu), metrics_uhdm, key_filter=lambda r: not r["is_val50"]),
                "fhdmi_official_2019": _paired_stats_by_image(bm["fhdmi"], _load_csv_by_image(lf), metrics_cross),
                "lcdmoire_val_100": _paired_stats_by_image(bm["lcd"], _load_csv_by_image(ll), metrics_cross),
            }

    report = {
        "protocol": "Exact IEEE fp32 (TF32=False, autocast=False) + Official ECCV22 Centered Mean Pad (_pad_official)",
        "card_id": f"mznet_m_15ep_repro{seed_suffix}",
        "label": "MZNet-M (Official, Repro Deterministic Loader)",
        "repro_meta": repro_meta,
        "modes": modes_out,
        "same_rng_paired_pmrnet_minus_mznet_repro": same_rng_pmr_vs_mznet,
        "rng_batch_shift_repro_minus_legacy": rng_shift_vs_legacy,
    }
    rep_p = mirror_dir / f"mznet_m_repro{seed_suffix}_15ep_strict_fp32_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Save standardized leaderboard card for default seed=2026 (TLC=Off primary anchor matching Table 1A)
    if not seed_suffix:
        ep_logs = ck.get("ep_logs", [])
        val50_bf16 = ep_logs[-1].get("eval") if (ep_logs and isinstance(ep_logs[-1], dict)) else None
        m_no = modes_out["notlc"]
        hw = m_no["hardware"]
        card = {
            "id": "mznet_m_15ep_repro",
            "name": "MZNet-M (Official, Repro TLC=Off)",
            "status": "completed",
            "exp_dir": "experiments/exp39_mznet_m_repro_15ep",
            "ckpt": "outputs/shootout_v7_15ep/mznet_m_repro_15ep.pth",
            "repro_meta": repro_meta,
            "hardware": {
                "params_M": hw["params_M"],
                "macs_4k_T": round(hw["flop_counter_macs_4k_T"], 3),
                "conv_plus_cola_macs_4k_T": round(hw["conv_plus_cola_macs_4k_T"], 3),
                "infer_4k_ms": hw["cudnn_bench_True"]["median_ms"],
                "infer_4k_bench_false_ms": hw["cudnn_bench_False"]["median_ms"],
                "vram_4k_GB": hw["cudnn_bench_True"]["vram_steady_GB"],
                "vram_pre_warmup_GB": hw["cudnn_bench_True"]["vram_pre_warmup_GB"],
                "vram_bench_false_GB": hw["cudnn_bench_False"]["vram_steady_GB"],
                "onnx_fp16": "Unsupported (cumsum/custom LN)",
            },
            "val50_4k": val50_bf16 if val50_bf16 is not None else {
                "psnr": m_no["uhdm_splits"]["val50"]["psnr"],
                "ssim": m_no["uhdm_splits"]["val50"]["ssim"],
                "lpips": m_no["uhdm_splits"]["val50"]["lpips"],
            },
            "val50_4k_ieee_fp32": {
                "psnr": m_no["uhdm_splits"]["val50"]["psnr"],
                "ssim": m_no["uhdm_splits"]["val50"]["ssim"],
                "lpips": m_no["uhdm_splits"]["val50"]["lpips"],
            },
            "uhdm_full500_ieee_fp32": m_no["uhdm_splits"]["full500"],
            "uhdm_unseen450_ieee_fp32": m_no["uhdm_splits"]["unseen450"],
            "fhdmi_official_2019_ieee_fp32": m_no["fhdmi_official_2019"],
            "lcdmoire_val_100_ieee_fp32": m_no["lcdmoire_val_100"],
            "clean_id_50": {"mznet_m_15ep_repro": m_no["clean_id_50_fp32"]},
        }
        save_card(card)

    print(
        f"\n[STRICT EVAL DONE: MZNet-M Repro 15ep]\n"
        f"  TLC=Off: UHDM-500={modes_out['notlc']['uhdm_splits']['full500']['psnr']:.4f} "
        f"(Unseen={modes_out['notlc']['uhdm_splits']['unseen450']['psnr']:.4f}) | "
        f"FHDMi-2019={modes_out['notlc']['fhdmi_official_2019']['psnr']:.4f} | "
        f"LCD-100={modes_out['notlc']['lcdmoire_val_100']['psnr']:.4f} | "
        f"Clean-ID={modes_out['notlc']['clean_id_50_fp32']:.3f}\n"
        f"  TLC=On : UHDM-500={modes_out['tlc']['uhdm_splits']['full500']['psnr']:.4f} "
        f"(Unseen={modes_out['tlc']['uhdm_splits']['unseen450']['psnr']:.4f}) | "
        f"FHDMi-2019={modes_out['tlc']['fhdmi_official_2019']['psnr']:.4f} | "
        f"LCD-100={modes_out['tlc']['lcdmoire_val_100']['psnr']:.4f} | "
        f"Clean-ID={modes_out['tlc']['clean_id_50_fp32']:.3f}",
        flush=True,
    )
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true", help="Skip training and run strict IEEE fp32 eval only")
    ap.add_argument("--resume", action="store_true", help="Resume from lossless per-epoch resume ckpt if present")
    ap.add_argument("--max-hours", type=float, default=None, help="Gracefully pause after N hours")
    ap.add_argument("--seed", type=int, default=2026, help="Model initialization RNG seed (set BEFORE building model)")
    ap.add_argument("--data-seed", type=int, default=2026, help="Independent DataLoader shuffle & crop RNG seed")
    ap.add_argument("--hw-worker", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--hw-bench", type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument("--hw-runs", type=int, default=20, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.hw_worker is not None:
        print(json.dumps(_bench_mznet_4k_worker(args.hw_worker == "tlc", bool(args.hw_bench), 3, args.hw_runs)), flush=True)
        return

    device = torch.device("cuda")
    seed_suffix = "" if (args.seed == 2026 and args.data_seed == 2026) else f"_s{args.seed}_d{args.data_seed}"
    run_prefix = f"mznet_m_repro{seed_suffix}"
    ckpt_p = GATE15_CKPT_DIR / f"{run_prefix}_15ep.pth"

    if not args.eval_only:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        # P0/P1 Reproducibility: seed STRICTLY BEFORE constructing MZNet-M
        seed_all(args.seed)
        model = build_official_mznet_m()
        init_sha = _state_dict_sha256(model)
        repro_meta = {
            "init_seed": args.seed,
            "data_seed": args.data_seed,
            "init_weight_sha256": init_sha,
            "deterministic_loader": True,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(device),
        }
        print(f"[Repro MZNet-M] init_seed={args.seed} data_seed={args.data_seed} init_sha256={init_sha[:16]}...", flush=True)

        train_pairs = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/train/train"))
        all_val = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))
        val50_pairs = all_val[::10][:50]

        _, res_train = train_15ep(
            run_prefix,
            model,
            True,
            train_pairs,
            val50_pairs,
            device,
            epochs=15,
            resume=args.resume,
            max_hours=args.max_hours,
            data_seed=args.data_seed,
            deterministic_loader=True,
        )
        if res_train.get("paused"):
            print(f"[MZNet-M Repro] Paused cleanly at Ep {res_train['completed_epoch']}/15.", flush=True)
            return

        # Release training weights & grads cleanly before strict fp32 eval
        model.zero_grad(set_to_none=True)
        model.cpu()
        del model
        gc.collect()
        torch.cuda.empty_cache()

        ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
        ck["arch"] = "mznet_m"
        ck["repro_meta"] = repro_meta
        atomic_torch_save(ck, ckpt_p)

    evaluate_mznet_repro_strict(ckpt_p, device, seed_suffix=seed_suffix)


if __name__ == "__main__":
    main()
