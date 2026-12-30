"""Zero-Retrain Forensic Suite for PMRNet-v8.2 (Ep 60) + Official 700-ep MZNet-M IEEE fp32 Anchor.

1. Signed `glob_logit` drift check (`15ep -> Ep 30 -> Ep 60`) on CPU.
2. True Pre-Clamp Explosion & Exposure-Shift Per-Image CSV Scan on `PMRNet-v8.2 (Ep 60)` across
   ALL 2,619 images (`UHDM-500` + `Unseen-450`, `Official FHDMi-2019`, `LCDMoiré-100`) under
   bit-exact `exp31` IEEE `fp32` (`TF32=False`, `autocast=False`, `_pad_official`):
   - Hooks `ending` BEFORE internal `.clamp(0, 1)` (`ending_max_abs`, `ending_frac_gt1p5`),
     ALL `_LinearLKA` outputs (`all_lka_max`), and `decoders.0.4.lka`.
   - Records `psnr`, `psnr_mean_aligned`, `ssim`, `lpips`, `luma_bias_255`, `max_rgb_bias_255`,
     `sat_pred_pct`, `sat_gt_pct`, `excess_sat_pct`.
   - Saves visual strip of any real-world UHDM/FHDMi image with `ending_max_abs > 2.5` or `all_lka_max > 500`.
3. Inference-Time Activation Clamping Experiment on `PMRNet-v8.2 (Ep 60)`:
   - Calibrates per-module `p99.99` on 30 UHDM *training* 768x768 crops (zero test leakage).
   - Evaluates clamping `lka/lsca` outputs AND clamping `lka.conv1 / lsca.proj` multipliers at
     `k in {1.0, 1.5, 2.0} * p99.99` on `LCDMoiré-100` and `UHDM Val50` (+ any exploding UHDM imgs).
   - Renders `lcd000023_clamp_test.jpg` for visual inspection.
4. Official 700-ep `MZNet_M_UHDM.pth` (`TLC=Off` Full-500 UHDM + `Unseen-450` + `LCDMoiré-100` + `Clean-ID-50`,
   plus `TLC=On` Full-500 UHDM) under bit-exact `exp31` IEEE `fp32` protocol!
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from pmr_net.audit_rigorous_paper import _discover_fhdmi_official_test, _load_mznet  # noqa: E402
from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.eval_lcdmoire import discover_lcdmoire_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr, _pad_official, _unpad_official  # noqa: E402
from pmr_net.find_and_bench_spiral_moire import _rainbow_residual_rms  # noqa: E402
from pmr_net.make_10img_4way_audit import _render_panel_with_inset, _save_4way_grid, _to_u8  # noqa: E402
from pmr_net.model_v7 import _LinearLKA  # noqa: E402
from pmr_net.model_v8 import FastLocalWindowSCA, HybridLocalGlobalSCA, HybridLocalGlobalSCAv2, build_pmrnet_v82  # noqa: E402

OUT_DIR = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp32_ep60_explosion_and_sota_diag")
EP15_CKPT = REPO_ROOT / "outputs" / "shootout_v7_15ep" / "pmrnet_v82_15ep.pth"
EP30_CKPT = REPO_ROOT / "outputs" / "long_v82_100ep" / "milestone_ep030.pth"
EP60_CKPT = REPO_ROOT / "outputs" / "long_v82_100ep" / "milestone_ep060.pth"
MZ700_CKPT = REPO_ROOT / "baselines" / "MZNet" / "checkpoints" / "MZNet_M_UHDM.pth"


def _load_v82(p: Path, device: torch.device) -> nn.Module:
    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    m = build_pmrnet_v82(**ck.get("model_cfg", {})).to(device).eval()
    m.load_state_dict(ck["ema"])
    return m


def check_signed_glob_logits() -> dict:
    cks = {t: torch.load(str(p), map_location="cpu", weights_only=False)["ema"] for t, p in [("15ep", EP15_CKPT), ("ep30", EP30_CKPT), ("ep60", EP60_CKPT)]}
    res = {}
    print("\n=== PART 0: SIGNED glob_logit & sigmoid(glob_logit) DRIFT (15ep -> Ep30 -> Ep60) ===", flush=True)
    for k in sorted(k for k in cks["15ep"] if k.endswith("glob_logit")):
        v15, v30, v60 = (float(cks[t][k].item()) for t in ("15ep", "ep30", "ep60"))
        s15, s30, s60 = (float(torch.sigmoid(torch.tensor(v)).item()) for v in (v15, v30, v60))
        res[k] = {"15ep": [round(v15, 3), round(s15, 3)], "ep30": [round(v30, 3), round(s30, 3)], "ep60": [round(v60, 3), round(s60, 3)]}
        print(f"  {k:36s} | 15ep={v15:+.2f} ({s15:.3f}) -> ep30={v30:+.2f} ({s30:.3f}) -> ep60={v60:+.2f} ({s60:.3f})", flush=True)
    return res


@torch.inference_mode()
def scan_dataset_ep60(
    model: nn.Module,
    pairs: list[tuple[Path, Path]],
    ds_name: str,
    device: torch.device,
    ssim_fn: OfficialUHDMSSIM,
    lpips_fn,
    csv_path: Path,
    val50_names: set[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Run exact IEEE fp32 eval + pre-clamp ending/LKA activation explosion & saturation metrics."""
    probe = {"ending_max": 0.0, "ending_gt1p5": 0.0, "all_lka_max": 0.0, "dec04_lka_max": 0.0}
    handles = []

    def _hk_ending(_m, _inp, out):
        ab = out.detach().float().abs()
        probe["ending_max"] = float(ab.max().item())
        probe["ending_gt1p5"] = float((ab > 1.5).float().mean().item() * 100.0)

    def _hk_lka(is_dec04: bool):
        def _fn(_m, _inp, out):
            mx = float(out.detach().float().abs().max().item())
            if mx > probe["all_lka_max"]:
                probe["all_lka_max"] = mx
            if is_dec04:
                probe["dec04_lka_max"] = mx
        return _fn

    for nm, mod in model.named_modules():
        if nm == "ending":
            handles.append(mod.register_forward_hook(_hk_ending))
        elif isinstance(mod, _LinearLKA):
            handles.append(mod.register_forward_hook(_hk_lka(nm == "decoders.0.4.lka")))

    w_y = torch.tensor([0.299, 0.587, 0.114], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    rows = []
    t0 = time.perf_counter()
    try:
        for i, (mp, gp) in enumerate(pairs, 1):
            probe["ending_max"] = probe["ending_gt1p5"] = probe["all_lka_max"] = probe["dec04_lka_max"] = 0.0
            with Image.open(mp) as im:
                x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            with Image.open(gp) as im:
                g = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            xp, pad = _pad_official(x, mult=32)
            with torch.amp.autocast("cuda", enabled=False):
                out = model(xp)[0]
            y = _unpad_official(out.float(), pad).clamp(0.0, 1.0)

            psnr = _official_psnr(y, g)
            y_al = (y - (y - g).mean(dim=(0, 2, 3), keepdim=True)).clamp(0.0, 1.0)
            psnr_al = _official_psnr(y_al, g)
            ssim = float(ssim_fn(y, g).item())
            lp = float(lpips_fn.forward(y, g, normalize=True).item())

            luma_bias = float(((y - g) * w_y).sum(dim=1).mean().item() * 255.0)
            max_rgb_bias = float(((y - g).mean(dim=(0, 2, 3)).abs().max().item()) * 255.0)
            sat_pred = float(((y <= 0.5 / 255.0) | (y >= 254.5 / 255.0)).float().mean().item() * 100.0)
            sat_gt = float(((g <= 0.5 / 255.0) | (g >= 254.5 / 255.0)).float().mean().item() * 100.0)

            row = {
                "image": mp.name,
                "psnr": round(psnr, 4),
                "psnr_mean_aligned": round(psnr_al, 4),
                "ssim": round(ssim, 4),
                "lpips": round(lp, 4),
                "luma_bias_255": round(luma_bias, 2),
                "max_rgb_bias_255": round(max_rgb_bias, 2),
                "sat_pred_pct": round(sat_pred, 3),
                "sat_gt_pct": round(sat_gt, 3),
                "excess_sat_pct": round(sat_pred - sat_gt, 3),
                "ending_max_abs": round(probe["ending_max"], 3),
                "ending_gt1p5_pct": round(probe["ending_gt1p5"], 4),
                "all_lka_max": round(probe["all_lka_max"], 2),
                "dec04_lka_max": round(probe["dec04_lka_max"], 2),
            }
            if val50_names is not None:
                row["is_val50"] = 1 if mp.name in val50_names else 0
            rows.append(row)

            step_log = 400 if len(pairs) > 500 else 100
            if i % step_log == 0 or i == len(pairs):
                n_boom = sum(1 for r in rows if r["ending_max_abs"] > 2.5 or r["all_lka_max"] > 1000.0)
                print(
                    f"  [{ds_name}] {i:4d}/{len(pairs)} | PSNR={np.mean([r['psnr'] for r in rows]):.3f} "
                    f"(aligned={np.mean([r['psnr_mean_aligned'] for r in rows]):.3f}) SSIM={np.mean([r['ssim'] for r in rows]):.4f} "
                    f"LPIPS={np.mean([r['lpips'] for r in rows]):.4f} | spikes(>2.5 end or >1k lka)={n_boom} ({time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )
    finally:
        for h in handles:
            h.remove()

    tmp = csv_path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(csv_path)

    spikes = sorted(
        [r for r in rows if r["ending_max_abs"] > 2.0 or r["all_lka_max"] > 500.0 or r["excess_sat_pct"] > 1.0],
        key=lambda r: max(r["ending_max_abs"] * 100.0, r["all_lka_max"]),
        reverse=True,
    )
    return rows, spikes


@torch.inference_mode()
def run_clamping_experiment(
    model: nn.Module,
    uhdm_train: list[tuple[Path, Path]],
    uhdm_val50: list[tuple[Path, Path]],
    uhdm_spike_pairs: list[tuple[Path, Path]],
    lcd_pairs: list[tuple[Path, Path]],
    device: torch.device,
    ssim_fn: OfficialUHDMSSIM,
    lpips_fn,
) -> dict:
    """Calibrate p99.99 activation quantiles on 30 UHDM training crops, then test inference clamping."""
    print("\n=== PART 2: INFERENCE-TIME ACTIVATION CLAMPING EXPERIMENT (Calibrated on 30 UHDM Train Crops) ===", flush=True)
    # 1. Calibrate per-module 99.99% quantiles on 30 deterministic 768x768 center crops from UHDM TRAIN
    q_out: dict[str, list[float]] = {}
    q_mul: dict[str, list[float]] = {}
    handles = []

    def _rec_q(store: dict[str, list[float]], nm: str):
        def _fn(_m, _inp, out):
            ab = out.detach().float().abs().flatten()
            if ab.numel() > 2_000_000:
                ab = ab[::4]
            store.setdefault(nm, []).append(float(ab.quantile(0.9999).item()))
        return _fn

    sca_types = (FastLocalWindowSCA, HybridLocalGlobalSCA, HybridLocalGlobalSCAv2)
    for nm, mod in model.named_modules():
        if isinstance(mod, (_LinearLKA, *sca_types)):
            handles.append(mod.register_forward_hook(_rec_q(q_out, nm)))
            if isinstance(mod, _LinearLKA):
                handles.append(mod.conv1.register_forward_hook(_rec_q(q_mul, f"{nm}.conv1")))
            else:
                handles.append(mod.proj.register_forward_hook(_rec_q(q_mul, f"{nm}.proj")))

    cal_pairs = uhdm_train[:: max(1, len(uhdm_train) // 30)][:30]
    for mp, _ in cal_pairs:
        with Image.open(mp) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        h, w = arr.shape[:2]
        y0, x0 = (h - 768) // 2, (w - 768) // 2
        xc = torch.from_numpy(arr[y0 : y0 + 768, x0 : x0 + 768]).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", enabled=False):
            _ = model(xc)[0]
    for h in handles:
        h.remove()

    # Take max across the 30 train crops' p99.99 as our safe per-layer ceiling
    q_out_ref = {nm: max(vs) for nm, vs in q_out.items()}
    q_mul_ref = {nm: max(vs) for nm, vs in q_mul.items()}
    print(f"  Calibrated {len(q_out_ref)} LKA/SCA output quantiles & {len(q_mul_ref)} multiplier quantiles (dec04_lka Q={q_out_ref.get('decoders.0.4.lka', 0):.2f}, conv1 Q={q_mul_ref.get('decoders.0.4.lka.conv1', 0):.2f})", flush=True)

    def _eval_with_clamp(mode: str, k_mult: float, pairs: list[tuple[Path, Path]]) -> dict:
        hs = []
        end_max = [0.0]

        def _end_hk(_m, _inp, out):
            mx = float(out.detach().float().abs().max().item())
            if mx > end_max[0]:
                end_max[0] = mx

        def _clamp_hk(lim: float):
            def _fn(_m, _inp, out):
                return out.clamp(-lim, lim)
            return _fn

        for nm, mod in model.named_modules():
            if nm == "ending":
                hs.append(mod.register_forward_hook(_end_hk))
            if mode == "out" and nm in q_out_ref:
                hs.append(mod.register_forward_hook(_clamp_hk(q_out_ref[nm] * k_mult)))
            elif mode == "mul" and nm in q_mul_ref:
                hs.append(mod.register_forward_hook(_clamp_hk(q_mul_ref[nm] * k_mult)))
            elif mode == "both":
                if nm in q_mul_ref:
                    hs.append(mod.register_forward_hook(_clamp_hk(q_mul_ref[nm] * k_mult)))
                if nm in q_out_ref:
                    hs.append(mod.register_forward_hook(_clamp_hk(q_out_ref[nm] * k_mult)))

        ps, p_al, ss, lp_l = [], [], [], []
        p023 = None
        try:
            for mp, gp in pairs:
                with Image.open(mp) as im:
                    x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
                with Image.open(gp) as im:
                    g = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
                xp, pad = _pad_official(x, mult=32)
                with torch.amp.autocast("cuda", enabled=False):
                    out = model(xp)[0]
                y = _unpad_official(out.float(), pad).clamp(0.0, 1.0)
                pv = _official_psnr(y, g)
                y_al = (y - (y - g).mean(dim=(0, 2, 3), keepdim=True)).clamp(0.0, 1.0)
                ps.append(pv)
                p_al.append(_official_psnr(y_al, g))
                ss.append(float(ssim_fn(y, g).item()))
                lp_l.append(float(lpips_fn.forward(y, g, normalize=True).item()))
                if mp.name == "000023.png":
                    p023 = round(pv, 3)
        finally:
            for h in hs:
                h.remove()
        return {
            "n": len(pairs),
            "psnr": round(float(np.mean(ps)), 4),
            "psnr_aligned": round(float(np.mean(p_al)), 4),
            "ssim": round(float(np.mean(ss)), 4),
            "lpips": round(float(np.mean(lp_l)), 4),
            "max_ending_abs": round(end_max[0], 3),
            **({"lcd_000023_psnr": p023} if p023 is not None else {}),
        }

    configs = [
        ("unclamped", "none", 0.0),
        ("out_1.0x", "out", 1.0),
        ("out_1.5x", "out", 1.5),
        ("out_2.0x", "out", 2.0),
        ("mul_1.0x", "mul", 1.0),
        ("mul_1.5x", "mul", 1.5),
        ("both_1.5x", "both", 1.5),
    ]
    lcd_res = {}
    for cname, mode, km in configs:
        r = _eval_with_clamp(mode, km, lcd_pairs)
        lcd_res[cname] = r
        print(
            f"  [LCDMoire-100 | {cname:10s}] PSNR={r['psnr']:.3f} (aligned={r['psnr_aligned']:.3f}) "
            f"SSIM={r['ssim']:.4f} LPIPS={r['lpips']:.4f} | 000023={r.get('lcd_000023_psnr')}dB | max_end={r['max_ending_abs']:.2f}",
            flush=True,
        )

    # Pick top 2 clamp configs (best 000023 & max_ending_abs) and verify ZERO degradation on UHDM Val50 (+ spike imgs)
    uhdm_check_res = {}
    for cname, mode, km in [("unclamped", "none", 0.0), ("out_1.5x", "out", 1.5), ("mul_1.5x", "mul", 1.5), ("both_1.5x", "both", 1.5)]:
        ru = _eval_with_clamp(mode, km, uhdm_val50)
        uhdm_check_res[cname] = ru
        print(
            f"  [UHDM-Val50   | {cname:10s}] PSNR={ru['psnr']:.4f} SSIM={ru['ssim']:.4f} LPIPS={ru['lpips']:.4f} | max_end={ru['max_ending_abs']:.2f}",
            flush=True,
        )

    spike_check_res = {}
    if uhdm_spike_pairs:
        for cname, mode, km in [("unclamped", "none", 0.0), ("out_1.5x", "out", 1.5), ("both_1.5x", "both", 1.5)]:
            spike_check_res[cname] = _eval_with_clamp(mode, km, uhdm_spike_pairs)
            print(f"  [UHDM-Spikes ({len(uhdm_spike_pairs)}) | {cname:10s}] {spike_check_res[cname]}", flush=True)

    # Render 4-way visual on LCDMoire 000023 (Input | Unclamped Ep60 | out_1.5x | both_1.5x)
    x23_u = np.asarray(Image.open("/home/abyss/datasets/lcdmoire/ValidationMoire/000023.png").convert("RGB"), dtype=np.uint8)
    g23_u = np.asarray(Image.open("/home/abyss/datasets/lcdmoire/ValidationClear/000023.png").convert("RGB"), dtype=np.uint8)
    x23 = torch.from_numpy(x23_u.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    g23 = torch.from_numpy(g23_u.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    xp23, pd23 = _pad_official(x23, 32)

    def _infer23(mode: str, km: float):
        hs = []
        for nm, mod in model.named_modules():
            if mode in ("out", "both") and nm in q_out_ref:
                hs.append(mod.register_forward_hook(lambda _m, _i, o, l=q_out_ref[nm] * km: o.clamp(-l, l)))
            if mode in ("mul", "both") and nm in q_mul_ref:
                hs.append(mod.register_forward_hook(lambda _m, _i, o, l=q_mul_ref[nm] * km: o.clamp(-l, l)))
        try:
            with torch.amp.autocast("cuda", enabled=False):
                y = _unpad_official(model(xp23)[0].float(), pd23).clamp(0.0, 1.0)
        finally:
            for h in hs:
                h.remove()
        u = _to_u8(y)
        return u, round(_official_psnr(y, g23), 2), _rainbow_residual_rms(u, g23_u)

    u_raw, p_raw, rb_raw = _infer23("none", 0.0)
    u_out, p_out, rb_out = _infer23("out", 1.5)
    u_both, p_both, rb_both = _infer23("both", 1.5)
    roi23 = (0.16, 0.58, 0.26, 0.26)
    _save_4way_grid(
        [
            _render_panel_with_inset(x23_u, "LCDMoire 000023 Input", roi23),
            _render_panel_with_inset(u_raw, f"Ep60 Unclamped | {p_raw:.2f}dB rb={rb_raw:.2f}", roi23),
            _render_panel_with_inset(u_out, f"Ep60 Clamp out_1.5x | {p_out:.2f}dB rb={rb_out:.2f}", roi23),
            _render_panel_with_inset(u_both, f"Ep60 Clamp both_1.5x | {p_both:.2f}dB rb={rb_both:.2f}", roi23),
        ],
        OUT_DIR / "lcd000023_clamp_test.jpg",
    )

    return {
        "lcdmoire_100": lcd_res,
        "uhdm_val50": uhdm_check_res,
        "uhdm_spikes": spike_check_res,
        "visual_000023": str(OUT_DIR / "lcd000023_clamp_test.jpg"),
    }


@torch.inference_mode()
def bench_official_mznet_700ep(
    all_val: list[tuple[Path, Path]],
    val50_pairs: list[tuple[Path, Path]],
    val50_names: set[str],
    lcd_pairs: list[tuple[Path, Path]],
    device: torch.device,
    ssim_fn: OfficialUHDMSSIM,
    lpips_fn,
) -> dict:
    """Official 700-ep MZNet_M_UHDM.pth under bit-exact exp31 IEEE fp32 + _pad_official protocol."""
    print("\n=== PART 3: OFFICIAL 700-EP MZNet-M (MZNet_M_UHDM.pth) ON BIT-EXACT exp31 IEEE fp32 PROTOCOL ===", flush=True)
    out = {}
    for use_tlc in (False, True):
        tag = "mznet_m_700ep_tlc_on" if use_tlc else "mznet_m_700ep_tlc_off"
        m = _load_mznet(use_tlc, MZ700_CKPT, device)
        ps_all, ss_all, lp_all = [], [], []
        ps_u450, ss_u450, lp_u450 = [], [], []
        ps_v50, ss_v50, lp_v50 = [], [], []
        rows = []
        t0 = time.perf_counter()
        for i, (mp, gp) in enumerate(all_val, 1):
            with Image.open(mp) as im:
                x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            with Image.open(gp) as im:
                g = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            xp, pad = _pad_official(x, mult=32)
            with torch.amp.autocast("cuda", enabled=False):
                y = _unpad_official(m(xp)[2].float(), pad).clamp(0.0, 1.0)
            pv, sv, lv = _official_psnr(y, g), float(ssim_fn(y, g).item()), float(lpips_fn.forward(y, g, normalize=True).item())
            ps_all.append(pv)
            ss_all.append(sv)
            lp_all.append(lv)
            is_v = mp.name in val50_names
            if is_v:
                ps_v50.append(pv)
                ss_v50.append(sv)
                lp_v50.append(lv)
            else:
                ps_u450.append(pv)
                ss_u450.append(sv)
                lp_u450.append(lv)
            rows.append({"image": mp.name, "is_val50": 1 if is_v else 0, "psnr": round(pv, 4), "ssim": round(sv, 4), "lpips": round(lv, 4)})
            if i % 100 == 0 or i == len(all_val):
                print(
                    f"  [{tag}] {i:3d}/500 | Full500 PSNR={np.mean(ps_all):.3f} SSIM={np.mean(ss_all):.4f} LPIPS={np.mean(lp_all):.4f} ({time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )

        # Save per-image CSV
        csv_p = OUT_DIR / f"per_image_uhdm500_{tag}.csv"
        with csv_p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["image", "is_val50", "psnr", "ssim", "lpips"])
            w.writeheader()
            w.writerows(rows)

        # Clean-ID-50 & LCDMoire-100
        cid = []
        for _, gp in val50_pairs:
            with Image.open(gp) as im:
                g = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            xp, pad = _pad_official(g, mult=32)
            with torch.amp.autocast("cuda", enabled=False):
                y = _unpad_official(m(xp)[2].float(), pad).clamp(0.0, 1.0)
            cid.append(_official_psnr(y, g))

        lcd_p, lcd_s, lcd_l = [], [], []
        for mp, gp in lcd_pairs:
            with Image.open(mp) as im:
                x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            with Image.open(gp) as im:
                g = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            xp, pad = _pad_official(x, mult=32)
            with torch.amp.autocast("cuda", enabled=False):
                y = _unpad_official(m(xp)[2].float(), pad).clamp(0.0, 1.0)
            lcd_p.append(_official_psnr(y, g))
            lcd_s.append(float(ssim_fn(y, g).item()))
            lcd_l.append(float(lpips_fn.forward(y, g, normalize=True).item()))

        out[tag] = {
            "full500": {"psnr": round(float(np.mean(ps_all)), 4), "ssim": round(float(np.mean(ss_all)), 4), "lpips": round(float(np.mean(lp_all)), 4)},
            "unseen450": {"psnr": round(float(np.mean(ps_u450)), 4), "ssim": round(float(np.mean(ss_u450)), 4), "lpips": round(float(np.mean(lp_u450)), 4)},
            "val50": {"psnr": round(float(np.mean(ps_v50)), 4), "ssim": round(float(np.mean(ss_v50)), 4), "lpips": round(float(np.mean(lp_v50)), 4)},
            "clean_id_50_fp32": round(float(np.mean(cid)), 3),
            "lcdmoire_100": {"psnr": round(float(np.mean(lcd_p)), 4), "ssim": round(float(np.mean(lcd_s)), 4), "lpips": round(float(np.mean(lcd_l)), 4)},
        }
        print(f"  [SUMMARY {tag}] {out[tag]}", flush=True)
        del m
        torch.cuda.empty_cache()
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True

    glob_logits = check_signed_glob_logits()

    uhdm_train = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/train/train"))
    all_val = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))
    val50_pairs = all_val[::10][:50]
    val50_names = {mp.name for mp, _ in val50_pairs}
    fhdmi_pairs = _discover_fhdmi_official_test(Path("/home/abyss/datasets/fhdmi_data/official_test"))
    lcd_pairs = discover_lcdmoire_pairs(Path("/home/abyss/datasets/lcdmoire"))

    ssim_fn = OfficialUHDMSSIM().to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    m60 = _load_v82(EP60_CKPT, device)
    print("\n=== PART 1: TRUE PRE-CLAMP EXPLOSION & SATURATION SCAN ON Ep 60 (2,619 IMAGES) ===", flush=True)
    r_uhdm, sp_uhdm = scan_dataset_ep60(m60, all_val, "UHDM-500", device, ssim_fn, lpips_fn, OUT_DIR / "per_image_uhdm500_ep60.csv", val50_names)
    r_fhdmi, sp_fhdmi = scan_dataset_ep60(m60, fhdmi_pairs, "FHDMi-2019", device, ssim_fn, lpips_fn, OUT_DIR / "per_image_fhdmi2019_ep60.csv")
    r_lcd, sp_lcd = scan_dataset_ep60(m60, lcd_pairs, "LCDMoire-100", device, ssim_fn, lpips_fn, OUT_DIR / "per_image_lcdmoire100_ep60.csv")

    def _agg(rows: list[dict], spikes: list[dict]) -> dict:
        return {
            "n": len(rows),
            "psnr": round(float(np.mean([r["psnr"] for r in rows])), 4),
            "psnr_mean_aligned": round(float(np.mean([r["psnr_mean_aligned"] for r in rows])), 4),
            "ssim": round(float(np.mean([r["ssim"] for r in rows])), 4),
            "lpips": round(float(np.mean([r["lpips"] for r in rows])), 4),
            "mean_abs_luma_bias": round(float(np.mean([abs(r["luma_bias_255"]) for r in rows])), 2),
            "n_ending_gt2p5": sum(1 for r in rows if r["ending_max_abs"] > 2.5),
            "n_ending_gt5": sum(1 for r in rows if r["ending_max_abs"] > 5.0),
            "n_lka_gt1000": sum(1 for r in rows if r["all_lka_max"] > 1000.0),
            "n_excess_sat_gt1pct": sum(1 for r in rows if r["excess_sat_pct"] > 1.0),
            "max_ending_abs": round(max(r["ending_max_abs"] for r in rows), 3),
            "max_lka_abs": round(max(r["all_lka_max"] for r in rows), 2),
            "top_spikes": spikes[:10],
        }

    scan_summary = {
        "uhdm_500": _agg(r_uhdm, sp_uhdm),
        "uhdm_unseen450": _agg([r for r in r_uhdm if r["is_val50"] == 0], [r for r in sp_uhdm if r["is_val50"] == 0]),
        "fhdmi_2019": _agg(r_fhdmi, sp_fhdmi),
        "lcdmoire_100": _agg(r_lcd, sp_lcd),
    }

    # Save visual sheet for any real-world UHDM/FHDMi image with ending_max_abs > 3.0 or all_lka_max > 1000
    real_booms = []
    uhdm_map = {mp.name: (mp, gp) for mp, gp in all_val}
    fhdmi_map = {mp.name: (mp, gp) for mp, gp in fhdmi_pairs}
    for r in sp_uhdm[:4]:
        if r["ending_max_abs"] > 2.5 or r["all_lka_max"] > 1000.0:
            real_booms.append(("UHDM", r, uhdm_map[r["image"]]))
    for r in sp_fhdmi[:4]:
        if r["ending_max_abs"] > 2.5 or r["all_lka_max"] > 1000.0:
            real_booms.append(("FHDMi", r, fhdmi_map[r["image"]]))
    if real_booms:
        rows_im = []
        with torch.inference_mode():
            for ds_tag, r, (mp, gp) in real_booms:
                xu = np.asarray(Image.open(mp).convert("RGB"), dtype=np.uint8)
                gu = np.asarray(Image.open(gp).convert("RGB"), dtype=np.uint8)
                xt = torch.from_numpy(xu.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
                xp, pd = _pad_official(xt, 32)
                with torch.amp.autocast("cuda", enabled=False):
                    yt = _unpad_official(m60(xp)[0].float(), pd).clamp(0.0, 1.0)
                yu = _to_u8(yt)
                panels = []
                for arr, lbl in [
                    (xu, f"{ds_tag} {r['image']} Input"),
                    (gu, "GT"),
                    (yu, f"Ep60 {r['psnr']:.1f}dB | end={r['ending_max_abs']:.1f} lka={r['all_lka_max']:.0f}"),
                ]:
                    im = Image.fromarray(arr).resize((640, 360), Image.Resampling.BILINEAR)
                    d = ImageDraw.Draw(im)
                    d.rectangle([0, 0, 640, 26], fill=(15, 18, 25))
                    d.text((8, 6), lbl, fill=(245, 245, 245))
                    panels.append(im)
                row_i = Image.new("RGB", (640 * 3, 360))
                for idx, pim in enumerate(panels):
                    row_i.paste(pim, (idx * 640, 0))
                rows_im.append(row_i)
        grid = Image.new("RGB", (640 * 3, 360 * len(rows_im)))
        for idx, ri in enumerate(rows_im):
            grid.paste(ri, (0, idx * 360))
        grid.save(str(OUT_DIR / "real_world_top_spikes.jpg"), quality=92)
        print(f"  [Saved Real-World Spike Sheet] {OUT_DIR / 'real_world_top_spikes.jpg'} ({len(real_booms)} imgs)", flush=True)

    # Flush Part 1 immediately
    partial = {"glob_logits": glob_logits, "part1_explosion_scan": scan_summary}
    (OUT_DIR / "diag_summary.json").write_text(json.dumps(partial, indent=2), encoding="utf-8")

    # Part 2: Inference-time clamping experiment
    uhdm_spike_pairs = [uhdm_map[r["image"]] for r in sp_uhdm[:5] if r["ending_max_abs"] > 2.5 or r["all_lka_max"] > 1000.0]
    clamp_summary = run_clamping_experiment(m60, uhdm_train, val50_pairs, uhdm_spike_pairs, lcd_pairs, device, ssim_fn, lpips_fn)
    del m60
    torch.cuda.empty_cache()

    partial["part2_clamping_experiment"] = clamp_summary
    (OUT_DIR / "diag_summary.json").write_text(json.dumps(partial, indent=2), encoding="utf-8")

    # Part 3: Official 700-ep MZNet-M on bit-exact exp31 IEEE fp32 protocol
    mz700_summary = bench_official_mznet_700ep(all_val, val50_pairs, val50_names, lcd_pairs, device, ssim_fn, lpips_fn)
    partial["part3_official_mznet_m_700ep_ieee_fp32"] = mz700_summary
    (OUT_DIR / "diag_summary.json").write_text(json.dumps(partial, indent=2), encoding="utf-8")
    print(f"\n[ALL 3 DIAGNOSTICS COMPLETE] Saved to {OUT_DIR / 'diag_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
