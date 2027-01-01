"""Standardized 15-Epoch Gate Scorecard & Leaderboard Builder (Pure CPU, Zero GPU Impact).

Fixed Gate Protocol (agreed standard for all architecture comparisons):
- Dataset : Official UHDM 4K (4,500 train pairs, 768x768 random crop, zero rot90/flip)
- Steps   : 15 epochs x 2,250 steps = 33,750 steps (BS=2, Seed=2026)
- Loss    : Official multi_VGGPerceptualLoss(lam=1.0, lam_p=1.0) on (out1, out2, out3)
- Solver  : Adam(lr=4e-4 -> 1e-5 Cosine, betas=(0.9, 0.9), wd=0.0, warmup=300, clip=5.0), EMA=0.998
- Long-run (separate, only after passing Gate): milestones fixed at 30 / 60 / 100 epochs.
"""

from __future__ import annotations

import json
from pathlib import Path

LEADERBOARD_DIR = Path("/mnt/d/abyss/Projects/PMoireR/experiments/gate_15ep_leaderboard")
CARDS_DIR = LEADERBOARD_DIR / "cards"
EXP31_AUDIT_JSON = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp31_rigorous_paper_audit/rigorous_audit_summary.json")
EXP39_REPRO_JSON = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp39_mznet_m_repro_15ep/mznet_m_repro_15ep_strict_fp32_report.json")
INPLACE_HW_JSON = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp35_v76_v83_preflight/inplace_lka_vram_verify.json")
_CARD_TO_INPLACE_KEY = {
    "pmrnet_v75_repro_15ep": "v75_repro",
    "pmrnet_v76_15ep": "v76",
    "pmrnet_v83s_15ep": "v83s",
    "pmrnet_v83a_15ep": "v83a",
    "pmrnet_v83b_15ep": "v83b",
}

PROTOCOL = {
    "gate_epochs": 15,
    "steps": 33750,
    "batch_size": 2,
    "crop_size": 768,
    "augment": "none (official UHDM no-rot90/no-flip)",
    "loss": "Official multi_VGGPerceptualLoss(lam=1.0, lam_p=1.0) on (out1, out2, out3)",
    "optimizer": "Adam(lr=4e-4 -> 1e-5 Cosine, betas=(0.9, 0.9), wd=0.0, warmup=300, clip=5.0)",
    "ema_decay": 0.998,
    "seed": 2026,
    "long_run_milestones": [30, 60, 100],
}


def save_card(card: dict) -> Path:
    CARDS_DIR.mkdir(parents=True, exist_ok=True)
    card_out = {"protocol": PROTOCOL, **card}
    p = CARDS_DIR / f"{card['id']}.json"
    p.write_text(json.dumps(card_out, indent=2, ensure_ascii=False), encoding="utf-8")
    rebuild_leaderboard()
    return p


def _build_strict_fp32_rows(cards: list[dict]) -> list[dict]:
    """Collect unified strict IEEE fp32 paper-audit rows from exp31 summary + new reproducible cards."""
    rows = []

    # 1. Load exp31 strict IEEE fp32 15ep anchors (Legacy RNG batch)
    if EXP31_AUDIT_JSON.is_file():
        exp31 = json.loads(EXP31_AUDIT_JSON.read_text(encoding="utf-8"))
        hw_all = exp31.get("hardware_unified", {})
        uhdm_all = exp31.get("splits_summary", {})
        fhdmi_all = exp31.get("cross_dataset_official_fp32", {}).get("fhdmi_official_2019", {}).get("summary", {})
        lcd_all = exp31.get("cross_dataset_official_fp32", {}).get("lcdmoire_val_100", {}).get("summary", {})
        exp31_explosions = {
            "pmrnet_v75_15ep": "0 / 2,119 (cross)",
            "pmrnet_v82_15ep": "0 / 100 (LCD)",
        }
        for key in ("mznet_m_15ep_notlc", "mznet_m_15ep_tlc", "pmrnet_v75_15ep", "pmrnet_v81_15ep", "pmrnet_v82_15ep"):
            if key not in uhdm_all or key not in hw_all:
                continue
            hw = hw_all[key]
            bt = hw["cudnn_bench_True"]
            bf = hw["cudnn_bench_False"]
            u = uhdm_all[key]
            f = fhdmi_all.get(key, {})
            l = lcd_all.get(key, {})
            rows.append(
                {
                    "name": hw["label"],
                    "rng_batch": "Legacy (`exp18–30`, serial HW)",
                    "params_M": hw["params_M"],
                    "macs_4k_T": hw["flop_counter_macs_4k_T"],
                    "vram_steady_T": bt["vram_steady_GB"],
                    "vram_pre_T": bt["vram_pre_warmup_GB"],
                    "vram_steady_F": bf["vram_steady_GB"],
                    "ms_T": bt["median_ms"],
                    "ms_F": bf["median_ms"],
                    "unseen450": u["unseen450_heldout"],
                    "full500_psnr": u["full500"]["psnr"],
                    "val50_fp32_psnr": u["val50_tuned"]["psnr"],
                    "fhdmi": f,
                    "lcd": l,
                    "clean_id": u.get("clean_id_50_fp32"),
                    "explosions": exp31_explosions.get(key, "—"),
                }
            )

    # 2. Load new reproducible strict IEEE fp32 cards (exp35+), overlaying verified post-in-place same-batch HW
    inplace_hw = {}
    if INPLACE_HW_JSON.is_file():
        inplace_hw = json.loads(INPLACE_HW_JSON.read_text(encoding="utf-8")).get("same_batch_4k_hw_after_inplace", {})

    for c in cards:
        if "uhdm_unseen450_ieee_fp32" not in c:
            continue
        hw = c["hardware"]
        u_un = c["uhdm_unseen450_ieee_fp32"]
        u_full = c["uhdm_full500_ieee_fp32"]
        u_v50 = c.get("val50_4k_ieee_fp32", {})
        f = c.get("fhdmi_official_2019_ieee_fp32", {})
        l = c.get("lcdmoire_val_100_ieee_fp32", {})
        cid_map = c.get("clean_id_50", {})
        clean_id = cid_map.get(c["id"]) if isinstance(cid_map, dict) else cid_map
        n_exp = int(u_full.get("n_ending_gt1p4", 0)) + int(f.get("n_ending_gt1p4", 0)) + int(l.get("n_ending_gt1p4", 0))
        max_end = max(
            float(u_full.get("max_ending_abs", 0.0)),
            float(f.get("max_ending_abs", 0.0)),
            float(l.get("max_ending_abs", 0.0)),
        )
        repro = c.get("repro_meta", {})
        ip_key = _CARD_TO_INPLACE_KEY.get(c["id"])
        if ip_key and ip_key in inplace_hw:
            bt = inplace_hw[ip_key]["cudnn_bench_True"]
            bf = inplace_hw[ip_key]["cudnn_bench_False"]
            vram_st_T = bt["vram_steady_GB"]
            vram_pre_T = bt["vram_pre_warmup_GB"]
            vram_st_F = bf["vram_steady_GB"]
            ms_T = bt["median_ms"]
            ms_F = bf["median_ms"]
            hw_tag = "isolated 12-31 in-place"
        else:
            vram_st_T = hw["vram_4k_GB"]
            vram_pre_T = hw.get("vram_pre_warmup_GB", hw["vram_4k_GB"])
            vram_st_F = hw.get("vram_bench_false_GB", hw["vram_4k_GB"])
            ms_T = hw["infer_4k_ms"]
            ms_F = hw.get("infer_4k_bench_false_ms", hw["infer_4k_ms"])
            if c["id"] == "pmrnet_v76_g12_15ep":
                hw_tag = "isolated 01-01 hot"
            elif c["id"] in ("mznet_s_15ep_repro", "mznet_m_ffsc_cola_15ep"):
                hw_tag = "isolated 01-01"
            else:
                hw_tag = "isolated 12-31"
        batch_lbl = (
            f"Repro (`s={repro.get('init_seed')}/d={repro.get('data_seed')}`, {hw_tag})"
            if repro.get("deterministic_loader")
            else "Legacy (serial HW)"
        )
        rows.append(
            {
                "name": c["name"],
                "rng_batch": batch_lbl,
                "params_M": hw["params_M"],
                "macs_4k_T": hw["macs_4k_T"],
                "vram_steady_T": vram_st_T,
                "vram_pre_T": vram_pre_T,
                "vram_steady_F": vram_st_F,
                "ms_T": ms_T,
                "ms_F": ms_F,
                "unseen450": u_un,
                "full500_psnr": u_full["psnr"],
                "val50_fp32_psnr": u_v50.get("psnr"),
                "fhdmi": f,
                "lcd": l,
                "clean_id": clean_id,
                "explosions": f"{n_exp} / 2,619 (`max {max_end:.2f}`)",
            }
        )

    # 3. Include Repro MZNet-M (TLC=On) alongside TLC=Off in Table 1A for complete anchor parity
    if EXP39_REPRO_JSON.is_file():
        exp39 = json.loads(EXP39_REPRO_JSON.read_text(encoding="utf-8"))
        m_tlc = exp39.get("modes", {}).get("tlc")
        if m_tlc:
            hw = m_tlc["hardware"]
            bt = hw["cudnn_bench_True"]
            bf = hw["cudnn_bench_False"]
            u_un = m_tlc["uhdm_splits"]["unseen450"]
            u_full = m_tlc["uhdm_splits"]["full500"]
            u_v50 = m_tlc["uhdm_splits"]["val50"]
            f = m_tlc["fhdmi_official_2019"]
            l = m_tlc["lcdmoire_val_100"]
            n_exp = int(u_full.get("n_ending_gt1p4", 0)) + int(f.get("n_ending_gt1p4", 0)) + int(l.get("n_ending_gt1p4", 0))
            max_end = max(
                float(u_full.get("max_ending_abs", 0.0)),
                float(f.get("max_ending_abs", 0.0)),
                float(l.get("max_ending_abs", 0.0)),
            )
            repro = exp39.get("repro_meta", {})
            rows.append(
                {
                    "name": "MZNet-M (Official, Repro TLC=On)",
                    "rng_batch": f"Repro (`s={repro.get('init_seed')}/d={repro.get('data_seed')}`, isolated HW)",
                    "params_M": hw["params_M"],
                    "macs_4k_T": hw["flop_counter_macs_4k_T"],
                    "vram_steady_T": bt["vram_steady_GB"],
                    "vram_pre_T": bt["vram_pre_warmup_GB"],
                    "vram_steady_F": bf["vram_steady_GB"],
                    "ms_T": bt["median_ms"],
                    "ms_F": bf["median_ms"],
                    "unseen450": u_un,
                    "full500_psnr": u_full["psnr"],
                    "val50_fp32_psnr": u_v50.get("psnr"),
                    "fhdmi": f,
                    "lcd": l,
                    "clean_id": m_tlc.get("clean_id_50_fp32"),
                    "explosions": f"{n_exp} / 2,619 (`max {max_end:.2f}`)",
                }
            )

    rows.sort(key=lambda r: r["unseen450"]["psnr"], reverse=True)
    return rows


def rebuild_leaderboard() -> Path:
    CARDS_DIR.mkdir(parents=True, exist_ok=True)
    cards = []
    for f in sorted(CARDS_DIR.glob("*.json")):
        cards.append(json.loads(f.read_text(encoding="utf-8")))
    cards.sort(key=lambda c: c.get("val50_4k", {}).get("psnr", -1.0), reverse=True)

    strict_rows = _build_strict_fp32_rows(cards)

    lines = [
        "# 15-Epoch Standardized Gate Leaderboard (UHDM 4K)",
        "",
        "> **Fixed Gate Protocol**: `15 epochs (33,750 steps, BS=2)` · `768x768` official UHDM (no rot90/flip) · Official `1.0*(L1 + VGG224_relu3_3)` on `(out1, out2, out3)` · `Adam(4e-4 -> 1e-5 Cosine, betas=(0.9, 0.9), wd=0, warmup=300, clip=5.0)` · `EMA 0.998`.",
        f"> **Strict Protocol Separation**: Table 1A reports **strict IEEE `fp32`** (`TF32=False, autocast=False`, official ECCV 22 centered mean pad, `FlopCounterMode` `conv/matmul MACs`). **HW Mode Caveat**: `Repro` rows (`exp35–44`) were timed in isolated subprocesses; the 5 `Legacy` rows come from `exp31`'s single-process serial benchmark (where `v8.2`'s `4.00G` cold VRAM reflects cuDNN cache reuse rather than absence of the `9.98G` cold spike seen on isolated `v8.3-A`). Do NOT compare 4K `ms` across different run dates/batches (`inplace_lka_vram_verify.json` same-batch 12-31 isolated `bench=T` after inference-only in-place `_BoundedLinearLKA`: `v7.5-Repro 685.6 ms / 4.004G`, `v7.6 729.6 ms / 4.002G` [`+44.0 ms`, `-0.505G` saved with `0.000e+00` diff], `v8.3-Spatial 700.2 ms / 4.002G`, `v8.3-A 739.5 ms / 4.004G`, `v8.3-B 890.6 ms / 4.003G`). Table 1B archives the **legacy `bf16` reflect-pad Val50 screening** protocol consistently across all {len(cards)} gate cards. **Never mix Table 1A and Table 1B numbers.**",
        "> **RNG Batch Caveat**: `Legacy (exp18–30)` runs initialized model weights before calling `seed_all(2026)` and used `persistent_workers=True`; `Repro (s=2026/d=2026)` runs (`exp35+`) call `seed_all(2026)` strictly before model instantiation with an independent deterministic `DataLoader` (`data_seed=2026`). Treat small cross-batch gaps as single-seed screening signals until multi-seed & same-RNG anchor validation.",
        "> **Long-Run Rule**: Kept strictly separate from the 15-ep gate; only architectures passing the gate advance to long training with fixed milestones at **Ep 30 / 60 / 100**.",
        "",
        "## 1A. Strict IEEE `fp32` Paper-Grade Comparison (Sorted by UHDM Unseen-450 PSNR)",
        "",
        "| Model | RNG Batch | Params (M) | Conv/MatMul MACs (T) | 4K VRAM Steady / Cold (`bench=T`, `F`) | 4K `fp32` ms (`T` / `F`) | **UHDM Unseen-450 (PSNR / SSIM / LPIPS)** | UHDM Full-500 PSNR | Val50 `fp32` PSNR | **FHDMi-2019 (PSNR / SSIM / LPIPS)** | **LCDMoiré-100 (PSNR / SSIM / LPIPS)** | Clean-ID-50 | Explosions (`end>1.4`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in strict_rows:
        u = r["unseen450"]
        f = r["fhdmi"]
        l = r["lcd"]
        v50_s = f"{r['val50_fp32_psnr']:.3f}" if r["val50_fp32_psnr"] is not None else "—"
        f_s = f"{f['psnr']:.3f} / {f['ssim']:.4f} / {f['lpips']:.4f}" if f else "—"
        l_s = f"{l['psnr']:.3f} / {l['ssim']:.4f} / {l['lpips']:.4f}" if l else "—"
        cid_s = f"{r['clean_id']:.3f}" if r["clean_id"] is not None else "—"
        vram_s = f"{r['vram_steady_T']:.2f}G / {r['vram_pre_T']:.2f}G (`F`: {r['vram_steady_F']:.2f}G)"
        ms_s = f"{r['ms_T']:.1f} / {r['ms_F']:.1f}"
        lines.append(
            f"| **{r['name']}** | {r['rng_batch']} | {r['params_M']:.3f} | {r['macs_4k_T']:.3f} | "
            f"{vram_s} | {ms_s} | "
            f"**{u['psnr']:.3f}** / {u['ssim']:.4f} / {u['lpips']:.4f} | {r['full500_psnr']:.3f} | {v50_s} | "
            f"{f_s} | {l_s} | {cid_s} | {r['explosions']} |"
        )

    lines += [
        "",
        f"## 1B. Legacy 15-Ep Fast Screening Archive (All {len(cards)} Models — Consistent `bf16` Reflect-Pad Val50-4K)",
        "",
        f"> **Note:** Every `Val50` score below uses the identical training-end `bf16` reflect-pad evaluation (`ep_logs[-1]['eval']`) so all {len(cards)} historical gate runs remain apples-to-apples comparable. For paper-grade `FlopCounterMode` MACs and isolated-subprocess 4K hardware benchmarks, use **Table 1A** above.",
        "",
        "| Model | Params (M) | Card 4K MACs (T) | 4K `fp32` ms / Steady VRAM | ONNX FP16 | **Val50 (`bf16`) PSNR ↑** | **SSIM ↑** | **LPIPS ↓** | `ui@18MP` chroma / FFT ↓ | `game@18MP` chroma / FFT ↓ | Card |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    inplace_hw_1b = {}
    if INPLACE_HW_JSON.is_file():
        inplace_hw_1b = json.loads(INPLACE_HW_JSON.read_text(encoding="utf-8")).get("same_batch_4k_hw_after_inplace", {})

    for c in cards:
        v = c["val50_4k"]
        hw = c["hardware"]
        sp = c.get("stripe_probe_18mp") or {}
        u18 = sp.get("ui_02_02")
        g18 = sp.get("game_02_02")
        u18_str = f"{u18['chroma_rms']:.3f} / {u18['fft_peak_ratio']:.1f}" if u18 else "—"
        g18_str = f"{g18['chroma_rms']:.3f} / {g18['fft_peak_ratio']:.1f}" if g18 else "—"
        ip_key = _CARD_TO_INPLACE_KEY.get(c["id"])
        if ip_key and ip_key in inplace_hw_1b:
            bt = inplace_hw_1b[ip_key]["cudnn_bench_True"]
            hw_str = f"{bt['median_ms']} ms (12-31) / {bt['vram_steady_GB']:.3f} GB"
        elif c["id"] in {"pmrnet_v76_g12_15ep", "mznet_s_15ep_repro", "mznet_m_ffsc_cola_15ep"}:
            hw_str = f"{hw['infer_4k_ms']} ms (01-01) / {hw['vram_4k_GB']} GB"
        else:
            hw_str = f"{hw['infer_4k_ms']} ms / {hw['vram_4k_GB']} GB"
        lines.append(
            f"| **{c['name']}** | {hw['params_M']:.2f} | {hw['macs_4k_T']:.3f} | "
            f"{hw_str} | {hw['onnx_fp16']} | "
            f"**{v['psnr']:.3f} dB** | {v['ssim']:.4f} | {v['lpips']:.4f} | "
            f"{u18_str} | {g18_str} | "
            f"[{c['id']}.json](cards/{c['id']}.json) |"
        )

    lines += [
        "",
        "## 2. 5-Image Extreme Subpixel-Grid Forensic Table (Legacy Screening Runs — `PSNR / SSIM / dx`)",
        "",
        "> Note: `exp35+` models (`v7.6`, `v8.3-Spatial`, `v8.3-A`, `v8.3-B`) replaced this 5-image subset with full 2,619-image strict IEEE `fp32` per-image CSVs (including `res_macro`, `res_mid`, `res_fine`, `dx_abs_err` on all 500 UHDM images) summarized in Table 1A.",
        "",
        "| Model | `0030` (`dx_in=0.183`) | `0070` (`dx_in=0.270`) | `0080` (`dx_in=0.253`) | `0110` (`dx_in=0.112`) | `0120` (`dx_in=0.023`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in cards:
        gf = c.get("grid_forensic_5img") or {}
        if not gf:
            continue
        cols = []
        for fn in ("0030_moire.jpg", "0070_moire.jpg", "0080_moire.jpg", "0110_moire.jpg", "0120_moire.jpg"):
            r = gf.get(fn)
            cols.append(f"{r['psnr']:.2f} / {r['ssim']:.3f} / `{r['dx']:.3f}`" if r else "—")
        lines.append(f"| **{c['name']}** | " + " | ".join(cols) + " |")

    done_ids = {c["id"] for c in cards}
    queue = [
        ("pmrnet_v71_15ep", "`PMRNet-v7.1 (Pure Local)` — `exp19_v71_local_15ep`"),
        ("pmrnet_v72_15ep", "`PMRNet-v7.2 (Hexagon Strip, <=12.6M / <=0.73T)` — `exp20_v72_hexagon_15ep`"),
        ("pmrnet_v73_15ep", "`PMRNet-v7.3 (Solid-2D Full-SCA, Paper 1 Ablation)` — `exp23_v73_solid2d_15ep`"),
        ("pmrnet_v74_15ep", "`PMRNet-v7.4 (Solid-2D Full23 AFG, Controlled Ablation)` — `exp25_v74_afg_15ep`"),
        ("pmrnet_v75_15ep", "`PMRNet-v7.5 (Pure-Spatial Diff-TLC Full23 AFG, Paper 1 Gate-Breaker)` — `exp29_v75_difftlc_15ep`"),
        ("esdnet_base_15ep", "`ESDNet-Base (ECCV 22)` — *backfill under exact 15-ep gate (`4e-4 -> 1e-5`)*"),
        ("pmrnet_v61_15ep", "`PMRNet-v6.1 (Direct)` — *backfill under exact 15-ep gate (`4e-4 -> 1e-5`)*"),
        ("pmrnet_v8_15ep", "`PMRNet-v8 (COLA-LSAN Physics Spectral Notch)` — `exp22_v8_specnotch_15ep`"),
        ("pmrnet_v81_15ep", "`PMRNet-v8.1 (SpecNotch v2: AFG-Head + Hybrid Context + Half VRAM)` — `exp24_v81_specnotch_15ep`"),
        ("pmrnet_v82_15ep", "`PMRNet-v8.2 (SpecNotch v3: Macro-COLA H/8..32 + H/16 6x6 + WB Anchor)` — `exp30_v82_specnotch_15ep`"),
        ("pmrnet_v76_15ep", "`PMRNet-v7.6 (Repro Bounded-LKA g=6, Paper 1)` — `exp35_v76_bounded_lka_15ep`"),
        ("pmrnet_v83s_15ep", "`PMRNet-v8.3-Spatial (Repro 0-COLA Control, Paper 2)` — `exp36_v83s_spatial_ctrl_15ep`"),
        ("pmrnet_v83a_15ep", "`PMRNet-v8.3-A (Repro +5 Macro COLA, Paper 2 Core)` — `exp37_v83a_bounded_lka_15ep`"),
        ("pmrnet_v83b_15ep", "`PMRNet-v8.3-B (Repro +7 H/4+Macro COLA, Paper 2)` — `exp38_v83b_h4cola_bounded_15ep`"),
        ("mznet_m_15ep_repro", "`MZNet-M (Repro Deterministic Loader Anchor, seed=2026/data_seed=2026)` — `exp39_mznet_m_repro_15ep`"),
        ("pmrnet_v75_repro_15ep", "`PMRNet-v7.5 (Repro Unbounded-LKA Control, init_sha256=75d9bb92...)` — `exp40_v75_repro_15ep`"),
        ("pmrnet_v76_g12_15ep", "`PMRNet-v7.6-g12 (Repro Bounded-LKA g=12, init_sha256=75d9bb92...)` — `exp42_v76_g12_15ep`"),
        ("mznet_s_15ep_repro", "`MZNet-S (Official Repro Deterministic Loader, 7.46M / 0.596T)` — `exp43_mznet_s_repro_15ep`"),
        ("mznet_m_ffsc_cola_15ep", "`MZNet-M + FactorizedFFSC + COLA-LSAN (Plug-and-Play Repro)` — `exp44_mznet_m_ffsc_cola_15ep`"),
    ]
    lines += [
        "",
        "## 3. Gate Queue (15-Ep Standardized Protocol)",
        "",
    ]
    for cid, desc in queue:
        mark = "x" if cid in done_ids else " "
        lines.append(f"- [{mark}] {desc}")
    lines.append("")

    md_path = LEADERBOARD_DIR / "LEADERBOARD.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def seed_existing_exp18_cards():
    exp18_p = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp18_v7_vs_mzm_15ep/shootout_v7_15ep_summary.json")
    data = json.loads(exp18_p.read_text(encoding="utf-8"))

    def _pick_grid(key: str) -> dict:
        return {fn: vals[key] for fn, vals in data["grid_forensic_5img"].items()}

    save_card(
        {
            "id": "mznet_m_15ep",
            "name": "MZNet-M (Official)",
            "status": "completed",
            "exp_dir": "experiments/exp18_v7_vs_mzm_15ep",
            "ckpt": "outputs/shootout_v7_15ep/mznet_m_15ep.pth",
            "hardware": {
                "params_M": 12.612,
                "macs_4k_T": 0.735,
                "infer_4k_ms": 704,
                "vram_4k_GB": 9.27,
                "train_wall_s": data["mznet_m_15ep"]["train_wall_s"],
                "onnx_fp16": "Unsupported (cumsum/custom LN)",
            },
            "val50_4k": data["mznet_m_15ep"]["final_eval"],
            "scale_consistency_sub20": {"c768": 22.2414, "f_at_c": 22.5044, "full": 20.9031},
            "grid_forensic_5img": _pick_grid("mznet_m_15ep"),
            "stripe_probe_18mp": {
                "ui_02_02": data["stripe_probe"]["ui_02_02_native18mp"]["mznet_m_15ep"],
                "game_02_02": data["stripe_probe"]["game_02_02_native18mp"]["mznet_m_15ep"],
            },
            "stripe_probe_1920p": {
                "ui_02_02": data["stripe_probe"]["ui_02_02_1920p"]["mznet_m_15ep"],
                "game_02_02": data["stripe_probe"]["game_02_02_1920p"]["mznet_m_15ep"],
            },
            "final_train_loss": data["mznet_m_15ep"]["ep_logs"][-1]["loss"],
        }
    )

    save_card(
        {
            "id": "pmrnet_v7_15ep",
            "name": "PMRNet-v7 (Global Gates)",
            "status": "completed",
            "exp_dir": "experiments/exp18_v7_vs_mzm_15ep",
            "ckpt": "outputs/shootout_v7_15ep/pmrnet_v7_15ep.pth",
            "hardware": {
                "params_M": 18.164,
                "macs_4k_T": 0.869,
                "infer_4k_ms": 624,
                "vram_4k_GB": 4.68,
                "train_wall_s": data["pmrnet_v7_15ep"]["train_wall_s"],
                "onnx_fp16": "35.23 MB (28 ops, 0 Tanh)",
            },
            "val50_4k": data["pmrnet_v7_15ep"]["final_eval"],
            "scale_consistency_sub20": {"c768": 22.4501, "f_at_c": 22.6291, "full": 20.8278},
            "grid_forensic_5img": _pick_grid("pmrnet_v7_15ep"),
            "stripe_probe_18mp": {
                "ui_02_02": data["stripe_probe"]["ui_02_02_native18mp"]["pmrnet_v7_15ep"],
                "game_02_02": data["stripe_probe"]["game_02_02_native18mp"]["pmrnet_v7_15ep"],
            },
            "stripe_probe_1920p": {
                "ui_02_02": data["stripe_probe"]["ui_02_02_1920p"]["pmrnet_v7_15ep"],
                "game_02_02": data["stripe_probe"]["game_02_02_1920p"]["pmrnet_v7_15ep"],
            },
            "final_train_loss": data["pmrnet_v7_15ep"]["ep_logs"][-1]["loss"],
        }
    )
    print(f"Seeded MZNet-M & PMRNet-v7 cards -> {LEADERBOARD_DIR / 'LEADERBOARD.md'}")


if __name__ == "__main__":
    seed_existing_exp18_cards()
