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


def rebuild_leaderboard() -> Path:
    CARDS_DIR.mkdir(parents=True, exist_ok=True)
    cards = []
    for f in sorted(CARDS_DIR.glob("*.json")):
        cards.append(json.loads(f.read_text(encoding="utf-8")))
    cards.sort(key=lambda c: c.get("val50_4k", {}).get("psnr", -1.0), reverse=True)

    lines = [
        "# 15-Epoch Standardized Gate Leaderboard (UHDM 4K)",
        "",
        "> **Fixed Gate Protocol**: `15 epochs (33,750 steps, BS=2, Seed=2026)` · `768x768` official UHDM (no rot90/flip) · Official `1.0*(L1 + VGG224_relu3_3)` on `(out1, out2, out3)` · `Adam(4e-4 -> 1e-5 Cosine, betas=(0.9, 0.9), wd=0, warmup=300, clip=5.0)` · `EMA 0.998`.",
        "> **Long-Run Rule**: Kept strictly separate from the 15-ep gate; only architectures passing the gate advance to long training with fixed milestones at **Ep 30 / 60 / 100**.",
        "",
        "## 1. Main Comparison Table (Sorted by Val50-4K PSNR)",
        "",
        "| Model | Params (M) | 4K MACs (T) | 4K fp32 ms / VRAM | ONNX FP16 | **Val50 PSNR ↑** | **SSIM ↑** | **LPIPS ↓** | `ui@18MP` chroma / FFT ↓ | `game@18MP` chroma / FFT ↓ | Card |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for c in cards:
        v = c["val50_4k"]
        hw = c["hardware"]
        sp = c["stripe_probe_18mp"]
        u18 = sp["ui_02_02"]
        g18 = sp["game_02_02"]
        lines.append(
            f"| **{c['name']}** | {hw['params_M']:.2f} | {hw['macs_4k_T']:.3f} | "
            f"{hw['infer_4k_ms']} ms / {hw['vram_4k_GB']} GB | {hw['onnx_fp16']} | "
            f"**{v['psnr']:.3f} dB** | {v['ssim']:.4f} | {v['lpips']:.4f} | "
            f"{u18['chroma_rms']:.3f} / {u18['fft_peak_ratio']:.1f} | "
            f"{g18['chroma_rms']:.3f} / {g18['fft_peak_ratio']:.1f} | "
            f"[{c['id']}.json](cards/{c['id']}.json) |"
        )

    lines += [
        "",
        "## 2. 5-Image Extreme Subpixel-Grid Forensic Table (`PSNR / SSIM / dx`)",
        "",
        "| Model | `0030` (`dx_in=0.183`) | `0070` (`dx_in=0.270`) | `0080` (`dx_in=0.253`) | `0110` (`dx_in=0.112`) | `0120` (`dx_in=0.023`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in cards:
        gf = c["grid_forensic_5img"]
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
    ]
    lines += [
        "",
        "## 3. Backfill Queue (15-Ep Gate)",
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
