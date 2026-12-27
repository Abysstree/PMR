"""Generate 10 Four-Way Full-Image + Bottom-Right Zoom-Inset Comparisons + ui_02_02 Band Forensic.

Compares identically-trained 15-epoch Gate checkpoints side-by-side:
    [Input] | [MZNet-M (15ep)] | [PMRNet-v7.4 (15ep)] | [PMRNet-v8.1 (15ep)]
across 10 diverse images spanning all 4 benchmarks:
  - 3 x UHDM 4K (public benchmark, with GT PSNR/SSIM overlay)
  - 3 x FHDMi 1080p (zero-shot public benchmark, with GT PSNR/SSIM overlay)
  - 2 x LCDMoiré AIM19 (zero-shot public benchmark, with GT PSNR/SSIM overlay)
  - 2 x Real-world 18MP Canon DSLR (`ui_02_02`, `game_02_02`, with wave/chroma/FFT overlay)

Also runs an exact frequency-band forensic breakdown on `ui_02_02` separating:
  - Macro/Mid Crisscross Moiré (period 12-100 px) vs Fine Subpixel Fabric Grid (period 2-6 px)
and prints v8.1's exact PSNR on v7's 6 broad-flat 4K outliers (`0440/0080/0260/0200/0280/0430`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.eval_lcdmoire import discover_fhdmi_val, discover_lcdmoire_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr  # noqa: E402
from pmr_net.model_v7 import build_pmrnet_v74  # noqa: E402
from pmr_net.model_v8 import build_pmrnet_v81  # noqa: E402
from pmr_net.shootout_v7_15ep import (  # noqa: E402
    OUT_DIR,
    REF_CACHE_DIR,
    build_official_mznet_m,
    infer_tiled_pad32,
    run_pad32,
)
from pmr_net.stripe_probe import CLEAN_ROIS, measure_roi_moire  # noqa: E402
from pmr_net.train_g4_sota import _ensure_esdnet_refs  # noqa: E402

SAVE_DIR = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp26_10img_4way_visual_audit")


def _load_font(size: int):
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(fp).is_file():
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


def _render_panel_with_inset(
    rgb_u8: np.ndarray,
    title: str,
    roi_frac: tuple[float, float, float, float],
    panel_w: int = 760,
    inset_frac: float = 0.44,
) -> Image.Image:
    """Render full-view panel with red ROI box in center/region and 1:1 zoomed inset in bottom-right."""
    h, w = rgb_u8.shape[:2]
    im = Image.fromarray(rgb_u8)
    scale = panel_w / float(w)
    panel_h = max(320, int(round(h * scale)))
    full_im = im.resize((panel_w, panel_h), Image.Resampling.LANCZOS)

    # Extract native ROI crop from original resolution
    cx, cy, rw, rh = roi_frac
    x0 = max(0, int(round((cx - rw / 2.0) * w)))
    y0 = max(0, int(round((cy - rh / 2.0) * h)))
    x1 = min(w, max(x0 + 64, int(round((cx + rw / 2.0) * w))))
    y1 = min(h, max(y0 + 64, int(round((cy + rh / 2.0) * h))))
    crop = im.crop((x0, y0, x1, y1))

    # Inset size at bottom-right
    ins_w = int(round(panel_w * inset_frac))
    ins_h = int(round(ins_w * (y1 - y0) / max(1, (x1 - x0))))
    ins_h = min(ins_h, int(round(panel_h * 0.50)))
    ins_w = int(round(ins_h * (x1 - x0) / max(1, (y1 - y0))))
    inset = crop.resize((ins_w, ins_h), Image.Resampling.NEAREST if (x1 - x0) < ins_w else Image.Resampling.LANCZOS)

    hdr_h = 44
    canvas = Image.new("RGB", (panel_w, panel_h + hdr_h), (18, 20, 28))
    canvas.paste(full_im, (0, hdr_h))

    draw = ImageDraw.Draw(canvas)
    font = _load_font(20)
    draw.text((12, 10), title, fill=(242, 246, 255), font=font)

    # Draw dashed-style double red box on full view
    bx0 = int(round(x0 * scale))
    by0 = hdr_h + int(round(y0 * scale))
    bx1 = int(round(x1 * scale))
    by1 = hdr_h + int(round(y1 * scale))
    draw.rectangle([bx0, by0, bx1, by1], outline=(235, 52, 52), width=3)

    # Paste zoomed inset at bottom-right with crisp border
    pad = 8
    ix0 = panel_w - ins_w - pad
    iy0 = hdr_h + panel_h - ins_h - pad
    draw.rectangle([ix0 - 3, iy0 - 3, ix0 + ins_w + 3, iy0 + ins_h + 3], fill=(235, 52, 52))
    canvas.paste(inset, (ix0, iy0))

    # Connector line from ROI corner to inset corner
    draw.line([(bx1, by1), (ix0, iy0)], fill=(235, 52, 52), width=2)
    return canvas


def _save_4way_grid(panels: list[Image.Image], out_path: Path):
    """Arrange 4 panels in a super-readable 2x2 high-res grid (1532px wide -> crystal clear!)."""
    w, h = panels[0].size
    gap = 12
    grid = Image.new("RGB", (w * 2 + gap, h * 2 + gap), (10, 12, 18))
    grid.paste(panels[0], (0, 0))
    grid.paste(panels[1], (w + gap, 0))
    grid.paste(panels[2], (0, h + gap))
    grid.paste(panels[3], (w + gap, h + gap))
    grid.save(out_path, quality=95)


def _band_energy_forensic(rgb_u8: np.ndarray, roi_norm: tuple[float, float, float, float]) -> dict:
    """Decompose ROI luminance into 3 exact physical spatial-period bands via 2D FFT! (roi_norm=(y0,y1,x0,x1))"""
    h, w = rgb_u8.shape[:2]
    y0, y1, x0, x1 = int(roi_norm[0] * h), int(roi_norm[1] * h), int(roi_norm[2] * w), int(roi_norm[3] * w)
    patch = rgb_u8[y0:y1, x0:x1].astype(np.float32)
    y = 0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]
    y = y - y.mean()
    ph, pw = y.shape
    win = np.outer(np.hanning(ph), np.hanning(pw)).astype(np.float32)
    F2 = np.fft.fftshift(np.fft.fft2(y * win))
    mag = np.abs(F2)
    power = mag * mag
    fy = np.fft.fftshift(np.fft.fftfreq(ph))
    fx = np.fft.fftshift(np.fft.fftfreq(pw))
    FX, FY = np.meshgrid(fx, fy)
    fr = np.sqrt(FX * FX + FY * FY)  # cycles per pixel; period = 1 / fr

    # Band 1: Macro/Mid Crisscross Moiré (period 12..100 px -> fr in [0.01, 0.0833])
    m_macro = (fr >= 0.01) & (fr <= 1.0 / 12.0)
    # Band 2: Mid-High Stripe (period 5..12 px -> fr in (0.0833, 0.20])
    m_mid = (fr > 1.0 / 12.0) & (fr <= 0.20)
    # Band 3: Fine 1-px Subpixel "Fabric Weave" Grid (period 2..5 px -> fr > 0.20)
    m_grid = fr > 0.20

    norm = float(ph * pw * np.mean(win * win))
    def _band_rms(mask):
        return round(float(np.sqrt(power[mask].sum() / (norm * ph * pw))), 3)

    def _band_peak_ratio(mask):
        vals = mag[mask]
        return round(float(vals.max() / (np.median(vals) + 1e-6)), 2)

    # Also build band-isolated visual of Macro Crisscross (period 12..100 px) amplified 8x!
    F_macro = F2 * m_macro
    macro_img = np.real(np.fft.ifft2(np.fft.ifftshift(F_macro)))
    # Build Fine Fabric Grid (period 2..5 px) amplified 8x!
    F_grid = F2 * m_grid
    grid_img = np.real(np.fft.ifft2(np.fft.ifftshift(F_grid)))

    return {
        "macro_12_100px_rms": _band_rms(m_macro),
        "macro_12_100px_peak": _band_peak_ratio(m_macro),
        "mid_5_12px_rms": _band_rms(m_mid),
        "mid_5_12px_peak": _band_peak_ratio(m_mid),
        "fine_grid_2_5px_rms": _band_rms(m_grid),
        "fine_grid_2_5px_peak": _band_peak_ratio(m_grid),
        "macro_vis": np.clip(128.0 + macro_img * 8.0, 0, 255).astype(np.uint8),
        "grid_vis": np.clip(128.0 + grid_img * 8.0, 0, 255).astype(np.uint8),
    }


def _to_u8(t: torch.Tensor) -> np.ndarray:
    return (t[0].permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)


def main():
    device = torch.device("cuda")
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    ssim_fn = OfficialUHDMSSIM().to(device)

    mzm = build_official_mznet_m().to(device).eval()
    mzm.load_state_dict(torch.load(str(OUT_DIR / "mznet_m_15ep.pth"), map_location=device, weights_only=False)["ema"])

    ck74 = torch.load(str(OUT_DIR / "pmrnet_v74_15ep.pth"), map_location="cpu", weights_only=False)
    v74 = build_pmrnet_v74(**ck74.get("model_cfg", {})).to(device).eval()
    v74.load_state_dict(ck74["ema"])

    ck81 = torch.load(str(OUT_DIR / "pmrnet_v81_15ep.pth"), map_location="cpu", weights_only=False)
    v81 = build_pmrnet_v81(**ck81.get("model_cfg", {})).to(device).eval()
    v81.load_state_dict(ck81["ema"])

    all_uhdm = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))
    val50 = all_uhdm[::10][:50]

    # 0. Exact v8.1 check on the 6 broad-flat 4K outliers (for fair comparison with v7.2/v7.3/v7.4!)
    outlier_cmp = {}
    with torch.inference_mode():
        for idx in (44, 8, 26, 20, 28, 43):
            mp, gp = val50[idx]
            x = torch.from_numpy(np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            outlier_cmp[mp.name] = {
                "mzm": round(_official_psnr(run_pad32(mzm, x, True), g), 3),
                "v74": round(_official_psnr(run_pad32(v74, x, False), g), 3),
                "v81": round(_official_psnr(run_pad32(v81, x, False), g), 3),
            }
    print("[Outlier 6-Image Check]", json.dumps(outlier_cmp, indent=2), flush=True)

    # Pick 3 FHDMi & 2 LCDMoiré pairs with strong visible moiré (lowest input PSNR vs GT -> strongest moiré!)
    fhdmi_pairs = discover_fhdmi_val(Path("/home/abyss/datasets/fhdmi_data/extracted"), n_val=200)
    fhdmi_scored = []
    for i in range(0, len(fhdmi_pairs), 5):
        mp, gp = fhdmi_pairs[i]
        a = np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0
        b = np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0
        mse = float(np.mean((a - b) ** 2))
        fhdmi_scored.append((mse, mp, gp))
    fhdmi_scored.sort(key=lambda t: t[0], reverse=True)
    # Pick 3 diverse high-moiré FHDMi scenes (ranks 2, 8, 16 to avoid pure blown-out glare)
    sel_fhdmi = [(fhdmi_scored[k][1], fhdmi_scored[k][2]) for k in (2, 8, 16)]

    lcd_pairs = discover_lcdmoire_pairs(Path("/home/abyss/datasets/lcdmoire"))
    lcd_scored = []
    for mp, gp in lcd_pairs:
        a = np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0
        b = np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0
        mse = float(np.mean((a - b) ** 2))
        lcd_scored.append((mse, mp, gp))
    lcd_scored.sort(key=lambda t: t[0], reverse=True)
    sel_lcd = [(lcd_scored[k][1], lcd_scored[k][2]) for k in (3, 12)]

    # Build 8 paired public-benchmark 4-way comparisons (3 UHDM + 3 FHDMi + 2 LCDMoiré)
    public_jobs = [
        ("01_uhdm4k_0080", val50[8][0], val50[8][1], (0.50, 0.62, 0.16, 0.16), "UHDM 4K 0080"),
        ("02_uhdm4k_0030", val50[3][0], val50[3][1], (0.50, 0.50, 0.16, 0.16), "UHDM 4K 0030"),
        ("03_uhdm4k_0440", val50[44][0], val50[44][1], (0.50, 0.50, 0.18, 0.18), "UHDM 4K 0440"),
        ("04_fhdmi_a", sel_fhdmi[0][0], sel_fhdmi[0][1], (0.50, 0.50, 0.22, 0.22), f"FHDMi {sel_fhdmi[0][0].stem}"),
        ("05_fhdmi_b", sel_fhdmi[1][0], sel_fhdmi[1][1], (0.50, 0.50, 0.22, 0.22), f"FHDMi {sel_fhdmi[1][0].stem}"),
        ("06_fhdmi_c", sel_fhdmi[2][0], sel_fhdmi[2][1], (0.50, 0.50, 0.22, 0.22), f"FHDMi {sel_fhdmi[2][0].stem}"),
        ("07_lcdmoire_a", sel_lcd[0][0], sel_lcd[0][1], (0.50, 0.50, 0.25, 0.25), f"LCDMoire {sel_lcd[0][0].stem}"),
        ("08_lcdmoire_b", sel_lcd[1][0], sel_lcd[1][1], (0.50, 0.50, 0.25, 0.25), f"LCDMoire {sel_lcd[1][0].stem}"),
    ]

    report = {"outliers_6": outlier_cmp, "public_8": {}, "dslr_2": {}}
    with torch.inference_mode():
        for tag, mp, gp, roi, label in public_jobs:
            x_u8 = np.asarray(Image.open(mp).convert("RGB"), dtype=np.uint8)
            g_u8 = np.asarray(Image.open(gp).convert("RGB"), dtype=np.uint8)
            x = torch.from_numpy(x_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(g_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)

            ym = run_pad32(mzm, x, True)
            y74 = run_pad32(v74, x, False)
            y81 = run_pad32(v81, x, False)

            in_p = _official_psnr(x, g)
            m_p, m_s = _official_psnr(ym, g), float(ssim_fn(ym, g).item())
            p74, s74 = _official_psnr(y74, g), float(ssim_fn(y74, g).item())
            p81, s81 = _official_psnr(y81, g), float(ssim_fn(y81, g).item())

            report["public_8"][tag] = {
                "file": mp.name,
                "input_psnr": round(in_p, 2),
                "mznet_m": {"psnr": round(m_p, 2), "ssim": round(m_s, 4)},
                "v74": {"psnr": round(p74, 2), "ssim": round(s74, 4)},
                "v81": {"psnr": round(p81, 2), "ssim": round(s81, 4)},
            }
            panels = [
                _render_panel_with_inset(x_u8, f"Input | {label} ({in_p:.2f} dB)", roi),
                _render_panel_with_inset(_to_u8(ym), f"MZNet-M (15ep) | {m_p:.2f} dB / SSIM {m_s:.3f}", roi),
                _render_panel_with_inset(_to_u8(y74), f"PMRNet-v7.4 (15ep) | {p74:.2f} dB / SSIM {s74:.3f}", roi),
                _render_panel_with_inset(_to_u8(y81), f"PMRNet-v8.1 (15ep) | {p81:.2f} dB / SSIM {s81:.3f}", roi),
            ]
            _save_4way_grid(panels, SAVE_DIR / f"{tag}_4way.jpg")
            print(f"  Saved {tag}_4way.jpg | MZM={m_p:.2f} | v7.4={p74:.2f} | v8.1={p81:.2f}", flush=True)

    # 9 & 10: Real-world 18MP Canon DSLR (`ui_02_02` and `game_02_02`) full view + center/face ROI inset + ui_02_02 Band Forensic!
    refs = _ensure_esdnet_refs(REF_CACHE_DIR, device)
    dslr_jobs = [
        ("09_dslr18mp_ui_02_02", "ui_02_02", (0.76, 0.34, 0.14, 0.14), "Canon 18MP ui_02_02"),
        ("10_dslr18mp_game_02_02", "game_02_02", (0.50, 0.44, 0.14, 0.14), "Canon 18MP game_02_02"),
    ]
    for tag, nm, roi, label in dslr_jobs:
        raw = refs[nm]["raw_18mp"]
        ym = infer_tiled_pad32(mzm, True, raw, device)
        y74 = infer_tiled_pad32(v74, False, raw, device)
        y81 = infer_tiled_pad32(v81, False, raw, device)

        roi_key = "ui_02_02_red" if nm == "ui_02_02" else "game_02_02_bg"
        pm = measure_roi_moire(ym, CLEAN_ROIS[roi_key])
        p74 = measure_roi_moire(y74, CLEAN_ROIS[roi_key])
        p81 = measure_roi_moire(y81, CLEAN_ROIS[roi_key])
        report["dslr_2"][tag] = {"mznet_m": pm, "v74": p74, "v81": p81}

        panels = [
            _render_panel_with_inset(raw, f"Input | {label}", roi),
            _render_panel_with_inset(ym, f"MZNet-M | wave={pm['wave_rms']:.2f} chr={pm['chroma_rms']:.2f} FFT={pm['fft_peak_ratio']:.0f}", roi),
            _render_panel_with_inset(y74, f"PMRNet-v7.4 | wave={p74['wave_rms']:.2f} chr={p74['chroma_rms']:.2f} FFT={p74['fft_peak_ratio']:.0f}", roi),
            _render_panel_with_inset(y81, f"PMRNet-v8.1 | wave={p81['wave_rms']:.2f} chr={p81['chroma_rms']:.2f} FFT={p81['fft_peak_ratio']:.0f}", roi),
        ]
        _save_4way_grid(panels, SAVE_DIR / f"{tag}_4way.jpg")
        print(f"  Saved {tag}_4way.jpg", flush=True)

        if nm == "ui_02_02":
            # Exact physical frequency-band breakdown on ui_02_02 pure-red background ROI!
            roi_bg = CLEAN_ROIS["ui_02_02_red"]
            b_in = _band_energy_forensic(raw, roi_bg)
            b_m = _band_energy_forensic(ym, roi_bg)
            b_74 = _band_energy_forensic(y74, roi_bg)
            b_81 = _band_energy_forensic(y81, roi_bg)
            report["ui_02_02_band_forensic"] = {
                k: {m: v for m, v in d.items() if not m.endswith("_vis")}
                for k, d in (("input", b_in), ("mznet_m", b_m), ("v74", b_74), ("v81", b_81))
            }
            print("[ui_02_02 Band Forensic]", json.dumps(report["ui_02_02_band_forensic"], indent=2), flush=True)

            # Build visual comparison of (Top row: 8x Amplified Macro Crisscross 12-100px; Bottom row: 8x Fine Fabric Grid 2-5px)
            font = _load_font(18)
            cols = [
                ("Input", b_in),
                ("MZNet-M (15ep)", b_m),
                ("PMRNet-v7.4 (15ep)", b_74),
                ("PMRNet-v8.1 (15ep)", b_81),
            ]
            cw, ch = 360, 360
            hdr = 38
            vis = Image.new("RGB", (cw * 4 + 24, (ch + hdr) * 2 + 12), (16, 18, 24))
            dr = ImageDraw.Draw(vis)
            for ci, (cname, bd) in enumerate(cols):
                xoff = ci * (cw + 8)
                im_m = Image.fromarray(bd["macro_vis"]).convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
                im_g = Image.fromarray(bd["grid_vis"]).convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
                dr.text((xoff + 8, 8), f"{cname} | Macro 12-100px={bd['macro_12_100px_rms']}", fill=(255, 220, 120), font=font)
                vis.paste(im_m, (xoff, hdr))
                y2 = hdr + ch + 12
                dr.text((xoff + 8, y2 + 8), f"{cname} | Grid 2-5px={bd['fine_grid_2_5px_rms']}", fill=(140, 220, 255), font=font)
                vis.paste(im_g, (xoff, y2 + hdr))
            vis.save(SAVE_DIR / "ui_02_02_band_forensic_8x.jpg", quality=95)

    (SAVE_DIR / "audit_10img_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"DONE -> {SAVE_DIR}", flush=True)


if __name__ == "__main__":
    main()
