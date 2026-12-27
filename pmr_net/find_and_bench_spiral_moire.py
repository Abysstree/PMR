"""Scan UHDM (500), FHDMi (200), and LCDMoiré (100) for Extreme Irregular/Spiral Rainbow Moiré & Stress-Test.

Phase 1 (`--scan-only`):
  Computes exact curved rainbow-ring score on `R = moire - gt` (YCrCb Cr/Cb mid-macro bandpass
  weighted by 2D FFT angular entropy -> specifically isolates concentric/spiral/irregular rainbow
  rings rather than flat exposure shift or straight 1-px grid!), saves 3x4 contact sheets of the
  top 12 candidates per dataset for human/agent visual verification.

Phase 2 (`--eval-list <json>`):
  Runs `MZNet-M (15ep)`, `PMRNet-v7.4 (15ep)`, `PMRNet-v8.1 (15ep)` (and `MZNet-M Official 700ep`
  in summary JSON) on the verified extreme curved/spiral rainbow scenes and builds full-image +
  bottom-right zoomed-inset 4-way grids with exact GT PSNR / SSIM / rainbow-chroma residual!
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from pmr_net.bench_mznet import load_mznet_model  # noqa: E402
from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.eval_lcdmoire import discover_fhdmi_val, discover_lcdmoire_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr  # noqa: E402
from pmr_net.make_10img_4way_audit import _load_font, _render_panel_with_inset, _save_4way_grid, _to_u8  # noqa: E402
from pmr_net.model_v7 import build_pmrnet_v74  # noqa: E402
from pmr_net.model_v8 import build_pmrnet_v81  # noqa: E402
from pmr_net.shootout_v7_15ep import OUT_DIR, build_official_mznet_m, run_pad32  # noqa: E402

SAVE_DIR = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp28_public_spiral_rainbow_stress")


def _spiral_rainbow_score(mp: Path, gp: Path, neutral_only: bool = False) -> tuple[float, float, float]:
    """Return (spiral_score, rainbow_chroma_rms, angular_entropy) on 384px resized residual."""
    im_m = np.asarray(Image.open(mp).convert("RGB").resize((384, 256), Image.Resampling.BILINEAR), dtype=np.uint8)
    im_g = np.asarray(Image.open(gp).convert("RGB").resize((384, 256), Image.Resampling.BILINEAR), dtype=np.uint8)
    ym = cv2.cvtColor(im_m, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    yg = cv2.cvtColor(im_g, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    d_cr = ym[:, :, 1] - yg[:, :, 1]
    d_cb = ym[:, :, 2] - yg[:, :, 2]

    # Bandpass Cr/Cb residual: remove global WB shift (sigma=32) & tiny pixel noise (sigma=1.5)
    bp_cr = cv2.GaussianBlur(d_cr, (0, 0), 1.5) - cv2.GaussianBlur(d_cr, (0, 0), 32.0)
    bp_cb = cv2.GaussianBlur(d_cb, (0, 0), 1.5) - cv2.GaussianBlur(d_cb, (0, 0), 32.0)
    if neutral_only:
        # Weight ONLY low-saturation, smooth GT areas (rejects red roses, parrots, high-freq edge misalignment!)
        gt_sat = np.hypot(yg[:, :, 1] - 128.0, yg[:, :, 2] - 128.0)
        gx = cv2.Sobel(yg[:, :, 0], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(yg[:, :, 0], cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)
        mask = ((gt_sat < 28.0) & (grad < 25.0)).astype(np.float32)
        cov = float(mask.mean())
        if cov < 0.12:
            return 0.0, 0.0, 0.0
        bp_cr = bp_cr * mask
        bp_cb = bp_cb * mask
        rainbow_rms = float(np.sqrt(0.5 * (np.sum(bp_cr**2) + np.sum(bp_cb**2)) / (mask.sum() + 1e-6)))
        # Bonus for wide spatial coverage of curved rainbow rings across the image
        rainbow_rms *= min(1.0, cov / 0.30)
    else:
        rainbow_rms = float(np.sqrt(0.5 * (np.mean(bp_cr**2) + np.mean(bp_cb**2))))

    # Measure 2D FFT angular entropy in curved-ring frequency annulus (period 6..80 px at 384w)
    win = np.outer(np.hanning(256), np.hanning(384)).astype(np.float32)
    mag = np.abs(np.fft.fftshift(np.fft.fft2(bp_cr * win))) + np.abs(np.fft.fftshift(np.fft.fft2(bp_cb * win)))
    fy = np.fft.fftshift(np.fft.fftfreq(256))
    fx = np.fft.fftshift(np.fft.fftfreq(384))
    FX, FY = np.meshgrid(fx, fy)
    fr = np.sqrt(FX * FX + FY * FY)
    ang = (np.arctan2(FY, FX) + np.pi) % np.pi  # 0..pi
    ann = (fr >= 1.0 / 80.0) & (fr <= 1.0 / 6.0)
    bins = np.histogram(ang[ann], bins=18, range=(0.0, np.pi), weights=(mag[ann] ** 2))[0]
    p = bins / (bins.sum() + 1e-8)
    ent = float(-np.sum(p * np.log(p + 1e-12)) / np.log(18.0))
    return rainbow_rms * (0.4 + 0.6 * ent), rainbow_rms, ent


def _make_contact_sheet(cands: list[tuple[float, float, float, Path, Path]], out_path: Path, title_prefix: str):
    tw, th, hdr = 360, 240, 32
    cols, rows = 4, 3
    canvas = Image.new("RGB", (tw * cols + 12 * (cols - 1), (th + hdr) * rows + 12 * (rows - 1)), (16, 18, 24))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(16)
    for i, (sc, rb, ent, mp, _) in enumerate(cands[:12]):
        r, c = divmod(i, cols)
        x0 = c * (tw + 12)
        y0 = r * (th + hdr + 12)
        im = Image.open(mp).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        draw.text((x0 + 6, y0 + 6), f"#{i+1} {mp.stem} | rb={rb:.1f} ent={ent:.2f}", fill=(255, 225, 130), font=font)
        canvas.paste(im, (x0, y0 + hdr))
    canvas.save(out_path, quality=92)


def _rainbow_residual_rms(pred_u8: np.ndarray, gt_u8: np.ndarray) -> float:
    """Mid-macro rainbow chroma error (Cr/Cb bandpass) between restored image and clean GT."""
    h, w = pred_u8.shape[:2]
    scale = max(1.0, w / 512.0)
    yp = cv2.cvtColor(pred_u8, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    yg = cv2.cvtColor(gt_u8, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    d_cr = yp[:, :, 1] - yg[:, :, 1]
    d_cb = yp[:, :, 2] - yg[:, :, 2]
    s_lo = max(1.5, 1.5 * scale)
    s_hi = max(25.0, 32.0 * scale)
    bp_cr = cv2.GaussianBlur(d_cr, (0, 0), s_lo) - cv2.GaussianBlur(d_cr, (0, 0), s_hi)
    bp_cb = cv2.GaussianBlur(d_cb, (0, 0), s_lo) - cv2.GaussianBlur(d_cb, (0, 0), s_hi)
    return round(float(np.sqrt(0.5 * (np.mean(bp_cr**2) + np.mean(bp_cb**2)))), 3)


def scan_all(neutral_only: bool = False):
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    datasets = {
        "uhdm": discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test")),
        "fhdmi": discover_fhdmi_val(Path("/home/abyss/datasets/fhdmi_data/extracted"), n_val=200),
        "lcdmoire": discover_lcdmoire_pairs(Path("/home/abyss/datasets/lcdmoire")),
    }
    prefix = "neutral_" if neutral_only else ""
    summary = {}
    for name, pairs in datasets.items():
        scored = []
        for mp, gp in pairs:
            sc, rb, ent = _spiral_rainbow_score(mp, gp, neutral_only=neutral_only)
            scored.append((sc, rb, ent, mp, gp))
        scored.sort(key=lambda t: t[0], reverse=True)
        _make_contact_sheet(scored, SAVE_DIR / f"scan_{prefix}top12_{name}.jpg", name)
        summary[name] = [
            {"rank": i + 1, "name": mp.name, "moire": str(mp), "gt": str(gp), "score": round(sc, 2), "rb": round(rb, 2), "ent": round(ent, 3)}
            for i, (sc, rb, ent, mp, gp) in enumerate(scored[:12])
        ]
        print(f"[{prefix}{name}] Top 5 curved/spiral rainbow candidates:", flush=True)
        for item in summary[name][:5]:
            print(f"  #{item['rank']:2d} {item['name']:24s} rb={item['rb']:5.2f} ent={item['ent']:.3f} score={item['score']:5.2f}", flush=True)
    (SAVE_DIR / f"scan_{prefix}candidates.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def eval_selected(items: list[dict]):
    device = torch.device("cuda")
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    ssim_fn = OfficialUHDMSSIM().to(device)

    mzm = build_official_mznet_m().to(device).eval()
    mzm.load_state_dict(torch.load(str(OUT_DIR / "mznet_m_15ep.pth"), map_location=device, weights_only=False)["ema"])

    ckpt700 = next((REPO_ROOT / "baselines" / "MZNet").rglob("MZNet_M_UHDM.pth"))
    mzm700 = load_mznet_model("UHDM_m.yml", ckpt700, device, use_tlc=False).eval()

    ck74 = torch.load(str(OUT_DIR / "pmrnet_v74_15ep.pth"), map_location="cpu", weights_only=False)
    v74 = build_pmrnet_v74(**ck74.get("model_cfg", {})).to(device).eval()
    v74.load_state_dict(ck74["ema"])

    ck81 = torch.load(str(OUT_DIR / "pmrnet_v81_15ep.pth"), map_location="cpu", weights_only=False)
    v81 = build_pmrnet_v81(**ck81.get("model_cfg", {})).to(device).eval()
    v81.load_state_dict(ck81["ema"])

    results = {}
    with torch.inference_mode():
        for it in items:
            tag = it["tag"]
            mp, gp = Path(it["moire"]), Path(it["gt"])
            roi = tuple(it["roi"])
            label = it["label"]

            x_u8 = np.asarray(Image.open(mp).convert("RGB"), dtype=np.uint8)
            g_u8 = np.asarray(Image.open(gp).convert("RGB"), dtype=np.uint8)
            x = torch.from_numpy(x_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(g_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)

            ym = run_pad32(mzm, x, True)
            ym7 = run_pad32(mzm700, x, True)
            y74 = run_pad32(v74, x, False)
            y81 = run_pad32(v81, x, False)

            u_m, u_m7, u_74, u_81 = _to_u8(ym), _to_u8(ym7), _to_u8(y74), _to_u8(y81)
            rb_in = _rainbow_residual_rms(x_u8, g_u8)

            def _stat(t, u):
                return {
                    "psnr": round(_official_psnr(t, g), 2),
                    "ssim": round(float(ssim_fn(t, g).item()), 4),
                    "rb_rms": _rainbow_residual_rms(u, g_u8),
                }

            st_m = _stat(ym, u_m)
            st_m7 = _stat(ym7, u_m7)
            st_74 = _stat(y74, u_74)
            st_81 = _stat(y81, u_81)
            results[tag] = {
                "file": mp.name,
                "input_psnr": round(_official_psnr(x, g), 2),
                "input_rb_rms": rb_in,
                "mznet_m_15ep": st_m,
                "pmrnet_v74_15ep": st_74,
                "pmrnet_v81_15ep": st_81,
                "mznet_m_700ep": st_m7,
            }
            panels = [
                _render_panel_with_inset(x_u8, f"Input | {label} (rb={rb_in:.1f})", roi),
                _render_panel_with_inset(u_m, f"MZNet-M (15ep) | {st_m['psnr']:.2f}dB SSIM {st_m['ssim']:.3f} rb={st_m['rb_rms']:.2f}", roi),
                _render_panel_with_inset(u_74, f"PMRNet-v7.4 (15ep) | {st_74['psnr']:.2f}dB SSIM {st_74['ssim']:.3f} rb={st_74['rb_rms']:.2f}", roi),
                _render_panel_with_inset(u_81, f"PMRNet-v8.1 (15ep) | {st_81['psnr']:.2f}dB SSIM {st_81['ssim']:.3f} rb={st_81['rb_rms']:.2f}", roi),
            ]
            _save_4way_grid(panels, SAVE_DIR / f"{tag}_4way.jpg")
            print(
                f"  {tag:20s} | rb_in={rb_in:5.2f} | MZM={st_m['psnr']:5.2f}/{st_m['rb_rms']:4.2f} | "
                f"v7.4={st_74['psnr']:5.2f}/{st_74['rb_rms']:4.2f} | v8.1={st_81['psnr']:5.2f}/{st_81['rb_rms']:4.2f} | "
                f"MZM700={st_m7['psnr']:5.2f}/{st_m7['rb_rms']:4.2f}",
                flush=True,
            )

    (SAVE_DIR / "spiral_stress_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"DONE -> {SAVE_DIR}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan-only", action="store_true")
    ap.add_argument("--neutral-only", action="store_true")
    ap.add_argument("--eval-json", type=Path, default=None)
    args = ap.parse_args()
    if args.scan_only:
        scan_all(neutral_only=args.neutral_only)
    elif args.eval_json:
        eval_selected(json.loads(args.eval_json.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
