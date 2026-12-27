"""Unbiased pure-background 2D FFT periodic stripe-peak & chroma-wave probe.

Evaluates strictly on verified text-free, edge-free background ROIs of our two hardest
wide-stripe real-world captures (`ui_02_02` 45-deg red waves, `game_02_02` vertical rainbow waves)
so stripe suppression is measured objectively alongside UHDM 4K PSNR/SSIM.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

# Normalized (y0, y1, x0, x1) ROIs strictly inside smooth uniform regions (ZERO text/edges!)
CLEAN_ROIS: dict[str, tuple[float, float, float, float]] = {
    # Right-side uniform red gradient right of lyrics on ui_02_02
    "ui_02_02_red": (0.24, 0.68, 0.72, 0.88),
    # Upper-left uniform dark-blue background above Erlang Shen's shoulder on game_02_02
    "game_02_02_bg": (0.14, 0.42, 0.05, 0.20),
}


def measure_roi_moire(rgb_u8: np.ndarray, roi_norm: tuple[float, float, float, float]) -> dict[str, float]:
    h, w = rgb_u8.shape[:2]
    y0, y1 = int(round(h * roi_norm[0])), int(round(h * roi_norm[1]))
    x0, x1 = int(round(w * roi_norm[2])), int(round(w * roi_norm[3]))
    patch = rgb_u8[y0:y1, x0:x1].astype(np.float32)

    # 1. Remove ultra-low illumination gradient (sigma = 12% of patch min dim)
    sig = max(9.0, min(patch.shape[0], patch.shape[1]) * 0.14)
    hp = patch - cv2.GaussianBlur(patch, (0, 0), sig)
    wave_rms = float(np.sqrt(np.mean(hp**2)))

    # 2. Chroma-specific (a*, b* / Cr, Cb) wave RMS (catches orange/cyan & red/green rainbow waves)
    ycrcb = cv2.cvtColor(rgb_u8[y0:y1, x0:x1], cv2.COLOR_RGB2YCrCb).astype(np.float32)
    cr_hp = ycrcb[:, :, 1] - cv2.GaussianBlur(ycrcb[:, :, 1], (0, 0), sig)
    cb_hp = ycrcb[:, :, 2] - cv2.GaussianBlur(ycrcb[:, :, 2], (0, 0), sig)
    chroma_rms = float(np.sqrt(0.5 * (np.mean(cr_hp**2) + np.mean(cb_hp**2))))

    # 3. 2D Hann-windowed FFT periodic peak-to-median ratio in stripe band (period 8..160 px at native scale)
    gray = hp.mean(axis=2)
    ph, pw = gray.shape
    win = np.outer(np.hanning(ph), np.hanning(pw)).astype(np.float32)
    mag = np.abs(np.fft.fftshift(np.fft.fft2(gray * win)))
    cy, cx = ph // 2, pw // 2
    yy, xx = np.ogrid[:ph, :pw]
    dist = np.hypot((yy - cy) / max(ph, 1), (xx - cx) / max(pw, 1))
    # Normalized spatial frequency in cycles/pixel -> period = 1/f_px
    # Convert to radius in cycles per min(ph,pw): target periods between 6px and min(ph,pw)/3
    r_px = np.hypot(yy - cy, xx - cx)
    r_lo = max(3.0, min(ph, pw) / 180.0)
    r_hi = min(ph, pw) / 5.0
    band = (r_px >= r_lo) & (r_px <= r_hi)
    band_vals = mag[band]
    med = float(np.median(band_vals)) + 1e-6
    p999 = float(np.percentile(band_vals, 99.95))
    fft_peak_ratio = p999 / med

    return {
        "wave_rms": round(wave_rms, 3),
        "chroma_rms": round(chroma_rms, 3),
        "fft_peak_ratio": round(fft_peak_ratio, 2),
    }


def measure_roi_bands(rgb_u8: np.ndarray, roi_norm: tuple[float, float, float, float]) -> dict[str, float]:
    """Frequency-band decomposed moiré probe separating Macro Crisscross (12-100px) from Fabric/Grid (2-12px)."""
    base = measure_roi_moire(rgb_u8, roi_norm)
    h, w = rgb_u8.shape[:2]
    y0, y1 = int(round(h * roi_norm[0])), int(round(h * roi_norm[1]))
    x0, x1 = int(round(w * roi_norm[2])), int(round(w * roi_norm[3]))
    patch = rgb_u8[y0:y1, x0:x1].astype(np.float32)
    y = 0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]
    y = y - y.mean()
    ph, pw = y.shape
    win = np.outer(np.hanning(ph), np.hanning(pw)).astype(np.float32)
    mag = np.abs(np.fft.fftshift(np.fft.fft2(y * win)))
    power = mag * mag
    fy = np.fft.fftshift(np.fft.fftfreq(ph))
    fx = np.fft.fftshift(np.fft.fftfreq(pw))
    FX, FY = np.meshgrid(fx, fy)
    fr = np.sqrt(FX * FX + FY * FY)
    norm = float(ph * pw * np.mean(win * win))

    m_macro = (fr >= 0.01) & (fr <= 1.0 / 12.0)
    m_mid = (fr > 1.0 / 12.0) & (fr <= 0.20)
    m_fine = fr > 0.20

    def _rms(mask):
        return round(float(np.sqrt(power[mask].sum() / (norm * ph * pw))), 3)

    def _peak(mask):
        vals = mag[mask]
        return round(float(vals.max() / (np.median(vals) + 1e-6)), 2)

    return {
        **base,
        "macro_12_100px_rms": _rms(m_macro),
        "macro_12_100px_peak": _peak(m_macro),
        "mid_5_12px_rms": _rms(m_mid),
        "fine_2_5px_rms": _rms(m_fine),
    }


def load_rgb(p: Path) -> np.ndarray:
    with Image.open(p) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)


if __name__ == "__main__":
    # Calibration check: Input vs ESDNet-Base (150ep) vs PMRNet-v5.1 Ep20
    base = Path("/mnt/d/abyss/Projects/PMoireR")
    checks = [
        (
            "ui_02_02_red",
            {
                "Input": base / "photos/paired/moire/ui_02_02.jpg",
                "ESDNet-150ep": base / "experiments/exp07_id_pmrnet_stage4/singles/ui_02_02_baseline_esdnet.jpg",
                "v5.1-Ep20": base / "experiments/exp09_pmrnet_v5/v51_ep20_preview/singles/ui_02_02_v51_ep20_restored.jpg",
            },
        ),
        (
            "game_02_02_bg",
            {
                "Input": base / "photos/paired/moire/game_02_02.jpg",
                "v5.1-Ep20": base / "experiments/exp09_pmrnet_v5/v51_ep20_preview/singles/game_02_02_v51_ep20_restored.jpg",
            },
        ),
    ]
    for roi_key, paths in checks:
        print(f"=== ROI: {roi_key} ===")
        for label, p in paths.items():
            if not p.is_file():
                continue
            m = measure_roi_moire(load_rgb(p), CLEAN_ROIS[roi_key])
            print(f"  {label:14s}: wave_rms={m['wave_rms']:6.3f} | chroma_rms={m['chroma_rms']:6.3f} | fft_peak_ratio={m['fft_peak_ratio']:6.2f}")
