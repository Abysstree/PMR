"""Stress Test on `ui_01_01.jpg` (Extreme Irregular Concentric Rainbow Moiré, 18MP Canon DSLR).

Evaluates 7 models at BOTH Native 18MP (5184x3456 tiled) AND 1920p (single-pass, zero tile seam):
  Group A (Fair 15-ep Gate 4-Way): Input | MZNet-M (15ep) | PMRNet-v7.4 (15ep) | PMRNet-v8.1 (15ep)
  Group B (Extended 4-Way)       : MZNet-M (Official 700ep) | PMRNet-v7.2 (15ep) | PMRNet-v7.3 (15ep) | PMRNet-v8.0 (15ep)

Computes exact pure-background curved-ring metrics on the text-free left-gray band (`y=0.20..0.72, x=0.13..0.27`):
  - `chroma_rms`: residual rainbow color-ring energy (Cr/Cb RMS after ultra-low illumination removal)
  - `macro_rms`:  luminance curved-ring energy (period 16..300 px)
  - `fine_rms`:   high-freq fabric/grid residual (period 2..12 px)
and saves crisp 2x2 full-image + bottom-right zoomed-inset comparisons into
`D:/abyss/Projects/PMoireR/experiments/exp27_ui01_irregular_moire/`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from pmr_net.bench_mznet import load_mznet_model  # noqa: E402
from pmr_net.make_10img_4way_audit import _render_panel_with_inset, _save_4way_grid  # noqa: E402
from pmr_net.model_v7 import build_pmrnet_v72, build_pmrnet_v73, build_pmrnet_v74  # noqa: E402
from pmr_net.model_v8 import build_pmrnet_v8, build_pmrnet_v81  # noqa: E402
from pmr_net.shootout_v7_15ep import OUT_DIR, build_official_mznet_m, infer_tiled_pad32  # noqa: E402

IMG_PATH = Path("/mnt/d/abyss/Projects/PMoireR/photos/paired/moire/ui_01_01.jpg")
SAVE_DIR = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp27_ui01_irregular_moire")

# Text-free uniform gray band left of Linkin Park Meteora album cover (pure curved rainbow rings!)
PURE_GRAY_ROI = (0.20, 0.72, 0.13, 0.27)
# Visual zoom-inset ROI covering curved rainbow rings + sharp white/pink lyrics
VISUAL_ROI = (0.66, 0.39, 0.20, 0.20)


def measure_curved_ring_moire(rgb_u8: np.ndarray) -> dict[str, float]:
    h, w = rgb_u8.shape[:2]
    y0, y1 = int(h * PURE_GRAY_ROI[0]), int(h * PURE_GRAY_ROI[1])
    x0, x1 = int(w * PURE_GRAY_ROI[2]), int(w * PURE_GRAY_ROI[3])
    patch = rgb_u8[y0:y1, x0:x1]

    # Ultra-low illumination trend (sigma = 25% of patch width) so wide curved rainbow rings are captured!
    sig = max(15.0, min(patch.shape[0], patch.shape[1]) * 0.35)
    ycrcb = cv2.cvtColor(patch, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    cr_hp = ycrcb[:, :, 1] - cv2.GaussianBlur(ycrcb[:, :, 1], (0, 0), sig)
    cb_hp = ycrcb[:, :, 2] - cv2.GaussianBlur(ycrcb[:, :, 2], (0, 0), sig)
    chroma_rms = float(np.sqrt(0.5 * (np.mean(cr_hp**2) + np.mean(cb_hp**2))))

    y = ycrcb[:, :, 0]
    y = y - y.mean()
    ph, pw = y.shape
    win = np.outer(np.hanning(ph), np.hanning(pw)).astype(np.float32)
    F2 = np.fft.fftshift(np.fft.fft2(y * win))
    power = np.abs(F2) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(ph))
    fx = np.fft.fftshift(np.fft.fftfreq(pw))
    FX, FY = np.meshgrid(fx, fy)
    fr = np.sqrt(FX * FX + FY * FY)
    norm = float(ph * pw * np.mean(win * win))

    # Scale-aware period split (at 18MP rings are ~40..300px, at 1920p ~15..120px)
    scale = w / 1920.0
    f_lo = 1.0 / (160.0 * scale)
    f_mid = 1.0 / (12.0 * scale)
    m_macro = (fr >= f_lo) & (fr <= f_mid)
    m_fine = fr > f_mid

    macro_rms = float(np.sqrt(power[m_macro].sum() / (norm * ph * pw)))
    fine_rms = float(np.sqrt(power[m_fine].sum() / (norm * ph * pw)))
    # Also check mean RGB color neutrality vs input mean (to detect overall tint/darkening!)
    mean_rgb = [round(float(v), 1) for v in patch.mean(axis=(0, 1))]
    return {
        "chroma_rms": round(chroma_rms, 3),
        "macro_rms": round(macro_rms, 3),
        "fine_rms": round(fine_rms, 3),
        "mean_rgb": mean_rgb,
    }


def main():
    device = torch.device("cuda")
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    with Image.open(IMG_PATH) as im:
        im_rgb = ImageOps.exif_transpose(im).convert("RGB")
        raw_18mp = np.asarray(im_rgb, dtype=np.uint8)
        w0, h0 = im_rgb.size
        h1920 = int(round(h0 * 1920.0 / w0))
        raw_1920 = np.asarray(im_rgb.resize((1920, h1920), Image.Resampling.LANCZOS), dtype=np.uint8)
    print(f"Loaded ui_01_01.jpg: 18MP={raw_18mp.shape}, 1920p={raw_1920.shape}", flush=True)

    # Load all 7 models one by one to keep VRAM ultra-clean
    specs = [
        ("mznet_m_15ep", "MZNet-M (15ep)", True),
        ("pmrnet_v74_15ep", "PMRNet-v7.4 (15ep)", False),
        ("pmrnet_v81_15ep", "PMRNet-v8.1 (15ep)", False),
        ("mznet_m_700ep", "MZNet-M (Official 700ep)", True),
        ("pmrnet_v72_15ep", "PMRNet-v7.2 (15ep)", False),
        ("pmrnet_v73_15ep", "PMRNet-v7.3 (15ep)", False),
        ("pmrnet_v80_15ep", "PMRNet-v8.0 (15ep)", False),
    ]

    def _load(key: str):
        if key == "mznet_m_15ep":
            m = build_official_mznet_m()
            m.load_state_dict(torch.load(str(OUT_DIR / "mznet_m_15ep.pth"), map_location="cpu", weights_only=False)["ema"])
            return m.to(device).eval()
        if key == "mznet_m_700ep":
            ckpt_p = next((REPO_ROOT / "baselines" / "MZNet").rglob("MZNet_M_UHDM.pth"))
            return load_mznet_model("UHDM_m.yml", ckpt_p, device, use_tlc=False).eval()
        if key == "pmrnet_v72_15ep":
            ck = torch.load(str(OUT_DIR / "pmrnet_v72_15ep.pth"), map_location="cpu", weights_only=False)
            m = build_pmrnet_v72(**ck.get("model_cfg", {}))
            m.load_state_dict(ck["ema"])
            return m.to(device).eval()
        if key == "pmrnet_v73_15ep":
            ck = torch.load(str(OUT_DIR / "pmrnet_v73_15ep.pth"), map_location="cpu", weights_only=False)
            m = build_pmrnet_v73(**ck.get("model_cfg", {}))
            m.load_state_dict(ck["ema"])
            return m.to(device).eval()
        if key == "pmrnet_v74_15ep":
            ck = torch.load(str(OUT_DIR / "pmrnet_v74_15ep.pth"), map_location="cpu", weights_only=False)
            m = build_pmrnet_v74(**ck.get("model_cfg", {}))
            m.load_state_dict(ck["ema"])
            return m.to(device).eval()
        if key == "pmrnet_v80_15ep":
            ck = torch.load(str(OUT_DIR / "pmrnet_v8_15ep.pth"), map_location="cpu", weights_only=False)
            m = build_pmrnet_v8(**ck.get("model_cfg", {}))
            m.load_state_dict(ck["ema"])
            return m.to(device).eval()
        if key == "pmrnet_v81_15ep":
            ck = torch.load(str(OUT_DIR / "pmrnet_v81_15ep.pth"), map_location="cpu", weights_only=False)
            m = build_pmrnet_v81(**ck.get("model_cfg", {}))
            m.load_state_dict(ck["ema"])
            return m.to(device).eval()
        raise ValueError(key)

    res_18mp = {"input": raw_18mp}
    res_1920 = {"input": raw_1920}
    metrics = {
        "18mp": {"input": measure_curved_ring_moire(raw_18mp)},
        "1920p": {"input": measure_curved_ring_moire(raw_1920)},
    }

    for key, label, is_mz in specs:
        m = _load(key)
        y18 = infer_tiled_pad32(m, is_mz, raw_18mp, device)
        y19 = infer_tiled_pad32(m, is_mz, raw_1920, device)
        res_18mp[key] = y18
        res_1920[key] = y19
        m18 = measure_curved_ring_moire(y18)
        m19 = measure_curved_ring_moire(y19)
        metrics["18mp"][key] = m18
        metrics["1920p"][key] = m19
        print(
            f"  {label:24s} | 18MP chr={m18['chroma_rms']:5.2f} mac={m18['macro_rms']:4.2f} fin={m18['fine_rms']:4.2f}"
            f" | 1920p chr={m19['chroma_rms']:5.2f} mac={m19['macro_rms']:4.2f} fin={m19['fine_rms']:4.2f}",
            flush=True,
        )
        del m
        torch.cuda.empty_cache()

    def _title(scale_k: str, key: str, label: str) -> str:
        mt = metrics[scale_k][key]
        return f"{label} | chr={mt['chroma_rms']:.2f} mac={mt['macro_rms']:.2f} fin={mt['fine_rms']:.2f}"

    # Group A: Fair 15-ep Gate 4-Way (18MP & 1920p)
    for sk, imgs in (("18mp", res_18mp), ("1920p", res_1920)):
        panels_a = [
            _render_panel_with_inset(imgs["input"], _title(sk, "input", f"Input ({sk})"), VISUAL_ROI),
            _render_panel_with_inset(imgs["mznet_m_15ep"], _title(sk, "mznet_m_15ep", "MZNet-M (15ep)"), VISUAL_ROI),
            _render_panel_with_inset(imgs["pmrnet_v74_15ep"], _title(sk, "pmrnet_v74_15ep", "PMRNet-v7.4 (15ep)"), VISUAL_ROI),
            _render_panel_with_inset(imgs["pmrnet_v81_15ep"], _title(sk, "pmrnet_v81_15ep", "PMRNet-v8.1 (15ep)"), VISUAL_ROI),
        ]
        _save_4way_grid(panels_a, SAVE_DIR / f"ui01_{sk}_gate4way.jpg")

        panels_b = [
            _render_panel_with_inset(imgs["mznet_m_700ep"], _title(sk, "mznet_m_700ep", "MZNet-M (Official 700ep)"), VISUAL_ROI),
            _render_panel_with_inset(imgs["pmrnet_v72_15ep"], _title(sk, "pmrnet_v72_15ep", "PMRNet-v7.2 (15ep)"), VISUAL_ROI),
            _render_panel_with_inset(imgs["pmrnet_v73_15ep"], _title(sk, "pmrnet_v73_15ep", "PMRNet-v7.3 (15ep)"), VISUAL_ROI),
            _render_panel_with_inset(imgs["pmrnet_v80_15ep"], _title(sk, "pmrnet_v80_15ep", "PMRNet-v8.0 (15ep)"), VISUAL_ROI),
        ]
        _save_4way_grid(panels_b, SAVE_DIR / f"ui01_{sk}_ext4way.jpg")

    (SAVE_DIR / "ui01_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"DONE -> {SAVE_DIR}", flush=True)


if __name__ == "__main__":
    main()
