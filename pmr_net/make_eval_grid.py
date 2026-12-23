"""Generate reproducible 2560px 2x2 comparison grids (with 2x native zoom) + full-res singles.

Layout of each 2x2 grid:
  Top-Left:     Input (with red box marking 2x zoom ROI)
  Top-Right:    Baseline ESDNet
  Bottom-Left:  Candidate Model (PMRNet)
  Bottom-Right: Side-by-side 2x Native Zoom (Left: Baseline ESDNet | Right: Candidate Model)

Also saves full-resolution individual outputs under `<out_dir>/singles/`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from demo_test import build_model as build_esdnet, load_checkpoint as load_esdnet  # noqa: E402
from pmr_net.model import build_sg_pmrnet  # noqa: E402
from pmr_net.train import pad_to_32, unpad  # noqa: E402

# Curated ROI boxes (x0_frac, y0_frac, w_frac, h_frac) highlighting critical details per benchmark photo
DEFAULT_ROIS: dict[str, tuple[float, float, float, float]] = {
    "ui_02_02": (0.16, 0.28, 0.26, 0.26),        # Red music UI diagonal stripes + album edge
    "photo_03_02": (0.39, 0.34, 0.25, 0.26),     # Milky Way dense starfield & dust
    "f0000_in": (0.31, 0.00, 0.34, 0.34),        # CS2 top HUD ($2550/$7100/$8250) + cyan sky
    "f0282_in": (0.35, 0.00, 0.34, 0.34),        # CS2 top HUD ($7100/$1450) + blue sky/orange wall
    "game_u03_04": (0.30, 0.16, 0.38, 0.38),     # Wukong armor + close-up 11.9px LCD grid
    "text_03_01": (0.37, 0.22, 0.26, 0.26),      # Canon DSLR underexposed PDF paper & fine black ink
}


def _load_font(size: int):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _draw_label(img: Image.Image, text: str, x: int = 12, y: int = 10, right_align: bool = False):
    draw = ImageDraw.Draw(img, "RGBA")
    font = _load_font(max(20, img.width // 45))
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 12, 6
    if right_align:
        x = img.width - tw - 2 * pad_x - 12
    draw.rectangle([x, y, x + tw + 2 * pad_x, y + th + 2 * pad_y], fill=(12, 14, 18, 215))
    draw.text((x + pad_x, y + pad_y - 2), text, fill=(248, 250, 255, 255), font=font)


@torch.inference_mode()
def infer_rgb(model, arr_u8: np.ndarray, device: torch.device, is_esdnet: bool) -> np.ndarray:
    x = torch.from_numpy(arr_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    xp, pad = pad_to_32(x)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        yp = model(xp)[0]
    y = unpad(yp, pad).clamp(0.0, 1.0)
    return y[0].float().permute(1, 2, 0).mul(255.0).round().byte().cpu().numpy()


def make_2x2_grid(
    stem: str,
    in_u8: np.ndarray,
    base_u8: np.ndarray,
    cand_u8: np.ndarray,
    cand_label: str,
    panel_w: int = 1280,
) -> Image.Image:
    h, w = in_u8.shape[:2]
    scale = panel_w / w
    panel_h = int(round(h * scale))

    rx, ry, rw, rh = DEFAULT_ROIS.get(stem, (0.35, 0.30, 0.30, 0.30))
    x0, y0 = int(round(rx * w)), int(round(ry * h))
    x1, y1 = min(w, x0 + int(round(rw * w))), min(h, y0 + int(round(rh * h)))

    # Top-left: Input with red ROI box
    in_box = in_u8.copy()
    thick = max(3, int(round(w / 450)))
    cv2.rectangle(in_box, (x0, y0), (x1, y1), (235, 45, 45), thick)

    def _fit(arr: np.ndarray) -> Image.Image:
        return Image.fromarray(cv2.resize(arr, (panel_w, panel_h), interpolation=cv2.INTER_AREA))

    p_in = _fit(in_box)
    p_base = _fit(base_u8)
    p_cand = _fit(cand_u8)

    # Bottom-right: True 2x side-by-side native crop comparison (no over-blur!)
    half_w = panel_w // 2
    # Crop centered on ROI matching panel aspect ratio for each half
    roi_cx, roi_cy = (x0 + x1) // 2, (y0 + y1) // 2
    # Show ~0.25 of original image width per half (= 2x magnification relative to top panels!)
    crop_w = max(64, min(w, int(round(w * 0.25))))
    crop_h = max(64, min(h, int(round(crop_w * (panel_h / half_w)))))
    cx0 = max(0, min(w - crop_w, roi_cx - crop_w // 2))
    cy0 = max(0, min(h - crop_h, roi_cy - crop_h // 2))

    z_base = cv2.resize(base_u8[cy0 : cy0 + crop_h, cx0 : cx0 + crop_w], (half_w, panel_h), interpolation=cv2.INTER_NEAREST if crop_w < half_w else cv2.INTER_CUBIC)
    z_cand = cv2.resize(cand_u8[cy0 : cy0 + crop_h, cx0 : cx0 + crop_w], (panel_w - half_w, panel_h), interpolation=cv2.INTER_NEAREST if crop_w < half_w else cv2.INTER_CUBIC)
    zoom_arr = np.concatenate([z_base, z_cand], axis=1)
    cv2.line(zoom_arr, (half_w, 0), (half_w, panel_h), (255, 255, 255), 3)
    p_zoom = Image.fromarray(zoom_arr)

    _draw_label(p_in, f"Input ({stem})")
    _draw_label(p_base, "Baseline ESDNet")
    _draw_label(p_cand, cand_label)
    _draw_label(p_zoom, "Zoom 2x: Baseline", x=10, y=10)
    _draw_label(p_zoom, f"Zoom 2x: {cand_label.split(' ')[0]} (Ours)", right_align=True)

    canvas = Image.new("RGB", (panel_w * 2, panel_h * 2), (10, 12, 16))
    canvas.paste(p_in, (0, 0))
    canvas.paste(p_base, (panel_w, 0))
    canvas.paste(p_cand, (0, panel_h))
    canvas.paste(p_zoom, (panel_w, panel_h))
    return canvas


def main():
    p = argparse.ArgumentParser(description="Build 2560px 2x2 comparison grids + full-res singles.")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--esd-ckpt", type=Path, default=REPO_ROOT / "baselines/UHDM/pretrain_model/uhdm_checkpoint.pth")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tag", type=str, default="stage3")
    p.add_argument("--label", type=str, default="PMRNet-v3 (Stage 3)")
    p.add_argument("--inputs", type=Path, nargs="+", required=True)
    p.add_argument("--max-edge", type=int, default=0, help="0 = native original resolution (no downscaling)")
    p.add_argument("--no-local-csaf", action="store_true")
    p.add_argument("--hybrid-csaf", action="store_true")
    p.add_argument("--no-gated-residual", action="store_true")
    p.add_argument("--no-ycbcr-haar", action="store_true")
    p.add_argument("--zero-dc-haar", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    esd = build_esdnet("base").to(device).eval()
    load_esdnet(esd, args.esd_ckpt, device)

    cand = build_sg_pmrnet(
        "base",
        use_local_csaf=(not args.no_local_csaf) or args.hybrid_csaf,
        hybrid_csaf=args.hybrid_csaf,
        use_gated_residual=not args.no_gated_residual,
        use_ycbcr_haar=not args.no_ycbcr_haar,
        zero_dc_haar=args.zero_dc_haar,
        device=device,
    ).eval()
    ck = torch.load(str(args.ckpt), map_location=device, weights_only=False)
    cand.load_state_dict(ck["model"] if "model" in ck else ck)

    singles_dir = args.out_dir / "singles"
    singles_dir.mkdir(parents=True, exist_ok=True)

    for img_p in args.inputs:
        if not img_p.is_file():
            print(f"[skip] missing {img_p}")
            continue
        with Image.open(img_p) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
        w, h = im.size
        if args.max_edge > 0 and max(w, h) > args.max_edge:
            s = args.max_edge / max(w, h)
            im = im.resize((int(round(w * s)), int(round(h * s))), Image.Resampling.LANCZOS)
        in_u8 = np.asarray(im, dtype=np.uint8)
        base_u8 = infer_rgb(esd, in_u8, device, is_esdnet=True)
        cand_u8 = infer_rgb(cand, in_u8, device, is_esdnet=False)

        Image.fromarray(base_u8).save(singles_dir / f"{img_p.stem}_baseline_esdnet.jpg", quality=95)
        Image.fromarray(cand_u8).save(singles_dir / f"{img_p.stem}_{args.tag}.jpg", quality=95)
        grid = make_2x2_grid(img_p.stem, in_u8, base_u8, cand_u8, args.label)
        out_grid = args.out_dir / f"{img_p.stem}_2x2.jpg"
        grid.save(out_grid, quality=94)
        print(f"Saved {out_grid.name} ({grid.size[0]}x{grid.size[1]})")


if __name__ == "__main__":
    main()
