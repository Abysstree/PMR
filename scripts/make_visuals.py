import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)


def load_font(size):
    for path in FONT_CANDIDATES:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def load_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def auto_select_roi(before_im, after_im, box_frac=0.18):
    """Pick a square ROI (in normalized [0,1] coords) where moire removal delta is strongest."""
    w, h = before_im.size
    side = int(round(min(w, h) * box_frac))
    # Work on downsampled diff map for speed
    sw, sh = 320, max(64, int(round(320 * h / w)))
    a = np.asarray(before_im.resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)
    b = np.asarray(after_im.resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)
    diff = np.abs(a - b).mean(axis=2)

    kw = max(8, int(round(side * sw / w)))
    kh = max(8, int(round(side * sh / h)))
    # Avoid outer 8% bezel/border margins
    mx = max(1, int(sw * 0.08))
    my = max(1, int(sh * 0.08))

    # Integral image for exact box sum
    integ = np.pad(diff, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    y_end = max(my + 1, sh - my - kh)
    x_end = max(mx + 1, sw - mx - kw)
    ys = np.arange(my, y_end)
    xs = np.arange(mx, x_end)
    box_sum = (
        integ[np.ix_(ys + kh, xs + kw)]
        - integ[np.ix_(ys, xs + kw)]
        - integ[np.ix_(ys + kh, xs)]
        + integ[np.ix_(ys, xs)]
    )
    best_idx = np.unravel_index(np.argmax(box_sum), box_sum.shape)
    bx = xs[best_idx[1]] / sw
    by = ys[best_idx[0]] / sh
    bw = side / w
    bh = side / h
    return (bx, by, bw, bh)


def draw_dashed_rect(draw, box, color, width=4, dash=12, gap=8):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    # Top & bottom
    for y in (y0, y1):
        x = x0
        while x < x1:
            draw.line([(x, y), (min(x + dash, x1), y)], fill=color, width=width)
            x += dash + gap
    # Left & right
    for x in (x0, x1):
        y = y0
        while y < y1:
            draw.line([(x, y), (x, min(y + dash, y1))], fill=color, width=width)
            y += dash + gap


def draw_label_badge(im, text, corner="tl", font_size=34, margin=22):
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = load_font(font_size)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = int(font_size * 0.45), int(font_size * 0.28)
    bw, bh = tw + pad_x * 2, th + pad_y * 2

    W, H = im.size
    if corner == "tl":
        x0, y0 = margin, margin
    elif corner == "tr":
        x0, y0 = W - margin - bw, margin
    elif corner == "bl":
        x0, y0 = margin, H - margin - bh
    else:
        x0, y0 = W - margin - bw, H - margin - bh

    draw.rounded_rectangle(
        [x0, y0, x0 + bw, y0 + bh],
        radius=max(6, font_size // 4),
        fill=(18, 18, 22, 175),
    )
    draw.text(
        (x0 + pad_x - bbox[0], y0 + pad_y - bbox[1]),
        text,
        font=font,
        fill=(255, 255, 255, 248),
    )
    return Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")


def choose_inset_corner(roi_norm, preferred="br"):
    """Pick an inset corner that does not overlap the ROI rectangle."""
    rx, ry, rw, rh = roi_norm
    rcx, rcy = rx + rw / 2, ry + rh / 2
    candidates = [preferred, "br", "bl", "tr"]
    seen = []
    for c in candidates:
        if c not in seen:
            seen.append(c)
    for c in seen:
        in_right = c in ("br", "tr")
        in_bottom = c in ("br", "bl")
        ix0, ix1 = (0.56, 1.0) if in_right else (0.0, 0.44)
        iy0, iy1 = (0.54, 1.0) if in_bottom else (0.0, 0.46)
        overlap = not (rx + rw < ix0 or rx > ix1 or ry + rh < iy0 or ry > iy1)
        if not overlap:
            return c
    # Fallback opposite to ROI center
    if rcx >= 0.5 and rcy >= 0.5:
        return "bl"
    return "br"


def render_panel(full_im, roi_norm, label, panel_width=1200, inset_corner="auto", inset_frac=0.40):
    orig_w, orig_h = full_im.size
    scale = panel_width / orig_w
    panel_h = int(round(orig_h * scale))
    base = full_im.resize((panel_width, panel_h), Image.Resampling.LANCZOS).convert("RGBA")

    rx, ry, rw, rh = roi_norm
    # Native full-res crop
    cx0 = max(0, min(orig_w - 16, int(round(rx * orig_w))))
    cy0 = max(0, min(orig_h - 16, int(round(ry * orig_h))))
    cx1 = max(cx0 + 16, min(orig_w, int(round((rx + rw) * orig_w))))
    cy1 = max(cy0 + 16, min(orig_h, int(round((ry + rh) * orig_h))))
    crop_full = full_im.crop((cx0, cy0, cx1, cy1))

    # Draw semi-transparent red ROI fill + dashed border (matching reference style)
    px0, py0 = int(round(cx0 * scale)), int(round(cy0 * scale))
    px1, py1 = int(round(cx1 * scale)), int(round(cy1 * scale))
    roi_overlay = Image.new("RGBA", (panel_width, panel_h), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(roi_overlay)
    odraw.rectangle([px0, py0, px1, py1], fill=(205, 25, 25, 92))
    draw_dashed_rect(odraw, (px0, py0, px1, py1), color=(190, 15, 15, 245), width=4, dash=12, gap=8)
    panel = Image.alpha_composite(base, roi_overlay).convert("RGB")

    # Inset zoom crop
    corner = choose_inset_corner(roi_norm) if inset_corner == "auto" else inset_corner
    inset_side = int(round(min(panel_width, panel_h) * inset_frac))
    crop_w, crop_h = crop_full.size
    if crop_w >= crop_h:
        iw = inset_side
        ih = max(32, int(round(inset_side * crop_h / crop_w)))
    else:
        ih = inset_side
        iw = max(32, int(round(inset_side * crop_w / crop_h)))
    inset_im = crop_full.resize((iw, ih), Image.Resampling.LANCZOS)

    border = 5
    margin = 14
    if corner == "br":
        ix, iy = panel_width - margin - iw, panel_h - margin - ih
    elif corner == "bl":
        ix, iy = margin, panel_h - margin - ih
    elif corner == "tr":
        ix, iy = panel_width - margin - iw, margin
    else:
        ix, iy = margin, margin

    pdraw = ImageDraw.Draw(panel)
    pdraw.rectangle(
        [ix - border, iy - border, ix + iw + border - 1, iy + ih + border - 1],
        fill=(190, 15, 15),
    )
    panel.paste(inset_im, (ix, iy))

    label_corner = "tr" if corner == "tl" else "tl"
    font_size = max(24, int(round(panel_width * 0.030)))
    panel = draw_label_badge(panel, label, corner=label_corner, font_size=font_size, margin=18)
    return panel


def make_collage(
    before_path,
    after_path,
    out_path,
    roi_norm=None,
    left_label="Moiré Image",
    right_label="ESDNet Result",
    panel_width=1200,
    inset_corner="auto",
    inset_frac=0.42,
    gap_ratio=0.04,
):
    before_im = load_rgb(before_path)
    after_im = load_rgb(after_path)
    if after_im.size != before_im.size:
        after_im = after_im.resize(before_im.size, Image.Resampling.LANCZOS)

    if roi_norm is None:
        roi_norm = auto_select_roi(before_im, after_im, box_frac=0.18)

    corner = choose_inset_corner(roi_norm) if inset_corner == "auto" else inset_corner
    left_panel = render_panel(before_im, roi_norm, left_label, panel_width, corner, inset_frac)
    right_panel = render_panel(after_im, roi_norm, right_label, panel_width, corner, inset_frac)

    gap = int(round(panel_width * gap_ratio))
    pad = int(round(panel_width * 0.015))
    canvas_w = pad * 2 + left_panel.width * 2 + gap
    canvas_h = pad * 2 + left_panel.height
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    canvas.paste(left_panel, (pad, pad))
    canvas.paste(right_panel, (pad + left_panel.width + gap, pad))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)
    return {
        "output": str(out_path),
        "roi_norm": [round(v, 4) for v in roi_norm],
        "inset_corner": corner,
        "canvas_size": list(canvas.size),
    }


def ease_in_out_cubic(t):
    if t < 0.5:
        return 4 * t * t * t
    return 1 - ((-2 * t + 2) ** 3) / 2


def make_wipe_gif(
    before_path,
    after_path,
    out_path,
    width=1080,
    sweep_frames=36,
    frame_ms=55,
    hold_before_ms=900,
    hold_after_ms=1500,
    before_label="Before (Moiré)",
    after_label="After (ESDNet)",
    crop_norm=None,
):
    before_im = load_rgb(before_path)
    after_im = load_rgb(after_path)
    if after_im.size != before_im.size:
        after_im = after_im.resize(before_im.size, Image.Resampling.LANCZOS)

    if crop_norm is not None:
        ow, oh = before_im.size
        cx0 = int(round(crop_norm[0] * ow))
        cy0 = int(round(crop_norm[1] * oh))
        cx1 = int(round((crop_norm[0] + crop_norm[2]) * ow))
        cy1 = int(round((crop_norm[1] + crop_norm[3]) * oh))
        before_im = before_im.crop((cx0, cy0, cx1, cy1))
        after_im = after_im.crop((cx0, cy0, cx1, cy1))

    ow, oh = before_im.size
    if ow >= oh:
        w = min(width, ow)
        h = int(round(oh * w / ow))
    else:
        # Cap portrait height so GIF stays compact and comfortable to view
        max_h = width
        h = min(max_h, oh)
        w = int(round(ow * h / oh))

    before_r = before_im.resize((w, h), Image.Resampling.LANCZOS)
    after_r = after_im.resize((w, h), Image.Resampling.LANCZOS)

    font_size = max(20, int(round(min(w, h) * 0.036)))
    before_labeled = draw_label_badge(before_r, before_label, corner="tr", font_size=font_size, margin=16)
    after_labeled = draw_label_badge(after_r, after_label, corner="tl", font_size=font_size, margin=16)

    b_arr = np.asarray(before_labeled)
    a_arr = np.asarray(after_labeled)

    # Build a shared 256-color palette from stacked before+after to avoid flicker and dithering noise
    combo = Image.fromarray(np.vstack([b_arr, a_arr]), mode="RGB")
    palette_img = combo.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)

    frames = []
    durations = []

    def to_pal(rgb_arr):
        return Image.fromarray(rgb_arr, mode="RGB").quantize(palette=palette_img, dither=Image.Dither.NONE)

    # Frame 0: full before
    frames.append(to_pal(b_arr))
    durations.append(hold_before_ms)

    line_half = max(2, w // 320)
    shadow = 1

    # Sweep left -> right: [0:x] becomes After, [x:w] stays Before
    for i in range(1, sweep_frames):
        t = ease_in_out_cubic(i / sweep_frames)
        x = max(1, min(w - 2, int(round(t * w))))
        frame = b_arr.copy()
        frame[:, :x] = a_arr[:, :x]

        # Subtle dark outer shadow around crisp pure-white divider line
        s0 = max(0, x - line_half - shadow)
        s1 = min(w, x + line_half + shadow + 1)
        frame[:, s0:s1] = (frame[:, s0:s1].astype(np.uint16) * 55 // 100).astype(np.uint8)
        w0 = max(0, x - line_half)
        w1 = min(w, x + line_half + 1)
        frame[:, w0:w1] = 255

        frames.append(to_pal(frame))
        durations.append(frame_ms)

    # Final frame: full after
    frames.append(to_pal(a_arr))
    durations.append(hold_after_ms)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=1,
    )
    return {
        "output": str(out_path),
        "size": [w, h],
        "frames": len(frames),
        "file_size_kb": round(out_path.stat().st_size / 1024, 1),
    }


def parse_roi(text):
    if not text or text == "auto":
        return None
    parts = [float(x.strip()) for x in text.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("ROI must be x,y,w,h in [0,1] or 'auto'")
    return tuple(parts)


def main():
    parser = argparse.ArgumentParser(description="Generate demoireing zoom-inset collages and wipe GIFs.")
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--collage-out", type=Path, default=None)
    parser.add_argument("--gif-out", type=Path, default=None)
    parser.add_argument("--roi", default="auto", help="Normalized x,y,w,h or 'auto'")
    parser.add_argument("--inset-corner", choices=("auto", "br", "bl", "tr", "tl"), default="auto")
    parser.add_argument("--panel-width", type=int, default=1200)
    parser.add_argument("--gif-width", type=int, default=1080)
    parser.add_argument("--left-label", default="Moiré Image")
    parser.add_argument("--right-label", default="ESDNet Result")
    args = parser.parse_args()

    roi = parse_roi(args.roi)
    report = {}
    if args.collage_out:
        report["collage"] = make_collage(
            args.before,
            args.after,
            args.collage_out,
            roi_norm=roi,
            left_label=args.left_label,
            right_label=args.right_label,
            panel_width=args.panel_width,
            inset_corner=args.inset_corner,
        )
    if args.gif_out:
        report["gif"] = make_wipe_gif(
            args.before,
            args.after,
            args.gif_out,
            width=args.gif_width,
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
