"""Real-time TensorRT FP16 video demoiréing pipeline with FFmpeg audio pass-through.

Streams frames through FFmpeg -> TensorRT FP16 (zero-copy CUDA) -> optional
ISP tone anchor & motion-gated temporal residual stabilization -> FFmpeg H.264 MP4
preserving original FPS and audio stream.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
UHDM_DIR = REPO_ROOT / "baselines" / "UHDM"
DEPLOY_DIR = REPO_ROOT / "deploy"
sys.path.insert(0, str(UHDM_DIR))
sys.path.insert(0, str(DEPLOY_DIR))

from demo_test import pad_to_multiple_of_32, remove_padding  # noqa: E402
from infer_deploy import TrtRunner  # noqa: E402
from physics_ops import _blur_batch_2d  # noqa: E402

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def make_label_mask(width: int, height: int, text: str, corner: str = "tl"):
    """Pre-render a crisp translucent badge overlay as (rgb_uint8, alpha_float32) once per video."""
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font_sz = max(20, int(round(height * 0.036)))
    font = ImageFont.truetype(FONT_PATH, font_sz) if Path(FONT_PATH).is_file() else ImageFont.load_default()
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    px, py = int(font_sz * 0.45), int(font_sz * 0.25)
    bw, bh = tw + px * 2, th + py * 2
    margin = 16
    x0 = margin if corner == "tl" else (width - margin - bw)
    y0 = margin
    draw.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=max(6, font_sz // 4), fill=(16, 18, 24, 180))
    draw.text((x0 + px - bbox[0], y0 + py - bbox[1]), text, font=font, fill=(255, 255, 255, 248))
    arr = np.asarray(overlay, dtype=np.float32)
    alpha = arr[:, :, 3:4] / 255.0
    rgb = arr[:, :, :3]
    # Return tight bounding box so per-frame blending is essentially free (<0.1 ms)
    y1 = min(height, y0 + bh + 4)
    x1 = min(width, x0 + bw + 4)
    return (x0, y0, x1, y1), rgb[y0:y1, x0:x1], alpha[y0:y1, x0:x1]


def stamp_badge(frame_hwc: np.ndarray, badge):
    (x0, y0, x1, y1), rgb, alpha = badge
    roi = frame_hwc[y0:y1, x0:x1].astype(np.float32)
    blended = roi * (1.0 - alpha) + rgb * alpha
    frame_hwc[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)


def open_ffmpeg_writer(ffmpeg_exe: str, out_path: Path, src_video: Path, width: int, height: int, fps: float, crf: int = 18):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}",
        "-r", f"{fps:.6f}",
        "-i", "-",
        "-i", str(src_video),
        "-map", "0:v:0",
        "-map", "1:a?",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        "-shortest",
        "-movflags", "+faststart",
        str(out_path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


@torch.inference_mode()
def process_video(
    engine_path: Path,
    input_video: Path,
    output_video: Path,
    compare_video: Path = None,
    tone_anchor: float = 0.0,
    temporal_ema: float = 0.0,
    motion_thresh: float = 0.06,
    crf: int = 18,
    max_frames: int = 0,
    save_sample_dir: Path = None,
):
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    reader = imageio_ffmpeg.read_frames(str(input_video))
    meta = next(reader)
    w, h = meta["size"]
    fps = float(meta["fps"])
    est_frames = int(round(float(meta.get("duration", 0)) * fps))

    runner = TrtRunner(engine_path)
    device = torch.device("cuda")
    # Warm-up exact padded frame shape
    dummy = torch.zeros((1, 3, h, w), device=device, dtype=torch.float32)
    dummy_pad, pad = pad_to_multiple_of_32(dummy)
    for _ in range(3):
        _ = runner(dummy_pad)
    del dummy, dummy_pad
    torch.cuda.synchronize(device)

    out_proc = open_ffmpeg_writer(ffmpeg_exe, output_video, input_video, w, h, fps, crf=crf)

    cmp_proc = None
    cmp_w, cmp_h = 0, 0
    badge_l = badge_r = None
    if compare_video is not None:
        # Side-by-side comparison capped cleanly to 2560px total width (each half 1280x720 for 1080p)
        half_w = min(1280, w)
        half_h = int(round(h * half_w / w))
        half_w -= half_w % 2
        half_h -= half_h % 2
        cmp_w, cmp_h = half_w * 2, half_h
        cmp_proc = open_ffmpeg_writer(ffmpeg_exe, compare_video, input_video, cmp_w, cmp_h, fps, crf=crf)
        badge_l = make_label_mask(half_w, half_h, "Before (Screen Capture)", corner="tl")
        right_lbl = "After (TRT-FP16 + Stabilized)" if (tone_anchor > 0.0 or temporal_ema > 0.0) else "After (ESDNet TRT-FP16)"
        badge_r = make_label_mask(half_w, half_h, right_lbl, corner="tl")

    prev_in_t = None
    prev_out_t = None
    gpu_times_ms = []
    flicker_in = []
    flicker_out = []
    static_in = []
    static_out = []
    sample_idxs = set()
    if save_sample_dir is not None and est_frames > 0:
        save_sample_dir.mkdir(parents=True, exist_ok=True)
        sample_idxs = {0, est_frames // 3, (2 * est_frames) // 3, max(0, est_frames - 2)}

    t_wall0 = time.perf_counter()
    frame_idx = 0
    pbar = tqdm(total=max_frames if max_frames > 0 else (est_frames or None), desc="Video TRT-FP16")

    for raw_bytes in reader:
        if max_frames > 0 and frame_idx >= max_frames:
            break
        in_np = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(h, w, 3).copy()
        x = torch.from_numpy(in_np).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
        padded, padding = pad_to_multiple_of_32(x)

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        y_pad = runner(padded)
        y = remove_padding(y_pad, padding).clamp(0.0, 1.0)

        if tone_anchor > 0.0:
            eff_sigma = min(160.0, max(12.0, min(h, w) * 0.08))
            low_in = _blur_batch_2d(x, sigma=eff_sigma)
            low_out = _blur_batch_2d(y, sigma=eff_sigma)
            y = torch.clamp(y + tone_anchor * (low_in - low_out), 0.0, 1.0)

        # Optional motion-gated temporal stabilization (only smooths static regions, never ghosts fast motion)
        if temporal_ema > 0.0 and prev_out_t is not None:
            motion = (x - prev_in_t).abs().mean(dim=1, keepdim=True)
            static_mask = torch.clamp(1.0 - motion / max(motion_thresh, 1e-4), 0.0, 1.0)
            alpha = temporal_ema * static_mask
            y = torch.clamp((1.0 - alpha) * y + alpha * prev_out_t, 0.0, 1.0)

        torch.cuda.synchronize(device)
        gpu_times_ms.append((time.perf_counter() - t0) * 1000.0)

        if prev_in_t is not None:
            di = (x - prev_in_t).abs().mean(dim=1) * 255.0
            do = (y - prev_out_t).abs().mean(dim=1) * 255.0
            flicker_in.append(float(di.mean().item()))
            flicker_out.append(float(do.mean().item()))
            smask = di < 6.0
            if int(smask.sum().item()) > 1000:
                static_in.append(float(di[smask].mean().item()))
                static_out.append(float(do[smask].mean().item()))
        prev_in_t = x
        prev_out_t = y

        out_np = (y[0].permute(1, 2, 0).mul(255.0).round().byte().cpu().numpy())
        out_proc.stdin.write(out_np.tobytes())

        if cmp_proc is not None:
            in_half = np.asarray(Image.fromarray(in_np).resize((cmp_w // 2, cmp_h), Image.Resampling.BILINEAR)).copy()
            out_half = np.asarray(Image.fromarray(out_np).resize((cmp_w // 2, cmp_h), Image.Resampling.BILINEAR)).copy()
            stamp_badge(in_half, badge_l)
            stamp_badge(out_half, badge_r)
            sbs = np.concatenate([in_half, out_half], axis=1)
            cmp_proc.stdin.write(sbs.tobytes())

        if frame_idx in sample_idxs:
            Image.fromarray(in_np).save(save_sample_dir / f"f{frame_idx:04d}_in.png")
            Image.fromarray(out_np).save(save_sample_dir / f"f{frame_idx:04d}_out.png")

        frame_idx += 1
        pbar.update(1)

    pbar.close()
    out_proc.stdin.close()
    err_out = out_proc.stderr.read().decode("utf-8", errors="replace")
    if out_proc.wait() != 0:
        raise RuntimeError(f"FFmpeg encode failed:\n{err_out[-800:]}")

    if cmp_proc is not None:
        cmp_proc.stdin.close()
        err_cmp = cmp_proc.stderr.read().decode("utf-8", errors="replace")
        if cmp_proc.wait() != 0:
            raise RuntimeError(f"FFmpeg compare encode failed:\n{err_cmp[-800:]}")

    wall_s = time.perf_counter() - t_wall0
    gpu_times_ms.sort()
    med_ms = gpu_times_ms[len(gpu_times_ms) // 2]
    p90_ms = gpu_times_ms[int(0.9 * (len(gpu_times_ms) - 1))]
    summary = {
        "input_video": str(input_video),
        "output_video": str(output_video),
        "compare_video": str(compare_video) if compare_video else None,
        "resolution": [w, h],
        "fps": fps,
        "frames_processed": frame_idx,
        "tone_anchor": tone_anchor,
        "temporal_ema": temporal_ema,
        "gpu_median_ms": round(med_ms, 2),
        "gpu_p90_ms": round(p90_ms, 2),
        "gpu_fps": round(1000.0 / med_ms, 2),
        "end_to_end_wall_s": round(wall_s, 2),
        "end_to_end_fps": round(frame_idx / max(wall_s, 1e-6), 2),
        "mean_frame_diff_in": round(float(np.mean(flicker_in)), 3) if flicker_in else 0.0,
        "mean_frame_diff_out": round(float(np.mean(flicker_out)), 3) if flicker_out else 0.0,
        "static_diff_in": round(float(np.mean(static_in)), 3) if static_in else 0.0,
        "static_diff_out": round(float(np.mean(static_out)), 3) if static_out else 0.0,
        "max_static_diff_in": round(float(np.max(static_in)), 3) if static_in else 0.0,
        "max_static_diff_out": round(float(np.max(static_out)), 3) if static_out else 0.0,
        "output_size_mb": round(output_video.stat().st_size / (1024 ** 2), 2),
    }
    print(json.dumps(summary, indent=2))
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Run TensorRT FP16 video demoiréing with FFmpeg.")
    parser.add_argument("--engine", type=Path, default=REPO_ROOT / "outputs" / "deploy" / "esdnet_fp16.engine")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare-out", type=Path, default=None, help="Optional side-by-side Before/After MP4.")
    parser.add_argument("--tone-anchor", type=float, default=0.0, help="ISP low-freq tone preservation [0..1].")
    parser.add_argument("--temporal-ema", type=float, default=0.0, help="Motion-gated temporal EMA strength [0..0.5].")
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--save-samples", type=Path, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    process_video(
        engine_path=args.engine,
        input_video=args.input,
        output_video=args.output,
        compare_video=args.compare_out,
        tone_anchor=args.tone_anchor,
        temporal_ema=args.temporal_ema,
        crf=args.crf,
        max_frames=args.max_frames,
        save_sample_dir=args.save_samples,
    )


if __name__ == "__main__":
    main()
