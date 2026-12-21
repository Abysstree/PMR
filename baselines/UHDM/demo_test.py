import argparse
import csv
import hashlib
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm

from model.nets import my_model
from physics_ops import (
    apply_isp_tone_anchor,
    apply_local_stft_gate,
    estimate_grid_scale,
    resize_pil_by_scale,
)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
PRECISION_DTYPES = {
    "fp32": None,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run ESDNet image demoireing.")
    parser.add_argument("--input", type=Path, required=True, help="Input image, directory, or dataset root (with --manifest).")
    parser.add_argument("--output", type=Path, default=Path("demo_dir/uhdm"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("pretrain_model/uhdm_checkpoint.pth"),
    )
    parser.add_argument("--variant", choices=("base", "large"), default="base")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional CSV manifest (filters role=moire if column exists).")
    parser.add_argument("--metrics-out", type=Path, default=None, help="JSONL metrics output path (defaults to <output>/metrics.jsonl).")
    parser.add_argument("--warmup", type=int, default=1, help="Warm-up forward passes on CUDA before timed inference.")
    parser.add_argument("--auto-scale", action="store_true", help="Enable FFT dominant grid period estimation and Nyquist-guided scale routing.")
    parser.add_argument("--tone-anchor", type=float, default=0.0, help="ISP ultra-low-frequency tone/WB anchoring strength in [0.0, 1.0].")
    parser.add_argument("--spectral-gate", action="store_true", help="Enable local 2D STFT spectral-peak gating on luminance residual to protect aperiodic HF details.")
    return parser.parse_args()


def resolve_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_items(input_path, manifest_path):
    """Return list of (image_path, relative_path) tuples."""
    if manifest_path is not None:
        root = input_path
        items = []
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if "role" in row and row["role"] != "moire":
                    continue
                rel_str = row.get("new_path") or row.get("input_path")
                if not rel_str:
                    continue
                rel = Path(rel_str)
                full = rel if rel.is_absolute() else (root / rel)
                items.append((full, rel if not rel.is_absolute() else Path(rel.name)))
        if not items:
            raise FileNotFoundError(f"No moire entries found in manifest: {manifest_path}")
        return items

    if input_path.is_file():
        return [(input_path, Path(input_path.name))]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input does not exist: {input_path}")
    images = sorted(
        item for item in input_path.rglob("*") if item.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise FileNotFoundError(f"No supported images found in: {input_path}")
    return [(item, item.relative_to(input_path)) for item in images]


def build_model(variant):
    sam_number = 1 if variant == "base" else 2
    return my_model(
        en_feature_num=48,
        en_inter_num=32,
        de_feature_num=64,
        de_inter_num=32,
        sam_number=sam_number,
    )


def load_checkpoint(model, checkpoint, device):
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}. Run scripts/download_model.sh first."
        )
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    if state and next(iter(state)).startswith("module."):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state)


def pad_to_multiple_of_32(image):
    _, _, height, width = image.shape
    width_total = math.ceil(width / 32) * 32 - width
    height_total = math.ceil(height / 32) * 32 - height
    left = width_total // 2
    right = width_total - left
    top = height_total // 2
    bottom = height_total - top

    channels = (
        F.pad(image[:, 0:1], (left, right, top, bottom), value=0.3827),
        F.pad(image[:, 1:2], (left, right, top, bottom), value=0.4141),
        F.pad(image[:, 2:3], (left, right, top, bottom), value=0.3912),
    )
    return torch.cat(channels, dim=1), (left, right, top, bottom)


def remove_padding(image, padding):
    left, right, top, bottom = padding
    height_end = -bottom if bottom else None
    width_end = -right if right else None
    return image[:, :, top:height_end, left:width_end]


def autocast_context(device, precision):
    dtype = PRECISION_DTYPES[precision]
    if device.type == "cuda" and dtype is not None:
        return torch.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def warmup_model(model, device, precision, runs):
    if device.type != "cuda" or runs <= 0:
        return False
    dummy = torch.zeros((1, 3, 512, 512), device=device)
    with torch.inference_mode(), autocast_context(device, precision):
        for _ in range(runs):
            _ = model(dummy)[0]
    torch.cuda.synchronize(device)
    del dummy
    torch.cuda.empty_cache()
    return True


def infer_pil_image(
    model,
    pil_image,
    device,
    precision="fp16",
    auto_scale=False,
    tone_anchor=0.0,
    spectral_gate=False,
    last_shape=None,
):
    """Run ESDNet (with optional physics-aware modules) on an RGB PIL image."""
    t_pre0 = time.perf_counter()
    in_width, in_height = pil_image.size
    scale_info = {"scale": 1.0, "period_px": None, "prominence": 0.0, "triggered": False}
    work_pil = pil_image
    if auto_scale:
        scale_info = estimate_grid_scale(pil_image, device)
        if scale_info["triggered"]:
            work_pil = resize_pil_by_scale(pil_image, scale_info["scale"])

    image = to_tensor(work_pil).unsqueeze(0).to(device)
    padded, padding = pad_to_multiple_of_32(image)
    preprocess_s = time.perf_counter() - t_pre0

    padded_shape = tuple(padded.shape)
    if device.type == "cuda":
        if last_shape is not None and padded_shape != last_shape:
            torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t_inf0 = time.perf_counter()
    with torch.inference_mode(), autocast_context(device, precision):
        restored = model(padded)[0]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_s = time.perf_counter() - t_inf0

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 4)
        if device.type == "cuda"
        else 0.0
    )

    t_post0 = time.perf_counter()
    restored = remove_padding(restored.float(), padding).clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
    if scale_info["triggered"]:
        up_pil = Image.fromarray((restored * 255.0).round().astype(np.uint8), mode="RGB").resize(
            (in_width, in_height), Image.Resampling.LANCZOS
        )
        restored = np.asarray(up_pil, dtype=np.float32) / 255.0

    if spectral_gate or tone_anchor > 0.0:
        arr_in = np.asarray(pil_image, dtype=np.float32) / 255.0
        if spectral_gate:
            restored = apply_local_stft_gate(arr_in, restored, device=device)
        if tone_anchor > 0.0:
            restored = apply_isp_tone_anchor(arr_in, restored, device=device, strength=tone_anchor)

    out_pil = Image.fromarray((np.clip(restored, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
    postprocess_s = time.perf_counter() - t_post0

    meta = {
        "input_size": [in_width, in_height],
        "output_size": [out_pil.width, out_pil.height],
        "preprocess_s": round(preprocess_s, 4),
        "inference_s": round(inference_s, 4),
        "postprocess_s": round(postprocess_s, 4),
        "peak_vram_gb": peak_vram_gb,
        "scale_info": scale_info,
        "padded_shape": padded_shape,
    }
    return out_pil, meta


def run_image(model, image_path, output_path, device, args, last_shape):
    with Image.open(image_path) as raw:
        pil_image = ImageOps.exif_transpose(raw).convert("RGB")
    out_pil, meta = infer_pil_image(
        model,
        pil_image,
        device,
        precision=args.precision,
        auto_scale=args.auto_scale,
        tone_anchor=args.tone_anchor,
        spectral_gate=args.spectral_gate,
        last_shape=last_shape,
    )
    t_save0 = time.perf_counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_pil.save(output_path, format="PNG", compress_level=1)
    meta["postprocess_save_s"] = round(meta.pop("postprocess_s") + (time.perf_counter() - t_save0), 4)
    return meta


def main():
    args = parse_args()
    device = resolve_device(args.device)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    t_load0 = time.perf_counter()
    model = build_model(args.variant).to(device)
    load_checkpoint(model, args.checkpoint, device)
    model.eval()
    model_load_s = round(time.perf_counter() - t_load0, 4)
    checkpoint_hash = sha256_file(args.checkpoint)

    items = collect_items(args.input, args.manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    metrics_path = args.metrics_out or (args.output / "metrics.jsonl")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    warmed_up = warmup_model(model, device, args.precision, args.warmup)
    print(
        f"device={device} ({gpu_name}) images={len(items)} variant={args.variant} "
        f"precision={args.precision} auto_scale={args.auto_scale} "
        f"tone_anchor={args.tone_anchor} spectral_gate={args.spectral_gate} "
        f"warmed_up={warmed_up} model_load_s={model_load_s}"
    )

    last_shape = None
    ok_count = 0
    err_count = 0
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        for image_path, rel_path in tqdm(items, desc="Demoireing"):
            output_path = args.output / rel_path.parent / f"{rel_path.stem}_demoire.png"
            record = {
                "input_path": str(image_path),
                "relative_input": rel_path.as_posix(),
                "output_path": str(output_path),
                "device": str(device),
                "gpu_name": gpu_name,
                "torch_version": torch.__version__,
                "model_variant": args.variant,
                "precision": args.precision,
                "auto_scale": args.auto_scale,
                "tone_anchor": args.tone_anchor,
                "spectral_gate": args.spectral_gate,
                "warmed_up": warmed_up,
                "model_load_s": model_load_s,
                "checkpoint_sha256": checkpoint_hash,
            }
            try:
                res = run_image(model, image_path, output_path, device, args, last_shape)
                last_shape = res.pop("padded_shape")
                record.update(res)
                record["status"] = "ok"
                record["error"] = None
                ok_count += 1
                tqdm.write(
                    f"{rel_path.as_posix()}: {res['inference_s']:.3f}s "
                    f"(vram {res['peak_vram_gb']:.2f}GB) -> {output_path}"
                )
            except Exception as exc:
                record["status"] = "error"
                record["error"] = f"{type(exc).__name__}: {exc}"
                err_count += 1
                tqdm.write(f"[ERROR] {rel_path.as_posix()}: {record['error']}")
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            metrics_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            metrics_file.flush()

    print(f"Finished: ok={ok_count} error={err_count} metrics={metrics_path}")


if __name__ == "__main__":
    main()
