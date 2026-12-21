"""Build dynamic-shape TensorRT engines (FP32 / FP16 / BF16 / INT8) from ESDNet ONNX.

Uses PyTorch CUDA tensors directly for INT8 EntropyCalibrator2 (no pycuda needed),
calibrating on real moiré image patches so INT8 quantization reflects real-world accuracy.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def parse_shape(text: str):
    parts = [int(x) for x in text.lower().replace("x", ",").split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(f"Expected NxCxHxW shape, got: {text}")
    return tuple(parts)


class RealMoireEntropyCalibrator(trt.IInt8EntropyCalibrator2):
    """PTQ calibrator feeding real moiré crops via PyTorch CUDA memory pointers."""

    def __init__(self, calib_dir: Path, cache_file: Path, crop_h: int = 1024, crop_w: int = 1024, max_images: int = 24):
        super().__init__()
        self.cache_file = cache_file
        self.crop_h = crop_h
        self.crop_w = crop_w
        self.index = 0

        images = sorted(p for p in calib_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        if not images:
            raise FileNotFoundError(f"No calibration images found in: {calib_dir}")
        # Uniformly sample across scenes
        if len(images) > max_images:
            idxs = np.linspace(0, len(images) - 1, max_images, dtype=int)
            images = [images[i] for i in idxs]
        self.images = images
        self.device_buf = torch.empty((1, 3, crop_h, crop_w), dtype=torch.float32, device="cuda")

    def get_batch_size(self):
        return 1

    def get_batch(self, names):
        if self.index >= len(self.images):
            return None
        path = self.images[self.index]
        self.index += 1
        with Image.open(path) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
        w, h = im.size
        # Center crop (or resize if smaller than calibration crop)
        if w < self.crop_w or h < self.crop_h:
            im = im.resize((self.crop_w, self.crop_h), Image.Resampling.LANCZOS)
        else:
            x0 = (w - self.crop_w) // 2
            y0 = (h - self.crop_h) // 2
            im = im.crop((x0, y0, x0 + self.crop_w, y0 + self.crop_h))
        arr = np.asarray(im, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
        self.device_buf.copy_(tensor)
        torch.cuda.synchronize()
        return [int(self.device_buf.data_ptr())]

    def read_calibration_cache(self):
        if self.cache_file.is_file():
            return self.cache_file.read_bytes()
        return None

    def write_calibration_cache(self, cache):
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.cache_file.write_bytes(bytes(cache))


def build_engine(
    onnx_path: Path,
    engine_path: Path,
    precision: str = "fp16",
    min_shape=(1, 3, 512, 512),
    opt_shape=(1, 3, 2176, 3840),
    max_shape=(1, 3, 3456, 5184),
    workspace_gb: float = 6.0,
    timing_cache_path: Path = None,
    calib_dir: Path = None,
    calib_cache_path: Path = None,
    calib_images: int = 24,
):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)

    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX file not found: {onnx_path}")
    if not parser.parse_from_file(str(onnx_path)):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("Failed to parse ONNX:\n" + "\n".join(errs))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1024 ** 3)))

    # Dynamic shape profile (all H/W multiples of 32)
    profile = builder.create_optimization_profile()
    input_name = network.get_input(0).name
    profile.set_shape(input_name, min_shape, opt_shape, max_shape)
    config.add_optimization_profile(profile)

    timing_cache = None
    if timing_cache_path is not None:
        buf = timing_cache_path.read_bytes() if timing_cache_path.is_file() else b""
        timing_cache = config.create_timing_cache(buf)
        config.set_timing_cache(timing_cache, ignore_mismatch=False)

    calibrator = None
    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "bf16":
        config.set_flag(trt.BuilderFlag.BF16)
    elif precision == "int8":
        config.set_flag(trt.BuilderFlag.INT8)
        config.set_flag(trt.BuilderFlag.FP16)
        if calib_dir is None:
            raise ValueError("--calib-dir is required for INT8 PTQ calibration.")
        c_cache = calib_cache_path or engine_path.with_suffix(".calib.cache")
        calibrator = RealMoireEntropyCalibrator(calib_dir, c_cache, crop_h=1024, crop_w=1024, max_images=calib_images)
        config.int8_calibrator = calibrator
        calib_profile = builder.create_optimization_profile()
        calib_profile.set_shape(input_name, (1, 3, 1024, 1024), (1, 3, 1024, 1024), (1, 3, 1024, 1024))
        config.set_calibration_profile(calib_profile)

    print(
        f"Building TensorRT {trt.__version__} engine: precision={precision} "
        f"profile=[min={min_shape}, opt={opt_shape}, max={max_shape}]"
    )
    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT failed to build {precision} engine.")
    elapsed = time.perf_counter() - t0

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized))
    if timing_cache is not None and timing_cache_path is not None:
        timing_cache_path.parent.mkdir(parents=True, exist_ok=True)
        timing_cache_path.write_bytes(bytes(timing_cache.serialize()))

    size_mb = engine_path.stat().st_size / (1024 ** 2)
    print(f"Built OK: {engine_path} ({size_mb:.2f} MB) in {elapsed:.1f}s")
    return {"engine": str(engine_path), "precision": precision, "size_mb": round(size_mb, 2), "build_s": round(elapsed, 1)}


def parse_args():
    parser = argparse.ArgumentParser(description="Build TensorRT engines from ESDNet ONNX.")
    parser.add_argument("--onnx", type=Path, default=REPO_ROOT / "outputs" / "deploy" / "esdnet_base.onnx")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16", "int8"), default="fp16")
    parser.add_argument("--min-shape", type=parse_shape, default=(1, 3, 512, 512))
    parser.add_argument("--opt-shape", type=parse_shape, default=(1, 3, 2176, 3840))
    parser.add_argument("--max-shape", type=parse_shape, default=(1, 3, 3456, 5184))
    parser.add_argument("--workspace-gb", type=float, default=6.0)
    parser.add_argument("--timing-cache", type=Path, default=REPO_ROOT / "outputs" / "deploy" / "timing.cache")
    parser.add_argument("--calib-dir", type=Path, default=None, help="Directory of real moiré images for INT8 calibration.")
    parser.add_argument("--calib-images", type=int, default=24)
    return parser.parse_args()


def main():
    args = parse_args()
    build_engine(
        onnx_path=args.onnx,
        engine_path=args.output,
        precision=args.precision,
        min_shape=args.min_shape,
        opt_shape=args.opt_shape,
        max_shape=args.max_shape,
        workspace_gb=args.workspace_gb,
        timing_cache_path=args.timing_cache,
        calib_dir=args.calib_dir,
        calib_images=args.calib_images,
    )


if __name__ == "__main__":
    main()
