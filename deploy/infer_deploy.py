"""Unified ONNX Runtime (CUDA IO-Binding) and TensorRT 10.x inference runners for ESDNet.

Provides zero-copy GPU tensor execution (no pycuda required) and an end-to-end
single-image/directory CLI supporting EXIF correction and optional physics_ops.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tensorrt as trt
import torch
from PIL import Image, ImageOps
from torchvision.transforms.functional import to_tensor

REPO_ROOT = Path(__file__).resolve().parent.parent
UHDM_DIR = REPO_ROOT / "baselines" / "UHDM"
sys.path.insert(0, str(UHDM_DIR))

from demo_test import IMAGE_SUFFIXES, pad_to_multiple_of_32, remove_padding  # noqa: E402
from physics_ops import (  # noqa: E402
    apply_isp_tone_anchor,
    apply_local_stft_gate,
    estimate_grid_scale,
    resize_pil_by_scale,
)


class OrtCudaRunner:
    """Zero-copy GPU runner for ESDNet ONNX using ONNX Runtime CUDA IO-Binding."""

    def __init__(self, onnx_path: Path):
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        if "CUDAExecutionProvider" not in self.session.get_providers():
            raise RuntimeError(f"CUDAExecutionProvider unavailable; got {self.session.get_providers()}")
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    @torch.inference_mode()
    def __call__(self, x_cuda: torch.Tensor) -> torch.Tensor:
        x_contig = x_cuda.contiguous().float()
        y_cuda = torch.empty_like(x_contig)
        io_binding = self.session.io_binding()
        io_binding.bind_input(
            name=self.input_name,
            device_type="cuda",
            device_id=x_contig.device.index or 0,
            element_type=np.float32,
            shape=tuple(x_contig.shape),
            buffer_ptr=int(x_contig.data_ptr()),
        )
        io_binding.bind_output(
            name=self.output_name,
            device_type="cuda",
            device_id=y_cuda.device.index or 0,
            element_type=np.float32,
            shape=tuple(y_cuda.shape),
            buffer_ptr=int(y_cuda.data_ptr()),
        )
        torch.cuda.synchronize()
        self.session.run_with_iobinding(io_binding)
        io_binding.synchronize_outputs()
        return y_cuda


class TrtRunner:
    """Zero-copy GPU runner for serialized TensorRT 10.x dynamic-shape engines."""

    def __init__(self, engine_path: Path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.input_name = self.engine.get_tensor_name(0)
        self.output_name = self.engine.get_tensor_name(1)
        self.device_memory_mb = round(self.engine.device_memory_size_v2 / (1024 ** 2), 2)

    @torch.inference_mode()
    def __call__(self, x_cuda: torch.Tensor) -> torch.Tensor:
        x_contig = x_cuda.contiguous().float()
        shape = tuple(x_contig.shape)
        if not self.context.set_input_shape(self.input_name, shape):
            raise RuntimeError(f"TensorRT rejected input shape {shape}")
        out_shape = tuple(self.context.get_tensor_shape(self.output_name))
        y_cuda = torch.empty(out_shape, dtype=torch.float32, device=x_contig.device)

        self.context.set_tensor_address(self.input_name, int(x_contig.data_ptr()))
        self.context.set_tensor_address(self.output_name, int(y_cuda.data_ptr()))
        torch.cuda.current_stream(x_contig.device).synchronize()
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execute_async_v3 failed.")
        self.stream.synchronize()
        return y_cuda


def infer_image_deployed(
    runner,
    image_path: Path,
    output_path: Path,
    auto_scale: bool = False,
    tone_anchor: float = 0.0,
    spectral_gate: bool = False,
):
    device = torch.device("cuda")
    with Image.open(image_path) as raw:
        pil_im = ImageOps.exif_transpose(raw).convert("RGB")
    orig_w, orig_h = pil_im.size

    scale_info = {"scale": 1.0, "period_px": None, "prominence": 0.0, "triggered": False}
    work_pil = pil_im
    if auto_scale:
        scale_info = estimate_grid_scale(pil_im, device)
        if scale_info["triggered"]:
            work_pil = resize_pil_by_scale(pil_im, scale_info["scale"])

    x = to_tensor(work_pil).unsqueeze(0).to(device)
    padded, pad = pad_to_multiple_of_32(x)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    y = runner(padded)
    torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0

    restored = remove_padding(y, pad).clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
    if scale_info["triggered"]:
        up = Image.fromarray((restored * 255.0).round().astype(np.uint8), mode="RGB").resize(
            (orig_w, orig_h), Image.Resampling.LANCZOS
        )
        restored = np.asarray(up, dtype=np.float32) / 255.0

    if spectral_gate or tone_anchor > 0.0:
        arr_in = np.asarray(pil_im, dtype=np.float32) / 255.0
        if spectral_gate:
            restored = apply_local_stft_gate(arr_in, restored, device=device)
        if tone_anchor > 0.0:
            restored = apply_isp_tone_anchor(arr_in, restored, device=device, strength=tone_anchor)

    out_pil = Image.fromarray((np.clip(restored, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_pil.save(output_path, format="PNG", compress_level=1)
    return dt, scale_info


def parse_args():
    parser = argparse.ArgumentParser(description="Run deployed ONNX Runtime or TensorRT ESDNet inference.")
    parser.add_argument("--backend", choices=("trt", "onnx"), required=True)
    parser.add_argument("--model", type=Path, required=True, help="Path to .engine or .onnx file.")
    parser.add_argument("--input", type=Path, required=True, help="Input image or directory.")
    parser.add_argument("--output", type=Path, required=True, help="Output directory.")
    parser.add_argument("--auto-scale", action="store_true")
    parser.add_argument("--tone-anchor", type=float, default=0.0)
    parser.add_argument("--spectral-gate", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    runner = TrtRunner(args.model) if args.backend == "trt" else OrtCudaRunner(args.model)
    # Warm-up
    _ = runner(torch.zeros((1, 3, 512, 512), device="cuda"))

    if args.input.is_file():
        items = [(args.input, Path(args.input.name))]
    else:
        items = [
            (p, p.relative_to(args.input))
            for p in sorted(args.input.rglob("*"))
            if p.suffix.lower() in IMAGE_SUFFIXES
        ]

    for img_path, rel in items:
        out_path = args.output / rel.parent / f"{rel.stem}_{args.backend}.png"
        dt, sc = infer_image_deployed(
            runner,
            img_path,
            out_path,
            auto_scale=args.auto_scale,
            tone_anchor=args.tone_anchor,
            spectral_gate=args.spectral_gate,
        )
        print(f"[{args.backend}] {rel.as_posix()}: {dt*1000:.1f} ms (scale={sc['scale']}x) -> {out_path}")


if __name__ == "__main__":
    main()
