"""Export UHDM / ESDNet to dynamic-resolution ONNX and verify numerical parity.

Prunes training-only deep-supervision decoder outputs (out_2, out_3) via a thin
inference wrapper while leaving upstream weights and nets.py untouched.
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
UHDM_DIR = REPO_ROOT / "baselines" / "UHDM"
sys.path.insert(0, str(UHDM_DIR))

from demo_test import build_model, load_checkpoint  # noqa: E402


class ESDNetInferenceWrapper(nn.Module):
    """Single-output wrapper returning only the full-resolution restored image."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)[0]


def verify_onnx_parity(pt_model: nn.Module, onnx_path: Path, shapes=((512, 512), (1088, 1920))):
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    active_providers = sess.get_providers()
    print(f"ONNX Runtime active providers: {active_providers}")

    device = torch.device("cuda" if "CUDAExecutionProvider" in active_providers and torch.cuda.is_available() else "cpu")
    pt_model = pt_model.to(device).eval()

    results = []
    for h, w in shapes:
        rng = np.random.default_rng(42)
        x_np = rng.random((1, 3, h, w), dtype=np.float32)
        with torch.inference_mode():
            y_pt = pt_model(torch.from_numpy(x_np).to(device)).cpu().numpy()
        y_ort = sess.run(["output"], {"input": x_np})[0]

        diff = np.abs(y_pt - y_ort)
        mae = float(diff.mean())
        max_diff = float(diff.max())
        mse = float((diff ** 2).mean())
        psnr = -10.0 * math.log10(max(mse, 1e-15))
        print(f"  Parity [{w}x{h}]: MAE={mae:.7f} max_diff={max_diff:.6f} PSNR={psnr:.2f} dB")
        results.append({"shape": [1, 3, h, w], "mae": mae, "max_diff": max_diff, "psnr_db": round(psnr, 2)})
    return results


def parse_args():
    parser = argparse.ArgumentParser(description="Export ESDNet to dynamic-shape ONNX.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=UHDM_DIR / "pretrain_model" / "uhdm_checkpoint.pth",
    )
    parser.add_argument("--variant", choices=("base", "large"), default="base")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "outputs" / "deploy" / "esdnet_base.onnx",
    )
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--skip-verify", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cpu")
    raw_model = build_model(args.variant).to(device)
    load_checkpoint(raw_model, args.checkpoint, device)
    raw_model.eval()
    wrapper = ESDNetInferenceWrapper(raw_model).eval()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, 512, 512, dtype=torch.float32)

    # Export with dynamic H/W axes (must be multiples of 32 at runtime)
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(args.output),
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {2: "height", 3: "width"},
            "output": {2: "height", 3: "width"},
        },
        dynamo=False,
    )

    model_proto = onnx.load(str(args.output))
    onnx.checker.check_model(model_proto)
    size_mb = args.output.stat().st_size / (1024 ** 2)
    op_count = len(model_proto.graph.node)
    print(f"Exported ONNX OK: {args.output} ({size_mb:.2f} MB, opset={args.opset}, nodes={op_count})")

    if not args.skip_verify:
        verify_onnx_parity(wrapper, args.output)


if __name__ == "__main__":
    main()
