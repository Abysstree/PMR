"""Comprehensive pre-training verification for PMRNet-v5.

Checks BEFORE spending GPU hours:
1. Exact Params & analytical 4K (3840x2176) MACs (using PyTorch FlopCounterMode).
2. Forward + Backward non-zero gradient check on every module (especially Tone Head & Green Prior).
3. Training step peak VRAM & throughput at 768x768 (bf16, BS=4).
4. Full 4K (3840x2176) inference speed & VRAM.
5. Dynamic-shape ONNX FP16 export + zero-Tanh op verification.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import onnx
import torch
from torch.utils.flop_counter import FlopCounterMode

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pmr_net.model_v5 import build_pmrnet_v5  # noqa: E402
from pmr_net.train_v5 import align_gt_illumination_batch, fft_spectral_loss  # noqa: E402


class ONNXWrapper(torch.nn.Module):
    def __init__(self, core: torch.nn.Module, alpha: float = 1.0):
        super().__init__()
        self.core = core
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.core(x, alpha=self.alpha)[0]


def count_4k_macs(model: torch.nn.Module, device: torch.device) -> float:
    # Measure exact FLOPs at 1/4 linear scale (960x544) and scale by 16x for exact 3840x2176 MACs
    # (every op in PMRNet-v5 scales linearly O(HW)!)
    x = torch.randn(1, 3, 544, 960, device=device)
    with torch.inference_mode(), FlopCounterMode(display=False) as fc:
        model(x, alpha=1.0)
    flops_1k = fc.get_total_flops()
    # 1 MAC = 2 FLOPs; 3840x2176 has 16x pixels of 960x544
    macs_4k_t = (flops_1k / 2.0) * 16.0 / 1e12
    return macs_4k_t


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})")

    for var in ["small", "base"]:
        m = build_pmrnet_v5(var).to(device).eval()
        params_m = sum(p.numel() for p in m.parameters()) / 1e6
        macs_t = count_4k_macs(m, device)
        print(f"  [{var:5s}] Params = {params_m:.3f}M | 4K (3840x2176) MACs = {macs_t:.3f}T")

    print("\n--- Testing [base] Training Forward + Backward + Gradients @ 768x768 BS=2 (bf16) ---")
    model = build_pmrnet_v5("base").to(device).train()
    x_in = torch.rand(2, 3, 768, 768, device=device)
    x_gt = torch.rand(2, 3, 768, 768, device=device)

    # Warmup 1 step then measure steady-state 3 steps
    for step_i in range(4):
        if step_i == 1:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
        model.zero_grad(set_to_none=True)
        y_al = align_gt_illumination_batch(x_in, x_gt)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out_r, out_f, out_b, out_2, out_3, d_tone = model(x_in, alpha=1.0, return_aux=True)
            loss = (
                (out_r - x_gt).abs().mean()
                + 0.15 * (out_b - x_gt).abs().mean()
                + 0.45 * fft_spectral_loss(out_r, x_gt)
                + 0.30 * (out_f - y_al).abs().mean()
                + 0.25 * (out_2 - torch.nn.functional.interpolate(x_gt, size=out_2.shape[-2:])).abs().mean()
                + 0.10 * (out_3 - torch.nn.functional.interpolate(x_gt, size=out_3.shape[-2:])).abs().mean()
            )
        loss.backward()
    torch.cuda.synchronize()
    dt_step = (time.perf_counter() - t0) * 1000.0 / 3.0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"  Steady step time (BS=2): {dt_step:.1f} ms | Peak VRAM: {peak_gb:.2f} GB | Est. 4500-img epoch: {dt_step * 2250 / 1000 / 60:.2f} min")

    # Verify non-zero gradients in every critical submodule
    key_checks = {
        "stem": model.stem.weight,
        "green_prior": model.green_prior.scale,
        "enc1_dw_horiz": model.enc1[0].dw_horiz.weight,
        "enc3_dw_diag": model.enc3[0].dw_diag.weight,
        "bot_mdta_temp": model.bottleneck[0].temperature,
        "bot_omni_d4": model.bottleneck[0].omni_d4.weight,
        "bot_axial_row": model.bottleneck[0].ax_row.weight,
        "tone_global_mlp_last": model.tone_head.global_mlp[-1].weight,
        "tone_vig_last": model.tone_head.vig_net[-1].weight,
        "head_1_last": model.head_1[2].weight,
        "head_faithful_last": model.head_faithful[2].weight,
    }
    for k, p in key_checks.items():
        gn = float(p.grad.norm().item()) if p.grad is not None else -1.0
        print(f"  grad[{k:22s}] = {gn:.6e}")
        assert gn > 0.0, f"DEAD GRADIENT in {k}!"

    # Measure steady-state 4K inference speed
    print("\n--- Testing [base] Full 4K (3840x2176) Inference Speed (bf16 & fp32) ---")
    model.eval()
    del x_in, x_gt, out_r, out_f, out_b, out_2, out_3, d_tone, loss
    torch.cuda.empty_cache()
    x_4k = torch.rand(1, 3, 2176, 3840, device=device)
    with torch.inference_mode():
        for name, dt in [("fp32", None), ("bf16", torch.bfloat16)]:
            torch.cuda.reset_peak_memory_stats()
            # warmup
            for _ in range(2):
                if dt is None:
                    _ = model(x_4k, alpha=1.0)
                else:
                    with torch.amp.autocast(device_type="cuda", dtype=dt):
                        _ = model(x_4k, alpha=1.0)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(5):
                if dt is None:
                    _ = model(x_4k, alpha=1.0)
                else:
                    with torch.amp.autocast(device_type="cuda", dtype=dt):
                        _ = model(x_4k, alpha=1.0)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / 5.0
            vram = torch.cuda.max_memory_allocated() / 1e9
            print(f"  4K [{name}]: {ms:.1f} ms/img | Peak VRAM: {vram:.2f} GB")

    # Export dynamic-shape FP16 ONNX and verify ZERO Tanh ops
    print("\n--- Testing Dynamic-Shape FP16 ONNX Export ---")
    out_onnx = Path("/tmp/pmrnet_v5_test_fp16.onnx")
    wrap = ONNXWrapper(model.half(), alpha=1.0).to(device).eval()
    dummy = torch.rand(1, 3, 256, 320, device=device, dtype=torch.float16)
    with torch.inference_mode():
        torch.onnx.export(
            wrap,
            (dummy,),
            str(out_onnx),
            opset_version=17,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch", 2: "height", 3: "width"}, "output": {0: "batch", 2: "height", 3: "width"}},
            dynamo=False,
        )
    om = onnx.load(str(out_onnx))
    ops = sorted({n.op_type for n in om.graph.node})
    print(f"  ONNX size: {out_onnx.stat().st_size / 1e6:.2f} MB | Ops ({len(ops)}): {ops}")
    assert "Tanh" not in ops, "Unexpected Tanh op found in ONNX graph!"
    print("  ZERO Tanh ops confirmed! Ready for DirectML DX12 test.")


if __name__ == "__main__":
    main()
