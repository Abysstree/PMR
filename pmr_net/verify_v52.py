"""Verify PMRNet-v5.2 MACs, balanced gradient flow, VRAM, speed, and zero-Tanh ONNX export."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import onnx
import torch
from torch.utils.flop_counter import FlopCounterMode

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pmr_net.model_v52 import build_pmrnet_v52  # noqa: E402
from pmr_net.train_v5 import fft_spectral_loss  # noqa: E402


class _Wrap(torch.nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, x):
        return self.core(x, alpha=1.0)[0]


def main():
    dev = torch.device("cuda")
    for var in ["small", "base"]:
        m = build_pmrnet_v52(var).to(dev).eval()
        pm = sum(p.numel() for p in m.parameters()) / 1e6
        with torch.inference_mode(), FlopCounterMode(display=False) as fc:
            m(torch.randn(1, 3, 544, 960, device=dev), alpha=1.0)
        macs_4k = (fc.get_total_flops() / 2.0) * 16.0 / 1e12
        print(f"  [v5.2/{var:5s}] Params={pm:.3f}M | 4K MACs={macs_4k:.3f}T", flush=True)

    m = build_pmrnet_v52("base").to(dev).train()
    x_in = torch.rand(2, 3, 768, 768, device=dev)
    x_gt = torch.rand(2, 3, 768, 768, device=dev)
    for i in range(4):
        if i == 1:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ir, ib, o2, o3, _ = m(x_in, alpha=1.0, return_aux=True)
            loss = (ir - x_gt).abs().mean() + 0.15 * (ib - x_gt).abs().mean() + 0.45 * fft_spectral_loss(ir, x_gt)
        loss.backward()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / 3.0
    gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"  [v5.2/base Eager BS=2] {ms:.1f} ms/step ({ms * 2250 / 60000:.2f} min/ep) | VRAM={gb:.2f} GB", flush=True)
    for k, p in [
        ("stem", m.stem.weight),
        ("enc1_b2", m.enc1[0].b2.weight),
        ("enc2_b3", m.enc2[0].b3.weight),
        ("enc3_b3", m.enc3[0].b3.weight),
        ("bot_spatial_b3", m.bottleneck[0].spatial.b3.weight),
        ("bot_mdta_temp", m.bottleneck[0].temperature),
        ("dec3_b3", m.dec3[0].b3.weight),
        ("tone_mlp", m.tone_head.global_mlp[-1].weight),
        ("head_1", m.head_1[2].weight),
    ]:
        gn = p.grad.norm().item() if p.grad is not None else -1.0
        print(f"  grad[{k:16s}] = {gn:.4e}", flush=True)

    # Zero-Tanh ONNX check
    w = _Wrap(m.eval().half()).to(dev)
    out_onnx = Path("/tmp/v52_test.onnx")
    torch.onnx.export(
        w,
        (torch.rand(1, 3, 256, 320, device=dev, dtype=torch.float16),),
        str(out_onnx),
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "b", 2: "h", 3: "w"}, "output": {0: "b", 2: "h", 3: "w"}},
        dynamo=False,
    )
    ops = sorted({n.op_type for n in onnx.load(str(out_onnx)).graph.node})
    print(f"  ONNX size={out_onnx.stat().st_size / 1e6:.2f} MB | ops ({len(ops)}) | Tanh in ops: {'Tanh' in ops}", flush=True)


if __name__ == "__main__":
    main()
