"""Pre-flight verification of PMRNet-v6: Params, exact 4K MACs, VRAM, speed, gradient flow, ONNX FP16."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import onnx
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from demo_test import build_model as build_esdnet  # noqa: E402
from pmr_net.model_v6 import build_pmrnet_v6  # noqa: E402
from pmr_net.train_g4_ft20 import OfficialMultiScaleVGG  # noqa: E402


def count_macs_4k(model: nn.Module, h: int = 2176, w: int = 3840) -> float:
    """Hook-based exact Conv2d/Linear MAC counter at 4K (meta/cuda friendly)."""
    macs = 0.0
    hooks = []

    def conv_hook(m: nn.Conv2d, inp, out):
        nonlocal macs
        _, cout, oh, ow = out.shape
        kh, kw = m.kernel_size
        cin_g = m.in_channels // m.groups
        macs += float(cout) * oh * ow * kh * kw * cin_g

    def lin_hook(m: nn.Linear, inp, out):
        nonlocal macs
        macs += float(out.numel()) * m.in_features

    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(lin_hook))

    dev = next(model.parameters()).device
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x = torch.randn(1, 3, h, w, device=dev)
        _ = model(x)
    for hk in hooks:
        hk.remove()
    return macs / 1e12


class _ONNXFP16(nn.Module):
    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.core(x.half())[0].float()


def main():
    dev = torch.device("cuda")
    v61 = "--v61" in sys.argv
    cfg = {"use_green_prior": False, "residual_output": False} if v61 else {}
    m = build_pmrnet_v6(**cfg).to(dev)
    n_params = sum(p.numel() for p in m.parameters()) / 1e6

    # 1. Exact 4K MACs vs ESDNet-Base
    m.eval()
    v6_tmacs = count_macs_4k(m)
    esd = build_esdnet("base").to(dev).eval()
    esd_tmacs = count_macs_4k(esd)
    del esd
    torch.cuda.empty_cache()

    # 2. 4K inference VRAM & latency (bf16 & fp32)
    torch.cuda.reset_peak_memory_stats()
    x4k = torch.randn(1, 3, 2176, 3840, device=dev)
    with torch.inference_mode():
        _ = m(x4k)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            _ = m(x4k)
        torch.cuda.synchronize()
        ms_fp32 = (time.perf_counter() - t0) * 1000 / 3
    vram_4k = torch.cuda.max_memory_allocated() / (1024**3)
    del x4k
    torch.cuda.empty_cache()

    # 3. Training step (768x768, BS=2, bf16 + OfficialMultiScaleVGG) + per-stage gradient audit
    m.train()
    loss_fn = OfficialMultiScaleVGG(1.0, 1.0).to(dev)
    x_tr = torch.rand(2, 3, 768, 768, device=dev)
    gt_tr = torch.rand(2, 3, 768, 768, device=dev)
    torch.cuda.reset_peak_memory_stats()
    for i in range(4):
        if i == 1:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o1, o2, o3 = m(x_tr)
            loss, _, _ = loss_fn(o1, o2, o3, gt_tr)
        loss.backward()
    torch.cuda.synchronize()
    ms_step = (time.perf_counter() - t0) * 1000 / 3
    vram_tr = torch.cuda.max_memory_allocated() / (1024**3)

    stage_grads = {}
    for stage in ("stem", "enc1", "enc2", "enc3", "bot", "ffsc3", "ffsc1", "dec3", "dec2", "dec1", "head1"):
        mod = getattr(m, stage)
        gs = [p.grad.detach().float().abs().mean().item() for p in mod.parameters() if p.grad is not None]
        stage_grads[stage] = sum(gs) / max(1, len(gs))
    g_ratio = max(stage_grads.values()) / max(1e-12, min(stage_grads.values()))

    # 4. FP16 ONNX Export Check
    m_fp16 = build_pmrnet_v6(**cfg).eval().half().to(dev)
    wrap = _ONNXFP16(m_fp16).eval()
    out_onnx = Path("/tmp/pmrnet_v6_check.onnx")
    torch.onnx.export(
        wrap,
        torch.randn(1, 3, 256, 256, device=dev, dtype=torch.float32),
        str(out_onnx),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {2: "height", 3: "width"}, "output": {2: "height", 3: "width"}},
        dynamo=False,
    )
    om = onnx.load(str(out_onnx))
    ops = sorted({n.op_type for n in om.graph.node})
    onnx_mb = out_onnx.stat().st_size / (1024 * 1024)
    out_onnx.unlink(missing_ok=True)

    print("================ PMRNet-v6 PRE-FLIGHT AUDIT ================")
    print(f"  Params          : {n_params:.3f} M")
    print(f"  4K MACs (3840p) : {v6_tmacs:.3f} T  (vs ESDNet-Base {esd_tmacs:.3f} T -> {(1 - v6_tmacs/esd_tmacs)*100:+.1f}% compute saved)")
    print(f"  4K fp32 Infer   : {ms_fp32:.1f} ms/img | Peak VRAM: {vram_4k:.2f} GB")
    print(f"  Train 768 BS=2  : {ms_step:.1f} ms/step (~{ms_step*2250/1000:.0f}s/ep uncompiled) | Peak VRAM: {vram_tr:.2f} GB")
    print(f"  ONNX FP16       : {onnx_mb:.2f} MB | Tanh={'Tanh' in ops} | Ops={len(ops)}")
    print("  Step-0 Mean |grad| per stage:")
    for k, v in stage_grads.items():
        print(f"    {k:8s}: {v:.3e}")
    print(f"  Grad max/min ratio: {g_ratio:.1f}x")
    assert "Tanh" not in ops, "Tanh found in ONNX!"
    assert g_ratio < 100.0, f"Gradient imbalance too high: {g_ratio:.1f}x!"
    print("ALL PMRNet-v6 PRE-FLIGHT CHECKS PASSED!")


if __name__ == "__main__":
    main()
