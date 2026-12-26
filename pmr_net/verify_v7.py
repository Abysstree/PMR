"""Pre-flight audit of PMRNet-v7 directly side-by-side with Official MZNet-M on RTX 5070 Ti."""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import onnx
import torch
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from pmr_net.model_v7 import build_pmrnet_v7  # noqa: E402
from pmr_net.train_g4_ft20 import OfficialMultiScaleVGG  # noqa: E402


def _load_mznet_m():
    mz_dir = REPO_ROOT / "baselines" / "MZNet"
    spec = importlib.util.spec_from_file_location("mznet_mod", str(mz_dir / "models" / "mznet.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def d2n(d):
        ns = argparse.Namespace()
        for k, v in d.items():
            setattr(ns, k, d2n(v) if isinstance(v, dict) else v)
        return ns

    cfg = d2n(yaml.safe_load((mz_dir / "configs" / "UHDM_m.yml").read_text(encoding="utf-8")))
    return mod.MZNet(cfg)


def count_macs_4k(model: nn.Module, h: int = 2176, w: int = 3840) -> float:
    macs = 0.0
    hooks = []

    def ch(m, inp, out):
        nonlocal macs
        _, co, oh, ow = out.shape
        macs += float(co) * oh * ow * m.kernel_size[0] * m.kernel_size[1] * (m.in_channels // m.groups)

    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(ch))
    dev = next(model.parameters()).device
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = model(torch.randn(1, 3, h, w, device=dev))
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
    v71 = "--v71" in sys.argv
    v7_cfg = {"local_only": True} if v71 else {}
    v7_label = "PMRNet-v7.1 (Local)" if v71 else "PMRNet-v7 (Ours)"
    loss_fn = OfficialMultiScaleVGG(1.0, 1.0).to(dev)

    for nm, builder, is_mz in [
        ("MZNet-M (Official)", _load_mznet_m, True),
        (v7_label, lambda: build_pmrnet_v7(**v7_cfg), False),
    ]:
        m = builder().to(dev).eval()
        n_p = sum(p.numel() for p in m.parameters()) / 1e6
        tmacs = count_macs_4k(m)

        # 4K fp32 inference speed & VRAM
        torch.cuda.reset_peak_memory_stats()
        x4k = torch.randn(1, 3, 2176, 3840, device=dev)
        with torch.inference_mode():
            _ = m(x4k)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(3):
                _ = m(x4k)
            torch.cuda.synchronize()
            ms_4k = (time.perf_counter() - t0) * 1000 / 3
        vram_4k = torch.cuda.max_memory_allocated() / 1024**3
        del x4k
        torch.cuda.empty_cache()

        # Train 768 BS=2 speed, VRAM, and gradient audit
        m.train()
        x_tr = torch.rand(2, 3, 768, 768, device=dev)
        gt_tr = torch.rand(2, 3, 768, 768, device=dev)
        torch.cuda.reset_peak_memory_stats()
        for i in range(4):
            if i == 1:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            m.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if is_mz:
                    o3, o2, o1 = m(x_tr)  # mznet returns (out2=H/4, out3=H/2, pred=H)
                else:
                    o1, o2, o3 = m(x_tr)
                loss, _, _ = loss_fn(o1, o2, o3, gt_tr)
            loss.backward()
        torch.cuda.synchronize()
        ms_tr = (time.perf_counter() - t0) * 1000 / 3
        vram_tr = torch.cuda.max_memory_allocated() / 1024**3
        print(
            f"[{nm:18s}] Params={n_p:6.3f}M | 4K_MACs={tmacs:.3f}T | 4K_fp32={ms_4k:6.1f}ms ({vram_4k:.2f}GB) | "
            f"Train768={ms_tr:5.1f}ms/step ({vram_tr:.2f}GB)",
            flush=True,
        )
        if not is_mz:
            for k in ("intro", "encoders", "bot", "ffscs", "decoders", "final_refine", "ending"):
                mod = getattr(m, k)
                gs = [p.grad.detach().float().abs().mean().item() for p in mod.parameters() if p.grad is not None]
                print(f"    v7 grad {k:13s}: {sum(gs)/max(1,len(gs)):.3e}", flush=True)
        del m
        torch.cuda.empty_cache()

    # FP16 ONNX export verification for PMRNet-v7 / v7.1
    m16 = build_pmrnet_v7(**v7_cfg).eval().half().to(dev)
    wrap = _ONNXFP16(m16).eval()
    out_onnx = Path("/tmp/pmrnet_v7_check.onnx")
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
    mb = out_onnx.stat().st_size / (1024 * 1024)
    out_onnx.unlink(missing_ok=True)
    print(f"[PMRNet-v7 ONNX FP16] {mb:.2f} MB | Tanh={'Tanh' in ops} | Erf={'Erf' in ops} | Ops={len(ops)}", flush=True)
    assert "Tanh" not in ops and "Erf" not in ops
    print("ALL PMRNet-v7 PRE-FLIGHT CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
