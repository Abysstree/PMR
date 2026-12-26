import sys
import time
import warnings
from pathlib import Path

import onnx
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines" / "UHDM"))

from pmr_net.model_v7 import build_pmrnet_v72  # noqa: E402


def profile_exact(m: nn.Module):
    x = torch.randn(1, 3, 256, 256)
    scale = (3840 * 2160) / (256 * 256)
    tot_mac = [0.0]
    hooks = []
    for mod in m.modules():
        if isinstance(mod, nn.Conv2d):
            def fn(mod, inp, out):
                h, w = out.shape[2], out.shape[3]
                tot_mac[0] += (
                    (mod.in_channels // mod.groups)
                    * mod.out_channels
                    * mod.kernel_size[0]
                    * mod.kernel_size[1]
                    * h
                    * w
                    * scale
                    / 1e12
                )
            hooks.append(mod.register_forward_hook(fn))
    with torch.no_grad():
        m(x)
    for h in hooks:
        h.remove()
    return sum(p.numel() for p in m.parameters()) / 1e6, tot_mac[0]


class _ONNXFP16(nn.Module):
    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.core(x.half())[0].float()


def main():
    m = build_pmrnet_v72().eval()
    p, macs = profile_exact(m)
    print(f"PMRNet-v7.2: Params={p:.3f}M (target <=12.60M) | 4K MACs={macs:.3f}T (target <=0.730T)", flush=True)

    device = torch.device("cuda")
    m = m.to(device)
    x4k = torch.randn(1, 3, 2176, 3840, device=device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for _ in range(2):
            _ = m(x4k)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            _ = m(x4k)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / 5.0
    vram = torch.cuda.max_memory_allocated() / (1024**3)
    print(f"4K fp32: {ms:.1f} ms | Peak VRAM: {vram:.2f} GB (MZNet-M: 704 ms / 9.27 GB)", flush=True)

    del m, x4k
    torch.cuda.empty_cache()

    m_tr = build_pmrnet_v72().to(device).train()
    xt = torch.randn(2, 3, 768, 768, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o1, o2, o3 = m_tr(xt)
        loss = o1.abs().mean() + o2.abs().mean() + o3.abs().mean()
    loss.backward()
    n_grad = sum(1 for pr in m_tr.parameters() if pr.grad is not None and torch.isfinite(pr.grad).all())
    n_tot = sum(1 for _ in m_tr.parameters())
    print(f"Train grad check: {n_grad}/{n_tot} finite | o1={tuple(o1.shape)} o2={tuple(o2.shape)} o3={tuple(o3.shape)}", flush=True)

    onnx_p = ROOT / "outputs" / "deploy" / "pmrnet_v72_fp16_check.onnx"
    onnx_p.parent.mkdir(parents=True, exist_ok=True)
    wrap = _ONNXFP16(build_pmrnet_v72().eval().half().cpu())
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        torch.onnx.export(
            wrap,
            torch.randn(1, 3, 256, 256),
            str(onnx_p),
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "h", 3: "w"}},
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    tracer_warns = [str(w.message) for w in wrec if "TracerWarning" in str(w.category)]
    om = onnx.load(str(onnx_p))
    ops = sorted({n.op_type for n in om.graph.node})
    mb = onnx_p.stat().st_size / (1024**2)
    has_tanh = "Tanh" in ops
    has_erf = "Erf" in ops
    has_cs = "CumSum" in ops
    print(
        f"ONNX FP16: {mb:.2f} MB | {len(ops)} ops | Tanh={has_tanh} | Erf={has_erf} | CumSum={has_cs} | TracerWarnings={len(tracer_warns)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
