"""Pre-flight Hardware, Budget, Gradient, & ONNX FP16 Verification for PMRNet-v7.3 & PMRNet-v8.1.

Strictly enforces every research & deployment gate BEFORE burning 2h GPU per training run:
- Exact Params (M) & 4K (2176x3840) MACs (T) — INCLUDING analytical `F.conv2d`/`F.conv_transpose2d`
  COLA-DCT/IDCT operations in v8.1 via TorchDispatchMode or exact formula hook!
- COLA 8x8 Hann 2D-DCT Perfect Reconstruction error (< 1e-5) for v8.1.
- Live 4K fp32 latency (ms) and Peak VRAM (GB) on RTX 5070 Ti.
- Finite forward + backward gradients on 768x768 BS=2 training batch.
- Single-file `dynamo=False, opset=17` FP16 ONNX export with ZERO `Tanh`, ZERO `Erf`, ZERO `CumSum`,
  and ZERO `TracerWarning`!
"""

from __future__ import annotations

import argparse
import io
import sys
import time
import warnings
from pathlib import Path

import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))

from pmr_net.model_v7 import build_pmrnet_v73, build_pmrnet_v74, build_pmrnet_v75  # noqa: E402
from pmr_net.model_v8 import COLALSAN, _build_cola_dct8_basis, build_pmrnet_v81, build_pmrnet_v82  # noqa: E402


def count_conv_macs_4k(model: nn.Module, h: int = 2176, w: int = 3840) -> tuple[float, float]:
    """Return (conv_module_macs_T, total_macs_incl_functional_cola_T) at (1, 3, h, w)."""
    mod_macs = [0]
    cola_macs = [0]
    handles = []

    def _conv_hook(m: nn.Conv2d, inp, out):
        _, c_out, oh, ow = out.shape
        k_ops = m.kernel_size[0] * m.kernel_size[1] * (m.in_channels // m.groups)
        mod_macs[0] += c_out * oh * ow * k_ops

    def _cola_hook(m: COLALSAN, inp, out):
        x = inp[0]
        _, _, ih, iw = x.shape
        hb = (ih + ((4 - ih % 4) % 4) + 8 - 8) // 4 + 1
        wb = (iw + ((4 - iw % 4) % 4) + 8 - 8) // 4 + 1
        # DCT conv2d (64 * 64 * hb * wb * m) + IDCT conv_transpose2d (64 * 64 * hb * wb * m) + spec_nbr_avg (64 * 64 * hb * wb * m)
        cola_macs[0] += m.spec_ch * hb * wb * (64 * 64 * 3)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(_conv_hook))
        elif isinstance(m, COLALSAN):
            handles.append(m.register_forward_hook(_cola_hook))

    # Run at H/4 scale (544x960) and multiply exact spatial MACs by 16x for exact 4K analytic count in <0.2s!
    device = next(model.parameters()).device
    x_q = torch.randn(1, 3, h // 4, w // 4, device=device)
    with torch.inference_mode():
        _ = model(x_q)
    for hh in handles:
        hh.remove()
    m_t = mod_macs[0] * 16.0 / 1e12
    c_t = cola_macs[0] * 16.0 / 1e12
    return round(m_t, 4), round(m_t + c_t, 4)


def verify_model(tag: str, model: nn.Module, max_params_m: float, max_macs_t: float, max_vram_gb: float) -> bool:
    device = torch.device("cuda")
    model = model.to(device).eval()
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    mod_t, tot_t = count_conv_macs_4k(model)

    # 1. Live 4K fp32 latency & VRAM
    x4k = torch.randn(1, 3, 2176, 3840, device=device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for _ in range(2):
            o1, o2, o3 = model(x4k)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            o1, o2, o3 = model(x4k)
        torch.cuda.synchronize()
        ms = round((time.perf_counter() - t0) * 1000.0 / 5.0)
    vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    assert o1.shape == (1, 3, 2176, 3840) and o2.shape == (1, 3, 1088, 1920) and o3.shape == (1, 3, 544, 960)
    del x4k, o1, o2, o3
    torch.cuda.empty_cache()

    # 2. Finite forward + backward gradients on 768x768 BS=2
    model.train()
    xb = torch.rand(2, 3, 768, 768, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y1, y2, y3 = model(xb)
        loss = y1.abs().mean() + y2.abs().mean() + y3.abs().mean()
    loss.backward()
    bad_grads = [n for n, p in model.named_parameters() if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
    model.zero_grad(set_to_none=True)
    del xb, y1, y2, y3, loss
    torch.cuda.empty_cache()

    # 3. Single-file ONNX FP16 DirectML verification (dynamo=False, opset=17)
    class _Wrap(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            return self.net(x)[0]

    model_cpu = model.eval().cpu().half()
    buf = io.BytesIO()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.onnx.export(
            _Wrap(model_cpu),
            torch.randn(1, 3, 256, 256, dtype=torch.float16),
            buf,
            opset_version=17,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "h", 3: "w"}},
            dynamo=False,
        )
    tracer_warns = [str(w.message) for w in caught if "Tracer" in w.category.__name__]
    onnx_bytes = buf.getvalue()
    om = onnx.load_from_string(onnx_bytes)
    ops = sorted({n.op_type for n in om.graph.node})
    forbidden = [op for op in ("Tanh", "Erf", "CumSum", "Loop", "If") if op in ops]
    onnx_mb = round(len(onnx_bytes) / (1024 * 1024), 2)

    ok = (
        params_m <= max_params_m
        and tot_t <= max_macs_t
        and vram_gb <= max_vram_gb
        and len(bad_grads) == 0
        and len(forbidden) == 0
        and len(tracer_warns) == 0
    )
    print(f"================ VERIFY {tag} ================", flush=True)
    print(f"  Params      : {params_m:.3f} M   (limit <= {max_params_m:.2f} M) -> {'PASS' if params_m <= max_params_m else 'FAIL'}", flush=True)
    print(f"  4K MACs     : {tot_t:.3f} T (conv={mod_t:.3f} T) (limit <= {max_macs_t:.3f} T) -> {'PASS' if tot_t <= max_macs_t else 'FAIL'}", flush=True)
    print(f"  4K fp32 HW  : {ms} ms | Peak VRAM {vram_gb:.2f} GB (limit <= {max_vram_gb:.2f} GB) -> {'PASS' if vram_gb <= max_vram_gb else 'FAIL'}", flush=True)
    print(f"  Gradients   : bad={len(bad_grads)} -> {'PASS' if not bad_grads else bad_grads[:5]}", flush=True)
    print(f"  ONNX FP16   : {onnx_mb:.2f} MB | {len(ops)} ops | forbidden={forbidden} | TracerWarnings={len(tracer_warns)}", flush=True)
    print(f"  OVERALL     : {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["v73", "v74", "v75", "v81", "v82", "both", "v75_v82"], default="v75_v82")
    args = ap.parse_args()

    # Check COLA 8x8 Hann 2D-DCT Perfect Reconstruction
    basis, _, _ = _build_cola_dct8_basis()
    x_test = torch.randn(2, 1, 64, 64)
    xp = F.pad(x_test, (4, 4, 4, 4), mode="reflect")
    rec = F.conv_transpose2d(F.conv2d(xp, basis, stride=4), basis, stride=4)[:, :, 4:68, 4:68]
    pr_err = float((rec - x_test).abs().max().item())
    print(f"[COLA-DCT8 PR Check] max abs error = {pr_err:.2e} -> {'PASS' if pr_err < 1e-5 else 'FAIL'}", flush=True)
    assert pr_err < 1e-5

    ok_all = True
    if args.arch in ("v73", "both"):
        ok_all &= verify_model("PMRNet-v7.3", build_pmrnet_v73(), max_params_m=12.60, max_macs_t=0.730, max_vram_gb=5.20)
    if args.arch == "v74":
        ok_all &= verify_model("PMRNet-v7.4", build_pmrnet_v74(), max_params_m=12.60, max_macs_t=0.730, max_vram_gb=5.20)
    if args.arch in ("v75", "v75_v82"):
        ok_all &= verify_model("PMRNet-v7.5", build_pmrnet_v75(), max_params_m=12.60, max_macs_t=0.730, max_vram_gb=5.20)
    if args.arch in ("v81", "both"):
        ok_all &= verify_model("PMRNet-v8.1", build_pmrnet_v81(), max_params_m=12.20, max_macs_t=0.700, max_vram_gb=5.40)
    if args.arch in ("v82", "v75_v82"):
        ok_all &= verify_model("PMRNet-v8.2", build_pmrnet_v82(), max_params_m=12.20, max_macs_t=0.700, max_vram_gb=5.40)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
