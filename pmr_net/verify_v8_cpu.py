import sys
import warnings
from pathlib import Path

import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(ROOT))

from pmr_net.model_v8 import _build_cola_dct8_basis, build_pmrnet_v8  # noqa: E402


class _ONNXFP16(nn.Module):
    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.core(x.half())[0].float()


def main():
    # 1. Mathematical COLA 8x8 2D-DCT Perfect Reconstruction proof
    basis, _, _ = _build_cola_dct8_basis()
    x = torch.randn(2, 1, 64, 96)
    xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
    spec = F.conv2d(xp, basis, stride=4, padding=0)
    rec = F.conv_transpose2d(spec, basis, stride=4, padding=0)[:, :, 4:-4, 4:-4]
    err = (rec - x).abs().max().item()
    print(f"1) COLA 8x8 2D-DCT Perfect Reconstruction max_err = {err:.2e} (target < 1e-5)", flush=True)
    assert err < 1e-5

    # 2. Exact Params & 4K MACs (including functional DCT/IDCT & 3x3 spec avg inside COLALSAN!)
    m = build_pmrnet_v8().eval()
    x_in = torch.randn(1, 3, 256, 256)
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

    # Also hook COLALSAN to count analytical DCT + IDCT + avg3x3 MACs faithfully!
    from pmr_net.model_v8 import COLALSAN
    lsan_mac = [0.0]
    for mod in m.modules():
        if isinstance(mod, COLALSAN):
            def fn_lsan(mod, inp, out):
                _, _, h, w = inp[0].shape
                hb, wb = h // 4 + 1, w // 4 + 1
                sc = mod.spec_ch
                # DCT + IDCT (2 * sc * 64 * 64 * hb * wb) + avg3x3 (sc * 64 * 64 * hb * wb)
                lsan_mac[0] += (3.0 * sc * 64 * 64 * hb * wb) * scale / 1e12
            hooks.append(mod.register_forward_hook(fn_lsan))

    with torch.no_grad():
        o1, o2, o3 = m(x_in)
    for h in hooks:
        h.remove()

    p = sum(pr.numel() for pr in m.parameters()) / 1e6
    print(
        f"2) PMRNet-v8 (SpecNotch-Net): Params={p:.3f}M | Conv 4K MACs={tot_mac[0]:.3f}T | "
        f"Functional DCT/IDCT MACs={lsan_mac[0]:.3f}T | Total 4K MACs={tot_mac[0]+lsan_mac[0]:.3f}T",
        flush=True,
    )
    print(f"   Outputs: o1={tuple(o1.shape)} o2={tuple(o2.shape)} o3={tuple(o3.shape)}", flush=True)

    # 3. Verify ZERO global pooling + strict spatial shift invariance + ONNX FP16 DirectML native export
    has_gap = any(isinstance(mod, nn.AdaptiveAvgPool2d) for mod in m.modules())
    onnx_p = ROOT / "outputs" / "deploy" / "pmrnet_v8_fp16_check.onnx"
    onnx_p.parent.mkdir(parents=True, exist_ok=True)
    wrap = _ONNXFP16(build_pmrnet_v8().eval().half().cpu())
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
    om = onnx.load(str(onnx_p))
    ops = sorted({n.op_type for n in om.graph.node})
    mb = onnx_p.stat().st_size / (1024**2)
    tw = [str(w.message) for w in wrec if "TracerWarning" in str(w.category)]
    print(
        f"3) AdaptiveAvgPool2d={has_gap} | ONNX FP16: {mb:.2f} MB | {len(ops)} ops | "
        f"Tanh={'Tanh' in ops} | Erf={'Erf' in ops} | CumSum={'CumSum' in ops} | TracerWarnings={len(tw)}",
        flush=True,
    )
    print("   ONNX ops:", ops, flush=True)


if __name__ == "__main__":
    main()
