"""15-second pre-flight check for Arena 1 (ESDNet-G4) and Arena 2 (NAFNet-Pyr) vs ESDNet-Base."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from demo_test import build_model as build_esdnet  # noqa: E402
from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM  # noqa: E402
from pmr_net.losses import charbonnier_loss  # noqa: E402
from pmr_net.model_esd_g4 import build_esdnet_g4  # noqa: E402
from pmr_net.model_naf_pyr import build_nafnet_pyr  # noqa: E402
from pmr_net.train_v5 import OfficialCropDataset, build_optimizer, fft_spectral_loss  # noqa: E402


class _Wrap(torch.nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c

    def forward(self, x):
        return self.c(x, alpha=1.0)[0]


def main():
    dev = torch.device("cuda")
    pairs = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/train/train"))[:8]
    ds = OfficialCropDataset(pairs, crop_size=256, p_clean=0.0)
    b0, b1 = ds[0], ds[1]
    x_in = torch.stack([b0["in_img"], b1["in_img"]]).to(dev)
    x_gt = torch.stack([b0["gt_img"], b1["gt_img"]]).to(dev)
    ssim_fn = OfficialUHDMSSIM().to(dev)

    specs = [
        ("esdnet_base", lambda: build_esdnet("base"), True, 3e-4),
        ("esdnet_g4  ", lambda: build_esdnet_g4(), False, 3e-4),
        ("nafnet_pyr ", lambda: build_nafnet_pyr(), False, 8e-4),
    ]

    for name, fn, is_esd, lr in specs:
        torch.manual_seed(0)
        m = fn().to(dev).eval()
        pm = sum(p.numel() for p in m.parameters()) / 1e6
        with torch.inference_mode(), FlopCounterMode(display=False) as fc:
            _ = m(torch.randn(1, 3, 544, 960, device=dev))
        macs_4k = (fc.get_total_flops() / 2.0) * 16.0 / 1e12

        # 30-step real-UHDM convergence check
        m.train()
        opt = build_optimizer(m, lr=lr, weight_decay=1e-4)
        hist = []
        for s in range(30):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if is_esd:
                    o1, o2, o3 = m(x_in)
                    l_rec = charbonnier_loss(o1, x_gt)
                else:
                    o1, ob, o2, o3, _ = m(x_in, alpha=1.0, return_aux=True)
                    l_rec = charbonnier_loss(o1, x_gt) + 0.15 * charbonnier_loss(ob, x_gt)
                loss = l_rec + 0.45 * fft_spectral_loss(o1, x_gt) + 0.10 * (1.0 - ssim_fn(o1, x_gt))
                g2 = F.interpolate(x_gt, size=o2.shape[-2:], mode="bilinear", align_corners=False)
                g3 = F.interpolate(x_gt, size=o3.shape[-2:], mode="bilinear", align_corners=False)
                loss = loss + 0.30 * (0.7 * charbonnier_loss(o2, g2) + 0.3 * charbonnier_loss(o3, g3))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            if s in (0, 10, 29):
                with torch.no_grad():
                    oc = o1.float().clamp(0, 1)
                    psnr = -10.0 * np.log10(((oc - x_gt) ** 2).mean().item() + 1e-12)
                    sv = ssim_fn(oc, x_gt).item()
                    hist.append(f"s{s}:{psnr:.2f}/{sv:.3f}")

        # 768x768 BS=2 peak VRAM check + ONNX zero-Tanh check
        del opt
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        xb = torch.rand(2, 3, 768, 768, device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = m(xb)[0] if is_esd else m(xb, alpha=1.0, return_aux=True)[0]
        out.mean().backward()
        vram = torch.cuda.max_memory_allocated() / 1e9

        onnx_ok = "N/A"
        if not is_esd:
            w = _Wrap(m.eval().half()).to(dev)
            op = Path(f"/tmp/{name.strip()}_test.onnx")
            torch.onnx.export(
                w,
                (torch.rand(1, 3, 256, 320, device=dev, dtype=torch.float16),),
                str(op),
                opset_version=17,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={"input": {0: "b", 2: "h", 3: "w"}, "output": {0: "b", 2: "h", 3: "w"}},
                dynamo=False,
            )
            ops = {n.op_type for n in onnx.load(str(op)).graph.node}
            onnx_ok = f"{op.stat().st_size / 1e6:.1f}MB,Tanh={'Tanh' in ops}"

        print(f"[{name}] Params={pm:6.3f}M | 4K MACs={macs_4k:.3f}T | BS2 VRAM={vram:.2f}GB | ONNX={onnx_ok} | 30-step: {' -> '.join(hist)}", flush=True)
        del m, xb, out
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
