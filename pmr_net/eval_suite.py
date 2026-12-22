"""OOD & Quantitative Evaluation Suite for SG-PMRNet vs Baseline ESDNet.

Generates side-by-side 1:1 inspection strips (Input | Baseline ESDNet | SG-PMRNet | Learned Gate Heatmap)
on:
- Real CS2 HUD frames (verifying $7100 small-text sharpness & zero blur)
- Cross-device Canon 18MP DSLR hard cases (text_03_01 exposure, game_u03_04 11.9px LCD grid, photo_03_02 stars)
- Clean-image identity pass-through test (verifying Clean-PSNR & Mean-Clean-Gate -> 0)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from demo_test import build_model as build_esdnet, load_checkpoint as load_esdnet  # noqa: E402
from pmr_net.model import build_sg_pmrnet  # noqa: E402
from pmr_net.train import compute_psnr, compute_ssim_fast, pad_to_32, unpad  # noqa: E402


@torch.inference_mode()
def run_pair_eval(
    esdnet,
    sg_model,
    img_path: Path,
    device: torch.device,
    max_edge: int = 2560,
):
    with Image.open(img_path) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
    w, h = im.size
    if max_edge > 0 and max(w, h) > max_edge:
        s = max_edge / max(w, h)
        im = im.resize((int(round(w * s)), int(round(h * s))), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    x_pad, pad = pad_to_32(x)

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        y_esd = unpad(esdnet(x_pad)[0], pad).clamp(0.0, 1.0)
        y_sg, _, _, gate_pad = sg_model(x_pad)
        y_sg = unpad(y_sg, pad).clamp(0.0, 1.0)
        gate = unpad(gate_pad, pad).clamp(0.0, 1.0)

    def to_u8(t):
        return (t[0].float().permute(1, 2, 0).mul(255).round().byte().cpu().numpy())

    g_u8 = (gate[0, 0].float().mul(255).round().byte().cpu().numpy())
    gate_rgb = cv2.cvtColor(cv2.applyColorMap(g_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    stats = {
        "image": img_path.name,
        "shape": [int(x.shape[3]), int(x.shape[2])],
        "esd_vs_in_psnr": round(compute_psnr(y_esd, x), 2),
        "sg_vs_in_psnr": round(compute_psnr(y_sg, x), 2),
        "sg_vs_in_ssim": round(compute_ssim_fast(y_sg, x), 4),
        "gate_mean": round(float(gate.mean().item()), 4),
        "gate_p90": round(float(torch.quantile(gate.float().flatten(), 0.90).item()), 4),
        "esd_clip_pct": round(float((y_esd > 0.99).float().mean().item() * 100.0), 2),
        "sg_clip_pct": round(float((y_sg > 0.99).float().mean().item() * 100.0), 2),
    }
    return to_u8(x), to_u8(y_esd), to_u8(y_sg), gate_rgb, stats


def main():
    p = argparse.ArgumentParser(description="Compare Baseline ESDNet vs SG-PMRNet on OOD real photos & frames.")
    p.add_argument("--sg-ckpt", type=Path, required=True)
    p.add_argument("--esd-ckpt", type=Path, default=REPO_ROOT / "baselines/UHDM/pretrain_model/uhdm_checkpoint.pth")
    p.add_argument("--inputs", type=Path, nargs="+", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--max-edge", type=int, default=2560)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    esd = build_esdnet("base").to(device).eval()
    load_esdnet(esd, args.esd_ckpt, device)

    sg = build_sg_pmrnet("base", device=device).eval()
    ck = torch.load(str(args.sg_ckpt), map_location=device, weights_only=False)
    sg.load_state_dict(ck["model"] if "model" in ck else ck)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for inp in args.inputs:
        if not inp.is_file():
            continue
        x_u8, esd_u8, sg_u8, g_u8, st = run_pair_eval(esd, sg, inp, device, max_edge=args.max_edge)
        results.append(st)
        strip = np.concatenate([x_u8, esd_u8, sg_u8, g_u8], axis=1)
        if strip.shape[1] > 3200:
            sc = 3200 / strip.shape[1]
            strip = cv2.resize(strip, (3200, int(round(strip.shape[0] * sc))), interpolation=cv2.INTER_AREA)
        Image.fromarray(strip).save(args.out_dir / f"{inp.stem}_compare.jpg", quality=92)
        print(json.dumps(st))

    (args.out_dir / "ood_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
