"""Reproducible benchmark suite comparing Baseline ESDNet vs SG-PMRNet on UHDM Test.

Measures three critical axes on the exact same test split:
1. Standard 4K/1080p Moiré Restoration (PSNR, SSIM, LPIPS)
2. Platform-Compressed Moiré (YUV420p 4:2:0 + JPEG Q=72 DCT, simulating Douyin/Bilibili)
3. Clean-Identity Preservation (feeding GT directly -> measures unconditional blur/degradation!)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from demo_test import build_model as build_esdnet, load_checkpoint as load_esdnet  # noqa: E402
from pmr_net.data import align_gt_illumination, discover_fhdmi_pairs, discover_uhdm_pairs, simulate_yuv420_dct_degradation  # noqa: E402
from pmr_net.model import build_sg_pmrnet  # noqa: E402
from pmr_net.train import compute_psnr, compute_ssim_fast, pad_to_32, unpad  # noqa: E402


def _read_u8(p: Path, max_edge: int) -> np.ndarray:
    with Image.open(p) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    if max_edge > 0 and max(arr.shape[:2]) > max_edge:
        h, w = arr.shape[:2]
        s = max_edge / max(h, w)
        arr = cv2.resize(arr, (max(32, int(round(w * s))), max(32, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    return arr


def _to_t(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description="Benchmark ESDNet or SG-PMRNet on UHDM Test.")
    p.add_argument("--arch", choices=["esdnet", "sg_pmrnet"], required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--test-dir", type=Path, default=Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))
    p.add_argument("--dataset-type", choices=["uhdm", "fhdmi"], default="uhdm")
    p.add_argument("--fhdmi-val-count", type=int, default=200)
    p.add_argument("--max-images", type=int, default=100, help="0 = all images")
    p.add_argument("--max-edge", type=int, default=1920, help="0 = native 4K")
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--no-local-csaf", action="store_true")
    p.add_argument("--hybrid-csaf", action="store_true")
    p.add_argument("--no-gated-residual", action="store_true")
    p.add_argument("--no-ycbcr-haar", action="store_true")
    p.add_argument("--zero-dc-haar", action="store_true")
    p.add_argument("--align-illum", action="store_true", help="Evaluate against illumination-aligned GT (pure demoiréing fidelity).")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dataset_type == "fhdmi":
        pairs = discover_fhdmi_pairs(args.test_dir, split="val", val_count=args.fhdmi_val_count)
    else:
        pairs = discover_uhdm_pairs(args.test_dir)
    if args.max_images > 0:
        pairs = pairs[: args.max_images]
    if not pairs:
        raise FileNotFoundError(f"No {args.dataset_type} pairs in {args.test_dir}")

    if args.arch == "esdnet":
        model = build_esdnet("base").to(device).eval()
        load_esdnet(model, args.ckpt, device)
    else:
        model = build_sg_pmrnet(
            "base",
            use_local_csaf=(not args.no_local_csaf) or args.hybrid_csaf,
            hybrid_csaf=args.hybrid_csaf,
            use_gated_residual=not args.no_gated_residual,
            use_ycbcr_haar=not args.no_ycbcr_haar,
            zero_dc_haar=args.zero_dc_haar,
            device=device,
        ).eval()
        ck = torch.load(str(args.ckpt), map_location=device, weights_only=False)
        model.load_state_dict(ck["model"] if "model" in ck else ck)

    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    def forward_img(x: torch.Tensor):
        xp, pad = pad_to_32(x)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if args.arch == "esdnet":
                yp = model(xp)[0]
                gp = torch.ones((1, 1, xp.shape[2], xp.shape[3]), device=device, dtype=yp.dtype)
            else:
                yp, _, _, gp = model(xp)
        return unpad(yp, pad).clamp(0.0, 1.0), unpad(gp, pad).clamp(0.0, 1.0)

    def lpips_score(a: torch.Tensor, b: torch.Tensor) -> float:
        # Compute LPIPS at <=1024px to keep VRAM bounded and fast
        h, w = a.shape[-2:]
        if max(h, w) > 1024:
            s = 1024 / max(h, w)
            sz = (int(round(h * s)), int(round(w * s)))
            a = torch.nn.functional.interpolate(a.float(), size=sz, mode="bilinear", align_corners=False)
            b = torch.nn.functional.interpolate(b.float(), size=sz, mode="bilinear", align_corners=False)
        else:
            a, b = a.float(), b.float()
        return float(lpips_fn(a * 2.0 - 1.0, b * 2.0 - 1.0).item())

    moire_psnr, moire_ssim, moire_lpips, moire_gate = [], [], [], []
    comp_psnr, comp_ssim, comp_lpips = [], [], []
    clean_psnr, clean_ssim, clean_lpips, clean_gate = [], [], [], []

    rng = random.Random(2026)
    t0 = time.perf_counter()
    for mp, gp in tqdm(pairs, desc=f"Bench {args.arch}"):
        in_u8 = _read_u8(mp, args.max_edge)
        gt_u8 = _read_u8(gp, args.max_edge)
        if args.align_illum:
            gt_u8 = align_gt_illumination(in_u8, gt_u8)
        comp_u8 = simulate_yuv420_dct_degradation(in_u8, rng)

        x_in = _to_t(in_u8, device)
        x_comp = _to_t(comp_u8, device)
        x_gt = _to_t(gt_u8, device)

        # 1. Standard Moiré
        y_m, g_m = forward_img(x_in)
        moire_psnr.append(compute_psnr(y_m, x_gt))
        moire_ssim.append(compute_ssim_fast(y_m, x_gt))
        moire_lpips.append(lpips_score(y_m, x_gt))
        moire_gate.append(float(g_m.mean().item()))

        # 2. Compressed Moiré (Douyin / H.264 4:2:0 proxy)
        y_c, _ = forward_img(x_comp)
        comp_psnr.append(compute_psnr(y_c, x_gt))
        comp_ssim.append(compute_ssim_fast(y_c, x_gt))
        comp_lpips.append(lpips_score(y_c, x_gt))

        # 3. Clean-Identity (zero moiré input -> must NOT degrade!)
        y_id, g_id = forward_img(x_gt)
        clean_psnr.append(compute_psnr(y_id, x_gt))
        clean_ssim.append(compute_ssim_fast(y_id, x_gt))
        clean_lpips.append(lpips_score(y_id, x_gt))
        clean_gate.append(float(g_id.mean().item()))

    res = {
        "arch": args.arch,
        "ckpt": str(args.ckpt),
        "n_images": len(pairs),
        "max_edge": args.max_edge,
        "wall_s": round(time.perf_counter() - t0, 1),
        "moire": {
            "psnr": round(float(np.mean(moire_psnr)), 3),
            "ssim": round(float(np.mean(moire_ssim)), 4),
            "lpips": round(float(np.mean(moire_lpips)), 4),
            "gate_mean": round(float(np.mean(moire_gate)), 4),
        },
        "compressed_moire": {
            "psnr": round(float(np.mean(comp_psnr)), 3),
            "ssim": round(float(np.mean(comp_ssim)), 4),
            "lpips": round(float(np.mean(comp_lpips)), 4),
        },
        "clean_identity": {
            "psnr": round(float(np.mean(clean_psnr)), 3),
            "ssim": round(float(np.mean(clean_ssim)), 4),
            "lpips": round(float(np.mean(clean_lpips)), 4),
            "gate_mean": round(float(np.mean(clean_gate)), 4),
        },
    }
    print(json.dumps(res, indent=2))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
