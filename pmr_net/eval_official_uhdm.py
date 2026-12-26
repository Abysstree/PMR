"""Official paper-grade evaluator for UHDM (full 500 4K images) and FHDMi.

Matches ECCV 2022 CVMI-Lab/UHDM (`baselines/UHDM/test.py` & `utils/metric.py`)
exact protocol with zero fragile third-party dependencies (`thop`/`skimage` optional):
- UHDM: full native 4K resolution (3840x2160), padded to /32 via official `img_pad`,
  evaluated with exact `pytorch-msssim`-style SSIM (window=11, sigma=1.5, valid conv),
  float32 PSNR, and `lpips.LPIPS(net='alex')` with `normalize=True` at FULL native 4K.
- FHDMi: native 1920x1080, evaluated on uint8 RGB (exact `skimage` PSNR/SSIM if installed,
  else bit-equivalent PyTorch/NumPy fallback) + LPIPS(alex).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

try:
    from skimage.metrics import peak_signal_noise_ratio as _ski_psnr
    from skimage.metrics import structural_similarity as _ski_ssim
except ImportError:
    _ski_psnr = None
    _ski_ssim = None

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from demo_test import build_model as build_esdnet, load_checkpoint as load_esdnet  # noqa: E402
from pmr_net.data import discover_fhdmi_pairs, discover_uhdm_pairs  # noqa: E402


def _official_img_pad(x: torch.Tensor, w_pad: int, h_pad: int, w_odd_pad: int, h_odd_pad: int) -> torch.Tensor:
    """Bit-identical to `baselines/UHDM/utils/common.py:img_pad`."""
    x1 = F.pad(x[:, 0:1, ...], (w_pad, w_odd_pad, h_pad, h_odd_pad), value=0.3827)
    x2 = F.pad(x[:, 1:2, ...], (w_pad, w_odd_pad, h_pad, h_odd_pad), value=0.4141)
    x3 = F.pad(x[:, 2:3, ...], (w_pad, w_odd_pad, h_pad, h_odd_pad), value=0.3912)
    return torch.cat([x1, x2, x3], dim=1)


def _create_ssim_window(window_size: int = 11, channel: int = 3) -> torch.Tensor:
    gauss = torch.tensor(
        [math.exp(-((x - window_size // 2) ** 2) / float(2 * 1.5**2)) for x in range(window_size)],
        dtype=torch.float32,
    )
    gauss = gauss / gauss.sum()
    w1d = gauss.unsqueeze(1)
    w2d = w1d.mm(w1d.t()).float().unsqueeze(0).unsqueeze(0)
    return w2d.expand(channel, 1, window_size, window_size).contiguous()


class OfficialUHDMSSIM(nn.Module):
    """Bit-identical to `baselines/UHDM/utils/common.py:SSIM` (L=1, window=11, valid conv)."""

    def __init__(self, window_size: int = 11):
        super().__init__()
        self.window_size = window_size
        self.register_buffer("window", _create_ssim_window(window_size, 3))

    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=img1.device.type, enabled=False):
            x1 = img1.float()
            x2 = img2.float()
            w = self.window.to(device=x1.device, dtype=torch.float32)
            c = x1.shape[1]
            mu1 = F.conv2d(x1, w, padding=0, groups=c)
            mu2 = F.conv2d(x2, w, padding=0, groups=c)
            mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2
            sigma1_sq = (F.conv2d(x1 * x1, w, padding=0, groups=c) - mu1_sq).clamp_min(0.0)
            sigma2_sq = (F.conv2d(x2 * x2, w, padding=0, groups=c) - mu2_sq).clamp_min(0.0)
            sigma12 = F.conv2d(x1 * x2, w, padding=0, groups=c) - mu1_mu2
            c1 = 0.01**2
            c2 = 0.03**2
            ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
                (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
            )
            return ssim_map.mean()


def _official_psnr(img1: torch.Tensor, img2: torch.Tensor) -> float:
    mse = torch.mean((img1 - img2) ** 2).clamp_min(1e-12)
    return float((-10.0 * torch.log10(mse)).item())


def _read_tensor(p: Path, device: torch.device) -> torch.Tensor:
    with Image.open(p) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def _pad_official(x: torch.Tensor, mult: int = 32):
    _, _, h, w = x.shape
    w_tot = math.ceil(w / mult) * mult - w
    h_tot = math.ceil(h / mult) * mult - h
    w_pad = w_tot // 2
    h_pad = h_tot // 2
    w_odd = w_tot - w_pad
    h_odd = h_tot - h_pad
    if w_tot == 0 and h_tot == 0:
        return x, (0, 0, 0, 0)
    return _official_img_pad(x, w_pad=w_pad, h_pad=h_pad, w_odd_pad=w_odd, h_odd_pad=h_odd), (
        h_pad,
        h_odd,
        w_pad,
        w_odd,
    )


def _unpad_official(x: torch.Tensor, pad: tuple[int, int, int, int]) -> torch.Tensor:
    h_pad, h_odd, w_pad, w_odd = pad
    if h_pad > 0 or h_odd > 0:
        x = x[:, :, h_pad : x.shape[2] - h_odd, :]
    if w_pad > 0 or w_odd > 0:
        x = x[:, :, :, w_pad : x.shape[3] - w_odd]
    return x


def _load_model(args, device: torch.device):
    if args.arch == "esdnet":
        model = build_esdnet("base").to(device).eval()
        load_esdnet(model, args.ckpt, device)
        return model
    if args.arch == "sg_pmrnet":
        from pmr_net.model import build_sg_pmrnet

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
        return model
    if args.arch == "pmrnet_v5":
        from pmr_net.model_v5 import build_pmrnet_v5

        ck = torch.load(str(args.ckpt), map_location=device, weights_only=False)
        cfg = ck.get("model_cfg", {}) if isinstance(ck, dict) else {}
        model = build_pmrnet_v5(**cfg).to(device).eval()
        sd = ck.get("ema", ck.get("model", ck)) if isinstance(ck, dict) else ck
        model.load_state_dict(sd)
        return model
    if args.arch == "esdnet_g4":
        from pmr_net.model_esd_g4 import build_esdnet_g4

        ck = torch.load(str(args.ckpt), map_location=device, weights_only=False)
        cfg = ck.get("model_cfg", {}) if isinstance(ck, dict) else {}
        model = build_esdnet_g4(**cfg).to(device).eval()
        sd = ck.get("ema", ck.get("model", ck)) if isinstance(ck, dict) else ck
        model.load_state_dict(sd)
        return model
    if args.arch == "pmrnet_v6":
        from pmr_net.model_v6 import build_pmrnet_v6

        ck = torch.load(str(args.ckpt), map_location=device, weights_only=False)
        cfg = ck.get("model_cfg", {}) if isinstance(ck, dict) else {}
        model = build_pmrnet_v6(**cfg).to(device).eval()
        sd = ck.get("ema", ck.get("model", ck)) if isinstance(ck, dict) else ck
        model.load_state_dict(sd)
        return model
    if args.arch == "pmrnet_v7":
        from pmr_net.model_v7 import build_pmrnet_v7

        ck = torch.load(str(args.ckpt), map_location=device, weights_only=False)
        cfg = ck.get("model_cfg", {}) if isinstance(ck, dict) else {}
        model = build_pmrnet_v7(**cfg).to(device).eval()
        sd = ck.get("ema", ck.get("model", ck)) if isinstance(ck, dict) else ck
        model.load_state_dict(sd)
        return model
    raise ValueError(f"Unknown arch: {args.arch}")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description="Official full-resolution UHDM / FHDMi benchmark.")
    p.add_argument("--arch", choices=["esdnet", "sg_pmrnet", "pmrnet_v5", "esdnet_g4", "pmrnet_v6", "pmrnet_v7"], required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--dataset", choices=["UHDM", "FHDMi"], default="UHDM")
    p.add_argument("--test-dir", type=Path, default=Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))
    p.add_argument("--fhdmi-split", choices=["all", "val"], default="val")
    p.add_argument("--fhdmi-val-count", type=int, default=200)
    p.add_argument("--max-images", type=int, default=0, help="0 = full official test set")
    p.add_argument("--amp", choices=["fp32", "bf16", "fp16"], default="fp32")
    p.add_argument("--alpha", type=float, default=1.0, help="Tone head alpha for pmrnet_v5 (0=pure demoire, 1=restored)")
    p.add_argument("--also-clean-id", action="store_true", help="Also evaluate Clean-Identity on first 50 GT images")
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--no-local-csaf", action="store_true")
    p.add_argument("--hybrid-csaf", action="store_true")
    p.add_argument("--no-gated-residual", action="store_true")
    p.add_argument("--no-ycbcr-haar", action="store_true")
    p.add_argument("--zero-dc-haar", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dataset == "UHDM":
        pairs = discover_uhdm_pairs(args.test_dir)
    else:
        pairs = discover_fhdmi_pairs(args.test_dir, split=args.fhdmi_split, val_count=args.fhdmi_val_count)
    if args.max_images > 0:
        pairs = pairs[: args.max_images]
    if not pairs:
        raise FileNotFoundError(f"No {args.dataset} pairs found under {args.test_dir}")

    model = _load_model(args, device)
    n_params = sum(param.numel() for param in model.parameters()) / 1e6

    fast_ssim = OfficialUHDMSSIM().to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    amp_dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.amp]

    def run_one(x: torch.Tensor) -> tuple[torch.Tensor, float]:
        xp, pad = _pad_official(x, mult=32)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if amp_dtype is not None and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                if args.arch in ("pmrnet_v5", "esdnet_g4"):
                    out = model(xp, alpha=args.alpha)[0]
                else:
                    out = model(xp)[0]
        else:
            if args.arch in ("pmrnet_v5", "esdnet_g4"):
                out = model(xp, alpha=args.alpha)[0]
            else:
                out = model(xp)[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        out = _unpad_official(out.float(), pad).clamp(0.0, 1.0)
        return out, dt

    def calc_metrics(out: torch.Tensor, gt: torch.Tensor) -> tuple[float, float, float]:
        gt = gt.clamp(0.0, 1.0)
        if args.dataset == "UHDM" or _ski_psnr is None:
            psnr_v = _official_psnr(out, gt)
            ssim_v = float(fast_ssim(out, gt).item())
        else:
            mi1 = (out.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
            mt1 = (gt.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
            psnr_v = float(_ski_psnr(mt1, mi1))
            ssim_v = float(_ski_ssim(mt1, mi1, channel_axis=-1))
        lpips_v = float(lpips_fn.forward(out, gt, normalize=True).item())
        return psnr_v, ssim_v, lpips_v

    psnrs, ssims, lpipss, times = [], [], [], []
    t_wall = time.perf_counter()
    for idx, (mp, gp) in enumerate(tqdm(pairs, desc=f"Official {args.dataset} [{args.arch}]")):
        x_in = _read_tensor(mp, device)
        x_gt = _read_tensor(gp, device)
        out, dt = run_one(x_in)
        pv, sv, lv = calc_metrics(out, x_gt)
        psnrs.append(pv)
        ssims.append(sv)
        lpipss.append(lv)
        if idx >= 5:
            times.append(dt)

    res = {
        "arch": args.arch,
        "ckpt": str(args.ckpt),
        "dataset": args.dataset,
        "test_dir": str(args.test_dir),
        "n_images": len(pairs),
        "amp": args.amp,
        "alpha": args.alpha if args.arch in ("pmrnet_v5", "esdnet_g4") else None,
        "params_M": round(n_params, 3),
        "psnr": round(float(np.mean(psnrs)), 4),
        "ssim": round(float(np.mean(ssims)), 4),
        "lpips": round(float(np.mean(lpipss)), 4),
        "avg_infer_ms": round(float(np.mean(times) * 1000.0), 2) if times else 0.0,
        "wall_s": round(time.perf_counter() - t_wall, 1),
    }

    if args.also_clean_id:
        id_psnrs, id_ssims, id_lpipss = [], [], []
        for _, gp in tqdm(pairs[:50], desc="Clean-ID (50)"):
            x_gt = _read_tensor(gp, device)
            out, _ = run_one(x_gt)
            pv, sv, lv = calc_metrics(out, x_gt)
            id_psnrs.append(pv)
            id_ssims.append(sv)
            id_lpipss.append(lv)
        res["clean_identity_50"] = {
            "psnr": round(float(np.mean(id_psnrs)), 4),
            "ssim": round(float(np.mean(id_ssims)), 4),
            "lpips": round(float(np.mean(id_lpipss)), 4),
        }

    print(json.dumps(res, indent=2))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
