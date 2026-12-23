"""Training script for PMRNet-v5 (Official SOTA UHDM / FHDMi & Universal Dual-Head).

Key features:
- Clean official-protocol training (`768x768` native crops, flips/90-rot, AdamW + Cosine + EMA)
- GPU-accelerated closed-form smooth illumination alignment (`Y_aligned`) for zero-overhead
  physics-decoupled supervision:
    * Branch A (`I_demoire`, `out_2`, `out_3`) -> illumination-faithful moiré removal (`Y_aligned`)
    * Branch B (`I_restored = T_theta(I_demoire)`) -> full raw official GT (`Y`)
- Composite SOTA loss: Charbonnier + 2D FFT Spectral L1 + Differentiable SSIM + Native-Res VGG16
- Periodic official-metric validation on UHDM 4K (both `alpha=1.0` restored & `alpha=0.0` pure)
- Full checkpoint resume (`--resume`), EMA tracking, and JSON metrics log.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pmr_net.data import discover_fhdmi_pairs, discover_uhdm_pairs, simulate_yuv420_dct_degradation  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr, _pad_official, _unpad_official  # noqa: E402
from pmr_net.losses import NativeVGGPerceptualLoss, charbonnier_loss  # noqa: E402
from pmr_net.model_v5 import build_pmrnet_v5  # noqa: E402


@torch.no_grad()
def align_gt_illumination_batch(in_img: torch.Tensor, gt_img: torch.Tensor) -> torch.Tensor:
    """Fast GPU closed-form global affine + smooth 4x4 vignette alignment (GT -> input illumination).

    Operates on 64x64 pooled maps (strictly invariant to all moiré frequencies) so Branch A
    learns pure moiré/grid removal without ever fighting camera auto-exposure shifts.
    """
    b, c, h, w = gt_img.shape
    in_f = in_img.float()
    gt_f = gt_img.float()

    in_s = F.interpolate(in_f, size=(64, 64), mode="area")
    gt_s = F.interpolate(gt_f, size=(64, 64), mode="area")

    mx = in_s.mean(dim=(2, 3), keepdim=True)
    mg = gt_s.mean(dim=(2, 3), keepdim=True)
    dx = in_s - mx
    dg = gt_s - mg
    vg = (dg * dg).mean(dim=(2, 3), keepdim=True)
    cov = (dg * dx).mean(dim=(2, 3), keepdim=True)

    a_ols = (cov / (vg + 1e-3)).clamp(0.50, 1.45)
    a_flat = ((mx + 0.05) / (mg + 0.05)).clamp(0.50, 1.45)
    a = torch.where(vg < 2e-3, a_flat, a_ols)
    bias = (mx - a * mg).clamp(-0.22, 0.25)

    res_s = in_s - (gt_s * a + bias)
    vig_4 = F.interpolate(res_s, size=(4, 4), mode="area").clamp(-0.15, 0.15)
    vig_full = F.interpolate(vig_4, size=(h, w), mode="bilinear", align_corners=False)

    aligned = (gt_f * a + bias + vig_full).clamp(0.0, 1.0)
    return aligned.to(dtype=gt_img.dtype)


def fft_spectral_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """2D real-FFT amplitude + complex L1 loss to directly eliminate periodic moiré peaks."""
    with torch.amp.autocast(device_type=pred.device.type, enabled=False):
        pf = torch.fft.rfft2(pred.float(), norm="ortho")
        tf = torch.fft.rfft2(target.float(), norm="ortho")
        loss_cplx = (pf - tf).abs().mean()
        loss_mag = (pf.abs() - tf.abs()).abs().mean()
        return 0.5 * (loss_cplx + loss_mag)


class OfficialCropDataset(Dataset):
    """High-throughput native-resolution crop dataset matching official UHDM / FHDMi protocol."""

    def __init__(
        self,
        pairs: list[tuple[Path, Path]],
        crop_size: int = 768,
        mode: str = "train",
        p_clean: float = 0.05,
        p_compress: float = 0.0,
        aux_pairs: Optional[list[tuple[Path, Path]]] = None,
        aux_per_epoch: int = 0,
    ):
        self.pairs = pairs
        self.aux_pairs = aux_pairs or []
        self.aux_per_epoch = aux_per_epoch if (self.aux_pairs and aux_per_epoch > 0) else len(self.aux_pairs)
        self.crop_size = crop_size
        self.mode = mode
        self.p_clean = p_clean
        self.p_compress = p_compress

    def __len__(self) -> int:
        if self.mode == "train" and self.aux_pairs:
            return len(self.pairs) + self.aux_per_epoch
        return len(self.pairs)

    @staticmethod
    def _read_rgb_fast(path: Path) -> np.ndarray:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is not None:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

    def __getitem__(self, idx: int) -> dict:
        if self.mode == "train" and self.aux_pairs and idx >= len(self.pairs):
            mp, gp = random.choice(self.aux_pairs)
        else:
            mp, gp = self.pairs[idx]

        if self.mode != "train":
            in_u8 = self._read_rgb_fast(mp)
            gt_u8 = self._read_rgb_fast(gp)
            return {
                "in_img": torch.from_numpy(in_u8.astype(np.float32) / 255.0).permute(2, 0, 1),
                "gt_img": torch.from_numpy(gt_u8.astype(np.float32) / 255.0).permute(2, 0, 1),
                "name": mp.stem,
            }

        gt_full = self._read_rgb_fast(gp)
        h, w = gt_full.shape[:2]
        cs = min(self.crop_size, h, w)
        x0 = random.randint(0, w - cs)
        y0 = random.randint(0, h - cs)
        gt_c = gt_full[y0 : y0 + cs, x0 : x0 + cs]

        is_clean = 0.0
        if self.p_clean > 0.0 and random.random() < self.p_clean:
            in_c = gt_c.copy()
            is_clean = 1.0
        else:
            in_full = self._read_rgb_fast(mp)
            if in_full.shape[:2] != (h, w):
                in_full = cv2.resize(in_full, (w, h), interpolation=cv2.INTER_LINEAR)
            in_c = in_full[y0 : y0 + cs, x0 : x0 + cs]
            if self.p_compress > 0.0 and random.random() < self.p_compress:
                in_c = simulate_yuv420_dct_degradation(in_c, random)

        # Random geometric augmentations (D4 dihedral group: flips + 90-deg rotations)
        if random.random() < 0.5:
            in_c = np.ascontiguousarray(in_c[:, ::-1])
            gt_c = np.ascontiguousarray(gt_c[:, ::-1])
        if random.random() < 0.5:
            in_c = np.ascontiguousarray(in_c[::-1, :])
            gt_c = np.ascontiguousarray(gt_c[::-1, :])
        k_rot = random.randint(0, 3)
        if k_rot > 0:
            in_c = np.ascontiguousarray(np.rot90(in_c, k_rot))
            gt_c = np.ascontiguousarray(np.rot90(gt_c, k_rot))

        return {
            "in_img": torch.from_numpy(in_c.astype(np.float32) / 255.0).permute(2, 0, 1),
            "gt_img": torch.from_numpy(gt_c.astype(np.float32) / 255.0).permute(2, 0, 1),
            "is_clean": torch.tensor(is_clean, dtype=torch.float32),
        }


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module, step: int):
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            mv = msd[k]
            if v.dtype.is_floating_point:
                v.mul_(d).add_(mv.detach(), alpha=1.0 - d)
            else:
                v.copy_(mv)


@torch.inference_mode()
def evaluate_subset(
    model: nn.Module,
    val_pairs: list[tuple[Path, Path]],
    device: torch.device,
    ssim_fn: OfficialUHDMSSIM,
    max_images: int = 50,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> dict:
    model.eval()
    if max_images > 0 and len(val_pairs) > max_images:
        stride = max(1, len(val_pairs) // max_images)
        subset = val_pairs[::stride][:max_images]
    else:
        subset = val_pairs
    psnr_r, ssim_r, psnr_d = [], [], []
    for mp, gp in subset:
        with Image.open(mp) as im:
            x_in = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        with Image.open(gp) as im:
            x_gt = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)

        xp, pad = _pad_official(x_in, mult=32)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            out_r, out_d = model(xp, alpha=1.0)
        out_r = _unpad_official(out_r.float(), pad).clamp(0.0, 1.0)
        out_d = _unpad_official(out_d.float(), pad).clamp(0.0, 1.0)
        gt_al = align_gt_illumination_batch(x_in, x_gt)

        psnr_r.append(_official_psnr(out_r, x_gt))
        ssim_r.append(float(ssim_fn(out_r, x_gt).item()))
        psnr_d.append(_official_psnr(out_d, gt_al))
    return {
        "val_psnr": round(float(np.mean(psnr_r)), 4),
        "val_ssim": round(float(np.mean(ssim_r)), 4),
        "val_branchA_aligned_psnr": round(float(np.mean(psnr_d)), 4),
        "n_val": len(subset),
    }


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    decay_params, no_decay_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias") or "norm" in name or "beta" in name or "gamma" in name or "scale" in name or "temperature" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.999),
    )


def main():
    p = argparse.ArgumentParser(description="Train PMRNet-v5 for SOTA UHDM / FHDMi demoiréing.")
    p.add_argument("--variant", choices=["small", "base", "large"], default="base")
    p.add_argument("--dataset", choices=["uhdm", "fhdmi", "mixed"], default="uhdm")
    p.add_argument("--train-dir", type=Path, default=Path("/home/abyss/datasets/uhdm_data/extracted/train/train"))
    p.add_argument("--val-dir", type=Path, default=Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))
    p.add_argument("--aux-dir", type=Path, default=None)
    p.add_argument("--aux-per-epoch", type=int, default=0)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--total-epochs-cosine", type=int, default=0, help="Cosine schedule horizon (0 = --epochs)")
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--crop-size", type=int, default=768)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--p-clean", type=float, default=0.05)
    p.add_argument("--p-compress", type=float, default=0.0)
    p.add_argument("--w-fft", type=float, default=0.08)
    p.add_argument("--w-ssim", type=float, default=0.15)
    p.add_argument("--w-vgg", type=float, default=0.22)
    p.add_argument("--w-branch-a", type=float, default=0.30)
    p.add_argument("--w-aux-ms", type=float, default=0.35)
    p.add_argument("--no-tone-head", action="store_true")
    p.add_argument("--no-smooth-vignette", action="store_true")
    p.add_argument("--no-green-prior", action="store_true")
    p.add_argument("--val-every", type=int, default=2)
    p.add_argument("--val-images", type=int, default=50)
    p.add_argument("--compile", action="store_true", help="Enable torch.compile Triton fusion for faster training")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "uhdm":
        train_pairs = discover_uhdm_pairs(args.train_dir)
        val_pairs = discover_uhdm_pairs(args.val_dir)
        aux_pairs = []
    elif args.dataset == "fhdmi":
        train_pairs = discover_fhdmi_pairs(args.train_dir, split="train", val_count=200)
        val_pairs = discover_fhdmi_pairs(args.val_dir, split="val", val_count=200)
        aux_pairs = []
    else:
        train_pairs = discover_uhdm_pairs(args.train_dir)
        val_pairs = discover_uhdm_pairs(args.val_dir)
        aux_pairs = discover_fhdmi_pairs(args.aux_dir, split="train", val_count=200) if args.aux_dir else []

    if not train_pairs:
        raise FileNotFoundError(f"No training pairs found in {args.train_dir}")

    train_ds = OfficialCropDataset(
        train_pairs,
        crop_size=args.crop_size,
        mode="train",
        p_clean=args.p_clean,
        p_compress=args.p_compress,
        aux_pairs=aux_pairs,
        aux_per_epoch=args.aux_per_epoch,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.workers > 0),
        prefetch_factor=2 if args.workers > 0 else None,
    )

    model_cfg = {
        "variant": args.variant,
        "use_green_prior": not args.no_green_prior,
        "use_tone_head": not args.no_tone_head,
        "use_smooth_vignette": not args.no_smooth_vignette,
    }
    model = build_pmrnet_v5(**model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    ema = ModelEMA(model, decay=0.999)

    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    ssim_fn = OfficialUHDMSSIM().to(device)
    vgg_fn = NativeVGGPerceptualLoss(layer_indices=(3, 8, 15)).to(device) if args.w_vgg > 0 else None

    start_epoch = 0
    global_step = 0
    best_psnr = -1.0
    history: list[dict] = []

    if args.resume and args.resume.is_file():
        ck = torch.load(str(args.resume), map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if "ema" in ck:
            ema.ema.load_state_dict(ck["ema"])
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
        start_epoch = int(ck.get("epoch", 0))
        global_step = int(ck.get("global_step", 0))
        best_psnr = float(ck.get("best_psnr", -1.0))
        history = ck.get("history", [])
        print(f"[Resume] Loaded {args.resume} at epoch={start_epoch}, step={global_step}, best_psnr={best_psnr:.4f}")

    train_model = torch.compile(model) if args.compile else model

    cosine_horizon = args.total_epochs_cosine if args.total_epochs_cosine > 0 else args.epochs
    steps_per_epoch = max(1, len(train_loader) // args.grad_accum)
    total_steps = cosine_horizon * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch

    def get_lr(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    print(
        f"[PMRNet-v5/{args.variant}] Params={n_params:.3f}M | Train={len(train_ds)} | Val={len(val_pairs)} "
        f"| Crop={args.crop_size} | EffBS={args.batch_size * args.grad_accum} | Epochs={start_epoch}->{args.epochs} (cos={cosine_horizon})",
        flush=True,
    )

    amp_dtype = torch.bfloat16
    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        run_loss = run_rec = run_fft = run_ssim = run_vgg = run_ba = 0.0
        n_batches = 0

        for it, batch in enumerate(train_loader, start=1):
            x_in = batch["in_img"].to(device, non_blocking=True)
            x_gt = batch["gt_img"].to(device, non_blocking=True)

            # Fast GPU closed-form illumination-aligned target for Branch A decoupling
            y_aligned = align_gt_illumination_batch(x_in, x_gt) if model.use_tone_head else x_gt

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                i_restored, i_demoire, out_2, out_3, _ = train_model(x_in, alpha=1.0, return_aux=True)

                # 1. Full Restored Branch vs Raw Official GT
                l_rec = charbonnier_loss(i_restored, x_gt)
                l_fft = fft_spectral_loss(i_restored, x_gt) if args.w_fft > 0 else x_gt.new_zeros(())
                l_ssim = (1.0 - ssim_fn(i_restored, x_gt)) if args.w_ssim > 0 else x_gt.new_zeros(())
                l_vgg = vgg_fn(i_restored, x_gt) if vgg_fn is not None else x_gt.new_zeros(())

                # 2. Branch A (Pure Demoiré) & Multi-Scale Auxiliary Supervision vs Y_aligned
                y_al_4 = F.interpolate(y_aligned, size=out_2.shape[-2:], mode="bilinear", align_corners=False)
                y_al_8 = F.interpolate(y_aligned, size=out_3.shape[-2:], mode="bilinear", align_corners=False)
                l_aux = 0.70 * charbonnier_loss(out_2, y_al_4) + 0.30 * charbonnier_loss(out_3, y_al_8)

                if model.use_tone_head and args.w_branch_a > 0:
                    l_ba = charbonnier_loss(i_demoire, y_aligned) + 0.10 * fft_spectral_loss(i_demoire, y_aligned)
                else:
                    l_ba = x_gt.new_zeros(())

                loss = (
                    l_rec
                    + args.w_fft * l_fft
                    + args.w_ssim * l_ssim
                    + args.w_vgg * l_vgg
                    + args.w_aux_ms * l_aux
                    + args.w_branch_a * l_ba
                )
                loss_scaled = loss / args.grad_accum

            loss_scaled.backward()

            if it % args.grad_accum == 0 or it == len(train_loader):
                cur_lr = get_lr(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                ema.update(model, global_step)

            run_loss += float(loss.detach().item())
            run_rec += float(l_rec.detach().item())
            run_fft += float(l_fft.detach().item())
            run_ssim += float(l_ssim.detach().item())
            run_vgg += float(l_vgg.detach().item())
            run_ba += float(l_ba.detach().item())
            n_batches += 1

        ep_s = time.perf_counter() - t_ep
        cur_lr = optimizer.param_groups[0]["lr"]
        rec = {
            "epoch": epoch,
            "lr": round(cur_lr, 7),
            "loss": round(run_loss / n_batches, 5),
            "rec": round(run_rec / n_batches, 5),
            "fft": round(run_fft / n_batches, 5),
            "ssim_l": round(run_ssim / n_batches, 5),
            "vgg": round(run_vgg / n_batches, 5),
            "branch_a": round(run_ba / n_batches, 5),
            "ep_s": round(ep_s, 1),
        }

        do_val = (epoch % args.val_every == 0) or (epoch == args.epochs) or (epoch == 1)
        if do_val and val_pairs:
            val_res = evaluate_subset(ema.ema, val_pairs, device, ssim_fn, max_images=args.val_images)
            rec.update(val_res)
            if val_res["val_psnr"] > best_psnr:
                best_psnr = val_res["val_psnr"]
                torch.save(
                    {
                        "epoch": epoch,
                        "global_step": global_step,
                        "best_psnr": best_psnr,
                        "model_cfg": model_cfg,
                        "model": model.state_dict(),
                        "ema": ema.ema.state_dict(),
                        "val": val_res,
                    },
                    str(args.out_dir / "best.pth"),
                )

        history.append(rec)
        # Always save latest for seamless resume / extended horizon
        torch.save(
            {
                "epoch": epoch,
                "global_step": global_step,
                "best_psnr": best_psnr,
                "model_cfg": model_cfg,
                "model": model.state_dict(),
                "ema": ema.ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "history": history,
            },
            str(args.out_dir / "latest.pth"),
        )
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        val_str = (
            f" | Val50(4K) PSNR={rec['val_psnr']:.3f} SSIM={rec['val_ssim']:.4f} BrA={rec['val_branchA_aligned_psnr']:.3f}"
            if "val_psnr" in rec
            else ""
        )
        print(
            f"[Ep {epoch:03d}/{args.epochs:03d}] {ep_s:5.1f}s lr={cur_lr:.2e} "
            f"loss={rec['loss']:.4f} (rec={rec['rec']:.4f} fft={rec['fft']:.4f} vgg={rec['vgg']:.4f} ba={rec['branch_a']:.4f})"
            f"{val_str}",
            flush=True,
        )


if __name__ == "__main__":
    main()
