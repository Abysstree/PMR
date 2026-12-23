"""Modern PyTorch 2.11 BF16 Training, Validation, OOD Inspection, and ONNX Export for SG-PMRNet.

Usage (smoke test without dataset):
    python -m pmr_net.train --smoke --exp smoke_check

Usage (Stage 1 warm-start from pretrained ESDNet on UHDM + FHDMi):
    python -m pmr_net.train \
        --uhdm-train /path/to/uhdm_data/Train \
        --uhdm-val /path/to/uhdm_data/Test \
        --warm-start baselines/UHDM/pretrain_model/uhdm_checkpoint.pth \
        --exp sg_pmrnet_s1 --epochs 25 --crop-size 512 --batch-size 4 --grad-accum 2
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import (
    DemoireTrainDataset,
    SyntheticSmokeDataset,
    discover_fhdmi_pairs,
    discover_uhdm_pairs,
)
from .losses import SGPMRLoss
from .model import SGPMRNet, SGPMRNetDeployWrapper, build_sg_pmrnet


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pad_to_32(x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    h, w = x.shape[-2:]
    ph = (32 - h % 32) % 32
    pw = (32 - w % 32) % 32
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, (ph, pw)


def unpad(x: torch.Tensor, pad: tuple[int, int]) -> torch.Tensor:
    ph, pw = pad
    if ph:
        x = x[:, :, :-ph, :]
    if pw:
        x = x[:, :, :, :-pw]
    return x


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = float(F.mse_loss(pred.float(), target.float()).item())
    if mse <= 1e-12:
        return 60.0
    return float(-10.0 * math.log10(mse))


def compute_ssim_fast(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Fast GPU SSIM on luminance (Y) in [0, 1]."""
    w_y = torch.tensor([0.299, 0.587, 0.114], device=pred.device, dtype=torch.float32).view(1, 3, 1, 1)
    x = (pred.float() * w_y).sum(dim=1, keepdim=True)
    y = (target.float() * w_y).sum(dim=1, keepdim=True)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_x = F.avg_pool2d(x, 11, stride=1, padding=5)
    mu_y = F.avg_pool2d(y, 11, stride=1, padding=5)
    sig_x = F.avg_pool2d(x * x, 11, stride=1, padding=5) - mu_x * mu_x
    sig_y = F.avg_pool2d(y * y, 11, stride=1, padding=5) - mu_y * mu_y
    sig_xy = F.avg_pool2d(x * y, 11, stride=1, padding=5) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)) / ((mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2))
    return float(ssim_map.mean().item())


class ModelEMA:
    """Exponential Moving Average copy of model weights for cleaner validation & export."""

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
            src = msd[k]
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src.detach(), alpha=1.0 - d)
            else:
                v.copy_(src)


def build_optimizer(model: SGPMRNet, lr: float, backbone_lr_mult: float, weight_decay: float) -> torch.optim.Optimizer:
    """Differential learning rate: gentler LR on warm-started backbone, full LR on new physics heads,
    and zero-decay boosted LR on zero-init residual scale gates so they wake up cleanly."""
    scale_params, new_params, base_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in ("local_alpha", "hf_scale", "chroma_scale")):
            scale_params.append(p)
        elif any(k in name for k in ("gate_head", "freq_refiner", "local_dw")):
            new_params.append(p)
        else:
            base_params.append(p)
    groups = [
        {"params": base_params, "lr": lr * backbone_lr_mult, "weight_decay": weight_decay},
        {"params": new_params, "lr": lr, "weight_decay": weight_decay},
    ]
    if scale_params:
        groups.append({"params": scale_params, "lr": lr * 5.0, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, betas=(0.9, 0.99))


@torch.inference_mode()
def evaluate(
    model: SGPMRNet,
    val_loader: DataLoader,
    device: torch.device,
    use_bf16: bool = True,
    max_batches: int = 0,
    save_visual_dir: Optional[Path] = None,
    epoch_tag: str = "val",
) -> dict:
    model.eval()
    psnrs, ssims, clean_psnrs, moire_gates, clean_gates = [], [], [], [], []
    amp_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
    saved_vis = 0

    for idx, batch in enumerate(val_loader):
        if max_batches > 0 and idx >= max_batches:
            break
        in_img = batch["in_img"].to(device, non_blocking=True)
        gt_img = batch["gt_img"].to(device, non_blocking=True)

        # 1. Real moiré restoration quality
        x_pad, pad = pad_to_32(in_img)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
            out_pad, _, _, gate_pad = model(x_pad)
        out = unpad(out_pad, pad).clamp(0.0, 1.0)
        gate = unpad(gate_pad, pad).clamp(0.0, 1.0)
        psnrs.append(compute_psnr(out, gt_img))
        ssims.append(compute_ssim_fast(out, gt_img))
        moire_gates.append(float(gate.mean().item()))

        # 2. Clean-image identity fidelity (feed GT directly -> must NOT blur!)
        g_pad, gpad = pad_to_32(gt_img)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
            c_out_pad, _, _, c_gate_pad = model(g_pad)
        c_out = unpad(c_out_pad, gpad).clamp(0.0, 1.0)
        c_gate = unpad(c_gate_pad, gpad).clamp(0.0, 1.0)
        clean_psnrs.append(compute_psnr(c_out, gt_img))
        clean_gates.append(float(c_gate.mean().item()))

        # Save up to 2 diagnostic visual strips [Input | Output | GT | Gate Heatmap]
        if save_visual_dir is not None and saved_vis < 2:
            save_visual_dir.mkdir(parents=True, exist_ok=True)
            def to_u8(t):
                return (t[0].float().permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().cpu().numpy())

            vis_in = to_u8(in_img)
            vis_out = to_u8(out)
            vis_gt = to_u8(gt_img)
            g_u8 = (gate[0, 0].float().clamp(0, 1).mul(255).round().byte().cpu().numpy())
            vis_gate = cv2.cvtColor(cv2.applyColorMap(g_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
            strip = np.concatenate([vis_in, vis_out, vis_gt, vis_gate], axis=1)
            if strip.shape[1] > 2400:
                s = 2400 / strip.shape[1]
                strip = cv2.resize(strip, (2400, int(round(strip.shape[0] * s))), interpolation=cv2.INTER_AREA)
            Image.fromarray(strip).save(save_visual_dir / f"{epoch_tag}_sample_{saved_vis}.jpg", quality=90)
            saved_vis += 1

    return {
        "val_psnr": round(float(np.mean(psnrs)), 3) if psnrs else 0.0,
        "val_ssim": round(float(np.mean(ssims)), 4) if ssims else 0.0,
        "clean_psnr": round(float(np.mean(clean_psnrs)), 3) if clean_psnrs else 0.0,
        "gate_moire_mean": round(float(np.mean(moire_gates)), 4) if moire_gates else 0.0,
        "gate_clean_mean": round(float(np.mean(clean_gates)), 4) if clean_gates else 0.0,
    }


def export_deploy_onnx(model: SGPMRNet, out_path: Path, fp16: bool = True):
    """Export clean single-output ONNX directly usable by PMR Studio (.exe) and TensorRT."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_mod = SGPMRNetDeployWrapper(copy.deepcopy(model).eval(), return_gate=False)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    export_mod = export_mod.to(dev)
    dtype = torch.float16 if (fp16 and dev.type == "cuda") else torch.float32
    if dtype == torch.float16:
        export_mod = export_mod.half()
    dummy = torch.randn(1, 3, 512, 512, device=dev, dtype=dtype)
    with torch.inference_mode():
        torch.onnx.export(
            export_mod,
            (dummy,),
            str(out_path),
            opset_version=18,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {2: "height", 3: "width"}, "output": {2: "height", 3: "width"}},
            dynamo=False,
        )
    print(f"Exported deploy ONNX ({'FP16' if dtype == torch.float16 else 'FP32'}): {out_path} ({out_path.stat().st_size / 1048576:.2f} MB)")


def parse_args():
    p = argparse.ArgumentParser(description="Train SG-PMRNet with BF16, EMA, Clean-Identity, and Compression Aug.")
    p.add_argument("--exp", type=str, default="sg_pmrnet_dev")
    p.add_argument("--out-root", type=Path, default=Path("outputs/train"))
    p.add_argument("--smoke", action="store_true", help="Run fast synthetic end-to-end smoke test (no external data needed).")

    # Datasets
    p.add_argument("--uhdm-train", type=Path, default=None)
    p.add_argument("--uhdm-val", type=Path, default=None)
    p.add_argument("--fhdmi-train", type=Path, default=None)
    p.add_argument("--fhdmi-val", type=Path, default=None)

    # Architecture & ablation flags
    p.add_argument("--variant", choices=["base", "large"], default="base")
    p.add_argument("--warm-start", type=Path, default=None, help="Optional pretrained uhdm_checkpoint.pth")
    p.add_argument("--resume", type=Path, default=None, help="Resume full SG-PMRNet training checkpoint")
    p.add_argument("--no-local-csaf", action="store_true")
    p.add_argument("--hybrid-csaf", action="store_true", help="Zero-init per-channel local/global CSAF routing.")
    p.add_argument("--no-gated-residual", action="store_true")
    p.add_argument("--no-ycbcr-haar", action="store_true")
    p.add_argument("--zero-dc-haar", action="store_true", help="Zero-DC high-freq luma + non-saddle Haar refiner.")
    p.add_argument("--vgg-deep", action="store_true", help="Use native VGG relu1_2..relu4_3 + multi-scale out_2 VGG.")
    p.add_argument("--fhdmi-per-epoch", type=int, default=0, help="Sample N FHDMi pairs/epoch alongside UHDM (0=all).")
    p.add_argument("--fhdmi-val-count", type=int, default=200, help="Deterministic held-out FHDMi val slice if unified dir.")
    p.add_argument("--warmup-epochs", type=float, default=0.0, help="Linear LR warmup epochs before cosine decay.")
    p.add_argument("--eval-step0", action="store_true", help="Run validation before epoch 1 to verify warm-start parity.")
    p.add_argument("--align-illum", action="store_true", help="Illumination-decoupled training (align GT lighting/WB to input).")
    p.add_argument("--w-illum", type=float, default=0.0, help="Ultra-low-frequency coarse illumination consistency weight.")

    # Augmentation ablation flags
    p.add_argument("--p-clean", type=float, default=0.20)
    p.add_argument("--p-cutmix", type=float, default=0.12)
    p.add_argument("--p-compress", type=float, default=0.35)
    p.add_argument("--p-photo", type=float, default=0.50)
    p.add_argument("--scale-min", type=float, default=0.60)
    p.add_argument("--scale-max", type=float, default=1.20)

    # Loss weights
    p.add_argument("--w-charb", type=float, default=1.0)
    p.add_argument("--w-haar", type=float, default=0.20)
    p.add_argument("--w-vgg", type=float, default=0.12)
    p.add_argument("--w-gate", type=float, default=0.25)
    p.add_argument("--w-identity", type=float, default=1.5)

    # Optimization
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--crop-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--backbone-lr-mult", type=float, default=0.25)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--val-every", type=int, default=1)
    p.add_argument("--val-max-batches", type=int, default=50)
    p.add_argument("--val-max-edge", type=int, default=1920)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--no-vgg", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--export-onnx", action="store_true", help="Export best EMA checkpoint to FP16 ONNX after training.")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (not args.no_bf16) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    exp_dir = args.out_root / args.exp
    ckpt_dir = exp_dir / "checkpoints"
    vis_dir = exp_dir / "visuals"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    # Build datasets
    if args.smoke:
        train_ds = SyntheticSmokeDataset(n_samples=16, crop_size=min(args.crop_size, 256))
        val_ds = SyntheticSmokeDataset(n_samples=4, crop_size=min(args.crop_size, 256))
        args.epochs = min(args.epochs, 2)
        args.workers = 0
        args.batch_size = min(args.batch_size, 4)
        args.grad_accum = 1
    else:
        uhdm_tr = discover_uhdm_pairs(args.uhdm_train)
        fhdmi_tr = discover_fhdmi_pairs(
            args.fhdmi_train,
            split="train" if (args.fhdmi_val is None or args.fhdmi_val == args.fhdmi_train) else "all",
            val_count=args.fhdmi_val_count,
        )
        uhdm_va = discover_uhdm_pairs(args.uhdm_val)
        fhdmi_va = discover_fhdmi_pairs(
            args.fhdmi_val,
            split="val" if (args.fhdmi_val is not None and args.fhdmi_val == args.fhdmi_train) else "all",
            val_count=args.fhdmi_val_count,
        )
        if uhdm_tr and fhdmi_tr and args.fhdmi_per_epoch > 0:
            primary_tr, aux_tr = uhdm_tr, fhdmi_tr
        else:
            primary_tr, aux_tr = uhdm_tr + fhdmi_tr, []
        val_pairs = uhdm_va if uhdm_va else fhdmi_va
        if not primary_tr:
            raise FileNotFoundError(
                "No training pairs found. Pass --uhdm-train and/or --fhdmi-train (or use --smoke to verify pipeline)."
            )
        print(
            f"Discovered UHDM train={len(uhdm_tr)}, FHDMi train={len(fhdmi_tr)} "
            f"(aux_per_epoch={args.fhdmi_per_epoch if aux_tr else len(fhdmi_tr)}) | "
            f"UHDM val={len(uhdm_va)}, FHDMi val={len(fhdmi_va)}."
        )
        train_ds = DemoireTrainDataset(
            primary_tr,
            crop_size=args.crop_size,
            mode="train",
            p_clean=args.p_clean,
            p_cutmix=args.p_cutmix,
            p_compress=args.p_compress,
            p_photo=args.p_photo,
            scale_range=(args.scale_min, args.scale_max),
            aux_pairs=aux_tr,
            aux_per_epoch=args.fhdmi_per_epoch,
            align_illum=args.align_illum,
        )
        val_ds = (
            DemoireTrainDataset(val_pairs, mode="val", val_max_edge=args.val_max_edge, align_illum=args.align_illum)
            if val_pairs
            else None
        )
        fhdmi_val_ds = (
            DemoireTrainDataset(fhdmi_va, mode="val", val_max_edge=args.val_max_edge, align_illum=args.align_illum)
            if (uhdm_va and fhdmi_va)
            else None
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
        drop_last=True,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=min(2, args.workers), pin_memory=(device.type == "cuda"))
        if val_ds is not None
        else None
    )

    if args.smoke:
        fhdmi_val_ds = None
    fhdmi_val_loader = (
        DataLoader(fhdmi_val_ds, batch_size=1, shuffle=False, num_workers=min(2, args.workers), pin_memory=(device.type == "cuda"))
        if fhdmi_val_ds is not None
        else None
    )

    model = build_sg_pmrnet(
        variant=args.variant,
        use_local_csaf=(not args.no_local_csaf) or args.hybrid_csaf,
        hybrid_csaf=args.hybrid_csaf,
        use_gated_residual=not args.no_gated_residual,
        use_ycbcr_haar=not args.no_ycbcr_haar,
        zero_dc_haar=args.zero_dc_haar,
        pretrained_esdnet=args.warm_start,
        device=device,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"SG-PMRNet ({args.variant}) | params={n_params:,} ({n_params/1e6:.2f}M) | "
        f"local_csaf={(not args.no_local_csaf) or args.hybrid_csaf} hybrid_csaf={args.hybrid_csaf} "
        f"gated={not args.no_gated_residual} haar={not args.no_ycbcr_haar} zero_dc={args.zero_dc_haar} | "
        f"bf16={use_bf16}"
    )

    ema = ModelEMA(model, decay=0.999)
    backbone_mult = args.backbone_lr_mult if args.warm_start is not None else 1.0
    optimizer = build_optimizer(model, lr=args.lr, backbone_lr_mult=backbone_mult, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, args.grad_accum)))
    total_opt_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = int(round(args.warmup_epochs * steps_per_epoch))
    min_lr_ratio = 2e-6 / max(args.lr, 1e-8)

    if warmup_steps > 0:
        def _lr_lambda(cur_step: int) -> float:
            if cur_step < warmup_steps:
                return 0.05 + 0.95 * (cur_step / max(1, warmup_steps))
            prog = (cur_step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
            prog = min(1.0, max(0.0, prog))
            return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        step_sched_per_opt = True
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-6)
        step_sched_per_opt = False

    criterion = SGPMRLoss(
        w_charb=args.w_charb,
        w_haar=args.w_haar,
        w_vgg=args.w_vgg,
        w_gate=args.w_gate,
        w_identity=args.w_identity,
        w_illum=args.w_illum,
        use_vgg=(not args.no_vgg),
        vgg_layers=(3, 8, 15, 22) if args.vgg_deep else (3, 8, 15),
        multi_scale_vgg=args.vgg_deep,
    ).to(device)

    start_epoch = 1
    global_step = 0
    best_score = -1.0
    best_psnr = -1.0

    if args.resume is not None and args.resume.is_file():
        ck = torch.load(str(args.resume), map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if "ema" in ck:
            ema.ema.load_state_dict(ck["ema"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = int(ck["epoch"]) + 1
        global_step = int(ck.get("global_step", 0))
        best_score = float(ck.get("best_score", -1.0))
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    # Save run config for strict reproducibility
    (exp_dir / "config.json").write_text(
        json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2),
        encoding="utf-8",
    )

    log_path = exp_dir / "metrics.jsonl"
    if args.eval_step0 and start_epoch == 1 and val_loader is not None:
        v0 = evaluate(
            ema.ema,
            val_loader,
            device=device,
            use_bf16=use_bf16,
            max_batches=args.val_max_batches,
            save_visual_dir=None,
            epoch_tag="ep000",
        )
        rec0 = {"epoch": 0, "val": v0}
        if fhdmi_val_loader is not None:
            rec0["fhdmi_val"] = evaluate(
                ema.ema, fhdmi_val_loader, device=device, use_bf16=use_bf16, max_batches=min(100, args.val_max_batches)
            )
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec0) + "\n")
        print("Step-0 warm-start:", json.dumps(rec0), flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = {"total": 0.0, "rec": 0.0, "haar": 0.0, "vgg": 0.0, "gate": 0.0, "id": 0.0, "illum": 0.0}
        t0 = time.perf_counter()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d}/{args.epochs:03d}", leave=False)
        for step, batch in enumerate(pbar, start=1):
            in_img = batch["in_img"].to(device, non_blocking=True)
            gt_img = batch["gt_img"].to(device, non_blocking=True)
            gate_mask = batch["gate_mask"].to(device, non_blocking=True)
            is_clean = batch["is_clean"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                out_1, out_2, out_3, gate = model(in_img)
                loss, stats = criterion(out_1, out_2, out_3, gate, in_img, gt_img, gate_mask, is_clean)
                loss = loss / args.grad_accum

            loss.backward()
            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if step_sched_per_opt:
                    scheduler.step()
                ema.update(model, global_step)

            for k in running:
                running[k] += stats[k]
            pbar.set_postfix(loss=f"{stats['total']:.4f}", id=f"{stats['id']:.4f}", g=f"{stats['gate']:.3f}")

        if not step_sched_per_opt:
            scheduler.step()
        avg = {k: round(v / max(1, len(train_loader)), 5) for k, v in running.items()}
        rec = {
            "epoch": epoch,
            "lr": round(optimizer.param_groups[min(1, len(optimizer.param_groups) - 1)]["lr"], 7),
            "epoch_s": round(time.perf_counter() - t0, 1),
            "train": avg,
        }

        if val_loader is not None and (epoch % args.val_every == 0 or epoch == args.epochs):
            val_metrics = evaluate(
                ema.ema,
                val_loader,
                device=device,
                use_bf16=use_bf16,
                max_batches=args.val_max_batches,
                save_visual_dir=vis_dir,
                epoch_tag=f"ep{epoch:03d}",
            )
            rec["val"] = val_metrics
            if fhdmi_val_loader is not None:
                rec["fhdmi_val"] = evaluate(
                    ema.ema,
                    fhdmi_val_loader,
                    device=device,
                    use_bf16=use_bf16,
                    max_batches=min(100, args.val_max_batches),
                )
            if val_metrics["val_psnr"] > best_psnr:
                best_psnr = val_metrics["val_psnr"]
                torch.save({"epoch": epoch, "model": ema.ema.state_dict(), "val": val_metrics}, ckpt_dir / "best_psnr_ema.pth")
            # Composite score balances real moiré PSNR with clean-image preservation (capped at 40 dB bonus)
            score = val_metrics["val_psnr"] + 0.08 * min(val_metrics["clean_psnr"], 40.0)
            if score > best_score:
                best_score = score
                torch.save({"epoch": epoch, "model": ema.ema.state_dict(), "val": val_metrics}, ckpt_dir / "best_ema.pth")

        torch.save(
            {
                "epoch": epoch,
                "global_step": global_step,
                "best_score": best_score,
                "model": model.state_dict(),
                "ema": ema.ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            ckpt_dir / "latest.pth",
        )
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec))

    if args.export_onnx:
        best_p = ckpt_dir / "best_ema.pth"
        if best_p.is_file():
            ema.ema.load_state_dict(torch.load(str(best_p), map_location=device, weights_only=False)["model"])
        export_deploy_onnx(ema.ema, exp_dir / f"{args.exp}_fp16.onnx", fp16=True)


if __name__ == "__main__":
    main()
