"""Plan B Ablation Fine-Tune (20 Epochs): Strip ToneHead + Official Multi-Scale L1+VGG + No-Aug.

Isolates the exact effect of our diagnosed post-mortem root causes on the 100-epoch ESDNet-G4
backbone (`outputs/esdnet_g4_uhdm_100ep/best.pth`, Full-500 4K: 21.624 dB / 0.7953 / 0.2887):
1. Removes overfitting `DecoupledGlobalToneHead` (`use_tone_head=False`, 8.795M pure
   100% translation-invariant backbone).
2. Switches to bit-exact official ESDNet `multi_VGGPerceptualLoss(lam=1.0, lam_p=1.0)` across
   all three decoder scales (`out1` H, `out2` H/2, `out3` H/4) with fp32 VGG16 relu3_3 @ 224x224.
3. Removes `rot90`/flips (matching official `baselines/UHDM/dataset/load_data.py` subpixel geometry).
4. Runs 20 epochs (~2.2h) with Adam (`1.5e-4 -> 1e-6` cosine, 300-step warmup, EMA 0.998),
   evaluates Ep 0/1/2/5/10/15/20 on Val50-4K, saves milestones (Ep 5/10/20) with stripe_probe
   & 1:1 high-res strips, and auto-runs official FULL-500 4K UHDM fp32 + Clean-ID + FP16 ONNX export.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM  # noqa: E402
from pmr_net.model_esd_g4 import build_esdnet_g4  # noqa: E402
from pmr_net.train_g4_sota import (  # noqa: E402
    append_jsonl,
    atomic_torch_save,
    evaluate_uhdm_subset,
    export_fp16_onnx,
    run_milestone_visuals_and_probe,
    seed_all,
)
from pmr_net.train_v5 import ModelEMA  # noqa: E402


class OfficialUHDMCropNoAug(Dataset):
    """Exact official UHDM training crop protocol (768x768 random crop, ZERO flips/rot90)."""

    def __init__(self, pairs: list[tuple[Path, Path]], crop_size: int = 768):
        self.pairs = pairs
        self.crop_size = crop_size

    def __len__(self) -> int:
        return len(self.pairs)

    @staticmethod
    def _read_rgb(path: Path) -> np.ndarray:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is not None:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

    def __getitem__(self, idx: int) -> dict:
        mp, gp = self.pairs[idx]
        gt = self._read_rgb(gp)
        in_img = self._read_rgb(mp)
        h, w = gt.shape[:2]
        if in_img.shape[:2] != (h, w):
            in_img = cv2.resize(in_img, (w, h), interpolation=cv2.INTER_LINEAR)
        cs = min(self.crop_size, h, w)
        x0 = random.randint(0, w - cs)
        y0 = random.randint(0, h - cs)
        in_c = np.ascontiguousarray(in_img[y0 : y0 + cs, x0 : x0 + cs])
        gt_c = np.ascontiguousarray(gt[y0 : y0 + cs, x0 : x0 + cs])
        return {
            "in_img": torch.from_numpy(in_c.astype(np.float32) / 255.0).permute(2, 0, 1),
            "gt_img": torch.from_numpy(gt_c.astype(np.float32) / 255.0).permute(2, 0, 1),
        }


class OfficialMultiScaleVGG(nn.Module):
    """Bit-identical to `baselines/UHDM/utils/loss_util.py:multi_VGGPerceptualLoss(lam=1, lam_p=1)`."""

    def __init__(self, lam: float = 1.0, lam_p: float = 1.0):
        super().__init__()
        self.lam = lam
        self.lam_p = lam_p
        vgg = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1).features[:16].eval()
        for p in vgg.parameters():
            p.requires_grad_(False)
        self.vgg_l2 = vgg
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))

    def _vgg_l1(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = (pred.float() - self.mean) / self.std
        t = (target.float() - self.mean) / self.std
        p = F.interpolate(p, size=(224, 224), mode="bilinear", align_corners=False)
        t = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)
        return F.l1_loss(self.vgg_l2(p), self.vgg_l2(t))

    def forward(
        self,
        out1: torch.Tensor,
        out2: torch.Tensor,
        out3: torch.Tensor,
        gt1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=out1.device.type, enabled=False):
            o1, o2, o3, g1 = out1.float(), out2.float(), out3.float(), gt1.float()
            g2 = F.interpolate(g1, size=o2.shape[-2:], mode="bilinear", align_corners=False)
            g3 = F.interpolate(g1, size=o3.shape[-2:], mode="bilinear", align_corners=False)

            l1_tot = F.l1_loss(o1, g1) + F.l1_loss(o2, g2) + F.l1_loss(o3, g3)
            vgg_tot = self._vgg_l1(o1, g1) + self._vgg_l1(o2, g2) + self._vgg_l1(o3, g3)
            loss = self.lam * l1_tot + self.lam_p * vgg_tot
            return loss, l1_tot, vgg_tot


def main():
    p = argparse.ArgumentParser(description="Plan B: 20-ep Fine-tune of ESDNet-G4 without ToneHead + Official MS-VGG.")
    p.add_argument(
        "--init-ckpt",
        type=Path,
        default=REPO_ROOT / "outputs" / "esdnet_g4_uhdm_100ep" / "best.pth",
    )
    p.add_argument("--train-dir", type=Path, default=Path("/home/abyss/datasets/uhdm_data/extracted/train/train"))
    p.add_argument("--val-dir", type=Path, default=Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "esdnet_g4_notone_ft20")
    p.add_argument(
        "--mirror-dir",
        type=Path,
        default=Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp14_g4_notone_msvgg_ft20"),
    )
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--crop-size", type=int, default=768)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--ema-decay", type=float, default=0.998)
    p.add_argument("--milestones", type=str, default="5,10,20")
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--max-steps-per-epoch", type=int, default=0)
    p.add_argument("--skip-final-full500", action="store_true")
    args = p.parse_args()

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    seed_all(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    try:
        args.mirror_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass

    milestone_set = {int(x.strip()) for x in args.milestones.split(",") if x.strip()}
    model_cfg = {"use_green_prior": True, "use_tone_head": False, "bottleneck_type": "mdta"}

    train_pairs = discover_uhdm_pairs(args.train_dir)
    all_val_pairs = discover_uhdm_pairs(args.val_dir)
    val50_pairs = all_val_pairs[::10][:50]

    ds = OfficialUHDMCropNoAug(train_pairs, crop_size=args.crop_size)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.workers > 0),
    )

    model = build_esdnet_g4(**model_cfg).to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))

    start_epoch = 1
    step = 0
    best_psnr = -1.0
    best_epoch = 0

    if args.resume is not None and args.resume.exists():
        ck = torch.load(str(args.resume), map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema = ModelEMA(model, decay=args.ema_decay)
        ema.ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch = int(ck["epoch"]) + 1
        step = int(ck["step"])
        best_psnr = float(ck.get("best_psnr", -1.0))
        best_epoch = int(ck.get("best_epoch", 0))
        print(f"[Resume] Loaded {args.resume}: start_epoch={start_epoch}, best={best_psnr:.4f}@ep{best_epoch}", flush=True)
    else:
        init_ck = torch.load(str(args.init_ckpt), map_location=device, weights_only=False)
        src_sd = init_ck.get("ema", init_ck.get("model", init_ck))
        clean_sd = {k: v for k, v in src_sd.items() if not k.startswith("tone_head.")}
        missing, unexpected = model.load_state_dict(clean_sd, strict=False)
        assert len(missing) == 0 and len(unexpected) == 0, f"Unexpected mismatch: missing={missing}, unexpected={unexpected}"
        ema = ModelEMA(model, decay=args.ema_decay)
        print(
            f"[Init] Stripped tone_head cleanly from {args.init_ckpt} "
            f"({len(src_sd) - len(clean_sd)} tone tensors dropped, 0 missing backbone tensors).",
            flush=True,
        )

    loss_fn = OfficialMultiScaleVGG(lam=1.0, lam_p=1.0).to(device)
    ssim_fn = OfficialUHDMSSIM().to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    train_m = model if args.no_compile else torch.compile(model)

    steps_per_ep = args.max_steps_per_epoch if args.max_steps_per_epoch > 0 else len(loader)
    total_steps = args.epochs * steps_per_ep
    n_params = sum(param.numel() for param in model.parameters()) / 1e6

    print(
        f"\n================ PLAN B: ESDNet-G4 (NO-TONE + OFFICIAL MS-VGG) 20-EP FT ================\n"
        f"  Params={n_params:.3f}M | Train={len(train_pairs)} 4K pairs (official no-rot90/no-flip)\n"
        f"  Steps/Ep={steps_per_ep} | Epochs={start_epoch}..{args.epochs} | LR={args.lr:.1e}->{args.min_lr:.1e}\n"
        f"  Loss=Official 1.0*(L1 + VGG224_relu3_3) on (out1, out2, out3) | EMA={args.ema_decay}\n"
        f"  OutDir={args.out_dir}\n"
        f"  Mirror={args.mirror_dir}\n"
        f"========================================================================================",
        flush=True,
    )

    log_local = args.out_dir / "train_log.jsonl"
    log_mirror = args.mirror_dir / "train_log.jsonl"
    # Reuse cached ESDNet-150 reference outputs from exp13!
    ref_cache_dir = REPO_ROOT / "outputs" / "esdnet_g4_uhdm_100ep" / "esd150_refs"
    t_run_start = time.perf_counter()

    # Ep 0 baseline check (pure I_base with ToneHead stripped, before any FT step)
    if start_epoch == 1:
        ep0_val = evaluate_uhdm_subset(ema.ema, val50_pairs, device, ssim_fn, lpips_fn)
        best_psnr = ep0_val["psnr"]
        best_epoch = 0
        print(
            f"[Ep 000/Init] Pure I_base (ToneHead stripped) Val50-4K: "
            f"PSNR={ep0_val['psnr']:.3f} dB SSIM={ep0_val['ssim']:.4f} LPIPS={ep0_val['lpips']:.4f}",
            flush=True,
        )
        row0 = {"epoch": 0, "step": 0, "val50_4k": ep0_val, "best_psnr": best_psnr, "best_epoch": 0}
        append_jsonl(log_local, row0)
        try:
            append_jsonl(log_mirror, row0)
        except Exception:
            pass
        torch.cuda.empty_cache()

    for ep in range(start_epoch, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        sum_loss = sum_l1 = sum_vgg = 0.0
        n_ok = n_skip = 0
        cur_lr = args.lr

        for b_idx, batch in enumerate(loader):
            if args.max_steps_per_epoch > 0 and b_idx >= args.max_steps_per_epoch:
                break

            x_in = batch["in_img"].to(device, non_blocking=True)
            x_gt = batch["gt_img"].to(device, non_blocking=True)

            if step < args.warmup_steps:
                cur_lr = args.lr * float(step + 1) / float(max(1, args.warmup_steps))
            else:
                prog = min(1.0, float(step - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps)))
                cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_1, _, out_2, out_3, _ = train_m(x_in, alpha=0.0, return_aux=True)
                loss, l1_tot, vgg_tot = loss_fn(out_1, out_2, out_3, x_gt)

            if not torch.isfinite(loss):
                n_skip += 1
                opt.zero_grad(set_to_none=True)
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            ema.update(model, step)

            n_ok += 1
            sum_loss += float(loss.detach().item())
            sum_l1 += float(l1_tot.detach().item())
            sum_vgg += float(vgg_tot.detach().item())

        ep_s = time.perf_counter() - t_ep
        denom = max(1, n_ok)
        row = {
            "epoch": ep,
            "step": step,
            "lr": round(cur_lr, 8),
            "loss": round(sum_loss / denom, 5),
            "l1_3s": round(sum_l1 / denom, 5),
            "vgg_3s": round(sum_vgg / denom, 5),
            "skipped_nan": n_skip,
            "ep_s": round(ep_s, 1),
            "elapsed_h": round((time.perf_counter() - t_run_start) / 3600.0, 2),
        }

        do_eval = (ep in (1, 2, args.epochs)) or (ep % 5 == 0) or (ep in milestone_set)
        if do_eval:
            val_res = evaluate_uhdm_subset(ema.ema, val50_pairs, device, ssim_fn, lpips_fn)
            row["val50_4k"] = val_res
            is_best = val_res["psnr"] > best_psnr
            if is_best:
                best_psnr = val_res["psnr"]
                best_epoch = ep
                atomic_torch_save(
                    {
                        "arch": "esdnet_g4",
                        "model_cfg": model_cfg,
                        "epoch": ep,
                        "step": step,
                        "best_psnr": best_psnr,
                        "best_epoch": best_epoch,
                        "val50_4k": val_res,
                        "model": model.state_dict(),
                        "ema": ema.ema.state_dict(),
                    },
                    args.out_dir / "best.pth",
                )
            row["best_psnr"] = best_psnr
            row["best_epoch"] = best_epoch
            print(
                f"[Ep {ep:02d}/{args.epochs}] ({ep_s:.1f}s) lr={cur_lr:.2e} loss={row['loss']:.4f} "
                f"(l1={row['l1_3s']:.4f} vgg={row['vgg_3s']:.4f}) | Val50-4K: PSNR={val_res['psnr']:.3f} dB "
                f"SSIM={val_res['ssim']:.4f} LPIPS={val_res['lpips']:.4f} "
                f"{'*BEST*' if is_best else f'(best {best_psnr:.3f}@ep{best_epoch})'}",
                flush=True,
            )
            torch.cuda.empty_cache()
        else:
            print(
                f"[Ep {ep:02d}/{args.epochs}] ({ep_s:.1f}s) lr={cur_lr:.2e} loss={row['loss']:.4f} "
                f"(l1={row['l1_3s']:.4f} vgg={row['vgg_3s']:.4f}) elapsed={row['elapsed_h']:.2f}h",
                flush=True,
            )

        atomic_torch_save(
            {
                "arch": "esdnet_g4",
                "model_cfg": model_cfg,
                "epoch": ep,
                "step": step,
                "best_psnr": best_psnr,
                "best_epoch": best_epoch,
                "model": model.state_dict(),
                "ema": ema.ema.state_dict(),
                "optimizer": opt.state_dict(),
            },
            args.out_dir / "latest.pth",
        )

        if ep in milestone_set:
            atomic_torch_save(
                {
                    "arch": "esdnet_g4",
                    "model_cfg": model_cfg,
                    "epoch": ep,
                    "step": step,
                    "best_psnr": best_psnr,
                    "best_epoch": best_epoch,
                    "val50_4k": row.get("val50_4k"),
                    "model": model.state_dict(),
                    "ema": ema.ema.state_dict(),
                },
                args.out_dir / f"ep{ep:03d}.pth",
            )
            try:
                probe_out = run_milestone_visuals_and_probe(ema.ema, ep, args.mirror_dir, ref_cache_dir, device)
                row["milestone_probe"] = probe_out
                u19 = probe_out.get("ui_02_02_1920p", {}).get(f"g4_ep{ep}", {})
                u18 = probe_out.get("ui_02_02_native18mp", {}).get(f"g4_ep{ep}", {})
                g18 = probe_out.get("game_02_02_native18mp", {}).get(f"g4_ep{ep}", {})
                print(
                    f"  [Milestone Ep {ep:02d}] ui@1920p chroma={u19.get('chroma_rms')} | "
                    f"ui@18MP chroma={u18.get('chroma_rms')} | game@18MP chroma={g18.get('chroma_rms')}",
                    flush=True,
                )
            except Exception as exc:
                print(f"  [Milestone Ep {ep:02d} WARN] {exc}", flush=True)
                traceback.print_exc()
            torch.cuda.empty_cache()

        append_jsonl(log_local, row)
        try:
            append_jsonl(log_mirror, row)
        except Exception:
            pass

    print(
        f"\n================ PLAN B COMPLETE ({args.epochs} ep, {(time.perf_counter()-t_run_start)/3600:.2f}h) ================\n"
        f"  Best Val50-4K PSNR: {best_psnr:.4f} dB @ Epoch {best_epoch}",
        flush=True,
    )

    del train_m, model, ema, opt, loss_fn, lpips_fn, ssim_fn
    torch.cuda.empty_cache()

    best_ckpt = args.out_dir / "best.pth"
    final_ckpt = args.out_dir / f"ep{args.epochs:03d}.pth"
    eval_target = best_ckpt if best_ckpt.exists() else (final_ckpt if final_ckpt.exists() else args.out_dir / "latest.pth")

    if not args.skip_final_full500:
        out_json_best = args.mirror_dir / "official_uhdm500_g4_ft20_best.json"
        cmd = [
            sys.executable,
            str(REPO_ROOT / "pmr_net" / "eval_official_uhdm.py"),
            "--arch",
            "esdnet_g4",
            "--ckpt",
            str(eval_target),
            "--dataset",
            "UHDM",
            "--amp",
            "fp32",
            "--also-clean-id",
            "--out-json",
            str(out_json_best),
        ]
        print(f"[Final Eval] Official full-500 4K UHDM fp32 benchmark on {eval_target}...", flush=True)
        subprocess.run(cmd, check=True)
        if final_ckpt.exists() and best_epoch != args.epochs:
            out_json_ep = args.mirror_dir / f"official_uhdm500_g4_ft20_ep{args.epochs}.json"
            cmd_ep = list(cmd)
            cmd_ep[cmd_ep.index(str(eval_target))] = str(final_ckpt)
            cmd_ep[cmd_ep.index(str(out_json_best))] = str(out_json_ep)
            subprocess.run(cmd_ep, check=True)

    try:
        onnx_local = args.out_dir / "esdnet_g4_notone_ft20_fp16.onnx"
        export_fp16_onnx(eval_target, onnx_local, model_cfg)
        try:
            shutil.copy2(str(onnx_local), str(args.mirror_dir / onnx_local.name))
        except Exception:
            pass
    except Exception as exc:
        print(f"[ONNX WARN] {exc}", flush=True)
        traceback.print_exc()

    print("\n================ PLAN B ALL FINISHED CLEANLY! ================", flush=True)


if __name__ == "__main__":
    main()
