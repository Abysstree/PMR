"""Fair 2-epoch (4,500-step, BS=2) head-to-head shootout: ESDNet-Base vs PMRNet-v5.2.

Identical dataset, seed, batch size (BS=2, 4,500 optimizer steps), cosine LR, EMA, and
composite loss (Charbonnier + FFT + fp32 SSIM + Native VGG + multi-scale aux).
Evaluates BOTH models on:
1. 50 stratified full-4K UHDM test images (PSNR, SSIM, LPIPS)
2. Calibrated pure-background 2D FFT stripe probe on `ui_02_02` & `game_02_02` (1920px & native 18MP)
3. High-res 1:1 crops & 2x2 comparisons saved to `experiments/exp10_v52_shootout/`
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from demo_test import build_model as build_esdnet  # noqa: E402
from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr, _pad_official, _unpad_official  # noqa: E402
from pmr_net.losses import NativeVGGPerceptualLoss, charbonnier_loss  # noqa: E402
from pmr_net.model_v52 import build_pmrnet_v52  # noqa: E402
from pmr_net.stripe_probe import CLEAN_ROIS, measure_roi_moire  # noqa: E402
from pmr_net.train_v5 import ModelEMA, OfficialCropDataset, build_optimizer, fft_spectral_loss  # noqa: E402

OUT_EXP = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp10_v52_shootout")
CKPT_DIR = REPO_ROOT / "outputs" / "shootout_2ep"
OUT_EXP.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def seed_all(seed: int = 2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_candidate(
    name: str,
    model: torch.nn.Module,
    train_pairs: list[tuple[Path, Path]],
    val_pairs: list[tuple[Path, Path]],
    device: torch.device,
    epochs: int = 2,
    lr: float = 3e-4,
    min_lr: float = 1e-5,
) -> tuple[torch.nn.Module, dict]:
    seed_all(2026)
    model = model.to(device).train()
    ema = ModelEMA(model, decay=0.998)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    ds = OfficialCropDataset(train_pairs, crop_size=768, mode="train", p_clean=0.0, p_compress=0.0)
    loader = DataLoader(
        ds, batch_size=2, shuffle=True, num_workers=8, pin_memory=True, drop_last=True, persistent_workers=True
    )

    opt = build_optimizer(model, lr=lr, weight_decay=1e-4)
    ssim_fn = OfficialUHDMSSIM().to(device)
    vgg_fn = NativeVGGPerceptualLoss((3, 8, 15)).to(device)
    train_m = torch.compile(model)

    total_steps = epochs * len(loader)
    warmup_steps = 200
    step = 0
    t_start = time.perf_counter()
    ep_logs = []

    print(f"\n========== SHOOTOUT [{name}] Params={n_params:.3f}M | Steps={total_steps} ==========", flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        sum_loss = sum_rec = 0.0
        for batch in loader:
            x_in = batch["in_img"].to(device, non_blocking=True)
            x_gt = batch["gt_img"].to(device, non_blocking=True)

            if step < warmup_steps:
                cur_lr = lr * float(step + 1) / float(warmup_steps)
            else:
                prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
                cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if name == "esdnet":
                    out_1, out_2, out_3 = train_m(x_in)
                    l_rec = charbonnier_loss(out_1, x_gt)
                else:
                    out_1, out_b, out_2, out_3, _ = train_m(x_in, alpha=1.0, return_aux=True)
                    l_rec = charbonnier_loss(out_1, x_gt) + 0.15 * charbonnier_loss(out_b, x_gt)

                l_fft = fft_spectral_loss(out_1, x_gt)
                l_ssim = 1.0 - ssim_fn(out_1, x_gt)
                l_vgg = vgg_fn(out_1, x_gt)
                gt_2 = F.interpolate(x_gt, size=out_2.shape[-2:], mode="bilinear", align_corners=False)
                gt_3 = F.interpolate(x_gt, size=out_3.shape[-2:], mode="bilinear", align_corners=False)
                l_aux = 0.70 * charbonnier_loss(out_2, gt_2) + 0.30 * charbonnier_loss(out_3, gt_3)
                loss = l_rec + 0.45 * l_fft + 0.10 * l_ssim + 0.20 * l_vgg + 0.30 * l_aux

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            ema.update(model, step)

            sum_loss += float(loss.detach().item())
            sum_rec += float(l_rec.detach().item())

        ep_s = time.perf_counter() - t_ep
        ep_logs.append({"epoch": ep, "loss": round(sum_loss / len(loader), 5), "rec": round(sum_rec / len(loader), 5), "ep_s": round(ep_s, 1)})
        print(f"  [{name}] Ep {ep}/{epochs} ({ep_s:.1f}s) lr={cur_lr:.2e} loss={ep_logs[-1]['loss']:.4f} rec={ep_logs[-1]['rec']:.4f}", flush=True)

    wall_s = round(time.perf_counter() - t_start, 1)
    torch.save({"name": name, "model": model.state_dict(), "ema": ema.ema.state_dict(), "epochs": epochs, "steps": step}, str(CKPT_DIR / f"{name}_2ep.pth"))

    # Evaluate on 50 stratified full-4K UHDM test images (PSNR, SSIM, LPIPS)
    eval_m = ema.ema.to(device).eval()
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    psnrs, ssims, lpipss = [], [], []
    with torch.inference_mode():
        for mp, gp in val_pairs:
            x = torch.from_numpy(np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            xp, pad = _pad_official(x, 32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = eval_m(xp)[0] if name == "esdnet" else eval_m(xp, alpha=1.0)[0]
            y = _unpad_official(y.float(), pad).clamp(0.0, 1.0)
            psnrs.append(_official_psnr(y, g))
            ssims.append(float(ssim_fn(y, g).item()))
            lpipss.append(float(lpips_fn.forward(y, g, normalize=True).item()))

    res = {
        "name": name,
        "params_M": round(n_params, 3),
        "steps": step,
        "train_wall_s": wall_s,
        "uhdm50_4k": {
            "psnr": round(float(np.mean(psnrs)), 4),
            "ssim": round(float(np.mean(ssims)), 4),
            "lpips": round(float(np.mean(lpipss)), 4),
        },
        "ep_logs": ep_logs,
    }
    print(f"  => [{name}] UHDM-50 4K: PSNR={res['uhdm50_4k']['psnr']:.3f} dB | SSIM={res['uhdm50_4k']['ssim']:.4f} | LPIPS={res['uhdm50_4k']['lpips']:.4f}", flush=True)
    del model, train_m, opt, vgg_fn, lpips_fn
    torch.cuda.empty_cache()
    return eval_m.cpu(), res


@torch.inference_mode()
def infer_full_or_tiled(model: torch.nn.Module, is_esd: bool, rgb_u8: np.ndarray, device: torch.device, tile: int = 2048, overlap: int = 128) -> np.ndarray:
    h, w = rgb_u8.shape[:2]
    if max(h, w) <= 2560:
        x = torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        xp, pad = _pad_official(x, 32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = model(xp)[0] if is_esd else model(xp, alpha=1.0)[0]
        y = _unpad_official(y.float(), pad).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        return (y * 255.0 + 0.5).astype(np.uint8)

    acc = np.zeros((h, w, 3), dtype=np.float32)
    wacc = np.zeros((h, w, 1), dtype=np.float32)
    step = tile - overlap
    ys = list(range(0, max(1, h - tile + 1), step))
    if ys[-1] + tile < h:
        ys.append(max(0, h - tile))
    xs = list(range(0, max(1, w - tile + 1), step))
    if xs[-1] + tile < w:
        xs.append(max(0, w - tile))
    for y0 in ys:
        y1 = min(h, y0 + tile)
        for x0 in xs:
            x1 = min(w, x0 + tile)
            patch = rgb_u8[y0:y1, x0:x1]
            ph, pw = patch.shape[:2]
            t = torch.from_numpy(patch.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            tp, pad = _pad_official(t, 32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yp = model(tp)[0] if is_esd else model(tp, alpha=1.0)[0]
            yp = _unpad_official(yp.float(), pad).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
            wy = np.ones((ph, 1), dtype=np.float32)
            wx = np.ones((1, pw), dtype=np.float32)
            if y0 > 0:
                wy[:overlap, 0] = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
            if y1 < h:
                wy[-overlap:, 0] = np.linspace(1.0, 0.0, overlap, dtype=np.float32)
            if x0 > 0:
                wx[0, :overlap] = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
            if x1 < w:
                wx[0, -overlap:] = np.linspace(1.0, 0.0, overlap, dtype=np.float32)
            wt = (wy * wx)[:, :, None]
            acc[y0:y1, x0:x1] += yp * wt
            wacc[y0:y1, x0:x1] += wt
    return (np.clip(acc / np.maximum(wacc, 1e-6), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _banner(im: Image.Image, text: str) -> Image.Image:
    bar_h = 44
    c = Image.new("RGB", (im.width, im.height + bar_h), (20, 24, 32))
    c.paste(im, (0, bar_h))
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except Exception:
        font = ImageFont.load_default()
    ImageDraw.Draw(c).text((12, 10), text, fill=(242, 246, 255), font=font)
    return c


def save_strip(panels: list[tuple[np.ndarray, str]], out_p: Path, crop_box: tuple[float, float, int] | None = None, resize_w: int = 0):
    imgs = []
    for arr, lbl in panels:
        if crop_box is not None:
            cy, cx, cs = crop_box
            h, w = arr.shape[:2]
            y0 = max(0, min(h - cs, int(round(h * cy)) - cs // 2))
            x0 = max(0, min(w - cs, int(round(w * cx)) - cs // 2))
            im = Image.fromarray(arr[y0 : y0 + cs, x0 : x0 + cs])
        else:
            im = Image.fromarray(arr)
            if resize_w > 0 and im.width > resize_w:
                im = im.resize((resize_w, int(round(im.height * resize_w / im.width))), Image.Resampling.LANCZOS)
        imgs.append(_banner(im, lbl))
    gap = 10
    canvas = Image.new("RGB", (sum(i.width for i in imgs) + gap * (len(imgs) - 1), imgs[0].height), (10, 12, 16))
    x = 0
    for im in imgs:
        canvas.paste(im, (x, 0))
        x += im.width + gap
    canvas.save(out_p, quality=94)


def main():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    train_pairs = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/train/train"))
    val_pairs = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))[::10][:50]

    esd_ema, res_esd = train_candidate("esdnet", build_esdnet("base"), train_pairs, val_pairs, device, epochs=2)
    v52_ema, res_v52 = train_candidate("pmrnet_v52", build_pmrnet_v52("base"), train_pairs, val_pairs, device, epochs=2)

    # Objective stripe probe + 1:1 visual comparisons on ui_02_02, game_02_02, text_04_01
    esd_ema = esd_ema.to(device).eval()
    v52_ema = v52_ema.to(device).eval()

    probe_results = {}
    visual_targets = [
        ("ui_02_02", Path("/mnt/d/abyss/Projects/PMoireR/photos/paired/moire/ui_02_02.jpg"), "ui_02_02_red", (0.45, 0.78, 640)),
        ("game_02_02", Path("/mnt/d/abyss/Projects/PMoireR/photos/paired/moire/game_02_02.jpg"), "game_02_02_bg", (0.36, 0.45, 640)),
        ("text_04_01", Path("/mnt/d/abyss/Projects/PMoireR/photos/paired/moire/text_04_01.jpg"), None, (0.46, 0.50, 640)),
    ]

    for nm, p, roi_k, crop_cfg in visual_targets:
        with Image.open(p) as im:
            raw = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
        # Native 1.0x tiled AND 1920px probe
        y_esd = infer_full_or_tiled(esd_ema, True, raw, device)
        y_v52 = infer_full_or_tiled(v52_ema, False, raw, device)

        save_strip(
            [(raw, f"{nm} Input (1.0x)"), (y_esd, "ESDNet-Base (2ep / 4.5k steps)"), (y_v52, "PMRNet-v5.2 (2ep / 4.5k steps)")],
            OUT_EXP / f"{nm}_full_compare.jpg",
            resize_w=900,
        )
        save_strip(
            [(raw, "1:1 Input"), (y_esd, "1:1 ESDNet (2ep)"), (y_v52, "1:1 PMRNet-v5.2 (2ep)")],
            OUT_EXP / f"{nm}_1to1_crop.jpg",
            crop_box=crop_cfg,
        )

        if roi_k is not None:
            probe_results[f"{nm}_native18mp"] = {
                "input": measure_roi_moire(raw, CLEAN_ROIS[roi_k]),
                "esdnet_2ep": measure_roi_moire(y_esd, CLEAN_ROIS[roi_k]),
                "pmrnet_v52_2ep": measure_roi_moire(y_v52, CLEAN_ROIS[roi_k]),
            }
            # Also 1920px scale check
            s = 1920.0 / max(raw.shape[:2])
            raw_1920 = cv2.resize(raw, (int(round(raw.shape[1] * s)), int(round(raw.shape[0] * s))), interpolation=cv2.INTER_AREA)
            e_1920 = infer_full_or_tiled(esd_ema, True, raw_1920, device)
            v_1920 = infer_full_or_tiled(v52_ema, False, raw_1920, device)
            probe_results[f"{nm}_1920p"] = {
                "input": measure_roi_moire(raw_1920, CLEAN_ROIS[roi_k]),
                "esdnet_2ep": measure_roi_moire(e_1920, CLEAN_ROIS[roi_k]),
                "pmrnet_v52_2ep": measure_roi_moire(v_1920, CLEAN_ROIS[roi_k]),
            }

    summary = {
        "esdnet_2ep": res_esd,
        "pmrnet_v52_2ep": res_v52,
        "stripe_probe": probe_results,
    }
    (OUT_EXP / "shootout_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ FINAL 2-EPOCH SHOOTOUT SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
