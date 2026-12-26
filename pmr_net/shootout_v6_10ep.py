"""Fair 10-Epoch (22,500-step, BS=2) Head-to-Head SOTA Gate: PMRNet-v6 vs Official ESDNet-Base.

100% identical official UHDM protocol for BOTH models from random init (seed 2026):
- Dataset: 4,500 UHDM 4K pairs, 768x768 random crop, ZERO rot90/flip (exact official load_data.py)
- Loss: Exact official `OfficialMultiScaleVGG(lam=1.0, lam_p=1.0)` on `(out1, out2, out3)`
- Optimizer: Adam (`lr=2e-4 -> 1e-5` cosine, 300-step warmup, exact official BASE_LR), EMA 0.998
- Evaluates BOTH at Ep 2, 5, 10 on:
  1. 50 stratified full-4K UHDM test images (`PSNR`, `SSIM`, `LPIPS`)
  2. 20-image `768px center crop vs Full-4K` consistency check (proving zero overfitting gap!)
  3. Calibrated pure-background 2D FFT `stripe_probe` (`ui_02_02`, `game_02_02` @ 1920p & 18MP)
  4. High-res 1:1 visual strips vs Official 150-ep ESDNet-Base in `experiments/exp15_v6_vs_esdnet_10ep/`
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from demo_test import build_model as build_esdnet  # noqa: E402
from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr, _pad_official, _unpad_official  # noqa: E402
from pmr_net.model_v6 import build_pmrnet_v6  # noqa: E402
from pmr_net.shootout_2ep import infer_full_or_tiled, save_strip  # noqa: E402
from pmr_net.stripe_probe import CLEAN_ROIS, measure_roi_moire  # noqa: E402
from pmr_net.train_g4_ft20 import OfficialMultiScaleVGG, OfficialUHDMCropNoAug  # noqa: E402
from pmr_net.train_g4_sota import (  # noqa: E402
    VISUAL_TARGETS,
    _ensure_esdnet_refs,
    atomic_torch_save,
    seed_all,
)
from pmr_net.train_v5 import ModelEMA  # noqa: E402

OUT_DIR = REPO_ROOT / "outputs" / "shootout_v6_10ep"
MIRROR_DIR = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp15_v6_vs_esdnet_10ep")
REF_CACHE_DIR = REPO_ROOT / "outputs" / "esdnet_g4_uhdm_100ep" / "esd150_refs"


@torch.inference_mode()
def eval_val50_and_crop20(
    eval_model: torch.nn.Module,
    val50_pairs: list[tuple[Path, Path]],
    sub20_pairs: list[tuple[Path, Path]],
    device: torch.device,
    ssim_fn: OfficialUHDMSSIM,
    lpips_fn: torch.nn.Module,
) -> dict:
    eval_model.eval()
    psnrs, ssims, lpipss = [], [], []
    for mp, gp in val50_pairs:
        with Image.open(mp) as im:
            x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        with Image.open(gp) as im:
            g = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        xp, pad = _pad_official(x, 32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = eval_model(xp)[0]
        y = _unpad_official(y.float(), pad).clamp(0.0, 1.0)
        psnrs.append(_official_psnr(y, g))
        ssims.append(float(ssim_fn(y, g).item()))
        lpipss.append(float(lpips_fn.forward(y, g, normalize=True).item()))

    # 768 center-crop vs full-4K center consistency
    c768, f_at_c768 = [], []
    for mp, gp in sub20_pairs:
        with Image.open(mp) as im:
            x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        with Image.open(gp) as im:
            g = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        _, _, h, w = x.shape
        y0, x0 = (h - 768) // 2, (w - 768) // 2
        xc, gc = x[:, :, y0 : y0 + 768, x0 : x0 + 768], g[:, :, y0 : y0 + 768, x0 : x0 + 768]
        xp, pad = _pad_official(x, 32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yc = eval_model(xc)[0]
            yf = eval_model(xp)[0]
        yc = yc.float().clamp(0.0, 1.0)
        yf = _unpad_official(yf.float(), pad).clamp(0.0, 1.0)
        c768.append(_official_psnr(yc, gc))
        f_at_c768.append(_official_psnr(yf[:, :, y0 : y0 + 768, x0 : x0 + 768], gc))

    return {
        "psnr": round(float(np.mean(psnrs)), 4),
        "ssim": round(float(np.mean(ssims)), 4),
        "lpips": round(float(np.mean(lpipss)), 4),
        "crop768_psnr": round(float(np.mean(c768)), 4),
        "full_at_center768_psnr": round(float(np.mean(f_at_c768)), 4),
    }


def train_10ep(
    name: str,
    model: torch.nn.Module,
    train_pairs: list[tuple[Path, Path]],
    val50_pairs: list[tuple[Path, Path]],
    sub20_pairs: list[tuple[Path, Path]],
    device: torch.device,
    epochs: int = 10,
    lr: float = 2e-4,
    min_lr: float = 1e-5,
) -> tuple[torch.nn.Module, dict]:
    seed_all(2026)
    model = model.to(device).train()
    ema = ModelEMA(model, decay=0.998)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    ds = OfficialUHDMCropNoAug(train_pairs, crop_size=768)
    loader = DataLoader(ds, batch_size=2, shuffle=True, num_workers=8, pin_memory=True, drop_last=True, persistent_workers=True)

    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
    loss_fn = OfficialMultiScaleVGG(lam=1.0, lam_p=1.0).to(device)
    ssim_fn = OfficialUHDMSSIM().to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    train_m = torch.compile(model)

    total_steps = epochs * len(loader)
    warmup_steps = 300
    step = 0
    t_start = time.perf_counter()
    ep_logs = []

    print(
        f"\n================ 10-EP SHOOTOUT [{name}] Params={n_params:.3f}M | Steps={total_steps} ================",
        flush=True,
    )
    for ep in range(1, epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        sum_loss = sum_l1 = sum_vgg = 0.0
        n_ok = n_skip = 0
        cur_lr = lr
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
                o1, o2, o3 = train_m(x_in)
                loss, l1_t, vgg_t = loss_fn(o1, o2, o3, x_gt)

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
            sum_l1 += float(l1_t.detach().item())
            sum_vgg += float(vgg_t.detach().item())

        ep_s = time.perf_counter() - t_ep
        denom = max(1, n_ok)
        row = {
            "epoch": ep,
            "lr": round(cur_lr, 7),
            "loss": round(sum_loss / denom, 5),
            "l1_3s": round(sum_l1 / denom, 5),
            "vgg_3s": round(sum_vgg / denom, 5),
            "nan_skip": n_skip,
            "ep_s": round(ep_s, 1),
        }
        if ep in (2, 5, epochs):
            ev = eval_val50_and_crop20(ema.ema, val50_pairs, sub20_pairs, device, ssim_fn, lpips_fn)
            row["eval"] = ev
            print(
                f"  [{name}] Ep {ep:02d}/{epochs} ({ep_s:.1f}s) loss={row['loss']:.4f} | "
                f"Val50-4K: PSNR={ev['psnr']:.3f} dB SSIM={ev['ssim']:.4f} LPIPS={ev['lpips']:.4f} | "
                f"768c={ev['crop768_psnr']:.2f} vs 4K@c={ev['full_at_center768_psnr']:.2f}",
                flush=True,
            )
            torch.cuda.empty_cache()
        else:
            print(
                f"  [{name}] Ep {ep:02d}/{epochs} ({ep_s:.1f}s) lr={cur_lr:.2e} "
                f"loss={row['loss']:.4f} (l1={row['l1_3s']:.4f} vgg={row['vgg_3s']:.4f})",
                flush=True,
            )
        ep_logs.append(row)

    wall_s = round(time.perf_counter() - t_start, 1)
    atomic_torch_save(
        {
            "arch": name,
            "model_cfg": {},
            "epochs": epochs,
            "steps": step,
            "model": model.state_dict(),
            "ema": ema.ema.state_dict(),
            "ep_logs": ep_logs,
        },
        OUT_DIR / f"{name}_10ep.pth",
    )
    res = {
        "name": name,
        "params_M": round(n_params, 3),
        "steps": step,
        "train_wall_s": wall_s,
        "final_eval": ep_logs[-1]["eval"],
        "ep_logs": ep_logs,
    }
    eval_cpu = ema.ema.cpu().eval()
    del model, train_m, opt, loss_fn, lpips_fn, ssim_fn
    torch.cuda.empty_cache()
    return eval_cpu, res


def main():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MIRROR_DIR.mkdir(parents=True, exist_ok=True)

    train_pairs = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/train/train"))
    all_val = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))
    val50_pairs = all_val[::10][:50]
    sub20_pairs = all_val[::25][:20]

    # 1. Train PMRNet-v6 (10 ep)
    v6_ema, res_v6 = train_10ep("pmrnet_v6", build_pmrnet_v6(), train_pairs, val50_pairs, sub20_pairs, device, epochs=10)
    (MIRROR_DIR / "partial_v6.json").write_text(json.dumps(res_v6, indent=2), encoding="utf-8")

    # 2. Train Official ESDNet-Base (10 ep, identical official loss/data/seed/lr/EMA)
    esd_ema, res_esd = train_10ep("esdnet", build_esdnet("base"), train_pairs, val50_pairs, sub20_pairs, device, epochs=10)

    # 3. High-res 1:1 visual comparison & calibrated pure-background stripe probe
    refs = _ensure_esdnet_refs(REF_CACHE_DIR, device)
    v6_ema = v6_ema.to(device).eval()
    esd_ema = esd_ema.to(device).eval()
    probe_results = {}

    for nm, p, roi_k, crop_cfg in VISUAL_TARGETS:
        if nm not in refs:
            continue
        raw = refs[nm]["raw_18mp"]
        # Both models return (out1, out2, out3) directly -> is_esd=True in infer_full_or_tiled
        y_esd10 = infer_full_or_tiled(esd_ema, True, raw, device)
        y_v6_10 = infer_full_or_tiled(v6_ema, True, raw, device)

        panels = [
            (raw, "1:1 Input"),
            (y_esd10, "1:1 ESDNet-Base (10ep)"),
            (y_v6_10, "1:1 PMRNet-v6 (10ep)"),
        ]
        if "esd_18mp" in refs[nm]:
            panels.append((refs[nm]["esd_18mp"], "1:1 Official ESDNet (150ep)"))
        save_strip(panels, MIRROR_DIR / f"{nm}_1to1_crop.jpg", crop_box=crop_cfg)

        if roi_k is not None:
            raw_1920 = refs[nm]["raw_1920"]
            e10_1920 = infer_full_or_tiled(esd_ema, True, raw_1920, device)
            v6_1920 = infer_full_or_tiled(v6_ema, True, raw_1920, device)
            probe_results[f"{nm}_native18mp"] = {
                "input": measure_roi_moire(raw, CLEAN_ROIS[roi_k]),
                "esdnet_10ep": measure_roi_moire(y_esd10, CLEAN_ROIS[roi_k]),
                "pmrnet_v6_10ep": measure_roi_moire(y_v6_10, CLEAN_ROIS[roi_k]),
                "esdnet_150ep": measure_roi_moire(refs[nm]["esd_18mp"], CLEAN_ROIS[roi_k]) if "esd_18mp" in refs[nm] else None,
            }
            probe_results[f"{nm}_1920p"] = {
                "input": measure_roi_moire(raw_1920, CLEAN_ROIS[roi_k]),
                "esdnet_10ep": measure_roi_moire(e10_1920, CLEAN_ROIS[roi_k]),
                "pmrnet_v6_10ep": measure_roi_moire(v6_1920, CLEAN_ROIS[roi_k]),
                "esdnet_150ep": measure_roi_moire(refs[nm]["esd_1920"], CLEAN_ROIS[roi_k]) if "esd_1920" in refs[nm] else None,
            }
            if nm == "ui_02_02":
                p1920 = [
                    (raw_1920, "ui_02_02 1920p Input"),
                    (e10_1920, "ESDNet-Base (10ep)"),
                    (v6_1920, "PMRNet-v6 (10ep)"),
                ]
                if "esd_1920" in refs[nm]:
                    p1920.append((refs[nm]["esd_1920"], "Official ESDNet (150ep)"))
                save_strip(p1920, MIRROR_DIR / "ui_02_02_1920p_compare.jpg", resize_w=760)

    summary = {
        "pmrnet_v6_10ep": res_v6,
        "esdnet_base_10ep": res_esd,
        "delta_v6_minus_esd": {
            "psnr": round(res_v6["final_eval"]["psnr"] - res_esd["final_eval"]["psnr"], 4),
            "ssim": round(res_v6["final_eval"]["ssim"] - res_esd["final_eval"]["ssim"], 4),
            "lpips": round(res_v6["final_eval"]["lpips"] - res_esd["final_eval"]["lpips"], 4),
        },
        "stripe_probe": probe_results,
    }
    (MIRROR_DIR / "shootout_v6_10ep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ 10-EPOCH HEAD-TO-HEAD SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
