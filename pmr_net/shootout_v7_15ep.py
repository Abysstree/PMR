"""Fair 15-Epoch (33,750-step, BS=2) Head-to-Head SOTA Gate: PMRNet-v7 vs Official MZNet-M.

100% identical MZNet-proven training protocol for BOTH models from random init (seed 2026):
- Dataset: 4,500 UHDM 4K pairs, 768x768 random crop, ZERO rot90/flip (official protocol)
- Loss: Exact official `OfficialMultiScaleVGG(lam=1.0, lam_p=1.0)` on `(out1, out2, out3)`
- Optimizer: Adam(`lr=4e-4 -> 1e-5` cosine, `betas=(0.9, 0.9)`, `wd=0.0`, `warmup=300`, `clip=5.0`)
  (exact sqrt-scaled LR for BS=2 matching MZNet's BS=8 @ 8e-4 with 4x more updates in 15 epochs!)
- EMA: `0.998`, bf16 autocast + torch.compile (Note: MZNet-M uses custom LayerNormFunction so we
  wrap LayerNorm2d cleanly or compile without graph-break failure).
- Evaluates BOTH at Ep 5, 10, 15 on:
  1. Val50-4K (`PSNR`, `SSIM`, `LPIPS`, exact reflect-pad/32 matching official MZNet eval)
  2. Exact 5-image high-grid forensic check (`0030, 0070, 0080, 0110, 0120`)
  3. Calibrated pure-background 2D FFT `stripe_probe` (`ui_02_02`, `game_02_02` @ 1920p & 18MP)
  4. High-res 1:1 visual crops (`Input` | `MZNet-M (15ep)` | `PMRNet-v7 (15ep)` | `Official MZNet-M (700ep)`)
     saved to `D:/abyss/Projects/PMoireR/experiments/exp18_v7_vs_mzm_15ep/`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from pmr_net.bench_mznet import infer_mznet_tiled, load_mznet_model  # noqa: E402
from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr  # noqa: E402
from pmr_net.model_v7 import build_pmrnet_v7  # noqa: E402
from pmr_net.shootout_2ep import save_strip  # noqa: E402
from pmr_net.stripe_probe import CLEAN_ROIS, measure_roi_moire  # noqa: E402
from pmr_net.train_g4_ft20 import OfficialMultiScaleVGG, OfficialUHDMCropNoAug  # noqa: E402
from pmr_net.train_g4_sota import VISUAL_TARGETS, _ensure_esdnet_refs, atomic_torch_save, seed_all  # noqa: E402
from pmr_net.train_v5 import ModelEMA  # noqa: E402

MZNET_DIR = REPO_ROOT / "baselines" / "MZNet"
OUT_DIR = REPO_ROOT / "outputs" / "shootout_v7_15ep"
MIRROR_DIR = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp18_v7_vs_mzm_15ep")
REF_CACHE_DIR = REPO_ROOT / "outputs" / "esdnet_g4_uhdm_100ep" / "esd150_refs"


def build_official_mznet_m() -> torch.nn.Module:
    spec = importlib.util.spec_from_file_location("mznet_mod", str(MZNET_DIR / "models" / "mznet.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def d2n(d):
        ns = argparse.Namespace()
        for k, v in d.items():
            setattr(ns, k, d2n(v) if isinstance(v, dict) else v)
        return ns

    cfg = d2n(yaml.safe_load((MZNET_DIR / "configs" / "UHDM_m.yml").read_text(encoding="utf-8")))
    return mod.MZNet(cfg)


@torch.inference_mode()
def run_pad32(model: torch.nn.Module, x: torch.Tensor, is_mz: bool) -> torch.Tensor:
    _, _, h, w = x.shape
    h32 = int(32 * math.ceil(h / 32.0))
    w32 = int(32 * math.ceil(w / 32.0))
    xp = F.pad(x, (0, w32 - w, 0, h32 - h), mode="reflect")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(xp)[2] if is_mz else model(xp)[0]
    return out[:, :, :h, :w].float().clamp(0.0, 1.0)


@torch.inference_mode()
def infer_tiled_pad32(model: torch.nn.Module, is_mz: bool, rgb_u8: np.ndarray, device: torch.device, tile: int = 2048, overlap: int = 128) -> np.ndarray:
    h, w = rgb_u8.shape[:2]
    if max(h, w) <= 2560:
        x = torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        y = run_pad32(model, x, is_mz)[0].permute(1, 2, 0).cpu().numpy()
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
            yp = run_pad32(model, t, is_mz)[0].permute(1, 2, 0).cpu().numpy()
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


@torch.inference_mode()
def eval_val50(eval_model: torch.nn.Module, is_mz: bool, val50_pairs: list[tuple[Path, Path]], device: torch.device, ssim_fn, lpips_fn) -> dict:
    eval_model.eval()
    psnrs, ssims, lpipss = [], [], []
    for mp, gp in val50_pairs:
        with Image.open(mp) as im:
            x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        with Image.open(gp) as im:
            g = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        y = run_pad32(eval_model, x, is_mz)
        psnrs.append(_official_psnr(y, g))
        ssims.append(float(ssim_fn(y, g).item()))
        lpipss.append(float(lpips_fn.forward(y, g, normalize=True).item()))
    return {
        "psnr": round(float(np.mean(psnrs)), 4),
        "ssim": round(float(np.mean(ssims)), 4),
        "lpips": round(float(np.mean(lpipss)), 4),
    }


def _seed_worker(_worker_id: int):
    """Deterministically seed Python `random` and NumPy inside each DataLoader worker."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def train_15ep(
    name: str,
    model: torch.nn.Module,
    is_mz: bool,
    train_pairs: list[tuple[Path, Path]],
    val50_pairs: list[tuple[Path, Path]],
    device: torch.device,
    epochs: int = 15,
    lr: float = 4e-4,
    min_lr: float = 1e-5,
    resume: bool = False,
    max_hours: float | None = None,
    pause_file: Path | None = None,
    save_every_epoch: bool = True,
    milestone_epochs: tuple[int, ...] = (),
    data_seed: int = 2026,
    deterministic_loader: bool = False,
) -> tuple[torch.nn.Module, dict]:
    seed_all(data_seed)
    model = model.to(device).train()
    ema = ModelEMA(model, decay=0.998)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    ds = OfficialUHDMCropNoAug(train_pairs, crop_size=768)
    loader_gen = torch.Generator()
    loader_gen.manual_seed(data_seed)
    if deterministic_loader:
        loader = DataLoader(
            ds,
            batch_size=2,
            shuffle=True,
            num_workers=8,
            pin_memory=True,
            drop_last=True,
            persistent_workers=False,
            worker_init_fn=_seed_worker,
            generator=loader_gen,
        )
    else:
        loader = DataLoader(ds, batch_size=2, shuffle=True, num_workers=8, pin_memory=True, drop_last=True, persistent_workers=True)

    # Exact MZNet optimizer family: Adam(betas=(0.9, 0.9), wd=0.0, clip=5.0)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.9), weight_decay=0.0)
    loss_fn = OfficialMultiScaleVGG(lam=1.0, lam_p=1.0).to(device)
    ssim_fn = OfficialUHDMSSIM().to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    total_steps = epochs * len(loader)
    warmup_steps = 300
    step = 0
    start_ep = 1
    prior_wall_s = 0.0
    ep_logs = []

    resume_path = OUT_DIR / f"{name}_{epochs}ep_resume.pth"
    if pause_file is None:
        pause_file = OUT_DIR / "PAUSE"

    if resume and resume_path.is_file():
        rck = torch.load(str(resume_path), map_location="cpu", weights_only=False)
        model.load_state_dict(rck["model"])
        ema.ema.load_state_dict(rck["ema"])
        opt.load_state_dict(rck["opt"])
        for st in opt.state.values():
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    st[k] = v.to(device)
        step = int(rck["step"])
        start_ep = int(rck["epoch"]) + 1
        prior_wall_s = float(rck.get("wall_s", 0.0))
        ep_logs = list(rck.get("ep_logs", []))
        if "rng_py" in rck:
            random.setstate(rck["rng_py"])
            np.random.set_state(rck["rng_np"])
            torch.set_rng_state(rck["rng_torch"])
            if torch.cuda.is_available() and "rng_cuda" in rck:
                torch.cuda.set_rng_state_all(rck["rng_cuda"])
        if "loader_gen_state" in rck:
            loader_gen.set_state(rck["loader_gen_state"])
        print(
            f"[Resume] Loaded {resume_path.name} -> continuing at Ep {start_ep:02d}/{epochs} "
            f"(step={step}/{total_steps}, prior_wall={prior_wall_s:.0f}s)",
            flush=True,
        )

    # Compile PMRNet-v7/v8 (pure algebraic); MZNet-M uses custom autograd LayerNormFunction -> eager bf16 is faster/safer
    train_m = model if is_mz else torch.compile(model)
    t_session = time.perf_counter()
    paused = False

    print(
        f"\n================ {epochs}-EP HEAD-TO-HEAD [{name}] Params={n_params:.3f}M | Steps={total_steps} ================",
        flush=True,
    )
    eval_epochs = set((2, 5, 10, epochs)) | set(milestone_epochs)
    for ep in range(start_ep, epochs + 1):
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
                if is_mz:
                    o3, o2, o1 = train_m(x_in)  # MZNet returns (out2=H/4, out3=H/2, pred=H)
                else:
                    o1, o2, o3 = train_m(x_in)
                loss, l1_t, vgg_t = loss_fn(o1, o2, o3, x_gt)

            if not torch.isfinite(loss):
                n_skip += 1
                opt.zero_grad(set_to_none=True)
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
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
        if ep in eval_epochs:
            ev = eval_val50(ema.ema, is_mz, val50_pairs, device, ssim_fn, lpips_fn)
            row["eval"] = ev
            print(
                f"  [{name}] Ep {ep:02d}/{epochs} ({ep_s:.1f}s) loss={row['loss']:.4f} | "
                f"Val50-4K: PSNR={ev['psnr']:.3f} dB SSIM={ev['ssim']:.4f} LPIPS={ev['lpips']:.4f}",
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

        total_wall_s = round(prior_wall_s + (time.perf_counter() - t_session), 1)
        if save_every_epoch and ep < epochs:
            atomic_torch_save(
                {
                    "arch": name,
                    "epochs": epochs,
                    "epoch": ep,
                    "step": step,
                    "wall_s": total_wall_s,
                    "model": model.state_dict(),
                    "ema": ema.ema.state_dict(),
                    "opt": opt.state_dict(),
                    "ep_logs": ep_logs,
                    "rng_py": random.getstate(),
                    "rng_np": np.random.get_state(),
                    "rng_torch": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                    "loader_gen_state": loader_gen.get_state(),
                },
                resume_path,
            )
        if ep in milestone_epochs and ep < epochs:
            atomic_torch_save(
                {
                    "arch": name,
                    "epochs": epochs,
                    "epoch": ep,
                    "steps": step,
                    "model": model.state_dict(),
                    "ema": ema.ema.state_dict(),
                    "ep_logs": ep_logs,
                },
                OUT_DIR / f"{name}_ep{ep:03d}.pth",
            )

        # Graceful lossless pause check (frees 100% GPU VRAM after cleanly saving this epoch!)
        session_h = (time.perf_counter() - t_session) / 3600.0
        if ep < epochs and ((pause_file is not None and pause_file.is_file()) or (max_hours is not None and session_h >= max_hours)):
            reason = f"PAUSE file ({pause_file})" if (pause_file and pause_file.is_file()) else f"max_hours={max_hours:.2f}h reached"
            print(f"[PAUSED LOSSLESSLY] {name} cleanly stopped after Ep {ep:02d}/{epochs} ({reason}). Re-run with --resume.", flush=True)
            paused = True
            break

    wall_s = round(prior_wall_s + (time.perf_counter() - t_session), 1)
    if paused:
        eval_cpu = ema.ema.cpu().eval()
        del model, train_m, opt, loss_fn, lpips_fn, ssim_fn
        torch.cuda.empty_cache()
        return eval_cpu, {
            "name": name,
            "params_M": round(n_params, 3),
            "steps": step,
            "train_wall_s": wall_s,
            "paused": True,
            "completed_epoch": ep_logs[-1]["epoch"] if ep_logs else 0,
            "resume_path": str(resume_path),
            "ep_logs": ep_logs,
        }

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
        OUT_DIR / f"{name}_{epochs}ep.pth",
    )
    if resume_path.is_file():
        resume_path.unlink()
    res = {
        "name": name,
        "params_M": round(n_params, 3),
        "steps": step,
        "train_wall_s": wall_s,
        "paused": False,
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

    # 1. Train PMRNet-v7 (15 ep)
    v7_ema, res_v7 = train_15ep("pmrnet_v7", build_pmrnet_v7(), False, train_pairs, val50_pairs, device, epochs=15)
    (MIRROR_DIR / "partial_v7.json").write_text(json.dumps(res_v7, indent=2), encoding="utf-8")

    # 2. Train Official MZNet-M from scratch (15 ep, exact same recipe!)
    mzm_ema, res_mzm = train_15ep("mznet_m", build_official_mznet_m(), True, train_pairs, val50_pairs, device, epochs=15)

    # 3. 5-image high-grid forensic check + calibrated stripe probe + 1:1 visual strips
    v7_ema = v7_ema.to(device).eval()
    mzm_ema = mzm_ema.to(device).eval()
    ssim_fn = OfficialUHDMSSIM().to(device)
    grid_5 = {}
    with torch.inference_mode():
        for idx in (3, 7, 8, 11, 12):
            mp, gp = val50_pairs[idx]
            x = torch.from_numpy(np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            ym = run_pad32(mzm_ema, x, True)
            yv = run_pad32(v7_ema, x, False)

            def _dx(t):
                return round(float((t[:, :, :, 1:] - t[:, :, :, :-1]).pow(2).mean().sqrt().item()), 4)

            grid_5[mp.name] = {
                "dx_in": _dx(x),
                "dx_gt": _dx(g),
                "mznet_m_15ep": {"psnr": round(_official_psnr(ym, g), 3), "ssim": round(float(ssim_fn(ym, g).item()), 4), "dx": _dx(ym)},
                "pmrnet_v7_15ep": {"psnr": round(_official_psnr(yv, g), 3), "ssim": round(float(ssim_fn(yv, g).item()), 4), "dx": _dx(yv)},
            }

    # Load Official Pretrained MZNet-M for 4th column visual reference
    mzm_off = load_mznet_model("UHDM_m.yml", MZNET_DIR / "checkpoints" / "MZNet_M_UHDM.pth", device, use_tlc=False)
    refs = _ensure_esdnet_refs(REF_CACHE_DIR, device)
    probe_results = {}
    for nm, p, roi_k, crop_cfg in VISUAL_TARGETS:
        if nm not in refs:
            continue
        raw = refs[nm]["raw_18mp"]
        y_m15 = infer_tiled_pad32(mzm_ema, True, raw, device)
        y_v7 = infer_tiled_pad32(v7_ema, False, raw, device)
        y_moff = infer_mznet_tiled(mzm_off, raw, device)

        save_strip(
            [
                (raw, "1:1 Input"),
                (y_m15, "1:1 MZNet-M (15ep)"),
                (y_v7, "1:1 PMRNet-v7 (15ep)"),
                (y_moff, "1:1 Official MZNet-M (700ep)"),
            ],
            MIRROR_DIR / f"{nm}_1to1_crop.jpg",
            crop_box=crop_cfg,
        )

        if roi_k is not None:
            raw_1920 = refs[nm]["raw_1920"]
            m15_1920 = infer_tiled_pad32(mzm_ema, True, raw_1920, device)
            v7_1920 = infer_tiled_pad32(v7_ema, False, raw_1920, device)
            moff_1920 = infer_mznet_tiled(mzm_off, raw_1920, device)
            probe_results[f"{nm}_native18mp"] = {
                "input": measure_roi_moire(raw, CLEAN_ROIS[roi_k]),
                "mznet_m_15ep": measure_roi_moire(y_m15, CLEAN_ROIS[roi_k]),
                "pmrnet_v7_15ep": measure_roi_moire(y_v7, CLEAN_ROIS[roi_k]),
                "mznet_m_official": measure_roi_moire(y_moff, CLEAN_ROIS[roi_k]),
            }
            probe_results[f"{nm}_1920p"] = {
                "input": measure_roi_moire(raw_1920, CLEAN_ROIS[roi_k]),
                "mznet_m_15ep": measure_roi_moire(m15_1920, CLEAN_ROIS[roi_k]),
                "pmrnet_v7_15ep": measure_roi_moire(v7_1920, CLEAN_ROIS[roi_k]),
                "mznet_m_official": measure_roi_moire(moff_1920, CLEAN_ROIS[roi_k]),
            }
            if nm == "ui_02_02":
                save_strip(
                    [
                        (raw_1920, "ui_02_02 1920p Input"),
                        (m15_1920, "MZNet-M (15ep)"),
                        (v7_1920, "PMRNet-v7 (15ep)"),
                        (moff_1920, "Official MZNet-M (700ep)"),
                    ],
                    MIRROR_DIR / "ui_02_02_1920p_compare.jpg",
                    resize_w=760,
                )

    summary = {
        "pmrnet_v7_15ep": res_v7,
        "mznet_m_15ep": res_mzm,
        "delta_v7_minus_mzm": {
            "psnr": round(res_v7["final_eval"]["psnr"] - res_mzm["final_eval"]["psnr"], 4),
            "ssim": round(res_v7["final_eval"]["ssim"] - res_mzm["final_eval"]["ssim"], 4),
            "lpips": round(res_v7["final_eval"]["lpips"] - res_mzm["final_eval"]["lpips"], 4),
        },
        "grid_forensic_5img": grid_5,
        "stripe_probe": probe_results,
    }
    (MIRROR_DIR / "shootout_v7_15ep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ 15-EPOCH HEAD-TO-HEAD: PMRNet-v7 vs MZNet-M ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
