"""LCDMoiré (AIM 2019) & Cross-Dataset FHDMi Benchmark Evaluator.

Supports standard LCDMoiré (1024x1024) directory layouts (`ValidationMoire`/`ValidationClear`,
`moire`/`gt`, `*_moire.*`/`*_gt.*`) as soon as the archive is unpacked into
`/home/abyss/datasets/lcdmoire/`, and also evaluates cross-dataset generalization on local
FHDMi 1080p (`/home/abyss/datasets/fhdmi_data/extracted/{source,target}`) for apples-to-apples
multi-benchmark comparison across MZNet-M, ESDNet-Base, PMRNet-v7.1, PMRNet-v7.2, and PMRNet-v8.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from demo_test import build_model as build_esdnet  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr  # noqa: E402
from pmr_net.model_v6 import build_pmrnet_v6  # noqa: E402
from pmr_net.model_v7 import build_pmrnet_v7, build_pmrnet_v72, build_pmrnet_v73, build_pmrnet_v74, build_pmrnet_v75  # noqa: E402
from pmr_net.model_v8 import build_pmrnet_v8, build_pmrnet_v81, build_pmrnet_v82  # noqa: E402
from pmr_net.shootout_v7_15ep import build_official_mznet_m, run_pad32  # noqa: E402


def discover_lcdmoire_pairs(root: Path) -> list[tuple[Path, Path]]:
    """Discover (moire, gt) pairs under standard AIM19 LCDMoiré layouts."""
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    # Layout 1: ValidationMoire / ValidationClear or moire / gt subfolders
    for src_sub, gt_sub in (
        ("ValidationMoire", "ValidationClear"),
        ("TestingMoire", "TestingClear"),
        ("moire", "gt"),
        ("source", "target"),
        ("input", "gt"),
    ):
        sdir, gdir = root / src_sub, root / gt_sub
        if sdir.is_dir() and gdir.is_dir():
            gmap = {p.stem.replace("_gt", "").replace("_clear", ""): p for p in gdir.iterdir() if p.suffix.lower() in exts}
            pairs = []
            for sp in sorted(sdir.iterdir()):
                if sp.suffix.lower() not in exts:
                    continue
                key = sp.stem.replace("_moire", "").replace("_source", "")
                if key in gmap:
                    pairs.append((sp, gmap[key]))
            if pairs:
                return pairs
    # Layout 2: flat directory with *_moire.* and *_gt.* / *_clear.*
    all_imgs = [p for p in root.rglob("*") if p.suffix.lower() in exts]
    moire_imgs = sorted([p for p in all_imgs if "moire" in p.stem.lower()])
    pairs = []
    for mp in moire_imgs:
        for rep in ("gt", "clear", "target"):
            cand = mp.with_name(mp.name.replace("moire", rep).replace("Moire", rep.capitalize()))
            if cand.is_file():
                pairs.append((mp, cand))
                break
    return pairs


def discover_fhdmi_val(root: Path, n_val: int = 200) -> list[tuple[Path, Path]]:
    sdir = root / "source"
    tdir = root / "target"
    srcs = sorted([p for p in sdir.iterdir() if p.suffix.lower() in {".png", ".jpg"}])
    # Deterministic held-out tail split (matches v3/v4 evaluation split)
    pairs = []
    for sp in srcs[-n_val:]:
        tp = tdir / sp.name.replace("src_", "tar_")
        if not tp.is_file():
            tp = tdir / sp.name
        if tp.is_file():
            pairs.append((sp, tp))
    return pairs


def load_arch(arch: str, ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, bool]:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ck.get("ema") or ck.get("model") or ck.get("state_dict") or ck
    cfg = ck.get("model_cfg") or {}
    is_mz = False
    if arch == "mznet_m":
        m = build_official_mznet_m()
        is_mz = True
    elif arch == "esdnet":
        m = build_esdnet("base")
    elif arch == "pmrnet_v61":
        m = build_pmrnet_v6(**(cfg or {"use_green_prior": False, "residual_output": False}))
    elif arch == "pmrnet_v71":
        m = build_pmrnet_v7(**(cfg or {"local_only": True}))
    elif arch == "pmrnet_v72":
        m = build_pmrnet_v72(**cfg)
    elif arch == "pmrnet_v73":
        m = build_pmrnet_v73(**cfg)
    elif arch == "pmrnet_v74":
        m = build_pmrnet_v74(**cfg)
    elif arch == "pmrnet_v75":
        m = build_pmrnet_v75(**cfg)
    elif arch == "pmrnet_v8":
        m = build_pmrnet_v8(**cfg)
    elif arch == "pmrnet_v81":
        m = build_pmrnet_v81(**cfg)
    elif arch == "pmrnet_v82":
        m = build_pmrnet_v82(**cfg)
    else:
        raise ValueError(f"Unknown arch: {arch}")
    m.load_state_dict(sd, strict=True)
    return m.to(device).eval(), is_mz


@torch.inference_mode()
def evaluate_pairs(model: torch.nn.Module, is_mz: bool, pairs: list[tuple[Path, Path]], device: torch.device, ssim_fn, lpips_fn) -> dict:
    psnrs, ssims, lpipss = [], [], []
    for mp, gp in pairs:
        x = torch.from_numpy(np.asarray(Image.open(mp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        g = torch.from_numpy(np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        y = run_pad32(model, x, is_mz)
        psnrs.append(_official_psnr(y, g))
        ssims.append(float(ssim_fn(y, g).item()))
        lpipss.append(float(lpips_fn.forward(y, g, normalize=True).item()))
    return {
        "n": len(pairs),
        "psnr": round(float(np.mean(psnrs)), 4),
        "ssim": round(float(np.mean(ssims)), 4),
        "lpips": round(float(np.mean(lpipss)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["lcdmoire", "fhdmi"], default="fhdmi")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda")
    ssim_fn = OfficialUHDMSSIM().to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    if args.dataset == "lcdmoire":
        ddir = args.data_dir or Path("/home/abyss/datasets/lcdmoire")
        pairs = discover_lcdmoire_pairs(ddir)
        if not pairs:
            raise FileNotFoundError(f"No LCDMoiré pairs found under {ddir}")
    else:
        ddir = args.data_dir or Path("/home/abyss/datasets/fhdmi_data/extracted")
        pairs = discover_fhdmi_val(ddir, n_val=200)

    print(f"[{args.dataset}] Evaluating {len(pairs)} pairs from {ddir}", flush=True)
    ckpt_dir = REPO_ROOT / "outputs" / "shootout_v7_15ep"
    candidates = [
        ("mznet_m_15ep", "mznet_m", ckpt_dir / "mznet_m_15ep.pth"),
        ("pmrnet_v71_15ep", "pmrnet_v71", ckpt_dir / "pmrnet_v71_15ep.pth"),
        ("pmrnet_v72_15ep", "pmrnet_v72", ckpt_dir / "pmrnet_v72_15ep.pth"),
        ("pmrnet_v73_15ep", "pmrnet_v73", ckpt_dir / "pmrnet_v73_15ep.pth"),
        ("pmrnet_v74_15ep", "pmrnet_v74", ckpt_dir / "pmrnet_v74_15ep.pth"),
        ("pmrnet_v75_15ep", "pmrnet_v75", ckpt_dir / "pmrnet_v75_15ep.pth"),
        ("esdnet_base_15ep", "esdnet", ckpt_dir / "esdnet_base_15ep.pth"),
        ("pmrnet_v61_15ep", "pmrnet_v61", ckpt_dir / "pmrnet_v61_15ep.pth"),
        ("pmrnet_v8_15ep", "pmrnet_v8", ckpt_dir / "pmrnet_v8_15ep.pth"),
        ("pmrnet_v81_15ep", "pmrnet_v81", ckpt_dir / "pmrnet_v81_15ep.pth"),
        ("pmrnet_v82_15ep", "pmrnet_v82", ckpt_dir / "pmrnet_v82_15ep.pth"),
    ]
    results = {}
    for label, arch, p in candidates:
        if not p.is_file():
            continue
        m, is_mz = load_arch(arch, p, device)
        res = evaluate_pairs(m, is_mz, pairs, device, ssim_fn, lpips_fn)
        results[label] = res
        print(f"  {label:20s}: PSNR={res['psnr']:.3f} dB | SSIM={res['ssim']:.4f} | LPIPS={res['lpips']:.4f}", flush=True)
        del m
        torch.cuda.empty_cache()

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
