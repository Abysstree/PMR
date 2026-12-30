"""Render crisp lossless 2x3 HD PNG comparisons (24px TrueType Bold) for:
Input | GT | v8.2 Ep60 | v8.2 Ep100 Original | v8.2 Ep100 Soft-Knee | 1:1 Crop / Diff check
on UHDM 0135_moire.jpg, FHDMi src_09852.png, FHDMi src_11030.png, LCDMoire 000023.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from pmr_net.audit_rigorous_paper import _discover_fhdmi_official_test  # noqa: E402
from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.diag_explosion_attribution import _load_crisp_font, _render_crisp_tile, _save_2x3_sheet  # noqa: E402
from pmr_net.diag_softknee_and_v75_scan import _find_peak_error_box, _load_rgb_np, _np_to_tensor, _tensor_to_u8  # noqa: E402
from pmr_net.eval_lcdmoire import discover_lcdmoire_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import _official_psnr, _pad_official, _unpad_official  # noqa: E402
from pmr_net.model_v7 import _LinearLKA  # noqa: E402
from pmr_net.model_v8 import build_pmrnet_v82  # noqa: E402
from pmr_net.soft_knee import attach_soft_knee  # noqa: E402

OUT_DIR = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp34_v82_softknee_ep59to100/hd_ep100_compare")
CK_EP15 = REPO_ROOT / "outputs" / "shootout_v7_15ep" / "pmrnet_v82_15ep.pth"
CK_EP60 = REPO_ROOT / "outputs" / "long_v82_100ep" / "archived_ep060_verified" / "milestone_ep060.pth"
CK_ORIG100 = REPO_ROOT / "outputs" / "long_v82_100ep" / "milestone_ep100.pth"
CK_SK100 = REPO_ROOT / "outputs" / "long_v82_softknee_ep59to100" / "milestone_ep100.pth"


def _load_ckpt_model(p: Path, device: torch.device) -> torch.nn.Module:
    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    m = build_pmrnet_v82(**ck.get("model_cfg", {})).to(device).eval()
    sk = ck.get("softknee_spec")
    if sk is not None:
        attach_soft_knee(
            m,
            sk["q_out"],
            sk["q_mul"],
            t_mult=sk["t_mult"],
            m_mult=sk["m_mult"],
            scope=sk.get("scope", "both"),
            target=sk.get("target", "lka"),
        )
    m.load_state_dict(ck["ema"], strict=True)
    return m


@torch.inference_mode()
def _infer_one(m: torch.nn.Module, x_u8: np.ndarray, g_u8: np.ndarray, device: torch.device):
    probe = {"end": 0.0, "lka": 0.0}
    hs = []
    for nm, mod in m.named_modules():
        if nm == "ending":
            hs.append(mod.register_forward_hook(lambda _m, _i, o: probe.__setitem__("end", max(probe["end"], float(o.detach().float().abs().max().item())))))
        elif isinstance(mod, _LinearLKA):
            hs.append(mod.register_forward_hook(lambda _m, _i, o: probe.__setitem__("lka", max(probe["lka"], float(o.detach().float().abs().max().item())))))
    try:
        x = _np_to_tensor(x_u8, device)
        g = _np_to_tensor(g_u8, device)
        xp, pad = _pad_official(x, 32)
        with torch.amp.autocast("cuda", enabled=False):
            y = _unpad_official(m(xp)[0].float(), pad).clamp(0.0, 1.0)
        psnr = _official_psnr(y, g)
        u8 = _tensor_to_u8(y)
    finally:
        for h in hs:
            h.remove()
    return u8, round(psnr, 2), round(probe["end"], 2), round(probe["lka"], 0)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True

    uhdm_map = {mp.name: (mp, gp) for mp, gp in discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))}
    fhdmi_map = {mp.name: (mp, gp) for mp, gp in _discover_fhdmi_official_test(Path("/home/abyss/datasets/fhdmi_data/official_test"))}
    lcd_map = {mp.name: (mp, gp) for mp, gp in discover_lcdmoire_pairs(Path("/home/abyss/datasets/lcdmoire"))}

    targets = [
        ("UHDM_0135", uhdm_map["0135_moire.jpg"], (800, 450), (640, 420)),
        ("FHDMi_src_09852", fhdmi_map["src_09852.png"], (800, 450), (540, 360)),
        ("FHDMi_src_11030", fhdmi_map["src_11030.png"], (800, 450), (540, 360)),
        ("LCD_000023", lcd_map["000023.png"], (640, 640), (384, 384)),
    ]

    models = {
        "ep15": _load_ckpt_model(CK_EP15, device),
        "ep60": _load_ckpt_model(CK_EP60, device),
        "orig100": _load_ckpt_model(CK_ORIG100, device),
        "sk100": _load_ckpt_model(CK_SK100, device),
    }
    font = _load_crisp_font(24)

    for tag, (mp, gp), full_sz, crop_sz in targets:
        x_u8, g_u8 = _load_rgb_np(mp), _load_rgb_np(gp)
        res = {k: _infer_one(m, x_u8, g_u8, device) for k, m in models.items()}
        # Center crop box around worst explosion region of orig100
        box = _find_peak_error_box(res["orig100"][0], g_u8, crop_w=crop_sz[0], crop_h=crop_sz[1])
        x0, y0, x1, y1 = box
        z_sz = (640, int(640 * crop_sz[1] / crop_sz[0]))

        labels = {
            "ep15": "v8.2 Ep15",
            "ep60": "v8.2 Ep60 Orig",
            "orig100": "v8.2 Ep100 Orig",
            "sk100": "v8.2 Ep100 SoftKnee",
        }
        full_tiles = [
            _render_crisp_tile(x_u8, f"{tag} — Input", full_sz, font, box=box),
            _render_crisp_tile(g_u8, "Ground Truth (GT)", full_sz, font, box=box),
        ]
        crop_tiles = [
            _render_crisp_tile(x_u8[y0:y1, x0:x1], f"{tag} — 1:1 Crop Input", z_sz, font),
            _render_crisp_tile(g_u8[y0:y1, x0:x1], "1:1 Crop GT", z_sz, font),
        ]
        for k in ("ep15", "ep60", "orig100", "sk100"):
            u8, ps, ed, lk = res[k]
            full_tiles.append(_render_crisp_tile(u8, f"{labels[k]} | {ps:.2f} dB | end={ed:.2f}", full_sz, font, box=box))
            crop_tiles.append(_render_crisp_tile(u8[y0:y1, x0:x1], f"{labels[k]} | {ps:.2f} dB | end={ed:.2f}", z_sz, font))

        _save_2x3_sheet(full_tiles, OUT_DIR / f"{tag}_full_2x3.png")
        _save_2x3_sheet(crop_tiles, OUT_DIR / f"{tag}_crop1to1_2x3.png")
        print(f"  [Saved] {tag}: orig100={res['orig100'][1]:.2f}dB(e={res['orig100'][2]:.2f}) -> sk100={res['sk100'][1]:.2f}dB(e={res['sk100'][2]:.2f})", flush=True)

    print(f"[DONE] Crisp Ep100 comparisons saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
