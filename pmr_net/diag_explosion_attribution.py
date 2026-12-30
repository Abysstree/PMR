"""Zero-Training Explosion Root-Cause Attribution & Crisp High-Res Visual Re-Renderer (exp33b).

1. Re-renders crisp lossless PNG comparison sheets (26px TrueType Bold font, 1 image per sheet,
   2x3 layout at >=800px per tile + 1:1 crop!) for the key exp33 images so every label and pixel
   is completely sharp without zooming.
2. Scans milestone_ep030.pth on FHDMi-Explode-8 & LCD-4 to check whether FHDMi explosions already
   started at Ep 30 or only emerged between Ep 30 and Ep 60.
3. Runs single-group counterfactual attribution on Ep 60 (`src_09852.png` and `000023.png`):
   selectively clamps ONLY one structural group at a time (e.g. shallow H/2-H/4 vs deep H/8-H/16,
   only LSCA vs only LKA vs only SimpleGate x1*x2) to pinpoint which operator ignites the explosion.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from pmr_net.audit_rigorous_paper import _discover_fhdmi_official_test  # noqa: E402
from pmr_net.diag_softknee_and_v75_scan import (  # noqa: E402
    EP60_CKPT,
    FHDMI_EXPLODE_8,
    LCD_EXPLODE_4,
    V82_SCA_TYPES,
    _find_peak_error_box,
    _load_rgb_np,
    _load_v82,
    _np_to_tensor,
    _tensor_to_u8,
    calibrate_quantiles,
    thresholded_soft_knee,
)
from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.eval_lcdmoire import discover_lcdmoire_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import _official_psnr, _pad_official, _unpad_official  # noqa: E402
from pmr_net.model_v7 import _LinearLKA  # noqa: E402
from pmr_net.model_v8 import SpecSpatialBlockV3  # noqa: E402

EP30_CKPT = REPO_ROOT / "outputs" / "long_v82_100ep" / "milestone_ep030.pth"
OUT_DIR = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp33_4k_softknee_and_v75_scan")
HD_DIR = OUT_DIR / "hd_png_panels"


def _load_crisp_font(size: int = 24) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/home/abyss/miniconda3/envs/pmr/lib/python3.13/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans-Bold.ttf",
        "/mnt/c/Windows/Fonts/arialbd.ttf",
        "/mnt/c/Windows/Fonts/segoeuib.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(p).is_file():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _render_crisp_tile(
    arr: np.ndarray,
    label: str,
    size: tuple[int, int],
    font,
    box: tuple[int, int, int, int] | None = None,
) -> Image.Image:
    im = Image.fromarray(arr)
    if box is not None:
        d0 = ImageDraw.Draw(im)
        d0.rectangle(list(box), outline=(255, 45, 45), width=max(4, arr.shape[1] // 320))
    im = im.resize(size, Image.Resampling.LANCZOS)
    hdr_h = 44
    out = Image.new("RGB", (size[0], size[1] + hdr_h), (18, 22, 30))
    out.paste(im, (0, hdr_h))
    d = ImageDraw.Draw(out)
    d.text((14, 9), label, fill=(248, 250, 252), font=font)
    return out


def _save_2x3_sheet(tiles: list[Image.Image], path: Path) -> None:
    assert len(tiles) == 6
    tw, th = tiles[0].size
    pad = 12
    canvas = Image.new("RGB", (tw * 3 + pad * 4, th * 2 + pad * 3), (10, 12, 18))
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, 3)
        canvas.paste(tile, (pad + c * (tw + pad), pad + r * (th + pad)))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(path), format="PNG", compress_level=6)


@torch.inference_mode()
def main():
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True

    uhdm_train = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/train/train"))
    fhdmi_pairs = _discover_fhdmi_official_test(Path("/home/abyss/datasets/fhdmi_data/official_test"))
    lcd_pairs = discover_lcdmoire_pairs(Path("/home/abyss/datasets/lcdmoire"))
    fhdmi_map = {mp.name: (mp, gp) for mp, gp in fhdmi_pairs}
    lcd_map = {mp.name: (mp, gp) for mp, gp in lcd_pairs}

    # 1. Scan Ep 30 on FHDMi-Explode-8 & LCD-4
    print("=== PART A: Ep 30 CHECK ON FHDMi-Explode-8 & LCD-4 ===", flush=True)
    m30 = _load_v82(EP30_CKPT, device)
    ep30_rows = {}
    for group_name, names, mp_map in [
        ("fhdmi_8", FHDMI_EXPLODE_8, fhdmi_map),
        ("lcd_4", LCD_EXPLODE_4, lcd_map),
    ]:
        probe = {"end": 0.0, "lka": 0.0, "sca": 0.0}
        hs = []
        for nm, mod in m30.named_modules():
            if nm == "ending":
                hs.append(mod.register_forward_hook(lambda _m, _i, o: probe.__setitem__("end", max(probe["end"], float(o.detach().float().abs().max().item())))))
            elif isinstance(mod, _LinearLKA):
                hs.append(mod.register_forward_hook(lambda _m, _i, o: probe.__setitem__("lka", max(probe["lka"], float(o.detach().float().abs().max().item())))))
            elif isinstance(mod, V82_SCA_TYPES):
                hs.append(mod.register_forward_hook(lambda _m, _i, o: probe.__setitem__("sca", max(probe["sca"], float(o.detach().float().abs().max().item())))))
        rows = []
        try:
            for nm in names:
                probe["end"] = probe["lka"] = probe["sca"] = 0.0
                mp, gp = mp_map[nm]
                x = _np_to_tensor(_load_rgb_np(mp), device)
                g = _np_to_tensor(_load_rgb_np(gp), device)
                xp, pad = _pad_official(x, 32)
                with torch.amp.autocast("cuda", enabled=False):
                    y = _unpad_official(m30(xp)[0].float(), pad).clamp(0.0, 1.0)
                psnr = _official_psnr(y, g)
                rows.append({"image": nm, "psnr": round(psnr, 2), "ending_max": round(probe["end"], 2), "lka_max": round(probe["lka"], 1), "sca_max": round(probe["sca"], 1)})
                print(f"  [Ep30 {group_name}] {nm:14s}: PSNR={psnr:6.2f} dB | end={probe['end']:6.2f} | lka={probe['lka']:7.1f} | sca={probe['sca']:6.1f}", flush=True)
        finally:
            for h in hs:
                h.remove()
        ep30_rows[group_name] = rows
    del m30
    torch.cuda.empty_cache()

    # 2. Ep 60 Layer-Group Counterfactual Attribution on src_09852.png & 000023.png
    print("\n=== PART B: Ep 60 COUNTERFACTUAL STRUCTURAL ATTRIBUTION ===", flush=True)
    m60 = _load_v82(EP60_CKPT, device)
    q_out_4k, q_mul_4k, _, _ = calibrate_quantiles(m60, uhdm_train, device, full_4k=True, n_imgs=30)

    def _run_selective(mp: Path, gp: Path, filter_fn, t_mult: float = 1.5, m_mult: float = 0.5):
        probe = {"end": 0.0, "lka": 0.0, "sca": 0.0}
        hs = []
        for nm, mod in m60.named_modules():
            if nm == "ending":
                hs.append(mod.register_forward_hook(lambda _m, _i, o: probe.__setitem__("end", max(probe["end"], float(o.detach().float().abs().max().item())))))
            if isinstance(mod, _LinearLKA):
                if filter_fn(nm, "lka_mul") and f"{nm}.conv1" in q_mul_4k:
                    q = q_mul_4k[f"{nm}.conv1"]
                    hs.append(mod.conv1.register_forward_hook(lambda _m, _i, o, qv=q: thresholded_soft_knee(o, qv * t_mult, qv * m_mult)))
                if filter_fn(nm, "lka_out") and nm in q_out_4k:
                    q = q_out_4k[nm]
                    hs.append(mod.register_forward_hook(lambda _m, _i, o, qv=q: thresholded_soft_knee(o, qv * t_mult, qv * m_mult)))
                hs.append(mod.register_forward_hook(lambda _m, _i, o: probe.__setitem__("lka", max(probe["lka"], float(o.detach().float().abs().max().item())))))
            elif isinstance(mod, V82_SCA_TYPES):
                if filter_fn(nm, "sca_mul") and f"{nm}.proj" in q_mul_4k:
                    q = q_mul_4k[f"{nm}.proj"]
                    hs.append(mod.proj.register_forward_hook(lambda _m, _i, o, qv=q: thresholded_soft_knee(o, qv * t_mult, qv * m_mult)))
                if filter_fn(nm, "sca_out") and nm in q_out_4k:
                    q = q_out_4k[nm]
                    hs.append(mod.register_forward_hook(lambda _m, _i, o, qv=q: thresholded_soft_knee(o, qv * t_mult, qv * m_mult)))
                hs.append(mod.register_forward_hook(lambda _m, _i, o: probe.__setitem__("sca", max(probe["sca"], float(o.detach().float().abs().max().item())))))
        try:
            x = _np_to_tensor(_load_rgb_np(mp), device)
            g = _np_to_tensor(_load_rgb_np(gp), device)
            xp, pad = _pad_official(x, 32)
            with torch.amp.autocast("cuda", enabled=False):
                y = _unpad_official(m60(xp)[0].float(), pad).clamp(0.0, 1.0)
            psnr = _official_psnr(y, g)
            u8 = _tensor_to_u8(y)
        finally:
            for h in hs:
                h.remove()
        return {"psnr": round(psnr, 2), "ending_max": round(probe["end"], 2), "lka_max": round(probe["lka"], 1), "sca_max": round(probe["sca"], 1)}, u8

    groups = {
        "none (unclamped)": lambda nm, k: False,
        "ONLY LKA (all scales)": lambda nm, k: k.startswith("lka_"),
        "ONLY SCA (all scales)": lambda nm, k: k.startswith("sca_"),
        "ONLY Shallow H/2+H/4 (enc0/1, dec2/3, final, ffsc2/3)": lambda nm, k: any(nm.startswith(p) for p in ("encoders.0", "encoders.1", "decoders.2", "decoders.3", "final_refine", "ffscs.2", "ffscs.3")),
        "ONLY Deep H/8+H/16+H/32 (enc2/3, bot, dec0/1, ffsc0/1)": lambda nm, k: any(nm.startswith(p) for p in ("encoders.2", "encoders.3", "bot", "decoders.0", "decoders.1", "ffscs.0", "ffscs.1")),
        "ONLY Encoders (all)": lambda nm, k: nm.startswith("encoders."),
        "ONLY Decoders (all)": lambda nm, k: nm.startswith("decoders."),
        "ALL (full sk T1.5 m0.5)": lambda nm, k: True,
    }
    attrib = {}
    for img_tag, (mp, gp) in [("FHDMi_src_09852", fhdmi_map["src_09852.png"]), ("FHDMi_src_11030", fhdmi_map["src_11030.png"]), ("LCD_000023", lcd_map["000023.png"])]:
        print(f"\n  --- Attribution on {img_tag} ---", flush=True)
        attrib[img_tag] = {}
        for gname, fn in groups.items():
            res, _ = _run_selective(mp, gp, fn)
            attrib[img_tag][gname] = res
            print(f"    {gname:54s} | PSNR={res['psnr']:6.2f} dB | end={res['ending_max']:6.2f} | lka={res['lka_max']:8.1f} | sca={res['sca_max']:7.1f}", flush=True)

    # 3. Crisp HD 2x3 PNG sheets (26px TrueType font, 1 image per sheet!) for key visuals
    print("\n=== PART C: RENDERING CRISP HD 2x3 PNG PANELS (26px TrueType Bold) ===", flush=True)
    font = _load_crisp_font(24)
    vis_targets = [
        ("FHDMi_src_09852", fhdmi_map["src_09852.png"], (800, 450), (540, 360)),
        ("FHDMi_src_11030", fhdmi_map["src_11030.png"], (800, 450), (540, 360)),
        ("FHDMi_src_12403", fhdmi_map["src_12403.png"], (800, 450), (540, 360)),
        ("LCD_000023", lcd_map["000023.png"], (640, 640), (384, 384)),
        ("LCD_000049", lcd_map["000049.png"], (640, 640), (384, 384)),
    ]
    for tag, (mp, gp), full_sz, crop_sz in vis_targets:
        x_u8, g_u8 = _load_rgb_np(mp), _load_rgb_np(gp)
        r_raw, u_raw = _run_selective(mp, gp, lambda nm, k: False)
        r_sk10, u_sk10 = _run_selective(mp, gp, lambda nm, k: True, t_mult=1.0, m_mult=0.5)
        r_sk15, u_sk15 = _run_selective(mp, gp, lambda nm, k: True, t_mult=1.5, m_mult=0.5)
        # Also hard clamp 1.5x
        r_h15, u_h15 = _run_selective(mp, gp, lambda nm, k: True, t_mult=1.5, m_mult=1e-4)

        box = _find_peak_error_box(u_raw, g_u8, crop_w=crop_sz[0], crop_h=crop_sz[1])
        x0, y0, x1, y1 = box
        # Full-frame 2x3 PNG
        _save_2x3_sheet(
            [
                _render_crisp_tile(x_u8, f"{tag} — Input", full_sz, font, box=box),
                _render_crisp_tile(g_u8, "Ground Truth (GT)", full_sz, font, box=box),
                _render_crisp_tile(u_raw, f"v8.2 Ep60 Unclamped | {r_raw['psnr']:.2f} dB | end={r_raw['ending_max']:.2f}", full_sz, font, box=box),
                _render_crisp_tile(u_h15, f"Hard4K 1.5x | {r_h15['psnr']:.2f} dB | end={r_h15['ending_max']:.2f}", full_sz, font, box=box),
                _render_crisp_tile(u_sk10, f"SoftKnee T1.0 m0.5 | {r_sk10['psnr']:.2f} dB | end={r_sk10['ending_max']:.2f}", full_sz, font, box=box),
                _render_crisp_tile(u_sk15, f"SoftKnee T1.5 m0.5 | {r_sk15['psnr']:.2f} dB | end={r_sk15['ending_max']:.2f}", full_sz, font, box=box),
            ],
            HD_DIR / f"{tag}_full_2x3.png",
        )
        # 1:1 Crop 2x3 PNG
        z_sz = (640, int(640 * crop_sz[1] / crop_sz[0]))
        _save_2x3_sheet(
            [
                _render_crisp_tile(x_u8[y0:y1, x0:x1], f"{tag} — 1:1 Crop Input", z_sz, font),
                _render_crisp_tile(g_u8[y0:y1, x0:x1], "1:1 Crop GT", z_sz, font),
                _render_crisp_tile(u_raw[y0:y1, x0:x1], f"Unclamped | {r_raw['psnr']:.2f} dB | end={r_raw['ending_max']:.2f}", z_sz, font),
                _render_crisp_tile(u_h15[y0:y1, x0:x1], f"Hard4K 1.5x | {r_h15['psnr']:.2f} dB | end={r_h15['ending_max']:.2f}", z_sz, font),
                _render_crisp_tile(u_sk10[y0:y1, x0:x1], f"SoftKnee T1.0 m0.5 | {r_sk10['psnr']:.2f} dB | end={r_sk10['ending_max']:.2f}", z_sz, font),
                _render_crisp_tile(u_sk15[y0:y1, x0:x1], f"SoftKnee T1.5 m0.5 | {r_sk15['psnr']:.2f} dB | end={r_sk15['ending_max']:.2f}", z_sz, font),
            ],
            HD_DIR / f"{tag}_crop1to1_2x3.png",
        )
    print(f"  Saved crisp 2x3 PNGs to {HD_DIR}", flush=True)

    (OUT_DIR / "exp33b_attribution.json").write_text(json.dumps({"ep30_check": ep30_rows, "ep60_attribution": attrib}, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {OUT_DIR / 'exp33b_attribution.json'}", flush=True)


if __name__ == "__main__":
    main()
