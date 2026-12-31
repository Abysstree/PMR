"""Full-Coverage Layer-wise LKA / SCA / Branch-Input Activation Probe (7 Models @ 15ep, Zero Training).

Automatically harvests from the saved exp35-39 strict fp32 CSVs:
  - ALL images with `raw_attn_max > 256` (100% coverage, zero blind spots)
  - Top-3 `all_sca_max` and Top-2 `all_lka_max` images per model across UHDM / FHDMi / LCDMoire
  - Fixed stress anchors (`uhdm_0135`, `fhdmi_09852`, `lcd_000023`, `lcd_000096`)

Records apples-to-apples separated quantities across ALL 7 models (including `mznet_repro`):
  - LKA: `max_in` (multi-scale branch product `x1*x2`), `max_out`, `max_raw_attn` (conv1),
         `max_frac_gt6`, `max_frac_gt10`, `max_frac_gt12`, `max_frac_gt256`,
         with separate `peak_img_out`, `peak_img_in`, `peak_img_raw_attn`!
  - SCA/LSCA: `max_in`, `max_w` (dimensionless channel multiplier BEFORE `x * w`),
         `max_out` (post-multiply `x * w`, apples-to-apples for BOTH PMRNet and MZNet!),
         with separate `peak_img_out`, `peak_img_w`, `peak_img_in`!
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))

from pmr_net.audit_rigorous_paper import _load_mznet  # noqa: E402
from pmr_net.eval_official_uhdm import _pad_official  # noqa: E402
from pmr_net.model_v7 import _BoundedLinearLKA, _LinearLKA, build_pmrnet_v75, build_pmrnet_v76  # noqa: E402
from pmr_net.model_v8 import build_pmrnet_v82, build_pmrnet_v83_spatial, build_pmrnet_v83a, build_pmrnet_v83b  # noqa: E402

CKPT_DIR = REPO_ROOT / "outputs" / "shootout_v7_15ep"
EXP_ROOT = Path("/mnt/d/abyss/Projects/PMoireR/experiments")
OUT_JSON = EXP_ROOT / "exp35_v76_v83_preflight" / "layer_activation_probe_15ep.json"

UHDM_TEST = Path("/home/abyss/datasets/uhdm_data/extracted/test/test")
FHDMI_SRC = Path("/home/abyss/datasets/fhdmi_data/official_test/source")
LCD_VAL = Path("/home/abyss/datasets/lcdmoire")

CSV_SOURCES = [
    ("exp35_v76_bounded_lka_15ep", "pmrnet_v76_15ep"),
    ("exp36_v83s_spatial_ctrl_15ep", "pmrnet_v83s_15ep"),
    ("exp37_v83a_bounded_lka_15ep", "pmrnet_v83a_15ep"),
    ("exp38_v83b_h4cola_bounded_15ep", "pmrnet_v83b_15ep"),
    ("exp39_mznet_m_repro_15ep", "mznet_m_repro_15ep_notlc"),
    ("exp40_v75_repro_15ep", "pmrnet_v75_repro_15ep"),
    ("exp42_v76_g12_15ep", "pmrnet_v76_g12_15ep"),
]

# Extra symmetric sources from exp33 for legacy unbounded v7.5 / v8.2 (fixes selection asymmetry)
EXTRA_EXP33_CSVS = [
    ("fhdmi", "v75_15ep", EXP_ROOT / "exp33_4k_softknee_and_v75_scan" / "per_image_fhdmi2019_v75_15ep.csv"),
    ("lcd",   "v75_15ep", EXP_ROOT / "exp33_4k_softknee_and_v75_scan" / "per_image_lcdmoire100_v75_15ep.csv"),
    ("lcd",   "v82_15ep", EXP_ROOT / "exp33_4k_softknee_and_v75_scan" / "per_image_lcdmoire100_v82_15ep.csv"),
]

FIXED_ANCHORS = [
    ("uhdm", "0135_moire.jpg"),
    ("fhdmi", "src_09852.png"),
    ("lcd", "000023.png"),
    ("lcd", "000096.png"),
]


def _resolve_img(ds: str, fname: str) -> Path | None:
    if ds == "uhdm":
        p = UHDM_TEST / fname
        if p.is_file():
            return p
    elif ds == "fhdmi":
        p = FHDMI_SRC / fname
        if p.is_file():
            return p
        hits = list(Path("/home/abyss/datasets/fhdmi_data/official_test").rglob(fname))
        return hits[0] if hits else None
    elif ds == "lcd":
        hits = list(LCD_VAL.rglob(fname))
        return hits[0] if hits else None
    return None


def _collect_full_coverage_images() -> list[tuple[str, Path, list[str]]]:
    """Harvest ALL raw_attn>256 images + Top-3 max_sca + Top-2 max_lka per model + fixed anchors."""
    reasons: dict[tuple[str, str], list[str]] = {}

    def _add(ds: str, fname: str, reason: str):
        key = (ds, fname)
        reasons.setdefault(key, [])
        if reason not in reasons[key]:
            reasons[key].append(reason)

    for ds, fn in FIXED_ANCHORS:
        _add(ds, fn, "anchor")

    ds_specs = [
        ("uhdm", "per_image_uhdm500_{cid}.csv"),
        ("fhdmi", "per_image_fhdmi_official_2019_{cid}.csv"),
        ("lcd", "per_image_lcdmoire_val_100_{cid}.csv"),
    ]
    for exp_dir, cid in CSV_SOURCES:
        all_rows = []
        for ds, pat in ds_specs:
            p = EXP_ROOT / exp_dir / pat.format(cid=cid)
            if not p.is_file():
                continue
            with p.open("r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    all_rows.append(
                        (
                            ds,
                            r["image"],
                            float(r.get("raw_attn_max", 0.0)),
                            float(r.get("all_lka_max", 0.0)),
                            float(r.get("all_sca_max", 0.0)),
                        )
                    )
        # 1. ALL raw_attn > 256
        for ds, fn, ra, _, _ in all_rows:
            if ra > 256.0:
                _add(ds, fn, f"{cid}:raw_attn={ra:.1f}")
        # 2. Top-3 max_sca (for PMRNet models) & Top-2 max_lka (all models)
        if not cid.startswith("mznet"):
            for ds, fn, _, _, sc in sorted(all_rows, key=lambda t: t[4], reverse=True)[:3]:
                _add(ds, fn, f"{cid}:top_sca={sc:.1f}")
        else:
            for ds, fn, _, _, sc in sorted(all_rows, key=lambda t: t[4], reverse=True)[:1]:
                _add(ds, fn, f"{cid}:top_sca_w={sc:.1f}")
        for ds, fn, _, lk, _ in sorted(all_rows, key=lambda t: t[3], reverse=True)[:2]:
            _add(ds, fn, f"{cid}:top_lka={lk:.1f}")

    # Harvest top-2 max_sca and top-1 max_lka from exp33 legacy unbounded scans so v7.5 & v8.2 are symmetrically represented
    for ds, cid, p in EXTRA_EXP33_CSVS:
        if not p.is_file():
            continue
        rows_e = []
        with p.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                fn = r.get("image") or r.get("name") or r.get("filename") or ""
                if fn:
                    rows_e.append((fn, float(r.get("all_lka_max", 0.0)), float(r.get("all_sca_max", 0.0))))
        for fn, _, sc in sorted(rows_e, key=lambda t: t[2], reverse=True)[:2]:
            _add(ds, fn, f"{cid}:top_sca={sc:.1f}")
        for fn, lk, _ in sorted(rows_e, key=lambda t: t[1], reverse=True)[:1]:
            _add(ds, fn, f"{cid}:top_lka={lk:.1f}")

    resolved = []
    for (ds, fn), rlist in sorted(reasons.items()):
        rp = _resolve_img(ds, fn)
        if rp is not None:
            tag = f"{ds}_{Path(fn).stem.replace('_moire', '').replace('src_', '')}"
            resolved.append((tag, rp, rlist))
        else:
            print(f"[WARN] Could not resolve {ds}/{fn}", flush=True)
    return resolved


def _load_model(mid: str, device: torch.device):
    if mid == "mznet_repro":
        return _load_mznet(False, CKPT_DIR / "mznet_m_repro_15ep.pth", device), True
    builders = {
        "v75": (build_pmrnet_v75, CKPT_DIR / "pmrnet_v75_15ep.pth"),
        "v75_repro": (build_pmrnet_v75, CKPT_DIR / "pmrnet_v75_repro_15ep.pth"),
        "v82": (build_pmrnet_v82, CKPT_DIR / "pmrnet_v82_15ep.pth"),
        "v76": (build_pmrnet_v76, CKPT_DIR / "pmrnet_v76_15ep.pth"),
        "v76_g12": (build_pmrnet_v76, CKPT_DIR / "pmrnet_v76_g12_15ep.pth"),
        "v83s": (build_pmrnet_v83_spatial, CKPT_DIR / "pmrnet_v83s_15ep.pth"),
        "v83a": (build_pmrnet_v83a, CKPT_DIR / "pmrnet_v83a_15ep.pth"),
        "v83b": (build_pmrnet_v83b, CKPT_DIR / "pmrnet_v83b_15ep.pth"),
    }
    builder, ckpt_p = builders[mid]
    ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    m = builder(**ck.get("model_cfg", {})).to(device).eval()
    m.load_state_dict(ck["ema"])
    return m, False


@torch.inference_mode()
def main():
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    resolved = _collect_full_coverage_images()
    print(f"Full-coverage probe set: {len(resolved)} unique images harvested from exp35-39 CSVs.", flush=True)
    for tag, _, rlist in resolved:
        print(f"  - {tag:16s} : {', '.join(rlist[:3])}", flush=True)

    # Pre-load image tensors on CPU once to avoid repeated JPEG/PNG decoding across 7 models
    cached_imgs = []
    for tag, rp, rlist in resolved:
        with Image.open(rp) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        cached_imgs.append((tag, torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0), rlist))

    summary: dict[str, dict] = {
        "n_images": len(cached_imgs),
        "images": [{"tag": t, "reasons": rl} for t, _, rl in cached_imgs],
        "models": {},
    }

    for mid in ("mznet_repro", "v75", "v75_repro", "v82", "v76", "v76_g12", "v83s", "v83a", "v83b"):
        if mid == "v76_g12" and not (CKPT_DIR / "pmrnet_v76_g12_15ep.pth").is_file():
            continue
        m, is_mz = _load_model(mid, device)
        layer_stats: dict[str, dict] = {}
        handles = []

        def _ensure(nm: str, kind: str):
            if nm not in layer_stats:
                layer_stats[nm] = {
                    "kind": kind,
                    "max_in": 0.0,
                    "peak_img_in": "",
                    "max_out": 0.0,
                    "peak_img_out": "",
                    "max_w": 0.0,
                    "peak_img_w": "",
                    "max_raw_attn": 0.0,
                    "peak_img_raw_attn": "",
                    "frac_gt6_at_raw_peak": 0.0,
                    "frac_gt12_at_raw_peak": 0.0,
                    "max_frac_gt6": 0.0,
                    "peak_img_frac_gt6": "",
                    "max_frac_gt10": 0.0,
                    "max_frac_gt12": 0.0,
                    "peak_img_frac_gt12": "",
                    "max_frac_gt256": 0.0,
                }
            return layer_stats[nm]

        cur_tag = [""]
        for nm, mod in m.named_modules():
            if isinstance(mod, (_BoundedLinearLKA, _LinearLKA)) or nm.endswith(".LKA"):
                def _lka_hook(_mod, inp_, out_, _nm=nm):
                    st = _ensure(_nm, "lka")
                    xin = float(inp_[0].detach().abs().max().item())
                    xout = float(out_.detach().abs().max().item())
                    if xin > st["max_in"]:
                        st["max_in"] = xin
                        st["peak_img_in"] = cur_tag[0]
                    if xout > st["max_out"]:
                        st["max_out"] = xout
                        st["peak_img_out"] = cur_tag[0]

                def _attn_hook(_mod, _inp, out_, _nm=nm):
                    st = _ensure(_nm, "lka")
                    a = out_.detach().abs()
                    amax = float(a.max().item())
                    f6 = float((a > 6.0).float().mean().item())
                    f10 = float((a > 10.0).float().mean().item())
                    f12 = float((a > 12.0).float().mean().item())
                    f256 = float((a > 256.0).float().mean().item())
                    if amax > st["max_raw_attn"]:
                        st["max_raw_attn"] = amax
                        st["peak_img_raw_attn"] = cur_tag[0]
                        st["frac_gt6_at_raw_peak"] = f6
                        st["frac_gt12_at_raw_peak"] = f12
                    if f6 > st["max_frac_gt6"]:
                        st["max_frac_gt6"] = f6
                        st["peak_img_frac_gt6"] = cur_tag[0]
                    if f10 > st["max_frac_gt10"]:
                        st["max_frac_gt10"] = f10
                    if f12 > st["max_frac_gt12"]:
                        st["max_frac_gt12"] = f12
                        st["peak_img_frac_gt12"] = cur_tag[0]
                    if f256 > st["max_frac_gt256"]:
                        st["max_frac_gt256"] = f256

                handles.append(mod.register_forward_hook(_lka_hook))
                if hasattr(mod, "conv1"):
                    handles.append(mod.conv1.register_forward_hook(_attn_hook))

            elif is_mz and (nm.endswith(".SCA") or nm.endswith(".sca")):
                # In MZNet, SCA(x) outputs dimensionless multiplier w; true post-multiply feature is x * w!
                def _mz_sca_hook(_mod, inp_, out_, _nm=nm):
                    st = _ensure(_nm, "sca")
                    x_t = inp_[0].detach()
                    w_t = out_.detach()
                    xin = float(x_t.abs().max().item())
                    wmax = float(w_t.abs().max().item())
                    xout = float((x_t * w_t).abs().max().item())
                    if xin > st["max_in"]:
                        st["max_in"] = xin
                        st["peak_img_in"] = cur_tag[0]
                    if wmax > st["max_w"]:
                        st["max_w"] = wmax
                        st["peak_img_w"] = cur_tag[0]
                    if xout > st["max_out"]:
                        st["max_out"] = xout
                        st["peak_img_out"] = cur_tag[0]

                handles.append(mod.register_forward_hook(_mz_sca_hook))

            elif (not is_mz) and (nm.endswith(".sca") or nm.endswith(".lsca")):
                def _pmr_sca_hook(_mod, inp_, out_, _nm=nm):
                    st = _ensure(_nm, "sca")
                    xin = float(inp_[0].detach().abs().max().item())
                    xout = float(out_.detach().abs().max().item())
                    if xin > st["max_in"]:
                        st["max_in"] = xin
                        st["peak_img_in"] = cur_tag[0]
                    if xout > st["max_out"]:
                        st["max_out"] = xout
                        st["peak_img_out"] = cur_tag[0]

                handles.append(mod.register_forward_hook(_pmr_sca_hook))
                if hasattr(mod, "proj"):
                    def _pmr_w_hook(_mod, _inp, out_, _nm=nm):
                        st = _ensure(_nm, "sca")
                        wmax = float(out_.detach().abs().max().item())
                        if wmax > st["max_w"]:
                            st["max_w"] = wmax
                            st["peak_img_w"] = cur_tag[0]

                    handles.append(mod.proj.register_forward_hook(_pmr_w_hook))

        for tag, x_cpu, _ in cached_imgs:
            cur_tag[0] = tag
            xp, _ = _pad_official(x_cpu.to(device), mult=32)
            _ = m(xp)[2] if is_mz else m(xp)[0]

        for h in handles:
            h.remove()
        del m
        torch.cuda.empty_cache()

        lka_all = [{"layer": k, **v} for k, v in layer_stats.items() if v["kind"] == "lka"]
        sca_all = [{"layer": k, **v} for k, v in layer_stats.items() if v["kind"] == "sca"]
        for r in lka_all + sca_all:
            for fk in ("max_in", "max_out", "max_w", "max_raw_attn"):
                r[fk] = round(r[fk], 2)
            for fk in ("frac_gt6_at_raw_peak", "frac_gt12_at_raw_peak", "max_frac_gt6", "max_frac_gt10", "max_frac_gt12", "max_frac_gt256"):
                r[fk] = round(r[fk], 6)

        lka_by_out = sorted(lka_all, key=lambda r: r["max_out"], reverse=True)
        lka_by_attn = sorted(lka_all, key=lambda r: r["max_raw_attn"], reverse=True)
        sca_by_out = sorted(sca_all, key=lambda r: r["max_out"], reverse=True)
        sca_by_w = sorted(sca_all, key=lambda r: r["max_w"], reverse=True)

        summary["models"][mid] = {
            "top6_lka_by_out": lka_by_out[:6],
            "top6_lka_by_raw_attn": lka_by_attn[:6],
            "top6_sca_by_out": sca_by_out[:6],
            "top6_sca_by_w": sca_by_w[:6],
            "layers_gt256": [r for r in lka_by_attn if r["max_raw_attn"] > 256.0],
            "n_lka_layers_gt6": sum(1 for r in lka_all if r["max_raw_attn"] > 6.0),
            "n_lka_layers_gt10": sum(1 for r in lka_all if r["max_raw_attn"] > 10.0),
            "n_lka_layers_gt12": sum(1 for r in lka_all if r["max_raw_attn"] > 12.0),
            "n_lka_layers_gt256": sum(1 for r in lka_all if r["max_raw_attn"] > 256.0),
        }
        t_lk = lka_by_out[0]
        t_ra = lka_by_attn[0]
        t_sc = sca_by_out[0]
        t_sw = sca_by_w[0]
        print(
            f"[{mid:11s}] LKA_out: {t_lk['layer']}={t_lk['max_out']} (in={t_lk['max_in']}, {t_lk['peak_img_out']}) | "
            f"raw_attn: {t_ra['layer']}={t_ra['max_raw_attn']} (f>6={t_ra['max_frac_gt6']*100:.2f}%, f>12={t_ra['max_frac_gt12']*100:.2f}%, {t_ra['peak_img_raw_attn']}) | "
            f"SCA_out: {t_sc['layer']}={t_sc['max_out']} (in={t_sc['max_in']}, w={t_sc['max_w']}, {t_sc['peak_img_out']}) | "
            f"SCA_w: {t_sw['layer']}={t_sw['max_w']} ({t_sw['peak_img_w']})",
            flush=True,
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved full-coverage layer probe -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
