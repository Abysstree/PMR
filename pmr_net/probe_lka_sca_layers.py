"""Layer-wise LKA / SCA / Input-Amplitude Activation Probe (15ep Checkpoints, Zero Training).

Diagnoses the auditor's P0 numerical-stability warning:
  - Why did `|raw_attn| > 6` trigger on 100% of images at 15ep (and hit `342.8 > 256`)?
  - Which exact layers push `max_lka` to `1,705` and unbounded `max_sca` to `1,755`?
  - How do bounded models (`v7.6`, `v8.3-Spatial`, `v8.3-A`, `v8.3-B`) compare per-layer against
    unbounded `v7.5` and `v8.2` (15ep) on identical peak-triggering images?
"""

from __future__ import annotations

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

from pmr_net.eval_official_uhdm import _pad_official  # noqa: E402
from pmr_net.model_v7 import _BoundedLinearLKA, _LinearLKA, build_pmrnet_v75, build_pmrnet_v76  # noqa: E402
from pmr_net.model_v8 import build_pmrnet_v82, build_pmrnet_v83_spatial, build_pmrnet_v83a, build_pmrnet_v83b  # noqa: E402

CKPT_DIR = REPO_ROOT / "outputs" / "shootout_v7_15ep"
OUT_JSON = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp35_v76_v83_preflight/layer_activation_probe_15ep.json")

UHDM_TEST = Path("/home/abyss/datasets/uhdm_data/extracted/test/test")
FHDMI_TEST = Path("/home/abyss/datasets/fhdmi_data/official_test/target")
FHDMI_SRC = Path("/home/abyss/datasets/fhdmi_data/official_test/source")
LCD_VAL = Path("/home/abyss/datasets/lcdmoire")

PROBE_IMAGES = [
    ("uhdm_0234", UHDM_TEST / "0234_moire.jpg"),
    ("uhdm_0152", UHDM_TEST / "0152_moire.jpg"),
    ("uhdm_0057", UHDM_TEST / "0057_moire.jpg"),
    ("uhdm_0023", UHDM_TEST / "0023_moire.jpg"),
    ("uhdm_0135", UHDM_TEST / "0135_moire.jpg"),
    ("fhdmi_12165", FHDMI_SRC / "src_12165.png"),
    ("fhdmi_08852", FHDMI_SRC / "src_08852.png"),
    ("fhdmi_08373", FHDMI_SRC / "src_08373.png"),
    ("fhdmi_09852", FHDMI_SRC / "src_09852.png"),
    ("lcd_000023", LCD_VAL / "val" / "moire" / "000023.png"),
    ("lcd_000096", LCD_VAL / "val" / "moire" / "000096.png"),
]

MODELS = [
    ("v75", build_pmrnet_v75, CKPT_DIR / "pmrnet_v75_15ep.pth"),
    ("v82", build_pmrnet_v82, CKPT_DIR / "pmrnet_v82_15ep.pth"),
    ("v76", build_pmrnet_v76, CKPT_DIR / "pmrnet_v76_15ep.pth"),
    ("v83s", build_pmrnet_v83_spatial, CKPT_DIR / "pmrnet_v83s_15ep.pth"),
    ("v83a", build_pmrnet_v83a, CKPT_DIR / "pmrnet_v83a_15ep.pth"),
    ("v83b", build_pmrnet_v83b, CKPT_DIR / "pmrnet_v83b_15ep.pth"),
]


def _resolve_existing(p: Path) -> Path | None:
    if p.is_file():
        return p
    # Fallback search for LCDMoire / FHDMi directory structure
    stem = p.name
    for root in (LCD_VAL, Path("/home/abyss/datasets/fhdmi_data/official_test"), UHDM_TEST):
        if root.is_dir():
            hits = list(root.rglob(stem))
            if hits:
                return hits[0]
    return None


@torch.inference_mode()
def main():
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    resolved = []
    for tag, p in PROBE_IMAGES:
        rp = _resolve_existing(p)
        if rp is not None:
            resolved.append((tag, rp))
        else:
            print(f"[WARN] Missing probe image: {tag} ({p})", flush=True)

    summary: dict[str, dict] = {"images": [t for t, _ in resolved], "models": {}}

    for mid, builder, ckpt_p in MODELS:
        ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
        cfg = ck.get("model_cfg", {})
        m = builder(**cfg).to(device).eval()
        m.load_state_dict(ck["ema"])

        layer_stats: dict[str, dict] = {}
        handles = []

        def _ensure(nm: str, kind: str):
            if nm not in layer_stats:
                layer_stats[nm] = {
                    "kind": kind,
                    "max_in": 0.0,
                    "max_out": 0.0,
                    "max_raw_attn": 0.0,
                    "max_frac_gt6": 0.0,
                    "max_frac_gt256": 0.0,
                    "peak_img": "",
                }
            return layer_stats[nm]

        cur_tag = [""]
        for nm, mod in m.named_modules():
            if isinstance(mod, (_BoundedLinearLKA, _LinearLKA)):
                def _lka_hook(mod_, inp_, out_, _nm=nm):
                    st = _ensure(_nm, "lka")
                    xin = float(inp_[0].detach().abs().max().item())
                    xout = float(out_.detach().abs().max().item())
                    if xin > st["max_in"]:
                        st["max_in"] = xin
                    if xout > st["max_out"]:
                        st["max_out"] = xout
                        st["peak_img"] = cur_tag[0]

                def _attn_hook(mod_, inp_, out_, _nm=nm):
                    st = _ensure(_nm, "lka")
                    a = out_.detach().abs()
                    amax = float(a.max().item())
                    f6 = float((a > 6.0).float().mean().item())
                    f256 = float((a > 256.0).float().mean().item())
                    if amax > st["max_raw_attn"]:
                        st["max_raw_attn"] = amax
                    if f6 > st["max_frac_gt6"]:
                        st["max_frac_gt6"] = f6
                    if f256 > st["max_frac_gt256"]:
                        st["max_frac_gt256"] = f256

                handles.append(mod.register_forward_hook(_lka_hook))
                handles.append(mod.conv1.register_forward_hook(_attn_hook))
            elif nm.endswith(".sca") or nm.endswith(".lsca"):
                def _sca_hook(mod_, inp_, out_, _nm=nm):
                    st = _ensure(_nm, "sca")
                    xin = float(inp_[0].detach().abs().max().item())
                    xout = float(out_.detach().abs().max().item())
                    if xin > st["max_in"]:
                        st["max_in"] = xin
                    if xout > st["max_out"]:
                        st["max_out"] = xout
                        st["peak_img"] = cur_tag[0]

                handles.append(mod.register_forward_hook(_sca_hook))

        for tag, rp in resolved:
            cur_tag[0] = tag
            with Image.open(rp) as im:
                x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            xp, _ = _pad_official(x, mult=32)
            _ = m(xp)[0]

        for h in handles:
            h.remove()
        del m
        torch.cuda.empty_cache()

        lka_rows = sorted(
            [{"layer": k, **v} for k, v in layer_stats.items() if v["kind"] == "lka"],
            key=lambda r: r["max_out"],
            reverse=True,
        )
        sca_rows = sorted(
            [{"layer": k, **v} for k, v in layer_stats.items() if v["kind"] == "sca"],
            key=lambda r: r["max_out"],
            reverse=True,
        )
        attn_rows = sorted(
            [{"layer": k, **v} for k, v in layer_stats.items() if v["kind"] == "lka"],
            key=lambda r: r["max_raw_attn"],
            reverse=True,
        )
        # Round values nicely
        for lst in (lka_rows, sca_rows, attn_rows):
            for r in lst:
                r["max_in"] = round(r["max_in"], 2)
                r["max_out"] = round(r["max_out"], 2)
                r["max_raw_attn"] = round(r["max_raw_attn"], 2)
                r["max_frac_gt6"] = round(r["max_frac_gt6"], 6)
                r["max_frac_gt256"] = round(r["max_frac_gt256"], 7)

        summary["models"][mid] = {
            "top5_lka_by_out": lka_rows[:5],
            "top5_lka_by_raw_attn": attn_rows[:5],
            "top5_sca_by_out": sca_rows[:5],
            "n_lka_layers_gt6": sum(1 for r in lka_rows if r["max_raw_attn"] > 6.0),
            "n_lka_layers_gt256": sum(1 for r in lka_rows if r["max_raw_attn"] > 256.0),
        }
        print(
            f"[{mid:4s}] Top LKA out: {lka_rows[0]['layer']}={lka_rows[0]['max_out']} (in={lka_rows[0]['max_in']}, raw_attn={lka_rows[0]['max_raw_attn']}, frac>6={lka_rows[0]['max_frac_gt6']*100:.3f}%, img={lka_rows[0]['peak_img']}) | "
            f"Top SCA out: {sca_rows[0]['layer']}={sca_rows[0]['max_out']} (in={sca_rows[0]['max_in']}, img={sca_rows[0]['peak_img']})",
            flush=True,
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved layer activation probe -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
