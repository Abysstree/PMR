"""Best-of-Breed README Visual Showcase & Wipe GIF Builder.

Mode 1 (`--mode candidates`):
  Runs our latest models (`v3`, `v4`, `v7.1`, `v7.2`, and optionally `v8`) across all 11 Canon
  EOS 100D 18MP showcase images, saves full-resolution PNGs, and emits 1:1 visual comparison sheets
  to `D:/abyss/Projects/PMoireR/experiments/readme_model_selection/` for high-res human/agent audit.

Mode 2 (`--mode publish --selection-json ...`):
  Generates final crisp `*_wipe.gif` (6 GIFs) and `*_collage.jpg` (8 zoom-inset collages) directly
  into `assets/showcase/` using the visually best model selected per image, with honest labels.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from make_visuals import make_collage, make_wipe_gif  # noqa: E402
from pmr_net.model import build_sg_pmrnet  # noqa: E402
from pmr_net.model_v7 import build_pmrnet_v7, build_pmrnet_v72  # noqa: E402
from pmr_net.model_v8 import build_pmrnet_v8  # noqa: E402
from pmr_net.shootout_2ep import save_strip  # noqa: E402
from pmr_net.shootout_v7_15ep import OUT_DIR as V7_DIR, infer_tiled_pad32  # noqa: E402

PHOTOS_ROOT = Path("/mnt/d/abyss/Projects/PMoireR/photos")
CAND_DIR = REPO_ROOT / "outputs" / "showcase_candidates"
AUDIT_DIR = Path("/mnt/d/abyss/Projects/PMoireR/experiments/readme_model_selection")
ASSETS_DIR = REPO_ROOT / "assets" / "showcase"

SHOWCASE_PHOTOS: dict[str, Path] = {
    "ui_02_02": PHOTOS_ROOT / "paired/moire/ui_02_02.jpg",
    "ui_01_01": PHOTOS_ROOT / "paired/moire/ui_01_01.jpg",
    "ui_03_01": PHOTOS_ROOT / "paired/moire/ui_03_01.jpg",
    "text_04_01": PHOTOS_ROOT / "paired/moire/text_04_01.jpg",
    "game_01_01": PHOTOS_ROOT / "paired/moire/game_01_01.jpg",
    "game_02_02": PHOTOS_ROOT / "paired/moire/game_02_02.jpg",
    "game_06_02": PHOTOS_ROOT / "paired/moire/game_06_02.jpg",
    "game_u01_01": PHOTOS_ROOT / "unpaired/game_u01_01.jpg",
    "game_u05_01": PHOTOS_ROOT / "unpaired/game_u05_01.jpg",
    "game_u06_01": PHOTOS_ROOT / "unpaired/game_u06_01.jpg",
    "photo_03_02": PHOTOS_ROOT / "paired/moire/photo_03_02.jpg",
}

GIF_IDS = ["ui_02_02", "ui_01_01", "text_04_01", "game_01_01", "game_02_02", "game_06_02"]
COLLAGE_IDS = [
    ("ui_02_02", "ui_02_02_collage.jpg"),
    ("ui_03_01", "ui_03_01_collage.jpg"),
    ("game_01_01", "game_01_01_collage.jpg"),
    ("text_04_01", "text_04_01_collage.jpg"),
    ("game_u05_01", "game_u05_01_collage.jpg"),
    ("game_u06_01", "game_u06_01_collage.jpg"),
    ("game_u01_01", "game_u01_01_collage.jpg"),
    ("photo_03_02", "photo_03_02_v4_collage.jpg"),
]

MODEL_LABELS = {
    "v3": "PMRNet v3",
    "v4": "ID-PMRNet v4",
    "v71": "PMRNet-v7.1",
    "v72": "PMRNet-v7.2",
    "v8": "PMRNet-v8",
}


def load_rgb_u8(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)


def load_candidate_models(names: list[str], device: torch.device):
    for nm in names:
        if nm == "v3":
            p = REPO_ROOT / "outputs/train/pmr_v3_uhdm_fhdmi_768_e8/checkpoints/best_ema.pth"
            m = build_sg_pmrnet(variant="base", use_local_csaf=True, hybrid_csaf=True, use_gated_residual=False, use_ycbcr_haar=True, zero_dc_haar=True, device=device)
            sd = torch.load(str(p), map_location=device, weights_only=False)
            m.load_state_dict(sd.get("ema") or sd.get("model") or sd)
            yield nm, m.eval()
        elif nm == "v4":
            p = REPO_ROOT / "outputs/train/id_pmrnet_s4_uhdm_fhdmi_768_e6/checkpoints/best_ema.pth"
            m = build_sg_pmrnet(variant="base", use_local_csaf=True, hybrid_csaf=True, use_gated_residual=False, use_ycbcr_haar=True, zero_dc_haar=True, device=device)
            sd = torch.load(str(p), map_location=device, weights_only=False)
            m.load_state_dict(sd.get("ema") or sd.get("model") or sd)
            yield nm, m.eval()
        elif nm == "v71":
            p = V7_DIR / "pmrnet_v71_15ep.pth"
            if not p.is_file():
                continue
            m = build_pmrnet_v7(local_only=True).to(device)
            m.load_state_dict(torch.load(str(p), map_location=device, weights_only=False)["ema"])
            yield nm, m.eval()
        elif nm == "v72":
            p = V7_DIR / "pmrnet_v72_15ep.pth"
            if not p.is_file():
                continue
            m = build_pmrnet_v72().to(device)
            m.load_state_dict(torch.load(str(p), map_location=device, weights_only=False)["ema"])
            yield nm, m.eval()
        elif nm == "v8":
            p = V7_DIR / "pmrnet_v8_15ep.pth"
            if not p.is_file():
                continue
            m = build_pmrnet_v8().to(device)
            m.load_state_dict(torch.load(str(p), map_location=device, weights_only=False)["ema"])
            yield nm, m.eval()


def render_candidates(models: list[str]):
    device = torch.device("cuda")
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    raws = {k: load_rgb_u8(p) for k, p in SHOWCASE_PHOTOS.items() if p.is_file()}
    present_models = []
    for nm, model in load_candidate_models(models, device):
        present_models.append(nm)
        mdir = CAND_DIR / nm
        mdir.mkdir(parents=True, exist_ok=True)
        for pid, raw in raws.items():
            out_p = mdir / f"{pid}.png"
            if out_p.is_file():
                continue
            y = infer_tiled_pad32(model, False, raw, device, tile=2048, overlap=128)
            Image.fromarray(y).save(out_p, compress_level=1)
            print(f"  [{nm}] rendered {pid} ({raw.shape[1]}x{raw.shape[0]})", flush=True)
        del model
        torch.cuda.empty_cache()

    # Build both full-frame comparison sheets and 1:1 center-crop inspection sheets
    for pid, raw in raws.items():
        h, w = raw.shape[:2]
        crop_box = (h // 2, w // 2, 768)
        panels = [(raw, f"Input ({pid})")]
        for nm in present_models:
            img = np.asarray(Image.open(CAND_DIR / nm / f"{pid}.png").convert("RGB"), dtype=np.uint8)
            panels.append((img, MODEL_LABELS[nm]))
        save_strip(panels, AUDIT_DIR / f"{pid}_full.jpg", resize_w=640)
        save_strip(panels, AUDIT_DIR / f"{pid}_1to1.jpg", crop_box=crop_box)
    print(f"Saved {len(raws)} visual selection sheets to {AUDIT_DIR}", flush=True)


def publish_assets(selection: dict[str, str]):
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    meta = {}
    for pid in GIF_IDS:
        mk = selection[pid]
        lbl = MODEL_LABELS[mk]
        before_p = SHOWCASE_PHOTOS[pid]
        after_p = CAND_DIR / mk / f"{pid}.png"
        out_gif = ASSETS_DIR / f"{pid}_wipe.gif"
        make_wipe_gif(
            before_p,
            after_p,
            out_gif,
            width=720,
            sweep_frames=28,
            frame_ms=55,
            before_label="Before (Moiré)",
            after_label=f"After ({lbl})",
        )
        print(f"  GIF -> {out_gif.name} [{lbl}] ({out_gif.stat().st_size/1024:.0f} KB)", flush=True)
        meta[f"gif:{pid}"] = lbl

    for pid, fname in COLLAGE_IDS:
        mk = selection[pid]
        lbl = MODEL_LABELS[mk]
        before_p = SHOWCASE_PHOTOS[pid]
        after_p = CAND_DIR / mk / f"{pid}.png"
        tmp_png = CAND_DIR / f"_tmp_{pid}_collage.png"
        make_collage(
            before_p,
            after_p,
            tmp_png,
            left_label="18MP Moiré Input",
            right_label=f"{lbl} Result",
            panel_width=960,
        )
        out_jpg = ASSETS_DIR / fname
        with Image.open(tmp_png) as im:
            im.convert("RGB").save(out_jpg, format="JPEG", quality=92, optimize=True)
        tmp_png.unlink(missing_ok=True)
        print(f"  Collage -> {out_jpg.name} [{lbl}] ({out_jpg.stat().st_size/1024:.0f} KB)", flush=True)
        meta[f"collage:{pid}"] = lbl

    (AUDIT_DIR / "published_selection.json").write_text(json.dumps({"selection": selection, "labels": meta}, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["candidates", "publish"], required=True)
    ap.add_argument("--models", nargs="+", default=["v3", "v4", "v71", "v72"])
    ap.add_argument("--selection-json", type=Path, default=None)
    args = ap.parse_args()
    if args.mode == "candidates":
        render_candidates(args.models)
    else:
        sel = json.loads(args.selection_json.read_text(encoding="utf-8"))
        publish_assets(sel)


if __name__ == "__main__":
    main()
