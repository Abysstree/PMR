"""Physics- and compression-aware dataset pipeline for SG-PMRNet.

Supports:
- UHDM (4K smartphone pairs: *_gt.jpg / *_moire.jpg)
- FHDMi (1080p pairs: target/tar_*.png / source/src_*.png)
- Mixed UHDM + FHDMi training
- Online Clean-Identity injection (20%), Soft-Mask CutMix (12%),
  YUV420p + DCT compression coupling (35%), Paired Photometric Jitter (50%),
  and multi-scale random cropping (0.55x - 1.25x).
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True


def discover_uhdm_pairs(root: Path) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    if not root or not root.exists():
        return pairs
    for dirpath, _, filenames in os.walk(root):
        dp = Path(dirpath)
        for fn in sorted(filenames):
            if fn.endswith("_gt.jpg") or fn.endswith("_gt.png"):
                stem = fn.rsplit("_gt.", 1)[0]
                ext = fn.rsplit(".", 1)[-1]
                moire_p = dp / f"{stem}_moire.{ext}"
                if not moire_p.is_file():
                    alt = dp / f"{stem}_moire.jpg"
                    moire_p = alt if alt.is_file() else moire_p
                if moire_p.is_file():
                    pairs.append((moire_p, dp / fn))
    return pairs


def discover_fhdmi_pairs(
    root: Optional[Path],
    split: str = "all",
    val_count: int = 200,
) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    if not root or not root.exists():
        return pairs
    src_dir = root / "source"
    tar_dir = root / "target"
    if not src_dir.is_dir() or not tar_dir.is_dir():
        return pairs
    for gt_p in sorted(tar_dir.iterdir()):
        if gt_p.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        name = gt_p.name
        if name.startswith("tar_"):
            src_name = "src_" + name[4:]
        else:
            src_name = name
        src_p = src_dir / src_name
        if src_p.is_file():
            pairs.append((src_p, gt_p))
    if val_count > 0 and len(pairs) > val_count * 2:
        if split == "train":
            return pairs[:-val_count]
        if split == "val":
            return pairs[-val_count:]
    return pairs


def align_gt_illumination(in_u8: np.ndarray, gt_u8: np.ndarray) -> np.ndarray:
    """Physically align digital GT exposure, WB, and smooth optical vignetting to camera input space.

    Uses closed-form per-channel affine OLS (a_c * gt + b_c) estimated on heavily blurred
    128x96 thumbnails (invariant to all moiré frequencies) plus an ultra-coarse 3x3 smooth
    optical vignette residual clamped to [-0.12, +0.12]. Preserves 100% GT sharpness & zero moiré.
    """
    h, w = gt_u8.shape[:2]
    in_f = in_u8.astype(np.float32) / 255.0
    gt_f = gt_u8.astype(np.float32) / 255.0

    in_s = cv2.GaussianBlur(cv2.resize(in_f, (128, 96), interpolation=cv2.INTER_AREA), (0, 0), 3.0)
    gt_s = cv2.GaussianBlur(cv2.resize(gt_f, (128, 96), interpolation=cv2.INTER_AREA), (0, 0), 3.0)

    a = np.ones((1, 1, 3), dtype=np.float32)
    b = np.zeros((1, 1, 3), dtype=np.float32)
    for c in range(3):
        xc = in_s[:, :, c]
        gc = gt_s[:, :, c]
        mx, mg = float(xc.mean()), float(gc.mean())
        vg = float(((gc - mg) ** 2).mean())
        if vg < 2e-3:
            ac = float(np.clip((mx + 0.05) / (mg + 0.05), 0.50, 1.45))
            bc = float(np.clip(mx - ac * mg, -0.20, 0.20))
        else:
            cov = float(((gc - mg) * (xc - mx)).mean())
            ac = float(np.clip(cov / (vg + 1e-3), 0.45, 1.45))
            bc = float(np.clip(mx - ac * mg, -0.22, 0.25))
        a[0, 0, c] = ac
        b[0, 0, c] = bc

    aligned = gt_f * a + b
    # Ultra-coarse 3x3 smooth optical vignette field (only 9 spatial knots -> zero moiré leakage)
    res_s = in_s - (gt_s * a + b)
    vig_3 = np.clip(cv2.resize(res_s, (3, 3), interpolation=cv2.INTER_AREA), -0.12, 0.12)
    vig_full = cv2.resize(vig_3, (w, h), interpolation=cv2.INTER_CUBIC)
    aligned = np.clip(aligned + vig_full, 0.0, 1.0)
    return (aligned * 255.0 + 0.5).astype(np.uint8)


def simulate_yuv420_dct_degradation(img_u8: np.ndarray, rng: random.Random) -> np.ndarray:
    """Simulate real platform H.264/HEVC 4:2:0 chroma subsampling + DCT block quantization."""
    h, w = img_u8.shape[:2]
    # 1. 4:2:0 chroma half-sampling (identical chroma aliasing to Douyin/Bilibili yuv420p)
    ycrcb = cv2.cvtColor(img_u8, cv2.COLOR_RGB2YCrCb)
    y_ch, cr, cb = cv2.split(ycrcb)
    hw, hh = max(16, w // 2), max(16, h // 2)
    cr = cv2.resize(cv2.resize(cr, (hw, hh), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    cb = cv2.resize(cv2.resize(cb, (hw, hh), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    out = cv2.cvtColor(cv2.merge([y_ch, cr, cb]), cv2.COLOR_YCrCb2RGB)

    # 2. 8x8 DCT quantization (fast JPEG encode/decode proxy at realistic 3-8 Mbps equivalent quality)
    q = rng.randint(58, 90)
    bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if ok:
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        if dec is not None:
            return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
    return out


def apply_paired_photometric_jitter(
    in_f: np.ndarray,
    gt_f: np.ndarray,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    """Synchronized exposure / gamma / white-balance jitter on BOTH input and GT.

    Forces the network to decouple physical moiré removal from smartphone ISP auto-exposure.
    """
    gain = rng.uniform(0.80, 1.20)
    gamma = rng.uniform(0.88, 1.14)
    wb = np.array(
        [rng.uniform(0.93, 1.07), rng.uniform(0.96, 1.04), rng.uniform(0.93, 1.07)],
        dtype=np.float32,
    ).reshape(1, 1, 3)

    in_j = np.clip((np.clip(in_f, 1e-6, 1.0) ** gamma) * gain * wb, 0.0, 1.0)
    gt_j = np.clip((np.clip(gt_f, 1e-6, 1.0) ** gamma) * gain * wb, 0.0, 1.0)
    return in_j, gt_j


class DemoireTrainDataset(Dataset):
    """Unified multi-dataset loader with clean-identity, CutMix, compression, and exposure aug."""

    def __init__(
        self,
        pairs: list[tuple[Path, Path]],
        crop_size: int = 512,
        mode: str = "train",
        p_clean: float = 0.20,
        p_cutmix: float = 0.12,
        p_compress: float = 0.35,
        p_photo: float = 0.50,
        scale_range: tuple[float, float] = (0.60, 1.20),
        val_max_edge: int = 0,
        aux_pairs: Optional[list[tuple[Path, Path]]] = None,
        aux_per_epoch: int = 0,
        align_illum: bool = False,
    ):
        self.pairs = pairs
        self.aux_pairs = aux_pairs or []
        self.aux_per_epoch = aux_per_epoch if (self.aux_pairs and aux_per_epoch > 0) else len(self.aux_pairs)
        self.crop_size = crop_size
        self.mode = mode
        self.p_clean = p_clean
        self.p_cutmix = p_cutmix
        self.p_compress = p_compress
        self.p_photo = p_photo
        self.scale_range = scale_range
        self.val_max_edge = val_max_edge
        self.align_illum = align_illum

    def __len__(self) -> int:
        if self.mode == "train" and self.aux_pairs:
            return len(self.pairs) + self.aux_per_epoch
        return len(self.pairs)

    @staticmethod
    def _read_rgb(path: Path) -> np.ndarray:
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

    def _random_multiscale_crop(self, in_u8: np.ndarray, gt_u8: np.ndarray, rng: random.Random):
        h, w = gt_u8.shape[:2]
        cs = self.crop_size
        # Sample a virtual scale so the network sees both coarse 4K moiré and 1080p tiny UI text
        lo, hi = self.scale_range
        scale = rng.uniform(lo, hi)
        src_crop = int(round(cs / scale))
        src_crop = max(64, min(src_crop, h, w))

        y0 = rng.randint(0, max(0, h - src_crop))
        x0 = rng.randint(0, max(0, w - src_crop))
        in_c = in_u8[y0 : y0 + src_crop, x0 : x0 + src_crop]
        gt_c = gt_u8[y0 : y0 + src_crop, x0 : x0 + src_crop]

        if src_crop != cs:
            interp = cv2.INTER_AREA if src_crop > cs else cv2.INTER_CUBIC
            in_c = cv2.resize(in_c, (cs, cs), interpolation=interp)
            gt_c = cv2.resize(gt_c, (cs, cs), interpolation=interp)
        return in_c, gt_c

    def __getitem__(self, idx: int) -> dict:
        if self.mode == "train" and self.aux_pairs and idx >= len(self.pairs):
            moire_p, gt_p = random.choice(self.aux_pairs)
        else:
            moire_p, gt_p = self.pairs[idx]
        if self.mode != "train":
            in_u8 = self._read_rgb(moire_p)
            gt_u8 = self._read_rgb(gt_p)
            if in_u8.shape[:2] != gt_u8.shape[:2]:
                in_u8 = cv2.resize(in_u8, (gt_u8.shape[1], gt_u8.shape[0]), interpolation=cv2.INTER_LINEAR)
            if self.align_illum:
                gt_u8 = align_gt_illumination(in_u8, gt_u8)
            if self.val_max_edge > 0 and max(in_u8.shape[:2]) > self.val_max_edge:
                h, w = in_u8.shape[:2]
                s = self.val_max_edge / max(h, w)
                nw, nh = max(32, int(round(w * s))), max(32, int(round(h * s)))
                in_u8 = cv2.resize(in_u8, (nw, nh), interpolation=cv2.INTER_AREA)
                gt_u8 = cv2.resize(gt_u8, (nw, nh), interpolation=cv2.INTER_AREA)
            in_t = torch.from_numpy(in_u8.astype(np.float32) / 255.0).permute(2, 0, 1)
            gt_t = torch.from_numpy(gt_u8.astype(np.float32) / 255.0).permute(2, 0, 1)
            return {
                "in_img": in_t,
                "gt_img": gt_t,
                "name": moire_p.stem,
            }

        rng = random
        in_u8 = self._read_rgb(moire_p)
        gt_u8 = self._read_rgb(gt_p)
        if in_u8.shape[:2] != gt_u8.shape[:2]:
            in_u8 = cv2.resize(in_u8, (gt_u8.shape[1], gt_u8.shape[0]), interpolation=cv2.INTER_LINEAR)
        if self.align_illum:
            gt_u8 = align_gt_illumination(in_u8, gt_u8)

        in_c, gt_c = self._random_multiscale_crop(in_u8, gt_u8, rng)

        # Geometric flips / 90-deg rotations
        if rng.random() < 0.5:
            in_c = np.ascontiguousarray(in_c[:, ::-1])
            gt_c = np.ascontiguousarray(gt_c[:, ::-1])
        if rng.random() < 0.5:
            in_c = np.ascontiguousarray(in_c[::-1, :])
            gt_c = np.ascontiguousarray(gt_c[::-1, :])
        k_rot = rng.randint(0, 3)
        if k_rot > 0:
            in_c = np.ascontiguousarray(np.rot90(in_c, k_rot))
            gt_c = np.ascontiguousarray(np.rot90(gt_c, k_rot))

        cs = self.crop_size
        gate_mask = np.ones((1, cs, cs), dtype=np.float32)
        is_clean = 0.0

        r = rng.random()
        if r < self.p_clean:
            # Pure clean identity sample: input == GT -> teaches G -> 0 & zero blur!
            in_c = gt_c.copy()
            gate_mask.fill(0.0)
            is_clean = 1.0
        else:
            # Optional video platform compression degradation on input moiré image
            if rng.random() < self.p_compress:
                in_c = simulate_yuv420_dct_degradation(in_c, rng)

            # Optional local Clean-HUD CutMix: pastes a clean GT region onto the moiré image
            if r < (self.p_clean + self.p_cutmix):
                bh = rng.randint(cs // 5, cs // 2)
                bw = rng.randint(cs // 4, int(cs * 0.75))
                by = rng.randint(0, cs - bh)
                bx = rng.randint(0, cs - bw)
                mask_2d = np.ones((cs, cs), dtype=np.float32)
                mask_2d[by : by + bh, bx : bx + bw] = 0.0
                # Soft feathering prevents artificial sharp boundary shortcuts
                mask_2d = cv2.GaussianBlur(mask_2d, (15, 15), 3.0)
                in_f_tmp = in_c.astype(np.float32) * mask_2d[:, :, None] + gt_c.astype(np.float32) * (1.0 - mask_2d[:, :, None])
                in_c = np.clip(in_f_tmp, 0, 255).astype(np.uint8)
                gate_mask = mask_2d[None, :, :]

        in_f = in_c.astype(np.float32) / 255.0
        gt_f = gt_c.astype(np.float32) / 255.0

        if rng.random() < self.p_photo:
            in_f, gt_f = apply_paired_photometric_jitter(in_f, gt_f, rng)

        return {
            "in_img": torch.from_numpy(in_f).permute(2, 0, 1),
            "gt_img": torch.from_numpy(gt_f).permute(2, 0, 1),
            "gate_mask": torch.from_numpy(gate_mask),
            "is_clean": torch.tensor(is_clean, dtype=torch.float32),
        }


class SyntheticSmokeDataset(Dataset):
    """Zero-download synthetic moiré dataset strictly for CI / forward-backward smoke tests."""

    def __init__(self, n_samples: int = 16, crop_size: int = 256):
        self.n_samples = n_samples
        self.cs = crop_size

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict:
        rng = np.random.default_rng(idx + 100)
        cs = self.cs
        yy, xx = np.mgrid[0:cs, 0:cs].astype(np.float32) / cs
        # Crisp synthetic UI + gradients + text-like bars
        gt = np.stack(
            [
                0.25 + 0.55 * xx,
                0.30 + 0.45 * yy,
                0.50 + 0.30 * np.sin(6.0 * xx),
            ],
            axis=-1,
        )
        gt[24:40, 24:140, :] = 0.92  # crisp HUD strip
        gt = np.clip(gt, 0.0, 1.0).astype(np.float32)

        is_clean = 1.0 if (idx % 4 == 0) else 0.0
        if is_clean > 0.5:
            in_f = gt.copy()
            gate_mask = np.zeros((1, cs, cs), dtype=np.float32)
        else:
            freq = rng.uniform(18.0, 42.0)
            phase = 2.0 * np.pi * (freq * (xx * 0.8 + yy * 0.6) + 0.5 * np.sin(5.0 * yy))
            moire = np.stack([np.sin(phase), np.sin(phase + 2.0), np.sin(phase + 4.0)], axis=-1) * 0.14
            # Keep top HUD clean in half of samples
            gate_2d = np.ones((cs, cs), dtype=np.float32)
            gate_2d[:56, :] = 0.0
            in_f = np.clip(gt + moire * gate_2d[:, :, None], 0.0, 1.0).astype(np.float32)
            gate_mask = gate_2d[None, :, :]

        return {
            "in_img": torch.from_numpy(in_f).permute(2, 0, 1),
            "gt_img": torch.from_numpy(gt).permute(2, 0, 1),
            "gate_mask": torch.from_numpy(gate_mask),
            "is_clean": torch.tensor(is_clean, dtype=torch.float32),
            "name": f"smoke_{idx:03d}",
        }
