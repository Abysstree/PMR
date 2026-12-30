"""PMR Studio Core Engine — DirectML/CPU ONNX Demoiréing + HD Screen-Capture Finish.

Self-contained, Windows-native engine supporting:
- Universal GPU acceleration via ONNX Runtime DirectML (NVIDIA / AMD / Intel DX12) with CPU fallback
- Scale-aware ESDNet FP16 inference (1.0x detail / 0.75x balanced / 0.65x wide moiré)
- Physics-aware ISP tone anchor & motion-gated temporal stabilization
- Optional HD Screen-Capture Finish (chroma-only residual cleanup, glare/black-floor dehaze,
  local micro-contrast, AMD FidelityFX CAS luminance sharpening, subtle vibrance)
- Optional 4-corner perspective screen rectification (flattens tilted monitor bezels into full 16:9)
- Streaming FFmpeg video decode/encode with original FPS & audio pass-through (NVENC auto-fallback)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ts", ".flv"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class ProcessConfig:
    preset: str = "screen_hd"
    model_mode: str = "v82_softknee"  # "v82_softknee" (primary) | "v82_orig" (backup) | "v4_faithful" (illumination-faithful)
    scale: float = 1.0                # 1.0 (native, default), 0.75 (user opt-in), 0.65 (user opt-in wide moiré)
    tone_anchor: float = 0.25         # 0..1 gentle ISP low-freq tone anchor
    temporal_ema: float = 0.22        # 0..0.45 motion-gated temporal stabilization (video)
    chroma_clean: float = 0.35        # 0..1 edge-preserving chroma-only moiré cleanup
    finish_enabled: bool = True       # master switch for Screen-Capture HD Finish & grading
    look_filter: str = "none"         # "none" | "esports" | "document" | "cinema"
    exposure: float = 0.0             # -0.50..+0.50 EV global exposure shift
    contrast: float = 0.0             # -0.40..+0.40 global contrast around mid-gray
    warmth: float = 0.0               # -0.30..+0.30 white-balance warmth (cool <-> warm)
    dehaze: float = 0.45              # 0..1 screen veiling-glare removal & uniform black/white floor
    sharpness: float = 0.45           # 0..1 AMD FidelityFX CAS luminance sharpening
    micro_contrast: float = 0.12      # 0..0.4 mid-tone clarity boost
    vibrance: float = 0.15            # -0.30..+0.45 saturation-aware color restore
    crf: int = 18                     # H.264 output quality (18=high, 21=balanced)
    export_compare: bool = False      # also write side-by-side Before/After comparison
    # Optional normalized 4-corner perspective quad [(x0,y0),(x1,y1),(x2,y2),(x3,y3)] in TL,TR,BR,BL order
    rectify_corners: Optional[list[list[float]]] = None

    @classmethod
    def from_dict(cls, data: dict) -> "ProcessConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, dict] = {
    "screen_hd": {
        "name": "录屏高清质感",
        "subtitle": "v8.2 防爆主力 + 原图 1.0× + 通透锐化",
        "model_mode": "v82_softknee",
        "scale": 1.0,
        "tone_anchor": 0.20,
        "temporal_ema": 0.22,
        "chroma_clean": 0.25,
        "finish_enabled": True,
        "look_filter": "none",
        "exposure": 0.0,
        "contrast": 0.0,
        "warmth": 0.0,
        "dehaze": 0.45,
        "sharpness": 0.45,
        "micro_contrast": 0.12,
        "vibrance": 0.15,
    },
    "wide_moire": {
        "name": "宽纹强力清理",
        "subtitle": "降采样大感受野清理超粗像素格/彩虹纹",
        "model_mode": "v82_softknee",
        "scale": 0.65,
        "tone_anchor": 0.20,
        "temporal_ema": 0.25,
        "chroma_clean": 0.55,
        "finish_enabled": True,
        "look_filter": "none",
        "exposure": 0.0,
        "contrast": 0.0,
        "warmth": 0.0,
        "dehaze": 0.50,
        "sharpness": 0.55,
        "micro_contrast": 0.14,
        "vibrance": 0.18,
    },
    "pure_research": {
        "name": "原色纯去纹",
        "subtitle": "v8.2 防爆原图 1.0× 零后期直出（可切原版/v4）",
        "model_mode": "v82_softknee",
        "scale": 1.0,
        "tone_anchor": 0.0,
        "temporal_ema": 0.0,
        "chroma_clean": 0.0,
        "finish_enabled": False,
        "look_filter": "none",
        "exposure": 0.0,
        "contrast": 0.0,
        "warmth": 0.0,
        "dehaze": 0.0,
        "sharpness": 0.0,
        "micro_contrast": 0.0,
        "vibrance": 0.0,
    },
}


def get_app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def find_model_paths() -> dict[str, Path]:
    """Discover available ONNX models mapped by engine mode (`v82_softknee`, `v82_orig`, `v4_faithful`)."""
    root = get_app_root()
    search_dirs = [
        root / "models",
        root / "_internal" / "models",
        root.parent / "outputs" / "deploy",
    ]
    found: dict[str, Path] = {}
    spec = {
        "v82_softknee": ["pmrnet_v82_softknee_ep100_fp16.onnx"],
        "v82_orig": ["pmrnet_v82_ep100_fp16.onnx"],
        "v4_faithful": ["id_pmrnet_fp16.onnx"],
        "v3_vivid": ["pmrnet_v3_fp16.onnx", "esdnet_fp16.onnx", "esdnet_base.onnx"],
    }
    for mode, names in spec.items():
        for d in search_dirs:
            for nm in names:
                p = d / nm
                if p.is_file():
                    found[mode] = p
                    break
            if mode in found:
                break
    if not found:
        raise FileNotFoundError(
            "未找到 ONNX 模型文件（models/pmrnet_v82_softknee_ep100_fp16.onnx 或备用权重）。请确认程序目录完整。"
        )
    return found


def find_model_path() -> Path:
    models = find_model_paths()
    for pref in ("v82_softknee", "v82_orig", "v4_faithful", "v3_vivid"):
        if pref in models:
            return models[pref]
    return next(iter(models.values()))


def find_ffmpeg_exe() -> str:
    root = get_app_root()
    for cand in [
        root / "bin" / "ffmpeg.exe",
        root / "_internal" / "bin" / "ffmpeg.exe",
        root / "ffmpeg.exe",
    ]:
        if cand.is_file():
            return str(cand)
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:
        pass
    which = shutil.which("ffmpeg")
    if which:
        return which
    raise FileNotFoundError("未找到 FFmpeg 可执行文件。")


def _subprocess_no_window_kwargs() -> dict:
    if os.name == "nt":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        return {"startupinfo": si, "creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


def probe_nvenc_available(ffmpeg_exe: str) -> bool:
    """Check if hardware h264_nvenc encoding actually works on this machine."""
    try:
        cmd = [
            ffmpeg_exe,
            "-hide_banner",
            "-loglevel", "error",
            "-f", "lavfi",
            "-i", "color=c=black:s=256x256:d=0.1",
            "-c:v", "h264_nvenc",
            "-f", "null",
            "-",
        ]
        res = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=6,
            **_subprocess_no_window_kwargs(),
        )
        return res.returncode == 0
    except Exception:
        return False


def probe_video_info(video_path: Path) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频文件：{video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    duration = frames / fps if frames > 0 and fps > 0 else 0.0
    return {
        "kind": "video",
        "path": str(video_path),
        "name": video_path.name,
        "width": w,
        "height": h,
        "fps": round(fps, 3),
        "frames": frames,
        "duration": round(duration, 2),
        "size_mb": round(video_path.stat().st_size / (1024 ** 2), 2),
    }


def probe_media_info(media_path: Path) -> dict:
    ext = media_path.suffix.lower()
    if ext in VIDEO_EXTS:
        return probe_video_info(media_path)
    if ext in IMAGE_EXTS:
        with Image.open(media_path) as im:
            im = ImageOps.exif_transpose(im)
            w, h = im.size
        return {
            "kind": "image",
            "path": str(media_path),
            "name": media_path.name,
            "width": w,
            "height": h,
            "fps": 0.0,
            "frames": 1,
            "duration": 0.0,
            "size_mb": round(media_path.stat().st_size / (1024 ** 2), 2),
        }
    raise ValueError(f"不支持的文件格式：{ext}")


def read_video_frame_rgb(video_path: Path, frame_idx: int = 0) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法读取视频：{video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target = max(0, min(frame_idx, max(0, total - 1)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
    ok, bgr = cap.read()
    cap.release()
    if not ok or bgr is None:
        raise RuntimeError(f"无法读取第 {target} 帧。")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_image_rgb(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def apply_perspective_rectify(img_rgb: np.ndarray, corners_norm: Optional[list[list[float]]]) -> np.ndarray:
    """Warp a user-selected 4-corner monitor quad into a clean rectangular frame."""
    if not corners_norm or len(corners_norm) != 4:
        return img_rgb
    h, w = img_rgb.shape[:2]
    src = np.array([[float(c[0]) * w, float(c[1]) * h] for c in corners_norm], dtype=np.float32)
    dst = np.array([[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img_rgb, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


_CAS_CROSS_K = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
_CAS_NEIGHBORS_K = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float32)


def tone_anchor_fast(x_f32: np.ndarray, y_f32: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 1e-4:
        return y_f32
    h, w = x_f32.shape[:2]
    dw, dh = max(32, w // 16), max(32, h // 16)
    diff_small = cv2.resize(x_f32, (dw, dh), interpolation=cv2.INTER_AREA) - cv2.resize(y_f32, (dw, dh), interpolation=cv2.INTER_AREA)
    diff_blur = cv2.GaussianBlur(diff_small, (0, 0), 5.5)
    diff_up = cv2.resize(diff_blur, (w, h), interpolation=cv2.INTER_LINEAR)
    out = cv2.addWeighted(y_f32, 1.0, diff_up, float(strength), 0.0)
    return np.clip(out, 0.0, 1.0, out=out)


def fidelityfx_cas_luma(y_ch: np.ndarray, sharpness: float) -> np.ndarray:
    """AMD FidelityFX Contrast Adaptive Sharpening on luminance Y [0..1] (OpenCV SIMD accelerated)."""
    if sharpness <= 1e-4:
        return y_ch
    mn = cv2.erode(y_ch, _CAS_CROSS_K, borderType=cv2.BORDER_REPLICATE)
    mx = cv2.dilate(y_ch, _CAS_CROSS_K, borderType=cv2.BORDER_REPLICATE)
    neigh_sum = cv2.filter2D(y_ch, -1, _CAS_NEIGHBORS_K, borderType=cv2.BORDER_REPLICATE)
    dist = np.minimum(mn, 1.0 - mx)
    np.maximum(mx, 1e-4, out=mx)
    amp = np.sqrt(np.clip(dist / mx, 0.0, 1.0))
    peak = -1.0 / (8.0 - 3.0 * float(np.clip(sharpness, 0.0, 1.0)))
    w = amp * peak
    out = (y_ch + w * neigh_sum) / (1.0 + 4.0 * w)
    return np.clip(out, 0.0, 1.0, out=out)


class TemporalState:
    """Holds lightweight temporal states for flicker-free video processing."""

    def __init__(self):
        self.prev_in: Optional[np.ndarray] = None
        self.prev_out: Optional[np.ndarray] = None
        self.smooth_p_lo: Optional[float] = None
        self.smooth_p_hi: Optional[float] = None

    def reset(self):
        self.prev_in = None
        self.prev_out = None
        self.smooth_p_lo = None
        self.smooth_p_hi = None


def apply_screen_capture_finish(
    y_f32: np.ndarray,
    cfg: ProcessConfig,
    state: Optional[TemporalState] = None,
) -> np.ndarray:
    """Fast (<12 ms @ 1080p) Screen-Capture Finish & Manual Color Grading."""
    need_chroma = cfg.chroma_clean > 1e-4
    need_finish = cfg.finish_enabled and (
        cfg.dehaze > 1e-4
        or cfg.micro_contrast > 1e-4
        or cfg.sharpness > 1e-4
        or abs(cfg.vibrance) > 1e-4
        or abs(cfg.exposure) > 1e-4
        or abs(cfg.contrast) > 1e-4
        or abs(cfg.warmth) > 1e-4
    )
    if not need_chroma and not need_finish:
        return y_f32

    ycrcb = cv2.cvtColor(y_f32, cv2.COLOR_RGB2YCrCb)
    Y, Cr, Cb = cv2.split(ycrcb)
    h, w = Y.shape

    # 1. Chroma-Only Residual Moiré Cleanup (fast uint8 bilateral on quarter-res chroma)
    if need_chroma:
        qw, qh = max(32, w // 4), max(32, h // 4)
        cr_q = cv2.convertScaleAbs(cv2.resize(Cr, (qw, qh), interpolation=cv2.INTER_AREA), alpha=255.0)
        cb_q = cv2.convertScaleAbs(cv2.resize(Cb, (qw, qh), interpolation=cv2.INTER_AREA), alpha=255.0)
        sig_c = 14.0 + 18.0 * cfg.chroma_clean
        sig_s = 6.0 + 8.0 * cfg.chroma_clean
        cr_f = cv2.bilateralFilter(cr_q, d=7, sigmaColor=sig_c, sigmaSpace=sig_s).astype(np.float32) * (1.0 / 255.0)
        cb_f = cv2.bilateralFilter(cb_q, d=7, sigmaColor=sig_c, sigmaSpace=sig_s).astype(np.float32) * (1.0 / 255.0)
        cr_up = cv2.resize(cr_f, (w, h), interpolation=cv2.INTER_LINEAR)
        cb_up = cv2.resize(cb_f, (w, h), interpolation=cv2.INTER_LINEAR)
        Cr = cv2.addWeighted(Cr, 1.0 - cfg.chroma_clean, cr_up, cfg.chroma_clean, 0.0)
        Cb = cv2.addWeighted(Cb, 1.0 - cfg.chroma_clean, cb_up, cfg.chroma_clean, 0.0)

    if cfg.finish_enabled:
        # 2. Screen Veiling-Glare Removal (fast 8x-downsampled inner percentile + temporal smoothing)
        if cfg.dehaze > 1e-4:
            sw, sh = max(32, w // 8), max(32, h // 8)
            y_small = cv2.resize(Y, (sw, sh), interpolation=cv2.INTER_AREA)
            inner = y_small[int(sh * 0.10):max(1, int(sh * 0.90)), int(sw * 0.10):max(1, int(sw * 0.90))]
            p_lo, p_hi = np.percentile(inner, [2.0, 99.5])
            p_lo, p_hi = float(p_lo), float(p_hi)
            if state is not None:
                if state.smooth_p_lo is None:
                    state.smooth_p_lo, state.smooth_p_hi = p_lo, p_hi
                else:
                    state.smooth_p_lo = 0.92 * state.smooth_p_lo + 0.08 * p_lo
                    state.smooth_p_hi = 0.92 * state.smooth_p_hi + 0.08 * p_hi
                p_lo, p_hi = state.smooth_p_lo, state.smooth_p_hi

            black_shift = min(max(p_lo - 0.015, 0.0), 0.18) * cfg.dehaze
            white_scale = max(p_hi - black_shift, 0.62)
            Y = np.clip((Y - black_shift) / white_scale, 0.0, 1.0)
            Y = np.clip(Y + (0.12 * cfg.dehaze) * Y * (1.0 - Y) * (2.0 * Y - 1.0), 0.0, 1.0)

        # 2b. Manual Global Exposure, Contrast, and White-Balance Warmth (100% spatially uniform!)
        if abs(cfg.exposure) > 1e-4:
            ev_gain = float(2.0 ** np.clip(cfg.exposure, -0.8, 0.8))
            Y = np.clip(Y * ev_gain, 0.0, 1.0)
        if abs(cfg.contrast) > 1e-4:
            c_gain = 1.0 + float(np.clip(cfg.contrast, -0.5, 0.6))
            Y = np.clip((Y - 0.5) * c_gain + 0.5, 0.0, 1.0)
        if abs(cfg.warmth) > 1e-4:
            w_shift = float(np.clip(cfg.warmth, -0.35, 0.35)) * 0.08
            Cr = np.clip(Cr + w_shift, 0.0, 1.0)
            Cb = np.clip(Cb - w_shift, 0.0, 1.0)

        # 3. Local Micro-Contrast / Clarity (mid-tone weighted)
        if cfg.micro_contrast > 1e-4:
            lw, lh = max(32, w // 4), max(32, h // 4)
            low = cv2.resize(
                cv2.GaussianBlur(cv2.resize(Y, (lw, lh), interpolation=cv2.INTER_AREA), (0, 0), 4.0),
                (w, h),
                interpolation=cv2.INTER_LINEAR,
            )
            mid_w = 4.0 * Y * (1.0 - Y)
            Y = np.clip(Y + cfg.micro_contrast * mid_w * (Y - low), 0.0, 1.0)

        # 4. AMD FidelityFX CAS Luminance Sharpening
        if cfg.sharpness > 1e-4:
            Y = fidelityfx_cas_luma(Y, cfg.sharpness)

        # 5. Subtle HDMI Vibrance (also supports negative desaturation for clean B&W-like docs)
        if abs(cfg.vibrance) > 1e-4:
            cr_c = Cr - 0.5
            cb_c = Cb - 0.5
            sat = np.sqrt(cr_c * cr_c + cb_c * cb_c) * 2.0
            gain = np.clip(1.0 + cfg.vibrance * np.clip(1.0 - sat, 0.20, 1.0), 0.0, 1.8)
            Cr = np.clip(0.5 + cr_c * gain, 0.0, 1.0)
            Cb = np.clip(0.5 + cb_c * gain, 0.0, 1.0)

    out = cv2.cvtColor(cv2.merge([Y, Cr, Cb]), cv2.COLOR_YCrCb2RGB)
    return np.clip(out, 0.0, 1.0, out=out)


class PMREngine:
    """Thread-safe wrapper around ONNX Runtime DirectML/CPU supporting dual Ep100 v8.2 + v4 models."""

    def __init__(self, model_path: Optional[Path] = None):
        if model_path is not None:
            self.model_paths = {"v82_softknee": Path(model_path)}
        else:
            self.model_paths = find_model_paths()

        avail = ort.get_available_providers()
        self._providers = ["DmlExecutionProvider", "CPUExecutionProvider"] if "DmlExecutionProvider" in avail else ["CPUExecutionProvider"]
        self._sessions: dict[str, tuple[ort.InferenceSession, str, str, bool]] = {}

        default_mode = self._resolve_mode("v82_softknee")
        self.active_mode = default_mode
        sess, _, _, is_fp16 = self._get_session(default_mode)
        self.model_path = self.model_paths[default_mode]
        self.using_gpu = "DmlExecutionProvider" in sess.get_providers()
        self.is_fp16 = is_fp16

        self.ffmpeg_exe = find_ffmpeg_exe()
        self.has_nvenc = probe_nvenc_available(self.ffmpeg_exe)

    def _resolve_mode(self, mode: str) -> str:
        if mode in self.model_paths:
            return mode
        for pref in ("v82_softknee", "v82_orig", "v4_faithful", "v3_vivid"):
            if pref in self.model_paths:
                return pref
        return next(iter(self.model_paths))

    def _get_session(self, mode: str) -> tuple[ort.InferenceSession, str, str, bool]:
        m = self._resolve_mode(mode)
        if m not in self._sessions:
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            so.log_severity_level = 3
            sess = ort.InferenceSession(str(self.model_paths[m]), sess_options=so, providers=self._providers)
            in_info = sess.get_inputs()[0]
            out_name = sess.get_outputs()[0].name
            is_fp16 = "float16" in in_info.type.lower()
            self._sessions[m] = (sess, in_info.name, out_name, is_fp16)
        self.active_mode = m
        self.model_path = self.model_paths[m]
        return self._sessions[m]

    def device_summary(self) -> dict:
        return {
            "backend": "DirectML GPU (DX12)" if self.using_gpu else "CPU",
            "precision": "FP16" if self.is_fp16 else "FP32",
            "encoder": "NVENC H.264" if self.has_nvenc else "x264",
            "model": self.model_path.name,
            "available_modes": list(self.model_paths.keys()),
        }

    def _run_patch(self, patch_u8: np.ndarray, mode: str) -> np.ndarray:
        sess, in_name, out_name, is_fp16 = self._get_session(mode)
        ph_in, pw_in = patch_u8.shape[:2]
        # Pad to mult-32 and >= 256px (guarantees COLA-LSAN H/32 reflect pad never fails on tiny crops)
        target_h = max(256, ((ph_in + 31) // 32) * 32)
        target_w = max(256, ((pw_in + 31) // 32) * 32)
        pad_h = target_h - ph_in
        pad_w = target_w - pw_in
        if pad_h or pad_w:
            border = cv2.BORDER_REFLECT_101 if (pad_h < ph_in and pad_w < pw_in) else cv2.BORDER_REPLICATE
            work_pad = cv2.copyMakeBorder(patch_u8, 0, pad_h, 0, pad_w, border)
        else:
            work_pad = patch_u8
        dtype = np.float16 if is_fp16 else np.float32
        x = (work_pad.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...].astype(dtype)
        y = sess.run([out_name], {in_name: x})[0]
        return np.clip(y[0, :, :ph_in, :pw_in].astype(np.float32).transpose(1, 2, 0), 0.0, 1.0)

    def _run_tiled(self, work_u8: np.ndarray, mode: str, tile: int = 2048, overlap: int = 128) -> np.ndarray:
        """Lossless overlapped tiling for ultra-high-res (>2560px, e.g. 18MP/24MP) photos without downscaling."""
        h, w = work_u8.shape[:2]
        stride = tile - overlap
        ys = list(range(0, max(1, h - tile + 1), stride))
        if ys[-1] + tile < h:
            ys.append(max(0, h - tile))
        xs = list(range(0, max(1, w - tile + 1), stride))
        if xs[-1] + tile < w:
            xs.append(max(0, w - tile))

        acc = np.zeros((h, w, 3), dtype=np.float32)
        wsum = np.zeros((h, w, 1), dtype=np.float32)
        for y0 in ys:
            y1 = min(h, y0 + tile)
            th = y1 - y0
            wy = np.ones(th, dtype=np.float32)
            if y0 > 0:
                ramp = min(overlap, th)
                wy[:ramp] = np.linspace(0.0, 1.0, ramp, dtype=np.float32)
            if y1 < h:
                ramp = min(overlap, th)
                wy[-ramp:] = np.minimum(wy[-ramp:], np.linspace(1.0, 0.0, ramp, dtype=np.float32))
            for x0 in xs:
                x1 = min(w, x0 + tile)
                tw = x1 - x0
                wx = np.ones(tw, dtype=np.float32)
                if x0 > 0:
                    ramp = min(overlap, tw)
                    wx[:ramp] = np.linspace(0.0, 1.0, ramp, dtype=np.float32)
                if x1 < w:
                    ramp = min(overlap, tw)
                    wx[-ramp:] = np.minimum(wx[-ramp:], np.linspace(1.0, 0.0, ramp, dtype=np.float32))
                w2d = (wy[:, None] * wx[None, :])[:, :, None] + 1e-4
                out_tile = self._run_patch(work_u8[y0:y1, x0:x1], mode)
                acc[y0:y1, x0:x1] += out_tile * w2d
                wsum[y0:y1, x0:x1] += w2d
        return np.clip(acc / wsum, 0.0, 1.0)

    def infer_neural(self, img_rgb_u8: np.ndarray, scale: float = 1.0, model_mode: str = "v82_softknee") -> np.ndarray:
        """Run selected ONNX model at the exact user-requested scale (1.0 = native uncompressed resolution)."""
        h, w = img_rgb_u8.shape[:2]
        eff_scale = float(np.clip(scale, 0.45, 1.0))

        if eff_scale < 0.999:
            sw = max(64, int(round(w * eff_scale)))
            sh = max(64, int(round(h * eff_scale)))
            work = cv2.resize(img_rgb_u8, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            work = img_rgb_u8
            sh, sw = h, w

        # Preserve 100% native pixels on 18MP/24MP photos via lossless overlapped tiling (safe on 6-8 GB GPUs)
        if max(sh, sw) > 2560:
            y_f32 = self._run_tiled(work, model_mode, tile=2048, overlap=128)
        else:
            y_f32 = self._run_patch(work, model_mode)

        if eff_scale < 0.999:
            y_f32 = cv2.resize(y_f32, (w, h), interpolation=cv2.INTER_LINEAR)
            np.clip(y_f32, 0.0, 1.0, out=y_f32)
        return y_f32

    def process_frame(
        self,
        raw_rgb_u8: np.ndarray,
        cfg: ProcessConfig,
        state: Optional[TemporalState] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Process one RGB uint8 frame. Returns (aligned_before_u8, restored_after_u8)."""
        work_before = apply_perspective_rectify(raw_rgb_u8, cfg.rectify_corners)
        x_f32 = work_before.astype(np.float32) / 255.0

        y_f32 = self.infer_neural(work_before, scale=cfg.scale, model_mode=cfg.model_mode)
        y_f32 = tone_anchor_fast(x_f32, y_f32, cfg.tone_anchor)

        # Motion-gated temporal residual stabilization for videos
        if state is not None and cfg.temporal_ema > 1e-4 and state.prev_out is not None and state.prev_in is not None:
            if state.prev_in.shape == x_f32.shape:
                motion = np.abs(x_f32 - state.prev_in).mean(axis=2, keepdims=True)
                static_mask = np.clip(1.0 - motion / 0.06, 0.0, 1.0)
                alpha = cfg.temporal_ema * static_mask
                y_f32 = np.clip((1.0 - alpha) * y_f32 + alpha * state.prev_out, 0.0, 1.0)

        if state is not None:
            state.prev_in = x_f32
            state.prev_out = y_f32

        y_final = apply_screen_capture_finish(y_f32, cfg, state=state)
        out_u8 = cv2.convertScaleAbs(y_final, alpha=255.0)
        return work_before, out_u8

    def process_image_file(self, input_path: Path, output_path: Path, cfg: ProcessConfig) -> dict:
        t0 = time.perf_counter()
        raw = read_image_rgb(input_path)
        before_u8, after_u8 = self.process_frame(raw, cfg, state=None)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(after_u8).save(output_path, quality=96)

        compare_path = None
        if cfg.export_compare:
            compare_path = output_path.with_name(f"{output_path.stem}_compare{output_path.suffix}")
            sbs = np.concatenate([before_u8, after_u8], axis=1)
            Image.fromarray(sbs).save(compare_path, quality=94)

        wall_s = time.perf_counter() - t0
        return {
            "output_path": str(output_path),
            "compare_path": str(compare_path) if compare_path else None,
            "frames": 1,
            "wall_s": round(wall_s, 2),
            "fps": round(1.0 / max(wall_s, 1e-6), 2),
            "size_mb": round(output_path.stat().st_size / (1024 ** 2), 2),
        }

    def _open_ffmpeg_writer(self, out_path: Path, src_video: Path, width: int, height: int, fps: float, crf: int):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if self.has_nvenc:
            vcodec_args = ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", str(max(16, crf + 1)), "-b:v", "0"]
        else:
            vcodec_args = ["-c:v", "libx264", "-preset", "fast", "-crf", str(crf)]

        cmd = [
            self.ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}",
            "-r", f"{fps:.6f}",
            "-i", "-",
            "-i", str(src_video),
            "-map", "0:v:0",
            "-map", "1:a?",
            *vcodec_args,
            "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            "-shortest",
            "-movflags", "+faststart",
            str(out_path),
        ]
        return subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            **_subprocess_no_window_kwargs(),
        )

    def process_video_file(
        self,
        input_path: Path,
        output_path: Path,
        cfg: ProcessConfig,
        on_progress: Optional[Callable[[int, int, float, float], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> dict:
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频：{input_path}")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Ensure even dims for H.264 yuv420p
        out_w = w - (w % 2)
        out_h = h - (h % 2)
        out_proc = self._open_ffmpeg_writer(output_path, input_path, out_w, out_h, fps, cfg.crf)

        cmp_proc = None
        compare_path = None
        cmp_hw, cmp_hh = 0, 0
        if cfg.export_compare:
            compare_path = output_path.with_name(f"{output_path.stem}_compare{output_path.suffix}")
            cmp_hw = min(1280, out_w)
            cmp_hh = int(round(out_h * cmp_hw / out_w))
            cmp_hw -= cmp_hw % 2
            cmp_hh -= cmp_hh % 2
            cmp_proc = self._open_ffmpeg_writer(compare_path, input_path, cmp_hw * 2, cmp_hh, fps, cfg.crf)

        state = TemporalState()
        t_start = time.perf_counter()
        idx = 0
        cancelled = False

        try:
            while True:
                if cancel_check and cancel_check():
                    cancelled = True
                    break
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if out_w != w or out_h != h:
                    rgb = rgb[:out_h, :out_w]

                before_u8, after_u8 = self.process_frame(rgb, cfg, state=state)
                out_proc.stdin.write(after_u8.tobytes())

                if cmp_proc is not None:
                    b_half = cv2.resize(before_u8, (cmp_hw, cmp_hh), interpolation=cv2.INTER_AREA)
                    a_half = cv2.resize(after_u8, (cmp_hw, cmp_hh), interpolation=cv2.INTER_AREA)
                    cv2.putText(b_half, "Before", (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(b_half, "Before", (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(a_half, "PMR Studio", (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(a_half, "PMR Studio", (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
                    sbs = np.concatenate([b_half, a_half], axis=1)
                    cmp_proc.stdin.write(sbs.tobytes())

                idx += 1
                if on_progress and (idx == 1 or idx % 3 == 0 or idx == total):
                    elapsed = max(time.perf_counter() - t_start, 1e-4)
                    cur_fps = idx / elapsed
                    eta = max(0.0, (total - idx) / max(cur_fps, 1e-4)) if total > 0 else 0.0
                    on_progress(idx, max(total, idx), cur_fps, eta)
        finally:
            cap.release()
            for proc in (out_proc, cmp_proc):
                if proc is not None:
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass
                    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                    rc = proc.wait()
                    if rc != 0 and not cancelled:
                        raise RuntimeError(f"FFmpeg 编码失败：{err[-500:]}")

        if cancelled:
            for p in (output_path, compare_path):
                if p and p.exists():
                    try:
                        p.unlink()
                    except Exception:
                        pass
            return {"cancelled": True}

        wall_s = time.perf_counter() - t_start
        return {
            "cancelled": False,
            "output_path": str(output_path),
            "compare_path": str(compare_path) if compare_path else None,
            "frames": idx,
            "wall_s": round(wall_s, 2),
            "fps": round(idx / max(wall_s, 1e-6), 2),
            "size_mb": round(output_path.stat().st_size / (1024 ** 2), 2),
        }
