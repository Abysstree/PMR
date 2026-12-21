"""PMR Studio — Minimalist Windows Desktop Application (pywebview + DirectML ONNX).

Double-click PMRStudio.exe to launch a native Edge WebView2 window with:
- Drag-and-drop or native file picker for Videos (MP4/MOV/MKV/AVI) and Photos (JPG/PNG/WEBP)
- Interactive real-time Before/After split slider with timeline scrubbing & 1:1 zoom
- Optional 4-corner Perspective Screen Rectification to eliminate monitor bezels
- 3 curated presets (Screen-Capture HD / Wide Moiré / Pure Research) + fine controls
- Background NVENC / x264 export with real-time FPS, ETA, cancel, and one-click folder reveal
"""

from __future__ import annotations

import base64
import io
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import webview
from PIL import Image

from engine import (
    IMAGE_EXTS,
    PRESETS,
    VIDEO_EXTS,
    PMREngine,
    ProcessConfig,
    get_app_root,
    probe_media_info,
    read_image_rgb,
    read_video_frame_rgb,
)


def encode_rgb_jpeg_b64(rgb_u8: np.ndarray, max_edge: int = 1600, quality: int = 90) -> str:
    h, w = rgb_u8.shape[:2]
    if max(h, w) > max_edge:
        scale = max_edge / max(h, w)
        rgb_u8 = cv2.resize(rgb_u8, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    buf = io.BytesIO()
    Image.fromarray(rgb_u8).save(buf, format="JPEG", quality=quality, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class PMRStudioAPI:
    """Exposed to the frontend UI via window.pywebview.api.*."""

    def __init__(self):
        self._window: Optional[webview.Window] = None
        self._engine: Optional[PMREngine] = None
        self._engine_err: Optional[str] = None
        self._engine_lock = threading.Lock()

        self._media_info: Optional[dict] = None
        self._cached_frame_idx: int = -1
        self._cached_raw_rgb: Optional[np.ndarray] = None

        self._export_lock = threading.Lock()
        self._export_state: dict[str, Any] = {
            "running": False,
            "done": False,
            "cancelled": False,
            "error": None,
            "current": 0,
            "total": 0,
            "percent": 0.0,
            "fps": 0.0,
            "eta_s": 0.0,
            "result": None,
        }
        self._cancel_event = threading.Event()

        # Warm up DirectML engine in background immediately at app launch so startup feels instant
        threading.Thread(target=self._ensure_engine, daemon=True).start()

    def attach_window(self, window: webview.Window):
        self._window = window

    def _ensure_engine(self) -> PMREngine:
        with self._engine_lock:
            if self._engine is not None:
                return self._engine
            try:
                self._engine = PMREngine()
                self._engine_err = None
                return self._engine
            except Exception as exc:
                self._engine_err = str(exc)
                raise

    # ---- App bootstrap & status ----
    def get_init_state(self) -> dict:
        device = None
        ready = False
        err = self._engine_err
        if self._engine is not None:
            ready = True
            device = self._engine.device_summary()
        return {
            "ready": ready,
            "error": err,
            "device": device,
            "presets": PRESETS,
            "default_config": ProcessConfig().to_dict(),
        }

    # ---- File selection & loading ----
    def open_file_dialog(self) -> dict:
        if self._window is None:
            return {"ok": False, "error": "窗口未就绪"}
        file_types = (
            "视频与图片 (*.mp4;*.mov;*.mkv;*.avi;*.webm;*.jpg;*.jpeg;*.png;*.webp)",
            "视频文件 (*.mp4;*.mov;*.mkv;*.avi;*.webm;*.m4v)",
            "图片文件 (*.jpg;*.jpeg;*.png;*.webp;*.bmp)",
            "所有文件 (*.*)",
        )
        dialog_type = getattr(webview, "FileDialog", None)
        mode = dialog_type.OPEN if dialog_type is not None else webview.OPEN_DIALOG
        selected = self._window.create_file_dialog(mode, allow_multiple=False, file_types=file_types)
        if not selected:
            return {"ok": False, "cancelled": True}
        path = selected[0] if isinstance(selected, (list, tuple)) else str(selected)
        return self.load_media(path)

    def load_media(self, file_path: str) -> dict:
        try:
            p = Path(file_path).resolve()
            if not p.is_file():
                return {"ok": False, "error": f"文件不存在：{p}"}
            ext = p.suffix.lower()
            if ext not in VIDEO_EXTS and ext not in IMAGE_EXTS:
                return {"ok": False, "error": f"不支持的格式 {ext}（支持 MP4/MOV/MKV/AVI/JPG/PNG/WEBP）"}
            info = probe_media_info(p)
            self._media_info = info
            self._cached_frame_idx = -1
            self._cached_raw_rgb = None
            return {"ok": True, "media": info}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _get_raw_frame(self, frame_idx: int) -> np.ndarray:
        if self._media_info is None:
            raise RuntimeError("请先导入视频或图片")
        p = Path(self._media_info["path"])
        if self._media_info["kind"] == "image":
            if self._cached_raw_rgb is None:
                self._cached_raw_rgb = read_image_rgb(p)
                self._cached_frame_idx = 0
            return self._cached_raw_rgb
        target = max(0, min(int(frame_idx), max(0, self._media_info["frames"] - 1)))
        if self._cached_raw_rgb is None or self._cached_frame_idx != target:
            self._cached_raw_rgb = read_video_frame_rgb(p, target)
            self._cached_frame_idx = target
        return self._cached_raw_rgb

    def get_raw_frame_preview(self, frame_idx: int = 0) -> dict:
        """Return un-rectified raw frame for 4-corner perspective selection."""
        try:
            raw = self._get_raw_frame(frame_idx)
            return {
                "ok": True,
                "frame_idx": self._cached_frame_idx,
                "raw_b64": encode_rgb_jpeg_b64(raw, max_edge=1600, quality=88),
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def render_preview(self, frame_idx: int, config_dict: dict) -> dict:
        """Process one frame and return Before & After base64 JPEGs + inference ms."""
        try:
            engine = self._ensure_engine()
            raw = self._get_raw_frame(frame_idx)
            cfg = ProcessConfig.from_dict(config_dict or {})
            t0 = time.perf_counter()
            before_u8, after_u8 = engine.process_frame(raw, cfg, state=None)
            ms = (time.perf_counter() - t0) * 1000.0
            return {
                "ok": True,
                "frame_idx": self._cached_frame_idx,
                "ms": round(ms, 1),
                "before_b64": encode_rgb_jpeg_b64(before_u8, max_edge=1600, quality=92),
                "after_b64": encode_rgb_jpeg_b64(after_u8, max_edge=1600, quality=92),
                "device": engine.device_summary(),
            }
        except Exception as exc:
            traceback.print_exc()
            return {"ok": False, "error": str(exc)}

    # ---- Export pipeline ----
    def start_export(self, config_dict: dict) -> dict:
        if self._media_info is None:
            return {"ok": False, "error": "请先导入视频或图片"}
        with self._export_lock:
            if self._export_state["running"]:
                return {"ok": False, "error": "已有导出任务正在运行"}

        src = Path(self._media_info["path"])
        cfg = ProcessConfig.from_dict(config_dict or {})
        out_dir = src.parent / "PMR_Output"
        out_dir.mkdir(parents=True, exist_ok=True)
        suffix_tag = cfg.preset if cfg.preset in PRESETS else "custom"
        ext = ".mp4" if self._media_info["kind"] == "video" else (".png" if src.suffix.lower() == ".png" else ".jpg")
        out_path = out_dir / f"{src.stem}_{suffix_tag}{ext}"
        # Avoid silent overwrite if user exports multiple times with same preset
        counter = 1
        while out_path.exists():
            out_path = out_dir / f"{src.stem}_{suffix_tag}_{counter}{ext}"
            counter += 1

        self._cancel_event.clear()
        with self._export_lock:
            self._export_state = {
                "running": True,
                "done": False,
                "cancelled": False,
                "error": None,
                "current": 0,
                "total": self._media_info["frames"],
                "percent": 0.0,
                "fps": 0.0,
                "eta_s": 0.0,
                "result": None,
            }

        def worker():
            try:
                engine = self._ensure_engine()
                if self._media_info["kind"] == "image":
                    res = engine.process_image_file(src, out_path, cfg)
                    with self._export_lock:
                        self._export_state.update(
                            running=False,
                            done=True,
                            current=1,
                            total=1,
                            percent=100.0,
                            fps=res["fps"],
                            eta_s=0.0,
                            result=res,
                        )
                else:
                    def on_prog(cur: int, tot: int, fps: float, eta: float):
                        with self._export_lock:
                            self._export_state.update(
                                current=cur,
                                total=tot,
                                percent=round(min(99.9, (cur / max(tot, 1)) * 100.0), 1),
                                fps=round(fps, 1),
                                eta_s=round(eta, 1),
                            )

                    res = engine.process_video_file(
                        src,
                        out_path,
                        cfg,
                        on_progress=on_prog,
                        cancel_check=self._cancel_event.is_set,
                    )
                    with self._export_lock:
                        if res.get("cancelled"):
                            self._export_state.update(running=False, done=False, cancelled=True)
                        else:
                            self._export_state.update(
                                running=False,
                                done=True,
                                current=res["frames"],
                                total=res["frames"],
                                percent=100.0,
                                fps=res["fps"],
                                eta_s=0.0,
                                result=res,
                            )
            except Exception as exc:
                traceback.print_exc()
                with self._export_lock:
                    self._export_state.update(running=False, done=False, error=str(exc))

        threading.Thread(target=worker, daemon=True).start()
        return {"ok": True, "output_path": str(out_path)}

    def get_export_status(self) -> dict:
        with self._export_lock:
            return dict(self._export_state)

    def cancel_export(self) -> dict:
        self._cancel_event.set()
        return {"ok": True}

    def reveal_in_explorer(self, file_path: str) -> dict:
        try:
            p = Path(file_path)
            if os.name == "nt":
                if p.exists():
                    subprocess.Popen(["explorer", "/select,", str(p)])
                else:
                    subprocess.Popen(["explorer", str(p.parent)])
            return {"ok": True}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def open_with_default_player(self, file_path: str) -> dict:
        try:
            p = Path(file_path)
            if p.exists() and os.name == "nt":
                os.startfile(str(p))
            return {"ok": True}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}


def resolve_ui_dir() -> Path:
    root = get_app_root()
    for cand in [root / "ui", root / "_internal" / "ui", Path(__file__).resolve().parent / "ui"]:
        if (cand / "index.html").is_file():
            return cand
    raise FileNotFoundError("未找到前端界面目录 ui/index.html")


def bind_native_drag_drop(window: webview.Window, api: PMRStudioAPI):
    """Attach pywebview native file drop handler to receive true OS file paths."""
    try:
        from webview.dom import DOMEventHandler

        def on_drop(e):
            try:
                files = e.get("dataTransfer", {}).get("files", [])
                if files:
                    full_path = files[0].get("pywebviewFullPath")
                    if full_path:
                        safe = full_path.replace("\\", "\\\\").replace("'", "\\'")
                        window.evaluate_js(f"window.__pmrHandleNativeDrop && window.__pmrHandleNativeDrop('{safe}')")
            except Exception:
                pass

        window.dom.document.events.dragenter += DOMEventHandler(lambda e: None, True, True)
        window.dom.document.events.dragover += DOMEventHandler(lambda e: None, True, True)
        window.dom.document.events.drop += DOMEventHandler(on_drop, True, True)
    except Exception:
        pass


def main():
    ui_dir = resolve_ui_dir()
    api = PMRStudioAPI()
    window = webview.create_window(
        title="PMR Studio — 屏摄去摩尔纹与录屏质感修复",
        url=str(ui_dir / "index.html"),
        js_api=api,
        width=1340,
        height=840,
        min_size=(1060, 680),
        background_color="#0A0C10",
    )
    api.attach_window(window)

    def on_loaded():
        bind_native_drag_drop(window, api)
        # Optional CLI file argument (supports dragging a file onto PMRStudio.exe icon!)
        if len(sys.argv) > 1 and Path(sys.argv[1]).is_file():
            safe = str(Path(sys.argv[1]).resolve()).replace("\\", "\\\\").replace("'", "\\'")
            window.evaluate_js(f"window.__pmrHandleNativeDrop && window.__pmrHandleNativeDrop('{safe}')")

    window.events.loaded += on_loaded
    webview.start(http_server=True, debug=("--debug" in sys.argv))


if __name__ == "__main__":
    main()
