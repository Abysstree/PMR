"""PMR Studio — Frameless Atmospheric Windows Desktop App (pywebview + DirectML ONNX).

Features:
- True frameless Win11 window (native rounded corners, DWM shadow & optional Acrylic glass backdrop)
- Smooth 8-way native Win32 edge/corner resizing + custom thin-stroke window controls
- 4 selectable themes (Vinyl Dusk / Porcelain Mist / Nordic Fjord / Translucent Acrylic)
- Dynamic ambient lighting extracted from loaded video/photo frames
- Drag-and-drop or native file picker, live Before/After split preview, timeline scrub,
  4-corner perspective screen rectification, on-demand glass tuning drawer, and NVENC/x264 export
"""

from __future__ import annotations

import base64
import ctypes
from ctypes import wintypes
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

# Win32 / DWM constants for frameless rounded corners, Acrylic backdrop, and smooth native resize
WM_NCLBUTTONDOWN = 0x00A1
HT_MAP = {
    "n": 12,   # HTTOP
    "s": 15,   # HTBOTTOM
    "w": 10,   # HTLEFT
    "e": 11,   # HTRIGHT
    "nw": 13,  # HTTOPLEFT
    "ne": 14,  # HTTOPRIGHT
    "sw": 16,  # HTBOTTOMLEFT
    "se": 17,  # HTBOTTOMRIGHT
}


class MARGINS(ctypes.Structure):
    _fields_ = [
        ("cxLeftWidth", ctypes.c_int),
        ("cxRightWidth", ctypes.c_int),
        ("cyTopHeight", ctypes.c_int),
        ("cyBottomHeight", ctypes.c_int),
    ]


def _get_hwnd_from_window(window: webview.Window) -> int:
    try:
        native = getattr(window, "native", None)
        if native is not None and hasattr(native, "Handle"):
            return int(native.Handle.ToInt64())
    except Exception:
        pass
    # Fallback: locate top-level visible window belonging to current PID
    if os.name != "nt":
        return 0
    user32 = ctypes.windll.user32
    my_pid = os.getpid()
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def enum_cb(hwnd, lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == my_pid:
            rect = wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            if (rect.right - rect.left) > 300 and (rect.bottom - rect.top) > 200:
                found.append(hwnd)
        return True

    user32.EnumWindows(enum_cb, 0)
    return found[0] if found else 0


def apply_win11_frameless_chrome(hwnd: int, backdrop: str = "none", dark: bool = True):
    """Apply native Windows 11 rounded corners, shadow, and optional Acrylic translucent backdrop."""
    if os.name != "nt" or not hwnd:
        return
    try:
        dwmapi = ctypes.windll.dwmapi
        # DWMWA_USE_IMMERSIVE_DARK_MODE (20)
        dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(ctypes.c_int(1 if dark else 0)), 4)
        # DWMWA_WINDOW_CORNER_PREFERENCE (33): DWMWCP_ROUND = 2
        dwmapi.DwmSetWindowAttribute(hwnd, 33, ctypes.byref(ctypes.c_int(2)), 4)
        # Extend DWM frame so rounded corners + shadow + Acrylic composite cleanly
        margins = MARGINS(-1, -1, -1, -1) if backdrop == "acrylic" else MARGINS(1, 1, 1, 1)
        dwmapi.DwmExtendFrameIntoClientArea(hwnd, ctypes.byref(margins))
        # DWMWA_SYSTEMBACKDROP_TYPE (38): 1=None, 2=Mica, 3=Acrylic(TransientWindow), 4=Tabbed
        bd_val = 3 if backdrop == "acrylic" else 1
        dwmapi.DwmSetWindowAttribute(hwnd, 38, ctypes.byref(ctypes.c_int(bd_val)), 4)
    except Exception:
        pass


def encode_rgb_jpeg_b64(rgb_u8: np.ndarray, max_edge: int = 1600, quality: int = 90) -> str:
    h, w = rgb_u8.shape[:2]
    if max(h, w) > max_edge:
        scale = max_edge / max(h, w)
        rgb_u8 = cv2.resize(rgb_u8, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    buf = io.BytesIO()
    Image.fromarray(rgb_u8).save(buf, format="JPEG", quality=quality, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def make_ambient_backdrop_b64(rgb_u8: np.ndarray) -> str:
    """Create a tiny ultra-smooth blurred ambient backdrop JPEG (<3 KB) for NetEase-style fluid lighting."""
    small = cv2.resize(rgb_u8, (48, 28), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (0, 0), 5.0)
    buf = io.BytesIO()
    Image.fromarray(blurred).save(buf, format="JPEG", quality=75)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class PMRStudioAPI:
    """Exposed to the frontend UI via window.pywebview.api.*."""

    def __init__(self):
        self._window: Optional[webview.Window] = None
        self._hwnd: int = 0
        self._is_maximized: bool = False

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
        threading.Thread(target=self._ensure_engine, daemon=True).start()

    def attach_window(self, window: webview.Window):
        self._window = window

    def _ensure_hwnd(self) -> int:
        if not self._hwnd and self._window is not None:
            self._hwnd = _get_hwnd_from_window(self._window)
        return self._hwnd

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

    # ---- Frameless Native Window Controls ----
    def win_minimize(self) -> dict:
        if self._window:
            self._window.minimize()
        return {"ok": True}

    def win_toggle_maximize(self) -> dict:
        if self._window:
            if self._is_maximized:
                self._window.restore()
                self._is_maximized = False
            else:
                self._window.maximize()
                self._is_maximized = True
        return {"ok": True, "maximized": self._is_maximized}

    def win_close(self) -> dict:
        if self._window:
            self._window.destroy()
        return {"ok": True}

    def win_start_move(self) -> dict:
        hwnd = self._ensure_hwnd()
        if hwnd and os.name == "nt":
            try:
                user32 = ctypes.windll.user32
                user32.ReleaseCapture()
                user32.SendMessageW(hwnd, WM_NCLBUTTONDOWN, 2, 0)  # HTCAPTION
            except Exception:
                pass
        return {"ok": True}

    def win_start_resize(self, edge: str) -> dict:
        ht = HT_MAP.get(edge)
        hwnd = self._ensure_hwnd()
        if ht and hwnd and os.name == "nt" and not self._is_maximized:
            try:
                user32 = ctypes.windll.user32
                user32.ReleaseCapture()
                user32.SendMessageW(hwnd, WM_NCLBUTTONDOWN, ht, 0)
            except Exception:
                pass
        return {"ok": True}

    def set_window_theme(self, theme_id: str) -> dict:
        hwnd = self._ensure_hwnd()
        is_light = theme_id == "porcelain"
        backdrop = "acrylic" if theme_id == "acrylic" else "none"
        apply_win11_frameless_chrome(hwnd, backdrop=backdrop, dark=not is_light)
        return {"ok": True}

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
                return {"ok": False, "error": f"不支持的格式 {ext}"}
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
                "ambient_b64": make_ambient_backdrop_b64(after_u8),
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


def bind_native_drag_drop(window: webview.Window):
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


def parse_cli_args(argv: list[str]) -> tuple[Optional[str], Optional[str], bool]:
    media_arg = None
    theme_arg = None
    open_tuning = False
    i = 1
    while i < len(argv):
        tok = argv[i]
        if tok == "--theme" and i + 1 < len(argv):
            theme_arg = argv[i + 1]
            i += 2
        elif tok == "--open-tuning":
            open_tuning = True
            i += 1
        elif tok == "--debug":
            i += 1
        elif not tok.startswith("-") and Path(tok).is_file():
            media_arg = str(Path(tok).resolve())
            i += 1
        else:
            i += 1
    return media_arg, theme_arg, open_tuning


def main():
    ui_dir = resolve_ui_dir()
    media_arg, theme_arg, open_tuning = parse_cli_args(sys.argv)
    api = PMRStudioAPI()

    webview.settings["DRAG_REGION_DIRECT_TARGET_ONLY"] = True
    window = webview.create_window(
        title="PMR Studio",
        url=str(ui_dir / "index.html"),
        js_api=api,
        width=1260,
        height=790,
        min_size=(960, 620),
        frameless=True,
        easy_drag=False,
        shadow=True,
        transparent=True,
        resizable=True,
        background_color="#18171B",
    )
    api.attach_window(window)

    def on_loaded():
        hwnd = api._ensure_hwnd()
        init_theme = theme_arg or "vinyl"
        apply_win11_frameless_chrome(
            hwnd,
            backdrop="acrylic" if init_theme == "acrylic" else "none",
            dark=(init_theme != "porcelain"),
        )
        bind_native_drag_drop(window)
        if theme_arg:
            window.evaluate_js(f"window.__pmrSetTheme && window.__pmrSetTheme('{theme_arg}')")
        if media_arg:
            safe = media_arg.replace("\\", "\\\\").replace("'", "\\'")
            window.evaluate_js(f"window.__pmrHandleNativeDrop && window.__pmrHandleNativeDrop('{safe}')")
        if open_tuning:
            window.evaluate_js("window.__pmrOpenTuning && window.__pmrOpenTuning()")

    window.events.loaded += on_loaded
    webview.start(http_server=True, debug=("--debug" in sys.argv))


if __name__ == "__main__":
    main()
