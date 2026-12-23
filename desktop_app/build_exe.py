"""Build standalone Windows portable release (PMRStudio.exe) using PyInstaller.

Bundles:
- PMRStudio.exe (native Edge WebView2 GUI, zero console window)
- onnxruntime-directml (universal DX12 GPU acceleration on NVIDIA/AMD/Intel + CPU fallback)
- models/esdnet_fp16.onnx (11.5 MB lossless FP16 demoiréing network)
- bin/ffmpeg.exe (portable FFmpeg for H.264/NVENC video + audio pass-through)
- ui/ (minimalist Obsidian Studio HTML/CSS/JS frontend)
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw


def generate_app_icon(ico_path: Path):
    """Generate a crisp minimalist studio icon (.ico) matching the topbar brand mark."""
    sizes = [256, 128, 64, 48, 32, 16]
    imgs = []
    for sz in sizes:
        im = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im)
        pad = max(1, sz // 14)
        rad = max(3, sz // 4)
        dr.rounded_rectangle([pad, pad, sz - pad, sz - pad], radius=rad, fill=(16, 20, 28, 255), outline=(62, 74, 96, 255), width=max(1, sz // 32))
        # Subtle inner screen frame
        m = int(sz * 0.22)
        dr.rounded_rectangle([m, int(sz * 0.27), sz - m, int(sz * 0.73)], radius=max(2, sz // 14), outline=(228, 234, 244, 235), width=max(1, sz // 24))
        # Optical blue clarity diagonal wave / slash
        p1 = (int(sz * 0.34), int(sz * 0.62))
        p2 = (int(sz * 0.50), int(sz * 0.48))
        p3 = (int(sz * 0.66), int(sz * 0.38))
        dr.line([p1, p2, p3], fill=(91, 155, 255, 255), width=max(2, sz // 18), joint="curve")
        r_dot = max(1, sz // 16)
        dr.ellipse([p3[0] - r_dot, p3[1] - r_dot, p3[0] + r_dot, p3[1] + r_dot], fill=(139, 190, 255, 255))
        imgs.append(im)
    ico_path.parent.mkdir(parents=True, exist_ok=True)
    imgs[0].save(ico_path, format="ICO", sizes=[(s, s) for s in sizes])


def main():
    parser = argparse.ArgumentParser(description="Build standalone Windows PMRStudio.exe bundle.")
    parser.add_argument("--src-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--model", type=Path, required=True, help="Primary ONNX model path (e.g. pmrnet_v3_fp16.onnx)")
    parser.add_argument("--extra-models", type=Path, nargs="*", default=[], help="Optional extra ONNX models bundled into models/")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory (will create PMRStudio/ inside)")
    parser.add_argument("--work-dir", type=Path, default=Path.home() / ".cache" / "pmr_studio_build")
    args = parser.parse_args()

    src_dir = args.src_dir.resolve()
    model_path = args.model.resolve()
    out_dir = args.out_dir.resolve()
    work_dir = args.work_dir.resolve()

    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    # Stage source onto fast local NTFS staging folder (avoids slow WSL 9P path issues in PyInstaller)
    stage_dir = work_dir / "stage"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    for fname in ["app.py", "engine.py"]:
        shutil.copy2(src_dir / fname, stage_dir / fname)
    shutil.copytree(src_dir / "ui", stage_dir / "ui")

    ico_path = stage_dir / "pmr_studio.ico"
    generate_app_icon(ico_path)

    # Locate portable FFmpeg from imageio_ffmpeg
    import imageio_ffmpeg
    ffmpeg_src = Path(imageio_ffmpeg.get_ffmpeg_exe())
    if not ffmpeg_src.is_file():
        raise FileNotFoundError(f"imageio_ffmpeg binary not found: {ffmpeg_src}")

    dist_dir = work_dir / "dist"
    build_dir = work_dir / "build"
    spec_dir = work_dir / "spec"
    for d in (dist_dir, build_dir, spec_dir):
        if d.exists():
            shutil.rmtree(d)

    cmd = [
        sys.executable,
        "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--name", "PMRStudio",
        "--icon", str(ico_path),
        "--distpath", str(dist_dir),
        "--workpath", str(build_dir),
        "--specpath", str(spec_dir),
        "--add-data", f"{stage_dir / 'ui'};ui",
        "--collect-binaries", "onnxruntime",
        "--collect-data", "webview",
        "--collect-binaries", "webview",
        "--hidden-import", "clr",
        "--hidden-import", "pythonnet",
        "--hidden-import", "bottle",
        "--exclude-module", "imageio_ffmpeg",
        "--exclude-module", "tkinter",
        "--exclude-module", "matplotlib",
        "--exclude-module", "scipy",
        "--exclude-module", "sympy",
        "--exclude-module", "torch",
        str(stage_dir / "app.py"),
    ]
    print("Running PyInstaller...")
    subprocess.run(cmd, check=True)

    bundle = dist_dir / "PMRStudio"
    # Place models & portable FFmpeg cleanly alongside PMRStudio.exe
    (bundle / "models").mkdir(exist_ok=True)
    shutil.copy2(model_path, bundle / "models" / model_path.name)
    for extra in args.extra_models:
        ep = extra.resolve()
        if not ep.is_file():
            raise FileNotFoundError(f"Extra ONNX model not found: {ep}")
        shutil.copy2(ep, bundle / "models" / ep.name)
    (bundle / "bin").mkdir(exist_ok=True)
    shutil.copy2(ffmpeg_src, bundle / "bin" / "ffmpeg.exe")

    # Copy finished bundle to target out_dir/PMRStudio
    target = out_dir / "PMRStudio"
    if target.exists():
        shutil.rmtree(target)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(bundle, target)

    # Report size
    total_bytes = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
    print(f"Built standalone PMRStudio successfully: {target / 'PMRStudio.exe'}")
    print(f"Total portable folder size: {total_bytes / (1024 ** 2):.1f} MB")


if __name__ == "__main__":
    main()
