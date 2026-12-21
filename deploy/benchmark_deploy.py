"""Apples-to-apples benchmark: PyTorch (FP32/FP16) vs ONNX Runtime (CUDA) vs TensorRT (FP32/FP16/BF16/INT8).

Runs each backend in an isolated subprocess so CUDA memory allocators (PyTorch caching
allocator, ONNX Runtime CUDA arena, TensorRT device memory) never contaminate each other's
VRAM measurements. Computes CUDA-synchronized median/p90 latency, FPS, peak GPU memory,
and real-image numerical + visual fidelity (PSNR / MAE / Max Diff vs PyTorch FP32).
"""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torchvision.transforms.functional import to_tensor

REPO_ROOT = Path(__file__).resolve().parent.parent
UHDM_DIR = REPO_ROOT / "baselines" / "UHDM"
DEPLOY_DIR = REPO_ROOT / "deploy"
sys.path.insert(0, str(UHDM_DIR))
sys.path.insert(0, str(DEPLOY_DIR))

from demo_test import autocast_context, build_model, load_checkpoint  # noqa: E402
from infer_deploy import OrtCudaRunner, TrtRunner  # noqa: E402

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

ALL_BACKENDS = [
    ("pt_fp32", "PyTorch FP32", False),
    ("pt_fp16", "PyTorch FP16", True),
    ("ort_fp32", "ONNX Runtime CUDA (FP32)", False),
    ("trt_fp32", "TensorRT FP32", False),
    ("trt_fp16", "TensorRT FP16", True),
    ("trt_bf16", "TensorRT BF16", True),
    ("trt_int8", "TensorRT INT8", True),
]


def cuda_used_gb():
    torch.cuda.synchronize()
    free_b, total_b = torch.cuda.mem_get_info()
    return (total_b - free_b) / (1024 ** 3)


def bench_callable(fn, x_cuda, warmup=5, runs=15):
    torch.cuda.synchronize()
    base_mem = cuda_used_gb()
    peak_mem = base_mem
    for _ in range(warmup):
        out = fn(x_cuda)
        peak_mem = max(peak_mem, cuda_used_gb())
    torch.cuda.synchronize()

    times_ms = []
    for _ in range(runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn(x_cuda)
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_mem = max(peak_mem, cuda_used_gb())

    times_ms.sort()
    med = times_ms[len(times_ms) // 2]
    p90 = times_ms[int(0.9 * (len(times_ms) - 1))]
    return {
        "median_ms": round(med, 2),
        "p90_ms": round(p90, 2),
        "fps": round(1000.0 / med, 2),
        "gpu_used_peak_gb": round(peak_mem, 2),
    }, out.detach().float().clamp(0, 1).cpu().numpy()


def compute_fidelity(ref_np, cand_np):
    diff = np.abs(ref_np - cand_np)
    mae = float(diff.mean())
    max_diff = float(diff.max())
    mse = float((diff ** 2).mean())
    psnr = -10.0 * math.log10(max(mse, 1e-15))
    return {"mae": round(mae, 6), "max_diff": round(max_diff, 5), "psnr_db": round(psnr, 2)}


def load_real_tensor(image_path: Path, target_w: int, target_h: int):
    with Image.open(image_path) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
    im_r = im.resize((target_w, target_h), Image.Resampling.LANCZOS)
    return to_tensor(im_r).unsqueeze(0).cuda().contiguous()


def run_single_backend(backend_id: str, args):
    device = torch.device("cuda")
    deploy_dir = args.deploy_dir
    tmp_dir = deploy_dir / "_bench_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    meta_map = {bid: (label, supports_18mp) for bid, label, supports_18mp in ALL_BACKENDS}
    label, supports_18mp = meta_map[backend_id]

    extra = {}
    if backend_id in ("pt_fp32", "pt_fp16"):
        prec = "fp32" if backend_id == "pt_fp32" else "fp16"
        model = build_model("base").to(device)
        load_checkpoint(model, args.checkpoint, device)
        model.eval()
        model_mb = round(args.checkpoint.stat().st_size / (1024 ** 2), 2)

        def fn(x):
            with torch.inference_mode(), autocast_context(device, prec):
                return model(x)[0]
    elif backend_id == "ort_fp32":
        p = deploy_dir / "esdnet_base.onnx"
        fn = OrtCudaRunner(p)
        model_mb = round(p.stat().st_size / (1024 ** 2), 2)
    else:
        prec = backend_id.split("_")[1]
        p = deploy_dir / f"esdnet_{prec}.engine"
        runner = TrtRunner(p)
        fn = runner
        model_mb = round(p.stat().st_size / (1024 ** 2), 2)
        extra["trt_device_memory_mb"] = runner.device_memory_mb

    resolutions = [("1080p", 1920, 1088), ("4K", 3840, 2176)]
    if supports_18mp:
        resolutions.append(("18MP", 5184, 3456))

    record = {"label": label, "model_size_mb": model_mb, **extra, "resolutions": {}}
    print(f"--- {label} ({model_mb:.2f} MB) ---", flush=True)

    for rlabel, w, h in resolutions:
        runs = args.runs if rlabel != "18MP" else 5
        warmup = args.warmup if rlabel != "18MP" else 2
        try:
            if args.sample_image.is_file() and rlabel in ("1080p", "4K"):
                x = load_real_tensor(args.sample_image, w, h)
            else:
                x = torch.rand((1, 3, h, w), device=device, dtype=torch.float32)
            stats, out_np = bench_callable(fn, x, warmup=warmup, runs=runs)
            if rlabel in ("1080p", "4K"):
                ref_path = tmp_dir / f"ref_{rlabel}.npy"
                if backend_id == "pt_fp32":
                    np.save(ref_path, out_np)
                    stats["fidelity_vs_pt_fp32"] = {"mae": 0.0, "max_diff": 0.0, "psnr_db": None}
                elif ref_path.is_file():
                    ref_np = np.load(ref_path)
                    stats["fidelity_vs_pt_fp32"] = compute_fidelity(ref_np, out_np)
                    del ref_np
                if rlabel == "1080p" and backend_id in ("pt_fp32", "ort_fp32", "trt_fp16", "trt_bf16", "trt_int8"):
                    np.save(tmp_dir / f"out_1080p_{backend_id}.npy", out_np)

            record["resolutions"][rlabel] = stats
            fid = stats.get("fidelity_vs_pt_fp32")
            fid_str = f" | PSNR={fid['psnr_db']}dB" if fid and fid["psnr_db"] is not None else ""
            print(
                f"  {rlabel:5s} ({w}x{h}): median={stats['median_ms']:7.2f}ms "
                f"p90={stats['p90_ms']:7.2f}ms ({stats['fps']:5.1f} fps) "
                f"gpu_mem={stats['gpu_used_peak_gb']:.2f}GB{fid_str}",
                flush=True,
            )
            del x, out_np
            torch.cuda.empty_cache()
        except Exception as exc:
            print(f"  {rlabel:5s} ({w}x{h}): FAILED ({type(exc).__name__}: {exc})", flush=True)
            record["resolutions"][rlabel] = {"error": f"{type(exc).__name__}: {exc}"}
            torch.cuda.empty_cache()

    (tmp_dir / f"res_{backend_id}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def save_fidelity_strip(tmp_dir: Path, bench_map: dict, out_path: Path, crop_box=(990, 270, 1470, 750)):
    items = [
        ("pt_fp32", "PyTorch FP32"),
        ("ort_fp32", "ORT CUDA FP32"),
        ("trt_fp16", "TensorRT FP16"),
        ("trt_bf16", "TensorRT BF16"),
        ("trt_int8", "TensorRT INT8"),
    ]
    loaded = []
    for bid, short in items:
        npy = tmp_dir / f"out_1080p_{bid}.npy"
        if not npy.is_file():
            continue
        arr = np.load(npy)
        rec = next((v for v in bench_map.values() if v.get("backend_id") == bid), None)
        r1080 = rec["resolutions"].get("1080p", {}) if rec else {}
        ms = r1080.get("median_ms", 0)
        fid = r1080.get("fidelity_vs_pt_fp32", {})
        psnr = "ref" if bid == "pt_fp32" else f"{fid.get('psnr_db', 0):.1f}dB"
        loaded.append((f"{short} ({ms:.0f}ms, {psnr})", arr))

    if not loaded:
        return
    pad, hdr, sub, tile = 14, 48, 36, 400
    n = len(loaded)
    canvas = Image.new("RGB", (pad + n * (tile + pad), hdr + sub + tile + pad), (22, 22, 26))
    draw = ImageDraw.Draw(canvas)
    ft = ImageFont.truetype(FONT_PATH, 22) if Path(FONT_PATH).is_file() else ImageFont.load_default()
    fs = ImageFont.truetype(FONT_PATH, 16) if Path(FONT_PATH).is_file() else ImageFont.load_default()
    draw.text((pad, 12), "Deployment Backend Fidelity Check (1080p Real Moiré Photo — 1:1 Crop)", font=ft, fill=(255, 255, 255))

    x0, y0, x1, y1 = crop_box
    for i, (lbl, arr_nchw) in enumerate(loaded):
        img = (np.clip(arr_nchw[0], 0, 1).transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
        crop = Image.fromarray(img, mode="RGB").crop((x0, y0, x1, y1)).resize((tile, tile), Image.Resampling.LANCZOS)
        px = pad + i * (tile + pad)
        py = hdr + sub
        draw.text((px + 2, hdr + 8), lbl, font=fs, fill=(235, 235, 240))
        canvas.paste(crop, (px, py))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark PyTorch, ONNX Runtime, and TensorRT ESDNet.")
    parser.add_argument("--deploy-dir", type=Path, default=REPO_ROOT / "outputs" / "deploy")
    parser.add_argument("--checkpoint", type=Path, default=UHDM_DIR / "pretrain_model" / "uhdm_checkpoint.pth")
    parser.add_argument("--sample-image", type=Path, default=Path("/mnt/d/abyss/Projects/PMoireR/photos/paired/moire/ui_02_02.jpg"))
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "outputs" / "deploy" / "benchmark_results.json")
    parser.add_argument("--out-strip", type=Path, default=REPO_ROOT / "outputs" / "deploy" / "backend_fidelity_1080p.png")
    parser.add_argument("--runs", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--worker-backend", default=None, help="Internal flag: run one isolated backend.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.worker_backend:
        run_single_backend(args.worker_backend, args)
        return

    gpu_name = torch.cuda.get_device_name(0)
    print(f"Benchmark GPU={gpu_name} | PyTorch={torch.__version__} | TensorRT={trt.__version__}", flush=True)
    tmp_dir = args.deploy_dir / "_bench_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    available = []
    for bid, label, _ in ALL_BACKENDS:
        if bid == "ort_fp32" and not (args.deploy_dir / "esdnet_base.onnx").is_file():
            continue
        if bid.startswith("trt_") and not (args.deploy_dir / f"esdnet_{bid.split('_')[1]}.engine").is_file():
            continue
        available.append((bid, label))

    bench_map = {}
    for bid, label in available:
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--deploy-dir", str(args.deploy_dir),
            "--checkpoint", str(args.checkpoint),
            "--sample-image", str(args.sample_image),
            "--runs", str(args.runs),
            "--warmup", str(args.warmup),
            "--worker-backend", bid,
        ]
        res = subprocess.run(cmd)
        res_file = tmp_dir / f"res_{bid}.json"
        if res.returncode == 0 and res_file.is_file():
            rec = json.loads(res_file.read_text(encoding="utf-8"))
            rec["backend_id"] = bid
            bench_map[label] = rec
        else:
            bench_map[label] = {"backend_id": bid, "error": f"worker exited with code {res.returncode}"}

    summary = {
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "tensorrt_version": trt.__version__,
        "sample_image": str(args.sample_image),
        "benchmarks": bench_map,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_fidelity_strip(tmp_dir, bench_map, args.out_strip)
    print(f"\nSaved benchmark JSON: {args.out_json}", flush=True)
    print(f"Saved fidelity strip: {args.out_strip}", flush=True)


if __name__ == "__main__":
    main()
