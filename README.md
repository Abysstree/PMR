# Photo Moiré Removal (`PMR`)

A reproducible **computational imaging & deployment project** for real-world photo demoiréing built on top of **UHDM / ESDNet** (`ECCV 2022`). Rather than just running an upstream script, this project diagnoses **cross-device 18MP DSLR failure modes**, introduces **zero-training physics-aware inference modules**, ships a **5.6×–20× faster TensorRT FP16 deployment pipeline**, and provides an **interactive Gradio 6 demo & offline gallery**.

| Red Gradient Music UI + Lyrics | Dark Music UI (Concentric Waves) | Light-Mode Academic Paper |
| :---: | :---: | :---: |
| ![Red UI wipe](assets/showcase/ui_02_02_wipe.gif) | ![Dark UI wipe](assets/showcase/ui_01_01_wipe.gif) | ![Paper wipe](assets/showcase/text_04_01_wipe.gif) |

| Stylized 2D Cutscene Clouds | Erlang Shen (Close-Up Portrait) | Zhu Bajie (Snowy Mountain) |
| :---: | :---: | :---: |
| ![Game cloud wipe](assets/showcase/game_01_01_wipe.gif) | ![Erlang Shen wipe](assets/showcase/game_02_02_wipe.gif) | ![Zhu Bajie wipe](assets/showcase/game_06_02_wipe.gif) |

### What We Built Beyond Upstream ESDNet

> **Transparency on scope:** The core neural backbone and pretrained weights are the unmodified official **ESDNet base** (`5.93M` params, Yu et al., ECCV 2022). All engineering, physical analysis, inference modules, and deployment optimizations below are built on top of it:

- **Cross-Device 18MP DSLR Evaluation:** Self-captured and standardized **69 handheld Canon EOS 100D (`5184×3456`)** screen photos (`samples/manifest.csv`) to stress-test smartphone-trained weights out-of-domain, uncovering **3 concrete failure modes** (coarse 6–12 px LCD pixel grids, 91.7% cross-camera highlight clipping, and starry-sky high-frequency over-smoothing).
- **Zero-Training Physics-Aware Inference (`baselines/UHDM/physics_ops.py`):**
  - *FFT Grid Scale Router (`--auto-scale`):* Measures dominant LCD pixel pitch via 2D FFT and applies Nyquist-guided scaling to erase `6–12 px` close-up grids that break baseline ESDNet (`game_u03_04`, `game_u05_01`, `game_u06_01`) while running **~15× faster**.
  - *ISP Tone Anchor (`--tone-anchor`):* Decouples local moiré removal from cross-camera exposure/white-balance drift, dropping document highlight clipping from **`91.7%` → `0.0%`**.
  - *Local 2D STFT Spectral-Peak Gate (`--spectral-gate`):* Applies overlapping `256×256` Hann-windowed STFT gating on luminance residuals (`Y`) while keeping ESDNet chrominance cleaning—recovering Milky Way stars (**HF RMS `9.0` → `37.4`**) without global-FFT edge ringing.
- **ONNX & TensorRT 10.16 Deployment (`deploy/`):** Exported dynamic-resolution ONNX (`93.4 dB` parity, pruning training-only heads) and benchmarked **7 isolated GPU backends** on RTX 5070 Ti: **TensorRT FP16** hits **37.9 fps @ 1080p**, **10.2 fps @ 4K (`5.6×` speedup)**, and **4.7 fps @ 18MP (`~20×` speedup, `64%` lower VRAM: `15.9 GB → 5.77 GB`, `72.9 dB` lossless)**—alongside an empirical diagnosis of why naive INT8 PTQ degrades both fidelity (`25.6 dB`) and latency (`3.3×` slower than FP16).
- **Modernized Tooling & Interactive Demo:** Fixed portrait EXIF rotation and 18MP FP32 OOM (`demo_test.py` + `metrics.jsonl`), built a local **Gradio 6 interactive slider + 1:1 crop viewer** (`app.py`), delta-optimized wipe-GIF / zoom-collage tools (`scripts/make_visuals.py`), and an offline HTML gallery (`gallery/index.html`).

---

## 1. Why Photo Moiré Happens

When photographing a digital display, two coupled physical processes degrade the captured image ($M = F(R * S)$, following Yu et al., ECCV 2022):

1. **Local Frequency Aliasing ($S$):** Slight geometric misalignment between the display's discrete RGB subpixel grid and the camera sensor's Bayer Color Filter Array (CFA) creates spatially periodic channel-imbalanced energy shifts—manifesting as colorful stripes, concentric ripples, or mesh patterns. Counterintuitively, **low-frequency flat regions** (solid UI backgrounds, snow, white paper) emit continuous high-frequency subpixel grids and therefore suffer the strongest large-scale moiré.
2. **Global ISP Nonlinearity ($F$):** Corrupted raw signals and ambient lighting further perturb auto-exposure, auto white balance, demosaicing, and global tone mapping. Traditional ISP pipelines struggle because moiré scale, orientation, and color phase vary dramatically with camera–screen distance, tilt angle, display type, and sensor pitch.

---

## 2. Pipeline Overview

![Pipeline Overview](assets/showcase/pipeline.svg)

---

## 3. Cross-Device 18MP Real-World Results (Canon EOS 100D)

Although the official `uhdm_checkpoint.pth` was trained exclusively on 4K **smartphone** captures (3 phones × 3 monitors), we evaluated it zero-shot on a self-captured handheld **Canon EOS 100D DSLR** dataset (69 full-resolution `5184×3456` / `3456×5184` captures across text, UI, photography, and 3D/2D game scenes).

### Highlight Zoom-Inset Comparisons

| Music UI (Red Gradient + Lyrics) | Game UI (Scroll Ink Illustration + Calligraphy) |
| :---: | :---: |
| ![ui_02_02](assets/showcase/ui_02_02_collage.jpg) | ![ui_03_01](assets/showcase/ui_03_01_collage.jpg) |

| Stylized 2D Clouds | Academic Paper (Light Mode) |
| :---: | :---: |
| ![game_01_01](assets/showcase/game_01_01_collage.jpg) | ![text_04_01](assets/showcase/text_04_01_collage.jpg) |

| Destined One — Snowy Temple (`FFT Auto-Scale 0.33x`) | Destined One & Kang-Jin Loong (`FFT Auto-Scale 0.46x`) |
| :---: | :---: |
| ![game_u05_01](assets/showcase/game_u05_01_collage.jpg) | ![game_u06_01](assets/showcase/game_u06_01_collage.jpg) |

| Brick Architecture (Grid & Color Aliasing) | Honest Limitation: Milky Way Star Smoothing |
| :---: | :---: |
| ![game_u01_01](assets/showcase/game_u01_01_collage.jpg) | ![photo_03_02](assets/showcase/photo_03_02_limitation_collage.jpg) |

---

## 4. Failure Diagnosis & Zero-Training Physics-Aware Modules

Manual inspection of all 69 DSLR outputs revealed **three recurring out-of-domain failure modes** when transferring smartphone-trained ESDNet to handheld DSLR photography, each addressed by an optional module in `baselines/UHDM/physics_ops.py`:

1. **Ultra-Close Physical LCD Grid (`--auto-scale`)**
   - *Failure:* On close-up screen captures (`game_u03_04`), the physical LCD pixel pitch reaches **`11.9 px`**—outside ESDNet's fixed `1×/2×/4×` pyramid training scale—leaving raw pixel dots intact.
   - *Fix:* A 2D FFT estimates the dominant grid period; when `period >= 4.5 px`, the image is scaled toward ESDNet's optimal ~`2.8 px` band before inference (by Nyquist sampling, frequencies above `1 / period` are subpixel-gap artifacts, not true display content). This drops residual grid prominence from `3.30` (baseline) to **`1.48`** while running **~15× faster (`0.050 s`)**.
2. **Cross-Camera Exposure / Color Shift (`--tone-anchor 0.0..1.0`)**
   - *Failure:* End-to-end sRGB training couples local moiré removal ($S^{-1}$) with the training smartphones' auto-exposure/WB curve ($F^{-1}$). On an underexposed Canon document photo (`text_03_01`), baseline ESDNet clips **91.7%** of pixels to white (`mean 126.7 -> 249.0`) and darkens red UI gradients (`ui_02_02`, `82.1 -> 66.8`).
   - *Fix:* Anchoring the ultra-low-frequency luminance/color envelope back to the input camera ISP keeps moiré removal intact while reducing highlight clipping to **`0.00%`**.
3. **Aperiodic High-Frequency Over-Smoothing (`--spectral-gate`)**
   - *Failure:* In starry-sky scenes (`photo_03_02`), ESDNet suppresses dense pinpoint stars (`HF RMS 42.3 -> 9.0`).
   - *Fix:* Keeping ESDNet's full `Cb/Cr` chrominance cleaning while applying **overlapping Hann-windowed local 2D STFT (`256×256`) spectral-peak gating** to the luminance residual (`Y_in - Y_esd`) removes periodic and perspective-chirped moiré while preserving sparkling stars (`HF RMS 37.4`) without global-FFT edge ringing. *(Trade-off: on tilted blank white paper with uniform high-frequency subpixel mesh, fixed-threshold STFT can retain faint paper grain—motivating future learned local spectral-spatial gating.)*

| Scale-Adaptive (`0.25x`) + Tone Anchor (`game_u03_04`) | ISP Tone Anchor (`text_03_01`) | Local 2D STFT Gate (`photo_03_02`) |
| :---: | :---: | :---: |
| ![Exp AB](assets/showcase/expAB_combined_crop.jpg) | ![Exp B](assets/showcase/expB_text_03_01_crop.jpg) | ![Exp C2](assets/showcase/expC2_stft_photo_03_02.jpg) |

---

## 5. Inference & Deployment Benchmark (RTX 5070 Ti 16 GB, CUDA 12.8)

Measured in isolated subprocesses (5× warm-up, 15× CUDA-synchronized runs at 1080p/4K; 2× warm-up, 5× runs at 18MP; PyTorch `2.11.0+cu128`, ONNX Runtime `1.24.4`, TensorRT `10.16.1.11`):

| Backend | Size | 1080p (`1920×1088`) | 4K (`3840×2176`) | 18MP (`5184×3456`) | Peak GPU Mem (4K / 18MP) | 4K Fidelity vs PT FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch FP32 | `22.79 MB` | `133.2 ms` (`7.5 fps`) | `550.4 ms` (`1.8 fps`) | OOM (`>16 GB`) | `11.07 GB` / — | Reference |
| PyTorch FP16 | `22.79 MB` | `78.9 ms` (`12.7 fps`) | `326.8 ms` (`3.1 fps`) | `4246 ms` (`0.2 fps`, sysmem spill) | `8.58 GB` / `15.89 GB` | `78.19 dB` |
| ONNX Runtime CUDA (FP32) | `22.79 MB` | `146.3 ms` (`6.8 fps`) | `1035.2 ms` (`1.0 fps`, spill) | OOM (`>16 GB`) | `15.89 GB` / — | `94.43 dB` |
| TensorRT FP32 | `25.99 MB` | `55.6 ms` (`18.0 fps`) | `206.1 ms` (`4.8 fps`) | — *(4K profile)* | `5.19 GB` / — | `93.60 dB` |
| **TensorRT FP16** | **`15.70 MB`** | **`26.4 ms` (`37.9 fps`, 5.0×)** | **`98.3 ms` (`10.2 fps`, 5.6×)** | **`213.6 ms` (`4.7 fps`, ~20×)** | **`5.45 GB` / `5.77 GB`** | **`72.94 dB` (lossless)** |
| **TensorRT BF16** | `15.78 MB` | `28.5 ms` (`35.1 fps`, 4.7×) | **`93.8 ms` (`10.7 fps`, 5.9×)** | **`203.9 ms` (`4.9 fps`, ~21×)** | `5.58 GB` / `5.90 GB` | `56.91 dB` (lossless) |
| TensorRT INT8 (PTQ, 24 real imgs) | `19.86 MB` | `60.5 ms` (`16.5 fps`) | `327.0 ms` (`3.1 fps`) | `750.6 ms` (`1.3 fps`) | `6.69 GB` / `7.01 GB` | `25.59 dB` *(degraded)* |

![Backend Fidelity Strip](assets/showcase/backend_fidelity_1080p.jpg)

**Deployment Engineering Takeaways:**
- **TensorRT FP16 is Pareto-optimal:** achieves **real-time 1080p (`37.9 fps`)**, **10.2 fps at 4K (`5.6×` over PyTorch FP32 / `3.3×` over PyTorch FP16)**, and **4.7 fps at native 18MP** while cutting 18MP GPU memory by **64%** (`15.89 GB -> 5.77 GB`) and shrinking the artifact from `22.79 MB` to **`15.70 MB`** with visually lossless **`72.94 dB`** fidelity.
- **Why naive INT8 PTQ underperforms FP16 on ESDNet:** (1) dense residual/skip activations and sigmoid channel attention lose dynamic range under post-training quantization (`25.59 dB`, visible highlight graying on white borders above), and (2) non-INT8 ops (`Resize`, `DepthToSpace`, `GlobalAveragePool`, `Sigmoid`) force hundreds of Q/DQ reformat nodes, making naive PTQ `3.3×` slower than pure FP16. True INT8 gains for pixel restoration require QAT or selective Q/DQ placement on heavy dilated conv blocks only.

---

## 6. Quick Start

### Environment & Checkpoint

```bash
conda env create -f baselines/UHDM/environment-modern.yml
conda activate pmr
pip install gradio   # for the local web demo

# Download official UHDM pretrained checkpoint to:
# baselines/UHDM/pretrain_model/uhdm_checkpoint.pth
```

### Single-Image or Batch Inference CLI

```bash
cd baselines/UHDM

# Baseline ESDNet (FP16) on a single image or folder
python demo_test.py   --input /path/to/images   --output ../../outputs/run_demo   --checkpoint pretrain_model/uhdm_checkpoint.pth   --precision fp16

# Manifest-driven batch inference (writes metrics.jsonl and preserves relative paths)
python demo_test.py   --input /path/to/dataset_root   --manifest /path/to/dataset_index.csv   --output ../../outputs/canon_uhdm_fp16   --precision fp16

# Optional zero-training physics-aware flags
python demo_test.py   --input /path/to/image.jpg   --output ../../outputs/physics_test   --precision fp16   --auto-scale   --tone-anchor 0.8   --spectral-gate
```

### Generate Zoom-Inset Collages & Wipe GIFs

```bash
python scripts/make_visuals.py   --before /path/to/input.jpg   --after outputs/run_demo/input_demoire.png   --collage-out outputs/run_demo/input_collage.png   --gif-out outputs/run_demo/input_wipe.gif   --roi auto
```

### ONNX Export & TensorRT Deployment

```bash
# 1. Export dynamic-shape ONNX (prunes training-only decoder heads & verifies ORT parity)
python deploy/export_onnx.py --output outputs/deploy/esdnet_base.onnx

# 2. Build dynamic TensorRT engine (fp16 recommended; also supports bf16 / fp32 / calibrated int8)
python deploy/build_trt.py --onnx outputs/deploy/esdnet_base.onnx --precision fp16 --output outputs/deploy/esdnet_fp16.engine

# 3. Run deployed TensorRT or ONNX Runtime inference on real images
python deploy/infer_deploy.py --backend trt --model outputs/deploy/esdnet_fp16.engine --input /path/to/photo.jpg --output outputs/deploy/out

# 4. Reproduce the 7-backend isolated benchmark & fidelity strip
python deploy/benchmark_deploy.py --runs 15 --warmup 5
```

### Launch Local Gradio Demo

```bash
python app.py --host 127.0.0.1 --port 7860
```

Features: image upload, Baseline vs. Physics-Aware mode (`Auto Scale`, `ISP Tone Anchor`, `Local STFT Spectral Gate`), interactive before/after `ImageSlider`, synchronized 1:1 zoom crop inspector, and live latency / VRAM / FFT-period telemetry.

![Local Gradio Demo](assets/showcase/gradio_demo.jpg)

### Offline Static Result Gallery

Open [`gallery/index.html`](gallery/index.html) directly in any browser (no server or GPU required), or regenerate it from [`samples/manifest.csv`](samples/manifest.csv):

```bash
python scripts/build_gallery.py
```

---

## 7. Repository Layout

```text
PMR/
├── app.py                        # Local Gradio 6 interactive comparison demo
├── assets/showcase/              # Lightweight README collages, wipe GIFs, Gradio UI, & validation strips
├── gallery/index.html            # Self-contained offline static HTML result gallery
├── samples/manifest.csv          # Curated 16-sample cross-device DSLR evaluation manifest
├── baselines/UHDM/
│   ├── demo_test.py              # Modernized single/batch/manifest CLI with metrics.jsonl
│   ├── physics_ops.py            # Zero-training FFT scale router, ISP tone anchor, local STFT gate
│   ├── model/                    # Preserved upstream ESDNet architecture
│   └── UPSTREAM.md               # Upstream commit provenance & license notes
├── deploy/
│   ├── export_onnx.py            # Dynamic-shape ONNX exporter + ORT CUDA parity verifier
│   ├── build_trt.py              # TensorRT 10.x builder (FP32 / FP16 / BF16 / real-photo INT8 PTQ)
│   ├── infer_deploy.py           # Zero-copy GPU ORT IO-Binding & TensorRT execute_async_v3 CLI
│   └── benchmark_deploy.py       # Subprocess-isolated 7-backend latency/VRAM/PSNR benchmark
└── scripts/
    ├── make_visuals.py           # Zoom-inset collage and delta-optimized wipe GIF generator
    └── build_gallery.py          # Offline static HTML result gallery generator
```

---

## 8. Acknowledgements & Upstream Baseline

The baseline network and pretrained weights originate from:

- Xin Yu, Peng Dai, Wenbo Li, Lan Ma, Jiajun Shen, Jia Li, and Xiaojuan Qi, *"Towards Efficient and Scale-Robust Ultra-High-Definition Image Demoiréing"*, **ECCV 2022** (`arXiv:2207.09935`).
- Upstream license and provenance are documented in [baselines/UHDM/UPSTREAM.md](baselines/UHDM/UPSTREAM.md) and [baselines/UHDM/LICENSE.md](baselines/UHDM/LICENSE.md) (Apache-2.0).
