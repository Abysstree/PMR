<div align="center">

# Photo & Video Moiré Removal (`PMR`)

### Self-trained dual-engine neural demoiréing & standalone Windows DX12 desktop studio.

Erase screen-capture moiré stripes, LCD pixel grids, and camera veiling glare on **18MP DSLR photos** and **1080p/4K handheld game recordings** — locally on your own GPU or CPU.

[Download PMR Studio v0.2.0](https://github.com/Abysstree/PMR/releases/tag/v0.2.0) · [Visual Showcase](#1-cross-device-18mp-real-world-results-canon-eos-100d) · [Dual-Engine Models](#2-self-trained-dual-engine-models-pmrnet-v3--id-pmrnet-v4) · [Benchmarks](#3-benchmarks--deployment) · [Quick Start](#5-quick-start)

<p>
  <strong>🇬🇧 English</strong> · <a href="docs/readme/README_CN.md">🇨🇳 简体中文</a>
</p>

<p>
  <a href="https://github.com/Abysstree/PMR/releases/tag/v0.2.0"><img src="https://img.shields.io/badge/release-v0.2.0-3b82f6?style=flat-square" alt="Release v0.2.0"></a>
  <img src="https://img.shields.io/badge/platform-Windows%20DX12%20%7C%20Linux%20CUDA-0f172a?style=flat-square" alt="Platform">
  <img src="https://img.shields.io/badge/runtime-DirectML%20%7C%20TensorRT%20FP16%20%7C%20CPU-10b981?style=flat-square" alt="Runtime">
  <a href="baselines/UHDM/LICENSE.md"><img src="https://img.shields.io/badge/license-Apache--2.0-64748b?style=flat-square" alt="License"></a>
</p>

</div>

---

| Red Gradient Music UI (`PMRNet v3`) | Dark Music UI (`PMRNet v3`) | Light Academic Paper (`ID-PMRNet v4`) |
| :---: | :---: | :---: |
| ![Red UI wipe](assets/showcase/ui_02_02_wipe.gif) | ![Dark UI wipe](assets/showcase/ui_01_01_wipe.gif) | ![Paper wipe](assets/showcase/text_04_01_wipe.gif) |

| Stylized 2D Cutscene (`PMRNet v3`) | Erlang Shen Close-Up (`PMRNet v3`) | Zhu Bajie Snowy Mountain (`PMRNet v3`) |
| :---: | :---: | :---: |
| ![Game cloud wipe](assets/showcase/game_01_01_wipe.gif) | ![Erlang Shen wipe](assets/showcase/game_02_02_wipe.gif) | ![Zhu Bajie wipe](assets/showcase/game_06_02_wipe.gif) |

---

## PMR Studio v0.2.0 — Standalone Desktop App (Windows x64)

No Python, CUDA, or command line required. Download [`PMRStudio-v0.2.0-win64.zip`](https://github.com/Abysstree/PMR/releases/tag/v0.2.0), unzip, and run `PMRStudio.exe` directly on **any NVIDIA, AMD, or Intel DX12 GPU** (with automatic FP16 CPU fallback).

![PMR Studio v0.2.0 Photo Processing UI](assets/showcase/pmr_studio_v02_photo.png)

- **Dual Built-In Self-Trained Engines:** Switch live between **`Clear v3` (`PMRNet v3`)** for crisp, punchy screen-capture clarity and **`Faithful v4` (`ID-PMRNet v4`)** for illumination-decoupled, halo-free document & starry-sky fidelity.
- **Native `1.0×` Uncompressed Default + Automatic Lossless Tiling:** Processes photos and videos at full native resolution by default (`0.75×` / `0.65×` strictly user opt-in for coarse macro grids); 18MP DSLR images (`>2560 px`) automatically tile seamlessly at `2048 px` with `128 px` feathered overlap.
- **Screen-Capture Finish & Manual Grading:** Interactive before/after wipe slider, 4-corner perspective screen rectification, manual **Exposure / Contrast / Warmth / Dehaze / FidelityFX CAS Sharpness / Vibrance** sliders, and 4 one-click look filters (**Standard**, **Esports HD**, halo-free **Doc White**, **Soft Cinema**).
- **Hardware-Accelerated Video Demoiréing:** Bundled portable FFmpeg (`NVENC H.264` with `libx264` fallback), motion-gated temporal stabilization, original FPS & audio pass-through, and optional side-by-side comparison export.
- **Frameless Win11 Glass UI:** Four selectable ambient themes (**Dusk Fjord** default, **Midnight Vinyl**, **Mist Porcelain**, **Win11 Acrylic**).

---

## 1. Cross-Device 18MP Real-World Results (Canon EOS 100D)

Every showcase below comes from our self-captured handheld **Canon EOS 100D DSLR (`5184×3456` / `3456×5184`)** out-of-domain stress-test suite (`samples/manifest.csv`), processed with our self-trained **`PMRNet v3`** and **`ID-PMRNet v4`** engines.

### Highlight Zoom-Inset Comparisons

| Music UI — Red Gradient + Lyrics (`PMRNet v3`) | Game UI — Scroll Ink & Calligraphy (`PMRNet v3`) |
| :---: | :---: |
| ![ui_02_02](assets/showcase/ui_02_02_collage.jpg) | ![ui_03_01](assets/showcase/ui_03_01_collage.jpg) |

| Stylized 2D Clouds (`PMRNet v3`) | Academic Paper — Uniform Zero-Halo White (`ID-PMRNet v4`) |
| :---: | :---: |
| ![game_01_01](assets/showcase/game_01_01_collage.jpg) | ![text_04_01](assets/showcase/text_04_01_collage.jpg) |

| Destined One — Snowy Temple (`PMRNet v3`) | Destined One & Kang-Jin Loong (`PMRNet v3`) |
| :---: | :---: |
| ![game_u05_01](assets/showcase/game_u05_01_collage.jpg) | ![game_u06_01](assets/showcase/game_u06_01_collage.jpg) |

| Brick Architecture (`PMRNet v3`) | Milky Way Night Sky — Full Star Preservation (`ID-PMRNet v4`) |
| :---: | :---: |
| ![game_u01_01](assets/showcase/game_u01_01_collage.jpg) | ![photo_03_02](assets/showcase/photo_03_02_v4_collage.jpg) |

---

## 2. Self-Trained Dual-Engine Models (`PMRNet v3` & `ID-PMRNet v4`)

Starting from ECCV 2022 **ESDNet (`5.93M`)**, we diagnosed real-world cross-device, cross-scale (4K + 1080p), compression, clean-image over-smoothing, and 18MP text-halo failures, and engineered two complementary **`6.08M`** models (`pmr_net/`):

- **Architectural Upgrades (`pmr_net/model.py`):**
  - *Zero-Init `HybridCSAF`:* Blends global and `8×8` local multi-scale context (`ctx_g + tanh(local_alpha) * (ctx_l - ctx_g)`) with zero step-0 warm-start drop, folded at export via `bake_for_deploy()` to eliminate FP16 `Tanh` warnings across DirectML GPU and CPU.
  - *`Zero-DC Haar` Frequency Refinement:* Refines high-frequency luminance/chroma subbands (`dy_ll = 0`) so fine 1–2 px UI typography stays razor-sharp without global illumination drift.
  - *Training-Time Gradient Fix:* Removed mid-training `torch.clamp` highlight gradient killing and replaced upstream `224×224` downscaled VGG with native-resolution 3-scale VGG16 perceptual supervision.
- **`PMRNet v3` (Joint UHDM 4K + FHDMi 1080p, `pmrnet_v3_fp16.onnx`):**
  - Jointly trained at `768×768` across UHDM (4,500 4K pairs) and FHDMi (9,782 1080p pairs) with YUV420p/DCT video compression simulation and Clean-Identity regularization.
  - Excels on **games, UI, and handheld screen recordings**: beats Baseline ESDNet by **`+1.29 dB` / `-19.4%` LPIPS** on raw FHDMi 1080p, wins unbiased exposure-aligned SSIM & LPIPS on both UHDM and FHDMi, and lifts Clean-Identity fidelity by **`+5.0–6.2 dB`**.
- **`ID-PMRNet v4` (Illumination-Decoupled, `id_pmrnet_fp16.onnx`):**
  - Fine-tuned against Retinex per-channel affine + ultra-coarse `3×3` smooth optical-vignette aligned targets with a `128 px` coarse illumination consistency constraint (`--align-illum --w-illum 0.60`).
  - Slashes 18MP document local white-halo nonuniformity by **4.7×** (`+0.1240 → +0.0263`, **2.1× smoother than Baseline ESDNet**), jumps Clean-Identity fidelity to **`31.04 dB` (4K) / `36.19 dB` (1080p)**, and preserves full Milky Way star brightness (`photo_03_02`).
- **Active Research Track — `PMRNet-v5` (In Progress):**
  - Next-generation **4-level PixelUnshuffle U-Net (`10.05M` params, `1.13T` 4K MACs — half of ESDNet)** combining Multi-Shape Anisotropic Strip Blocks (`MSAMB`), $O(HW)$ global `MDTA` + row/col axial bottleneck, Bayer Green-Haar detail highway, and an explicit physics-decoupled global tone head for single-model $\alpha \in [0,1]$ control and UHDM/FHDMi SOTA targeting.

---

## 3. Benchmarks & Deployment

### Model Quality Comparison (Self-Trained `v3` & `v4` vs. Baseline ESDNet)

Evaluated on UHDM Test (`1920p` subset), FHDMi Held-Out Val (`1080p`, 200 imgs), Unbiased Global-Exposure-Aligned evaluation (50 UHDM / 50 FHDMi), and native 18MP Canon DSLR `text_04_01` halo delta:

| Model (`Params`) | Raw FHDMi PSNR / SSIM / LPIPS | Aligned UHDM PSNR / SSIM / LPIPS | Aligned FHDMi PSNR / SSIM / LPIPS | Clean-ID (4K / 1080p) | 18MP `text_04_01` Halo Δ ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline ESDNet (`5.93M`) | `19.52` / `0.7636` / `0.1972` | **`24.81`** / `0.8212` / `0.1328` | `21.50` / `0.7711` / `0.1818` | `22.99` / `22.44 dB` | `+0.0563` |
| **`PMRNet v3`** (`6.08M`, default) | **`20.81`** / **`0.7844`** / **`0.1590`** | `24.76` / **`0.8227`** / **`0.1301`** | **`22.14`** / **`0.7832`** / **`0.1534`** | `28.00` / `28.61 dB` | `+0.1240` |
| **`ID-PMRNet v4`** (`6.08M`, faithful) | `18.35`* / `0.7627` / `0.1743` | `24.51` / `0.8180` / `0.1361` | `21.62` / `0.7782` / `0.1610` | **`31.04`** / **`36.19 dB`** | **`+0.0263` (4.7× ↓)** |

*\*`ID-PMRNet v4` intentionally preserves input camera exposure instead of mimicking smartphone ISP brightening, so raw unaligned pixel PSNR reflects exposure offset while aligned demoiréing and Clean-ID excel.*

### 7-Backend GPU Deployment Benchmark (RTX 5070 Ti 16 GB, CUDA 12.8)

Measured in isolated subprocesses (`PyTorch 2.11.0+cu128`, `ONNX Runtime 1.24.4`, `TensorRT 10.16.1.11`):

| Backend | Artifact Size | 1080p (`1920×1088`) | 4K (`3840×2176`) | 18MP (`5184×3456`) | Peak VRAM (4K / 18MP) | 4K Fidelity vs PT FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch FP32 | `22.79 MB` | `133.2 ms` (`7.5 fps`) | `550.4 ms` (`1.8 fps`) | OOM (`>16 GB`) | `11.07 GB` / — | Reference |
| PyTorch FP16 | `22.79 MB` | `78.9 ms` (`12.7 fps`) | `326.8 ms` (`3.1 fps`) | `4246 ms` (`0.2 fps`, spill) | `8.58 GB` / `15.89 GB` | `78.19 dB` |
| ONNX Runtime CUDA (FP32) | `22.79 MB` | `146.3 ms` (`6.8 fps`) | `1035.2 ms` (`1.0 fps`, spill) | OOM (`>16 GB`) | `15.89 GB` / — | `94.43 dB` |
| TensorRT FP32 | `25.99 MB` | `55.6 ms` (`18.0 fps`) | `206.1 ms` (`4.8 fps`) | — *(4K profile)* | `5.19 GB` / — | `93.60 dB` |
| **TensorRT FP16** | **`15.70 MB`** | **`26.4 ms` (`37.9 fps`, 5.0×)** | **`98.3 ms` (`10.2 fps`, 5.6×)** | **`213.6 ms` (`4.7 fps`, ~20×)** | **`5.45 GB` / `5.77 GB`** | **`72.94 dB` (lossless)** |
| **TensorRT BF16** | `15.78 MB` | `28.5 ms` (`35.1 fps`, 4.7×) | **`93.8 ms` (`10.7 fps`, 5.9×)** | **`203.9 ms` (`4.9 fps`, ~21×)** | `5.58 GB` / `5.90 GB` | `56.91 dB` (lossless) |
| TensorRT INT8 (PTQ) | `19.86 MB` | `60.5 ms` (`16.5 fps`) | `327.0 ms` (`3.1 fps`) | `750.6 ms` (`1.3 fps`) | `6.69 GB` / `7.01 GB` | `25.59 dB` *(degraded)* |

![Backend Fidelity Strip](assets/showcase/backend_fidelity_1080p.jpg)

---

## 4. Pipeline Overview & Zero-Training Physics Modules

![Pipeline Overview](assets/showcase/pipeline.svg)

Alongside our trained models, `baselines/UHDM/physics_ops.py` provides zero-training physics-aware operators for extreme out-of-domain captures:

1. **FFT Grid Scale Router (`--auto-scale`):** Estimates dominant LCD pixel pitch via 2D FFT; when macro pitch reaches `6–12 px` (`game_u03_04`), scales to the network's Nyquist-optimal band (`~2.8 px`), dropping grid prominence from `3.30 → 1.48` at **~15× faster** speed.
2. **ISP Tone Anchor (`--tone-anchor 0..1`):** Anchors ultra-low-frequency luminance/color envelopes back to camera exposure, dropping cross-camera highlight clipping on underexposed documents (`text_03_01`) from **`91.7% → 0.0%`**.
3. **Local 2D STFT Spectral-Peak Gate (`--spectral-gate`):** Overlapping `256×256` Hann-windowed luminance STFT gating preserves pinpoint Milky Way stars (`HF RMS 9.0 → 37.4`) without global-FFT ringing.

| Scale-Adaptive (`0.25x`) + Tone Anchor (`game_u03_04`) | ISP Tone Anchor (`text_03_01`) | Local 2D STFT Gate (`photo_03_02`) |
| :---: | :---: | :---: |
| ![Exp AB](assets/showcase/expAB_combined_crop.jpg) | ![Exp B](assets/showcase/expB_text_03_01_crop.jpg) | ![Exp C2](assets/showcase/expC2_stft_photo_03_02.jpg) |

---

## 5. Quick Start

### Option A: Windows Desktop App (Recommended for End Users)

Download [`PMRStudio-v0.2.0-win64.zip`](https://github.com/Abysstree/PMR/releases/tag/v0.2.0), extract anywhere, and double-click `PMRStudio.exe`.

### Option B: Python / Research & Training CLI

```bash
conda env create -f baselines/UHDM/environment-modern.yml
conda activate pmr

# Official full-500 4K UHDM benchmark (bit-exact ECCV 2022 metrics)
python -m pmr_net.eval_official_uhdm \
  --arch esdnet \
  --ckpt baselines/UHDM/pretrain_model/uhdm_checkpoint.pth \
  --dataset UHDM \
  --test-dir /path/to/uhdm/test

# Train PMRNet v3 / ID-PMRNet v4 (HybridCSAF + Zero-DC Haar)
python -m pmr_net.train --help

# Train next-gen PMRNet-v5 (4-level MSAMB + Global MDTA + Decoupled Tone Head)
python -m pmr_net.train_v5 --variant base --dataset uhdm --compile --out-dir outputs/pmrnet_v5_uhdm

# Export ONNX / Build TensorRT FP16 Engine
python deploy/export_onnx.py --output outputs/deploy/esdnet_base.onnx
python deploy/build_trt.py --onnx outputs/deploy/esdnet_base.onnx --precision fp16 --output outputs/deploy/esdnet_fp16.engine

# Launch Local Gradio 6 Demo or Offline Gallery
python app.py --host 127.0.0.1 --port 7860
```

Offline static result gallery (no server or GPU needed): open [`gallery/index.html`](gallery/index.html).

---

## 6. Repository Layout

```text
PMR/
├── README.md                     # English homepage
├── docs/readme/README_CN.md      # Simplified Chinese README (中文主页)
├── desktop_app/                  # PMR Studio v0.2.0 (pywebview frameless UI, DirectML engine, PyInstaller build)
├── pmr_net/                      # Self-trained PMRNet v3/v4, next-gen PMRNet-v5, losses, & official 4K evaluator
├── deploy/                       # Dynamic ONNX export, TensorRT 10.x builder, zero-copy IO-Binding, 7-backend bench
├── baselines/UHDM/               # Upstream ECCV 2022 ESDNet baseline + modernized CLI & physics_ops.py
├── scripts/                      # Zoom-inset collage, wipe GIF, & offline HTML gallery builders
├── assets/showcase/              # README wipe GIFs, zoom collages, PMR Studio screenshot, & validation strips
├── gallery/index.html            # Self-contained offline static HTML result gallery
├── samples/manifest.csv          # Curated 16-sample cross-device Canon 18MP DSLR evaluation manifest
└── app.py                        # Local Gradio 6 interactive web demo
```

---

## 7. Acknowledgements & Upstream Baseline

The initial baseline backbone and pretrained reference checkpoint originate from:

- Xin Yu, Peng Dai, Wenbo Li, Lan Ma, Jiajun Shen, Jia Li, and Xiaojuan Qi, *"Towards Efficient and Scale-Robust Ultra-High-Definition Image Demoiréing"*, **ECCV 2022** (`arXiv:2207.09935`).
- Upstream license and provenance are documented in [baselines/UHDM/UPSTREAM.md](baselines/UHDM/UPSTREAM.md) and [baselines/UHDM/LICENSE.md](baselines/UHDM/LICENSE.md) (Apache-2.0).
