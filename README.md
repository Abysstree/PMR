# Photo Moiré Removal (`PMR-code`)

A practical, reproducible **photo demoiréing** pipeline and portfolio demo built around **UHDM / ESDNet**, extended with **cross-device 18MP DSLR evaluation**, **FP16 full-resolution batch inference**, **standardized zoom-inset / wipe-GIF visualizers**, and **zero-training physics-aware inference modules** for extreme scales, ISP color preservation, and non-periodic detail protection.

| Red Gradient Music UI + Lyrics | Stylized 2D Game Cutscene | Light-Mode Academic Paper |
| :---: | :---: | :---: |
| ![Red UI wipe](assets/showcase/ui_02_02_wipe.gif) | ![Game cloud wipe](assets/showcase/game_01_01_wipe.gif) | ![Paper wipe](assets/showcase/text_04_01_wipe.gif) |

---

## 1. Why Photo Moiré Happens

When photographing a digital display, two coupled physical processes degrade the captured image ($M = F(R * S)$, following Yu et al., ECCV 2022):

1. **Local Frequency Aliasing ($S$):** Slight geometric misalignment between the display's discrete RGB subpixel grid and the camera sensor's Bayer Color Filter Array (CFA) creates spatially periodic channel-imbalanced energy shifts—manifesting as colorful stripes, concentric ripples, or mesh patterns. Counterintuitively, **low-frequency flat regions** (solid UI backgrounds, snow, white paper) emit continuous high-frequency subpixel grids and therefore suffer the strongest large-scale moiré.
2. **Global ISP Nonlinearity ($F$):** Corrupted raw signals and ambient lighting further perturb auto-exposure, auto white balance, demosaicing, and global tone mapping. Traditional ISP pipelines struggle because moiré scale, orientation, and color phase vary dramatically with camera–screen distance, tilt angle, display type, and sensor pitch.

---

## 2. Pipeline Overview

```mermaid
flowchart LR
    A["Input Photo (4K / 18MP)"] --> B["EXIF Orientation Fix"]
    B --> C{"Optional: FFT Grid<br/>Scale Router"}
    C -->|"period >= 4.5 px"| D["Nyquist-Guided Downscale"]
    C -->|"normal pitch"| E["Native Resolution"]
    D --> F["ESDNet Base (FP16 / FP32)"]
    E --> F
    F --> G{"Optional: Physics-Aware<br/>Post-Processing"}
    G --> H["Local 2D STFT Spectral Gate (Y)<br/>+ ISP Tone Anchor"]
    G --> I["Direct ESDNet Output"]
    H --> J["Restored PNG + metrics.jsonl<br/>+ Collages / Wipe GIFs / Gradio"]
    I --> J
```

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

## 5. Performance Benchmark (RTX 5070 Ti 16 GB, PyTorch `2.11.0+cu128`)

| Setting | Resolution | Latency (Median / p90) | Peak Allocated VRAM | Notes |
| :--- | :---: | :---: | :---: | :--- |
| ESDNet Base (`fp32`) | `1920×1088` (1080p) | `133.0 ms` / `134.9 ms` (`7.5 fps`) | `1.63 GB` | 3× warm-up, 10× CUDA-synced forward passes |
| ESDNet Base (`fp16`) | `1920×1088` (1080p) | **`79.8 ms`** / `80.5 ms` (`12.5 fps`) | **`1.24 GB`** | 1.67× faster than FP32 |
| ESDNet Base (`fp32`) | `3840×2176` (4K) | `557.0 ms` / `561.3 ms` (`1.8 fps`) | `6.47 GB` | Full-frame 4K native inference |
| ESDNet Base (`fp16`) | `3840×2176` (4K) | **`354.5 ms`** / `359.1 ms` (`2.8 fps`) | **`4.88 GB`** | 1.57× faster, 25% lower VRAM |
| ESDNet Base (`fp32`) | `5184×3456` (18 MP) | `13.30 s` | `14.24 GB` (reserved `21.36 GB`) | Spills into shared system memory on 16 GB GPU |
| ESDNet Base (`fp16`) | `5184×3456` (18 MP) | **`0.78 s`** (single) / **`2.29 s`** batch median (p90 `5.94 s`) | **`10.64 GB`** | Lossless vs FP32 (**PSNR 78.22 dB**, MAE `0.000087`) |
| ESDNet Base (`fp16` + `--auto-scale`, `0.25x`) | `3456×5184` → `864×1296` | **`0.050 s`** | `< 1.0 GB` | Triggered automatically on coarse LCD grid (`11.9 px`) |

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

### Launch Local Gradio Demo

```bash
python app.py --host 127.0.0.1 --port 7860
```

Features: image upload, Baseline vs. Physics-Aware mode (`Auto Scale`, `ISP Tone Anchor`, `Local STFT Spectral Gate`), interactive before/after comparison, synchronized zoom crop inspector, and per-run latency / VRAM / FFT-period telemetry.

---

## 7. Repository Layout

```text
PMR-code/
├── app.py                        # Local Gradio interactive comparison demo
├── assets/showcase/              # Lightweight README collages, wipe GIFs, & validation strips
├── baselines/UHDM/
│   ├── demo_test.py              # Modernized single/batch/manifest CLI with metrics.jsonl
│   ├── physics_ops.py            # Zero-training FFT scale router, ISP tone anchor, local STFT gate
│   ├── model/                    # Preserved upstream ESDNet architecture
│   └── UPSTREAM.md               # Upstream commit provenance & license notes
└── scripts/
    └── make_visuals.py           # Zoom-inset collage and delta-optimized wipe GIF generator
```

---

## 8. Acknowledgements & Upstream Baseline

The baseline network and pretrained weights originate from:

- Xin Yu, Peng Dai, Wenbo Li, Lan Ma, Jiajun Shen, Jia Li, and Xiaojuan Qi, *"Towards Efficient and Scale-Robust Ultra-High-Definition Image Demoiréing"*, **ECCV 2022** (`arXiv:2207.09935`).
- Upstream license and provenance are documented in [baselines/UHDM/UPSTREAM.md](baselines/UHDM/UPSTREAM.md) and [baselines/UHDM/LICENSE.md](baselines/UHDM/LICENSE.md) (Apache-2.0).
