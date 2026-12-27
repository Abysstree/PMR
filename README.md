<div align="center">

# Photo & Video Moiré Removal (`PMR`)

### Next-generation efficient neural demoiréing (`PMRNet v3–v8`) & standalone Windows DX12 desktop studio.

Erase screen-capture moiré stripes, LCD pixel grids, and camera veiling glare on **18MP DSLR photos** and **1080p/4K handheld game recordings** — locally on your own GPU or CPU.

[Download PMR Studio v0.2.0](https://github.com/Abysstree/PMR/releases/tag/v0.2.0) · [Visual Showcase](#1-visual-results--public-benchmarks--18mp-cross-device-captures) · [Architectures (`v3–v8`)](#2-pmrnet-architecture-evolution-v3v4--v72--v8) · [15-Ep Gate Leaderboard](#3-benchmarks-15-epoch-gate-leaderboard--deployment) · [Quick Start](#5-quick-start)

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

| Red Gradient Music UI (`PMRNet-v7.1`) | Dark Music UI Concentric Rings (`PMRNet-v7.1`) | Academic Paper — Print White (`PMRNet-v7.2`) |
| :---: | :---: | :---: |
| ![Red UI wipe](assets/showcase/ui_02_02_wipe.gif) | ![Dark UI wipe](assets/showcase/ui_01_01_wipe.gif) | ![Paper wipe](assets/showcase/text_04_01_wipe.gif) |

| Stylized 2D Cutscene Clouds (`PMRNet-v7.2`) | Erlang Shen Close-Up (`PMRNet-v7.1`) | Zhu Bajie Snowy Mountain (`PMRNet-v7.2`) |
| :---: | :---: | :---: |
| ![Game cloud wipe](assets/showcase/game_01_01_wipe.gif) | ![Erlang Shen wipe](assets/showcase/game_02_02_wipe.gif) | ![Zhu Bajie wipe](assets/showcase/game_06_02_wipe.gif) |

---

## PMR Studio v0.2.0 — Standalone Desktop App (Windows x64)

No Python, CUDA, or command line required. Download [`PMRStudio-v0.2.0-win64.zip`](https://github.com/Abysstree/PMR/releases/tag/v0.2.0), unzip, and run `PMRStudio.exe` directly on **any NVIDIA, AMD, or Intel DX12 GPU** (with automatic FP16 CPU fallback).

![PMR Studio v0.2.0 Photo Processing UI](assets/showcase/pmr_studio_v02_photo.png)

- **Dual Built-In Self-Trained Engines:** Switch live between **`Clear v3` (`PMRNet v3`)** for crisp, punchy screen-capture clarity and **`Faithful v4` (`ID-PMRNet v4`)** for illumination-decoupled, halo-free document & starry-sky fidelity *(next-gen `v7.2 / v8` native DirectML FP16 ONNX engines targeting `v0.3`)*.
- **Native `1.0×` Uncompressed Default + Automatic Lossless Tiling:** Processes photos and videos at full native resolution by default (`0.75×` / `0.65×` strictly user opt-in for coarse macro grids); 18MP DSLR images (`>2560 px`) automatically tile seamlessly at `2048 px` with `128 px` feathered overlap.
- **Screen-Capture Finish & Manual Grading:** Interactive before/after wipe slider, 4-corner perspective screen rectification, manual **Exposure / Contrast / Warmth / Dehaze / FidelityFX CAS Sharpness / Vibrance** sliders, and 4 one-click look filters (**Standard**, **Esports HD**, halo-free **Doc White**, **Soft Cinema**).
- **Hardware-Accelerated Video Demoiréing:** Bundled portable FFmpeg (`NVENC H.264` with `libx264` fallback), motion-gated temporal stabilization, original FPS & audio pass-through, and optional side-by-side comparison export.
- **Frameless Win11 Glass UI:** Four selectable ambient themes (**Dusk Fjord** default, **Midnight Vinyl**, **Mist Porcelain**, **Win11 Acrylic**).

---

## 1. Visual Results — Public Benchmarks & 18MP Cross-Device Captures

### A. Public Benchmark Visual Comparisons (`UHDM 4K` & `FHDMi 1080p`)

Unseen test/validation pairs evaluated side-by-side against ground truth (DirectML FP16 ONNX engines `PMRNet v3` & `ID-PMRNet v4`, `2.5×` zoom insets):

![Official UHDM 4K Test Split Comparisons](assets/showcase/public_uhdm_4k_showcase.jpg)

*Official **UHDM 4K test split** (unseen in training): dense curved moiré on ice (`0080`, `+9.21 dB`), translucent dragonfly wing venation (`0060`, `+6.26 dB`), and rainbow banding across fine kitten fur (`0020`, exposure-aligned `29.03 / 29.01 dB`).*

![Official FHDMi 1080p Held-Out Validation Comparisons](assets/showcase/public_fhdmi_1080p_showcase.jpg)

*Official **FHDMi 1080p held-out validation split**: keynote backdrop (`12411`, `+4.31 dB`), tilted book typography (`12202`, illustrating `PMRNet v3` brightening toward digital GT vs. `ID-PMRNet v4` preserving camera paper exposure), and low-light indoor scene (`12256`, `+6.09 dB`).*

### B. Cross-Device 18MP Real-World Results (Canon EOS 100D)

Every showcase below comes from our self-captured handheld **Canon EOS 100D DSLR (`5184×3456` / `3456×5184`)** out-of-domain stress-test suite (`samples/manifest.csv`), with each image paired to the visually best-performing model after `1:1` native-pixel auditing (`PMRNet-v7.1`, `PMRNet-v7.2`, and `ID-PMRNet v4`).

### Highlight Zoom-Inset Comparisons

| Music UI — Red Gradient + Lyrics (`PMRNet-v7.1`) | Game UI — Scroll Ink & Calligraphy (`PMRNet-v7.2`) |
| :---: | :---: |
| ![ui_02_02](assets/showcase/ui_02_02_collage.jpg) | ![ui_03_01](assets/showcase/ui_03_01_collage.jpg) |

| Stylized 2D Clouds (`PMRNet-v7.2`) | Academic Paper — Uniform Zero-Halo White (`PMRNet-v7.2`) |
| :---: | :---: |
| ![game_01_01](assets/showcase/game_01_01_collage.jpg) | ![text_04_01](assets/showcase/text_04_01_collage.jpg) |

| Destined One — Snowy Temple (`ID-PMRNet v4`) | Destined One & Kang-Jin Loong (`ID-PMRNet v4`) |
| :---: | :---: |
| ![game_u05_01](assets/showcase/game_u05_01_collage.jpg) | ![game_u06_01](assets/showcase/game_u06_01_collage.jpg) |

| Brick Architecture (`PMRNet-v7.2`) | Milky Way Night Sky — Full Star Preservation (`ID-PMRNet v4`) |
| :---: | :---: |
| ![game_u01_01](assets/showcase/game_u01_01_collage.jpg) | ![photo_03_02](assets/showcase/photo_03_02_v4_collage.jpg) |

---

## 2. PMRNet Architecture Evolution (`v3/v4` → `v7.2` → `v8`)

![PMRNet v7.2 and v8 Architecture](assets/showcase/architecture_v72_v8.svg)

### A. Production Dual-Engine Models (`PMRNet v3` & `ID-PMRNet v4`, `6.08M`)
Built on ECCV 2022 **ESDNet (`5.93M`)** inside `pmr_net/model.py` and shipped in **PMR Studio v0.2.0**:
- **Zero-Init `HybridCSAF` + `Zero-DC Haar` Frequency Head:** Blends global and `8×8` local multi-scale context (`bake_for_deploy()` eliminates FP16 `Tanh` warnings across DirectML/CPU) while refining high-frequency subbands with `dy_ll = 0` so fine typography stays crisp without exposure drift.
- **`PMRNet v3` (Joint UHDM 4K + FHDMi 1080p):** Beats Baseline ESDNet by **`+1.29 dB` / `-19.4%` LPIPS** on raw FHDMi 1080p and lifts Clean-Identity fidelity by **`+5.0–6.2 dB`**.
- **`ID-PMRNet v4` (Illumination-Decoupled):** Slashes 18MP document local white-halo nonuniformity by **4.7×** (`+0.1240 → +0.0263`), reaches **`31.04 dB` (4K) / `36.19 dB` (1080p)** Clean-ID fidelity, and preserves full Milky Way starfields and snow-scene exposure without tile seams.

### B. Next-Gen Efficient 5-Level Backbone (`PMRNet-v7.1`, `v7.2`, & `v7.3`, `pmr_net/model_v7.py`)
Engineered to surpass 2025 #1 SOTA **MZNet-M (`12.61M / 0.735T`, `9.27 GB` 4K VRAM, non-ONNX `cumsum` TLC)** under strictly lower compute, half the 4K VRAM, and 100% native DirectML FP16 ONNX compatibility:
- **Bidirectional Optimal-Order `FactorizedFFSC`:** Exploits linear commutativity between bilinear resizing and `1×1` projection — projecting *before* upsampling (`small → big`) and downsampling *before* projecting (`big → small`). Mathematically identical to MZNet's dense 480-ch `FFSC`, while slashing 4K H/2 skip DRAM by **14×**, cutting **4K Peak VRAM by ~50% (`9.27 GB → 4.63–4.76 GB`)**, and saving `-0.053T` MACs for free.
- **Zero-Hole `AAMSDABv2 / v3` (`PMRNet-v7.2 / v7.3`, `12.24–12.40M / 0.696–0.704T`):** Replaces MZNet's sparse dilated comb filters (`d=1, 4, 9` → `188–293×` 18MP FFT spikes) with cross-chromatic `3×3`, hole-free `7×7` isotropic (`5×5 + d=3`), and sequential solid-2D large kernels (`id + 1×K + K×1 + K×K`), beating `MZNet-M` by **`+0.194 dB`** on `768×768` (`v7.3`) and achieving the cleanest 18MP DSLR portrait (`game_02_02` chroma `1.052` vs `1.185`, FFT `-31%`).
- **100% Native DirectML FP16 ONNX:** Zero `cumsum` TLC, zero custom `autograd.Function`, zero `Tanh`, zero `Erf` (`23.80–24.10 MB`, 21–24 native ops, 0 `TracerWarning`).

### C. Physics-Driven Spectral-Spatial Research (`PMRNet-v8.0` & **`PMRNet-v8.1 / SpecNotch v2 AFG`**, `pmr_net/model_v8.py`)
Directly solves the empirical failure laws uncovered across 4K, 1080p, LCDMoiré, and 18MP cross-device testing — and **breaks the Standardized 15-Epoch Gate across ALL 3 public benchmarks (`9/9` metrics vs. `MZNet-M`) at `11.33M / 0.697T / 4.00 GB VRAM` (`-56.9%` VRAM!)**:
1. **`COLA-LSAN v2` (Constant-Overlap-Add Local Spectral Adaptive Notch):** Exact analytical 50%-overlapping Hann-windowed `8×8` 2D-DCT (`stride=4`, `sin² + cos² ≡ 1`, bit-exact reconstruction error `1.67×10⁻⁶`, pure `Conv2d`/`ConvTranspose2d` ONNX FP16 native) deployed at `H/4 → H/32` (`32 px – 256 px` wavelengths), isolating narrowband moiré spikes via 2D Spectral Prominence `P(u,v) = ReLU(log(1+F²) - Avg3×3_nbr)` with hard-wired Zero-DC Protection (`M_AC[0,0] = 0`) and physically initialized narrowband notch (`bias = -2.0`). Removing `H/2` COLA slashes 4K peak VRAM from **`9.97 GB → 4.00 GB` (`-59.9%`)**.
2. **Adaptive Frequency-Gated Output Head (`AFG-Head`):** `out = x_lp + g_hf(f) · (x - x_lp) + Δ`, where `x_lp` is an analytical `Binomial 3×3` Nyquist-zero low-pass skip (`H(π) = 0`) and `g_hf ∈ (0, 1)` is learned end-to-end without supervision — shutting off 1-px LCD grid leakage (`g_hf → 0`, boosting Val50 SSIM `+0.0211` and `0080` SSIM `+0.118`!) while opening selectively on crisp edges and clean photos (rescuing `Clean-ID-50` by **`+2.10 dB`** over `v8.0` and cutting LPIPS `-0.0266`).
3. **Hierarchical Scale-Invariant Context (`FastLocalWindowSCA` + `HybridLocalGlobalSCA`):** Strictly local fixed-radius windows at `H/2..H/8` (zero global pooling, zero tile seams) paired with bounded learned local-global residual modulation (`loc + σ(α)(glob - loc)`) ONLY at `H/16 & H/32` — capturing both #1 in-domain UHDM 4K (`22.081 dB`) and strong zero-shot cross-dataset generalization on FHDMi (`19.073 dB`) & LCDMoiré (`20.734 dB`, with pure-local `v8.0` hitting **`22.093 dB`, `+1.912 dB` over `MZNet-M`**).

---

## 3. Benchmarks, 15-Epoch Gate Leaderboard & Deployment

### Standardized 15-Epoch Architecture Gate (UHDM 4K + Zero-Shot FHDMi & LCDMoiré, Seed=2026)

Every architecture below is trained from scratch on **UHDM 4K only** under the **exact same 15-epoch gate protocol** (`33,750 steps`, `BS=2`, `768×768` official UHDM no-rot90/no-flip, official `1.0*(L1 + VGG224_relu3_3)` 3-scale loss, `Adam 4e-4 → 1e-5 Cosine, betas=(0.9, 0.9), wd=0, warmup=300, clip=5.0, EMA=0.998`), then evaluated in-domain on **UHDM 4K Val50** AND **zero-shot** on **FHDMi 1080p (200 pairs)** and **LCDMoiré AIM19 (100 pairs)**:

| Model | Params (M) | 4K MACs (T) | 4K `fp32` ms / VRAM | ONNX FP16 | **UHDM Val50 PSNR / SSIM / LPIPS** | **Zero-Shot FHDMi PSNR / SSIM ↑** | **Zero-Shot LCDMoiré PSNR / SSIM ↑** | `ui@18MP` chroma ↓ | `game@18MP` chroma ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PMRNet-v8.1 (SpecNotch v2 AFG)`** | **11.33** | 0.697 | 795 ms / **4.00 GB** | **22.39 MB** (30 ops) | **`22.081 dB`** / `0.7712` / `0.2868` | `19.073` / `0.7193` | `20.734` / `0.8580` | `0.853` | `1.300` |
| **MZNet-M (Official, 2025)** | 12.61 | 0.735 | 704 ms / 9.27 GB | Unsupported (`cumsum`/LN) | `21.936 dB` / `0.7501` / `0.2986` | `18.988` / `0.7179` | `20.181` / `0.8051` | `0.913` | `1.185` |
| **PMRNet-v7.1 (Pure Local)** | 16.03 | 0.862 | 602 ms / 4.66 GB | 31.12 MB (24 ops) | `21.727 dB` / `0.7497` / `0.2871` | `19.006` / `0.7183` | `20.895` / `0.8149` | `0.964` | `1.208` |
| **PMRNet-v7.3 (Solid-2D Full-SCA)** | 12.40 | 0.704 | 678 ms / 4.63 GB | 24.10 MB (21 ops) | `21.723 dB` / `0.7501` / `0.3075` | `18.669` / `0.7172` | `19.732` / `0.8114` | `0.885` | **`1.052`** |
| **PMRNet-v7.2 (Hexagon Strip)** | 12.24 | **0.696** | 601 ms / 4.76 GB | 23.80 MB (24 ops) | `21.679 dB` / `0.7526` / `0.2868` | `18.797` / `0.7184` | `20.968` / `0.8293` | `0.902` | `1.218` |
| **PMRNet-v7 (Global Gates)** | 18.16 | 0.869 | 624 ms / 4.68 GB | 35.23 MB (28 ops) | `21.657 dB` / `0.7494` / `0.3167` | — | — | `1.006` | `1.310` |
| **PMRNet-v7.4 (Solid-2D Full23 AFG)** | 12.41 | 0.704 | 697 ms / 4.50 GB | 24.13 MB (24 ops) | `21.508 dB` / `0.7641` / `0.2874` | `18.681` / `0.7222` | `20.532` / `0.8457` | `0.924` | `1.162` |
| **PMRNet-v8.0 (Pure-Local COLA)** | 11.52 | 0.728 | 708 ms / 9.97 GB | 22.80 MB (31 ops) | `21.149 dB` / `0.7624` / `0.3134` | **`19.309 (+0.32!)`** / `0.7215` | **`22.093 (+1.91!)`** / `0.8678` | `0.946` | `1.204` |
| **PMRNet-v6.1 (Direct)** | 9.53 | 1.297 | 611 ms / 10.41 GB | 18.30 MB (Native FP16) | `21.005 dB` / **`0.7829`** / **`0.2806`** | `18.546` / **`0.7319`** | `19.983` / **`0.8891`** | **`0.693`** | `1.391` |
| **ESDNet-Base (ECCV 22)** | 5.93 | 2.221 | **426 ms** / 13.80 GB | 11.40 MB (Native FP16) | `20.599 dB` / `0.7785` / `0.2900` | `18.480` / `0.7282` | `19.785` / `0.8880` | `0.868` | `1.607` |

> **Four Empirically Proven Scientific Findings:**
> 1. **Triple-Crown 9/9 Metric Sweep (`PMRNet-v8.1` vs. `MZNet-M`):** With **`-10.1%` fewer parameters (`11.33M`)**, **`-5.2%` lower 4K MACs (`0.697T`)**, **`-56.9%` lower 4K peak VRAM (`4.00 GB` vs. `9.27 GB`)**, and **`22.39 MB` native DirectML FP16 ONNX**, **`PMRNet-v8.1`** decisively sweeps **all 9/9 metrics** (`PSNR / SSIM / LPIPS`) across **UHDM 4K** (`+0.145 dB / +0.0211 / -0.0118`), **Zero-Shot FHDMi** (`+0.085 dB / +0.0014 / -0.0039`), and **Zero-Shot LCDMoiré** (`+0.553 dB / +0.0529 / -0.0505`).
> 2. **Nyquist Residual-Skip Leakage Law & `AFG-Head`:** Raw `x + Δ` skips leak the 1-px LCD subpixel grid, while unconditional low-pass skips soften clean photos (`Clean-ID = 21.89 dB`). `PMRNet-v8.1`'s unsupervised `AFG-Head` spontaneously closes `g_hf → 0` on moiré backgrounds (`0080` SSIM `0.744 → 0.862`, `0030` `+0.84 dB / +0.066 SSIM`) while opening on crisp edges (`Clean-ID +2.10 dB → 23.99 dB`, LPIPS `0.3134 → 0.2868`).
> 3. **Cross-Device Overfitting vs. Physical Generalization:** On **zero-shot LCDMoiré AIM19** & **FHDMi 1080p**, `MZNet-M`'s global pooling collapses (`20.181 dB` LCDMoiré, `18.988 dB` FHDMi), whereas pure-local **`PMRNet-v8.0`** dominates both (**`22.093 dB`, `+1.912 dB`** on LCDMoiré; **`19.309 dB`, `+0.321 dB`** on FHDMi) and **`PMRNet-v8.1`**'s learned deep hybrid context (`α ∈ [0.22, 0.62]` at `H/16..H/32`) achieves the Pareto-optimal balance across both in-domain 4K and cross-dataset generalization.
> 4. **Controlled Ablation Proof (`v7.4` vs. `v8.1`):** `PMRNet-v7.4` shares `v8.1`'s exact Solid-2D mixer, full `23×23` `H/32` bottleneck, `FactorizedFFSC`, and `AFG-Head` with **`+1.08M` more params** and achieves the **lowest 768-crop train loss (`1.5054`)**, yet suffers `-0.075 dB` negative `768→4K` drift (`21.508 dB` UHDM, `18.681 dB` FHDMi) due to global `SCA` without `COLA-LSAN`. Replacing global `SCA` with `v8.1`'s **Hierarchical Local-Hybrid Context + `COLA-LSAN v2`** flips `768→4K` scaling to **`+0.396 dB`** and lifts UHDM **`+0.573 dB`**, FHDMi **`+0.392 dB`**, and LCDMoiré **`+0.202 dB`** with **1.08M fewer params** — conclusively isolating our physics modules as the source of the SOTA jump!

### Production Dual-Engine Quality (`PMRNet v3` & `ID-PMRNet v4` vs. Baseline ESDNet)

| Model (`Params`) | Raw FHDMi PSNR / SSIM / LPIPS | Aligned UHDM PSNR / SSIM / LPIPS | Aligned FHDMi PSNR / SSIM / LPIPS | Clean-ID (4K / 1080p) | 18MP `text_04_01` Halo Δ ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline ESDNet (`5.93M`) | `19.52` / `0.7636` / `0.1972` | **`24.81`** / `0.8212` / `0.1328` | `21.50` / `0.7711` / `0.1818` | `22.99` / `22.44 dB` | `+0.0563` |
| **`PMRNet v3`** (`6.08M`, default) | **`20.81`** / **`0.7844`** / **`0.1590`** | `24.76` / **`0.8227`** / **`0.1301`** | **`22.14`** / **`0.7832`** / **`0.1534`** | `28.00` / `28.61 dB` | `+0.1240` |
| **`ID-PMRNet v4`** (`6.08M`, faithful) | `18.35`* / `0.7627` / `0.1743` | `24.51` / `0.8180` / `0.1361` | `21.62` / `0.7782` / `0.1610` | **`31.04`** / **`36.19 dB`** | **`+0.0263` (4.7× ↓)** |

*\*`ID-PMRNet v4` preserves input camera exposure instead of mimicking smartphone ISP brightening, so raw unaligned pixel PSNR reflects exposure offset while aligned demoiréing and Clean-ID excel.*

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

# Verify hardware profile & DirectML FP16 ONNX export for PMRNet-v7.3 & PMRNet-v8.1
python pmr_net/verify_v73_v81.py --arch both

# Standardized 15-Epoch Gate benchmarks (UHDM 4K, Seed=2026)
python pmr_net/shootout_v81_15ep.py     # PMRNet-v8.1 SpecNotch v2 AFG (11.33M / 0.697T / 4.00 GB VRAM — #1 Gate-Breaker!)
python pmr_net/shootout_v73_15ep.py     # PMRNet-v7.3 Solid-2D Full-SCA (12.40M / 0.704T / 4.63 GB VRAM)
python pmr_net/shootout_v72_15ep.py     # PMRNet-v7.2 Hexagon Strip (12.24M / 0.696T / 4.76 GB VRAM)
python pmr_net/gate15_backfill.py       # ESDNet-Base & PMRNet-v6.1 backfill

# Cross-dataset FHDMi / LCDMoiré (AIM19) evaluation
python pmr_net/eval_lcdmoire.py --dataset fhdmi
python pmr_net/eval_lcdmoire.py --dataset lcdmoire --data-dir /path/to/lcdmoire

# Export ONNX / Build TensorRT FP16 Engine
python deploy/export_onnx.py --output outputs/deploy/esdnet_base.onnx
python deploy/build_trt.py --onnx outputs/deploy/esdnet_base.onnx --precision fp16 --output outputs/deploy/esdnet_fp16.engine
```

Offline static result gallery (no server or GPU needed): open [`gallery/index.html`](gallery/index.html).

---

## 6. Repository Layout

```text
PMR/
├── README.md                     # English homepage
├── docs/readme/README_CN.md      # Simplified Chinese README (中文主页)
├── desktop_app/                  # PMR Studio v0.2.0 (pywebview frameless UI, DirectML engine, PyInstaller build)
├── pmr_net/                      # PMRNet v3/v4, v6.1, v7–v7.3, v8.0/v8.1 (COLA-LSAN + AFG-Head), 15-ep gate & evals
├── deploy/                       # Dynamic ONNX export, TensorRT 10.x builder, zero-copy IO-Binding, 7-backend bench
├── baselines/UHDM/               # Upstream ECCV 2022 ESDNet baseline + modernized CLI & physics_ops.py
├── scripts/                      # Best-of-breed showcase builder, zoom-inset collages, wipe GIFs & HTML gallery
├── assets/showcase/              # README wipe GIFs, zoom collages, architecture & pipeline SVGs, PMR Studio UI
├── gallery/index.html            # Self-contained offline static HTML result gallery
├── samples/manifest.csv          # Curated 16-sample cross-device Canon 18MP DSLR evaluation manifest
└── app.py                        # Local Gradio 6 interactive web demo
```

---

## 7. Acknowledgements & Upstream Baselines

- Xin Yu, Peng Dai, Wenbo Li, Lan Ma, Jiajun Shen, Jia Li, and Xiaojuan Qi, *"Towards Efficient and Scale-Robust Ultra-High-Definition Image Demoiréing"*, **ECCV 2022** (`arXiv:2207.09935`). Upstream license & provenance: [baselines/UHDM/UPSTREAM.md](baselines/UHDM/UPSTREAM.md) / [LICENSE.md](baselines/UHDM/LICENSE.md) (Apache-2.0).
- Official 2025 `MZNet` benchmark reference (`arXiv:2507.22407`) used solely for fair head-to-head evaluation under identical 15-epoch gate protocols.
