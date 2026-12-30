<div align="center">

# Photo & Video Moiré Removal (`PMR`)

### Next-generation efficient neural demoiréing (`PMRNet v3–v8`) & standalone Windows DX12 desktop studio.

Erase screen-capture moiré stripes, LCD pixel grids, and camera veiling glare on **18MP DSLR photos** and **1080p/4K handheld game recordings** — locally on your own GPU or CPU.

[Download PMR Studio v0.3.0](https://github.com/Abysstree/PMR/releases/tag/v0.3.0) · [Visual Showcase](#1-visual-results--public-benchmarks--18mp-cross-device-captures) · [Architectures (`v3–v8`)](#2-pmrnet-architecture-evolution-v3v4--v72--v8) · [15-Ep Gate Leaderboard](#3-benchmarks-paper-grade-audit--deployment) · [Quick Start](#5-quick-start)

<p>
  <strong>🇬🇧 English</strong> · <a href="docs/readme/README_CN.md">🇨🇳 简体中文</a>
</p>

<p>
  <a href="https://github.com/Abysstree/PMR/releases/tag/v0.3.0"><img src="https://img.shields.io/badge/release-v0.3.0-3b82f6?style=flat-square" alt="Release v0.3.0"></a>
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

## PMR Studio v0.3.0 — Standalone Desktop App (Windows x64)

No Python, CUDA, or command line required. Download [`PMRStudio-v0.3.0-win64.zip`](https://github.com/Abysstree/PMR/releases/tag/v0.3.0) (`188.2 MB`), unzip, and run `PMRStudio.exe` directly on **any NVIDIA, AMD, or Intel DX12 GPU** (with automatic FP16 CPU fallback).

![PMR Studio Photo Processing UI](assets/showcase/pmr_studio_v02_photo.png)

- **Triple Built-In DirectML FP16 Engines (`v8.2` + `v4`):**
  - **`v8.2 防爆 Ep 100` (Default, `24.16 MB`):** Forked `LKA-only C¹ Soft-Knee` (`±16384` FP16 NaN guard) reaching `22.79 dB` UHDM-500 / `20.66 dB` unseen FHDMi-2019 with **`0 / 2,619` activation explosions**.
  - **`v8.2 原版 Ep 100` (Backup, `24.03 MB`):** Unmodified 100-ep `PMRNet-v8.2` (`22.80 dB` UHDM-500), faster DirectML inference without Soft-Knee ops.
  - **`v4 原色 ID-PMRNet` (Legacy Faithful, `11.85 MB`):** Illumination-decoupled engine for maximum camera exposure faithfulness, zero document white halo, and full night-sky star preservation.
- **Native `1.0×` Uncompressed Default + Automatic Lossless Tiling + Small-Image COLA Guard:** Processes photos and videos at full native resolution by default (`0.75×` / `0.65×` strictly user opt-in for coarse macro grids); 18MP DSLR images (`>2560 px`) automatically tile seamlessly at `2048 px` with `128 px` feathered overlap, and sub-256px crops are safely reflect-padded for `COLA-LSAN`.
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

### B. Next-Gen Efficient Pure-Spatial 5-Level Backbone (`PMRNet-v7.1` → **`PMRNet-v7.5`**, `pmr_net/model_v7.py`)
Pure-spatial engineering track (zero DCT/frequency ops) designed as a drop-in, ONNX-native replacement for 2025 SOTA **MZNet-M (`12.61M / 0.735T`, `9.26 GB` steady 4K VRAM, non-ONNX `cumsum` TLC)** at less than half the VRAM:
- **Bidirectional Optimal-Order `FactorizedFFSC`:** Projects *before* upsampling (`small → big`) and downsamples *before* projecting (`big → small`), algebraically lossless (`140.84 dB` equivalence vs. MZNet's dense 480-ch `FFSC`). Isolated-subprocess attribution confirms this drop-in fusion operator alone cuts unmodified official `MZNet-M`'s steady 4K `fp32` VRAM by **`-65.2%` (`9.26 GB → 3.22 GB`; reserved `11.56 → 3.86 GB`)**; `PMRNet-v7.5` holds **`4.00 GB` steady (`-56.8%` vs. original `MZNet-M`)** while investing `+0.78 GB` into solid-2D/Diff-TLC quality and native ONNX deployability.
- **Zero-Hole Solid-2D `AAMSDABv5` + Full `23×23` `H/32`:** Replaces MZNet's sparse `d=9` comb filters with fixed 4-ch cross-chromatic `3×3`, hole-free `7×7` isotropic (`5×5 + d=3`), and sequential solid-2D large kernels (`id + 1×K + K×1 + K×K`), paired with **`AFG-Head`** (`0.001M` params) to block 1-px LCD grid leakage.
- **ONNX-Native Differentiable TLC (`PMRNet-v7.5`, `12.41M / 0.721T` conv/matmul MACs / `4.00 GB` steady VRAM):** Replaces both MZNet's non-ONNX `cumsum` TLC and `v7.4`'s global `SCA` with `0.5×` smooth-envelope `_FastLocalSCA (H/2, H/4)` + bounded `_HybridSpatialSCA (H/8..H/32)` — achieving **#1 15-ep Full-500 / Unseen-450 UHDM PSNR (`21.341 / 21.268 dB`)**, **`p < 10⁻⁶⁴` SSIM & `p < 10⁻¹¹` LPIPS wins**, and **`+0.279 dB` / `+0.783 dB` statistically significant zero-shot wins** on official FHDMi-2019 & LCDMoiré-100 in **`24.28 MB`** native DirectML FP16 ONNX (26 ops, 0 `Tanh/Erf/CumSum`).

### C. Physics-Driven Spectral-Spatial Flagship (`PMRNet-v8.0` → **`PMRNet-v8.1` & `PMRNet-v8.2`**, `pmr_net/model_v8.py`)
Original physics-driven spectral-spatial framework delivering **`-56.8%` steady 4K VRAM (`4.00 vs 9.26 GB`)**, lower conv/matmul MACs (`0.699–0.710T vs 0.735T / 0.808T`), native DirectML FP16 ONNX, and statistically overwhelming perceptual & cross-dataset generalization:
1. **Macro `COLA-LSAN` (`v8.1` on `H/4..H/32`, `v8.2` focused on `H/8..H/32`):** Exact analytical 50%-overlapping Hann-windowed `8×8` 2D-DCT (`stride=4`, `sin² + cos² ≡ 1`, reconstruction error `1.43×10⁻⁶`, pure `Conv2d`/`ConvTranspose2d` ONNX FP16 native) with 2D Spectral Prominence `P(u,v) = ReLU(log(1+F²) - Avg3×3_nbr)` and hard-wired Zero-DC Protection (`M_AC[0,0] = 0`).
   - **`PMRNet-v8.1` (`11.33M / 0.710T / 4.00 GB`)** achieves **#1 15-ep UHDM Full-500 & Unseen-450 SSIM (`0.7666 / 0.7661`, `416W/34L`, `p=1.6e-64`) and LPIPS (`0.2772 / 0.2760`, `322W/128L`, `p=6.3e-25`)**, and significantly beats both `v7.5` (`LPIPS p=2.1e-11`) and `v8.2` (`SSIM p=7.5e-28`, `LPIPS p=2.0e-9`) on UHDM Unseen-450.
   - **`PMRNet-v8.2` (`12.16M / 0.699T / 703.5 ms` median / `4.00 GB`)** ties `MZNet-M (TLC=Off 706.7 ms)` and beats official `MZNet-M (TLC=On 768.1 ms)` by `-8.4%`, cures `v8.1`'s warm skin cast on 18MP DSLR portraits, and significantly beats `MZNet-M` (`+0.415 dB, p=9.8e-57`), `v8.1` (`+0.143 dB, p=1.5e-20`), and `v7.5` (`+0.136 dB, p=2.1e-13`) on **strictly unseen official FHDMi-2019 (`2,019` test pairs)**.
2. **Adaptive Frequency-Gated Output Head (`AFG-Head`):** `out = x_lp + g_hf(f) · (x - x_lp) + Δ` (`Binomial 3×3` Nyquist-zero low-pass skip `H(π) = 0`) eliminates 1-px LCD grid leakage without supervision (`SSIM +0.012–0.017`, `p < 10⁻⁵²` across 450 held-out 4K images).
3. **Hierarchical Scale-Invariant Context (`FastLocalWindowSCA` + `HybridLocalGlobalSCAv2`):** Strictly local fixed-radius windows at `H/2..H/4` paired with `0.5×` smooth-envelope bounded local-global residual modulation at `H/8..H/32`.

---

## 3. Benchmarks, Paper-Grade Audit & Deployment

### A. Rigorous Paper-Grade Unified Audit (Pure IEEE `fp32` · Official Centered Pad · 20-Iter Median HW)

Every model below is evaluated in a **single unified GPU session** (`TF32=False`, `autocast=False`, exact ECCV 2022 centered mean padding `_pad_official`, PyTorch `FlopCounterMode` conv/matmul MACs, 20-iteration median latency & pre-/post-warmup VRAM under identical `cudnn.benchmark` flags). UHDM-500 is split into **`Val50` (screening slice)** and **`Unseen-450` (never used for quantitative tuning; ~13/450 overlap with visual/sub20 checks)**, alongside **strictly unseen official FHDMi-2019 Test (`2,019` zero-shot pairs)** and **official LCDMoiré-100 Validation (`100` zero-shot pairs)** with 10,000-resample Paired Bootstrap 95% CIs vs. the strongest 15-ep `MZNet-M` anchor:

| Model (All 15ep, Seed=2026) | Params / Conv+MM MACs | 4K `fp32` Med. ms (`bench=T/F`) | 4K VRAM Steady (Res.) | **UHDM Full-500 PSNR / SSIM / LPIPS** | **UHDM Unseen-450 PSNR / SSIM / LPIPS** | **Official FHDMi-2019 (Unseen, `N=2019`)** | **Official LCDMoiré-100 (Zero-Shot, `N=100`)** | Clean-ID-50 `fp32` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PMRNet-v7.5`** *(Pure-Spatial)* | `12.41M` / `0.721T` | `718.0` / `725.0 ms` | **`4.00 GB`**‡ (`4.90–5.28G`) | **`21.341`** / `0.7656`\* / `0.2823`\* | **`21.268`** / `0.7653`\* / `0.2810`\* | `20.323`\* / `0.7493`\* / `0.2964` | **`20.961`**\* / `0.8535`\* / `0.2435`\* | `23.97 dB` |
| **`PMRNet-v8.1`** *(COLA H/4..32)* | **`11.33M`** / `0.710T` | `737.5` / `741.6 ms` | **`4.00 GB`** (`5.21–5.72G`) | `21.322` / **`0.7666`**\* / **`0.2772`**\* | `21.244` / **`0.7661`**\* / **`0.2760`**\* | `20.316`\* / `0.7470`\* / `0.2935`\* | `20.721`\* / **`0.8585`**\* / **`0.2337`**\* | `24.02 dB` |
| **`PMRNet-v8.2`** *(Macro-COLA)* | `12.16M` / **`0.699T`** | **`703.5`** / `718.2 ms` | **`4.00 GB`** (`5.47G`) | `21.290` / `0.7624`\* / `0.2864` | `21.200` / `0.7620`\* / `0.2852` | **`20.459`**\* / **`0.7502`**\* / **`0.2876`**\* | `20.757`\* / `0.8546`\* / `0.2492`\* | `23.96 dB` |
| `MZNet-M` *(TLC=Off, Strongest UHDM)* | `12.61M` / `0.735T` | `706.7` / **`705.6 ms`** | `9.26 GB` (`11.59–11.74G`) | `21.297` / `0.7497` / `0.2880` | `21.211` / `0.7496` / `0.2869` | `20.017` / `0.7404` / `0.2967` | `20.178` / `0.8063` / `0.2830` | **`24.60 dB`** |
| `MZNet-M` *(TLC=On, Official Local)* | `12.61M` / `0.808T` | `768.1` / `760.1 ms` | `9.26 GB` (`11.71G`) | `21.232` / `0.7490` / `0.2882` | `21.162` / `0.7489` / `0.2872` | `20.044` / `0.7398` / `0.2968` | `20.178` / `0.8063` / `0.2830` | `24.13 dB` |
| *Reference: `PMRNet-v8.2 (Ep 30)`†* | `12.16M` / `0.699T` | `703.5` / `718.2 ms` | `4.00 GB` (`5.47G`) | `21.482` / `0.7724` / `0.2714` | `21.412` / `0.7719` / `0.2705` | `20.423` / `0.7573` / `0.2816` | `20.294` / `0.8451` / `0.2647` | **`25.05 dB`** |

*\* = 10,000-resample Paired Bootstrap 95% CI strictly beats the strongest 15-ep `MZNet-M` anchor (`TLC=Off` on UHDM/LCDMoiré; `TLC=On` on FHDMi). †Fixed `milestone_ep030.pth` checkpoint (2× budget, NOT equal-epoch to 15-ep baselines; `best_val50.pth` is never used for paper reporting). ‡With `cudnn.benchmark=True` in PyTorch, `v7.5` transiently allocates `9.98 GB` during first-pass cuDNN autotuning before settling to `4.00 GB` steady (`bench=False`: `4.00 GB` throughout; DirectML/ONNX unaffected).*

> **Verified Scientific Takeaways & Honest Limitations (`exp31_rigorous_paper_audit`):**
> 1. **Hardware `-56.8%` Steady VRAM & Lower Conv/MatMul MACs Confirmed; Latency Tied with `TLC=Off`:** In unified 20-iter profiling, `MZNet-M` genuinely requires `9.26 GB` steady (`11.59–11.74 GB` reserved) under both `cudnn.benchmark=True/False`, whereas `v7.5 / v8.1 / v8.2` hold **`4.00 GB` steady (`4.90–5.72 GB` reserved)** with lower `FlopCounterMode` conv/matmul MACs (`0.699–0.721T` vs `0.735T / 0.808T`). `v8.2` (`703.5 ms`) is statistically tied with `MZNet-M (TLC=Off 706.7 ms)` and `-8.4%` faster than official `MZNet-M (TLC=On 768.1 ms)`.
> 2. **UHDM Unseen-450 Structural/Perceptual Sweep vs. Single-Seed PSNR Noise:** On 450 held-out 4K images, `v7.5` (`418W/32L` SSIM, `p=1.1e-65`; `304W/145L` LPIPS, `p=1.4e-11`) and `v8.1` (`416W/34L` SSIM, `p=1.6e-64`; `322W/128L` LPIPS, `p=6.3e-25`) decisively beat `MZNet-M`, while single-seed PSNR margins (`v7.5 +0.057 dB`, `v8.1 +0.033 dB`) still have 95% CIs crossing 0 (multi-seed validation planned). Between our own models on Unseen-450, `v8.1` vs `v8.2` PSNR difference (`0.044 dB`, `p=0.245`) is not statistically significant, whereas `v8.1` significantly beats both `v8.2` (`SSIM p=7.5e-28`, `LPIPS p=2.0e-9`) and `v7.5` (`SSIM p=0.021`, `LPIPS p=2.1e-11`) on structural/perceptual quality.
> 3. **Overwhelming Strictly-Unseen Cross-Dataset Generalization (`N=2,019` Official FHDMi):** On the **2,019 strictly unseen official FHDMi test images**, `PMRNet-v8.2` beats `MZNet-M (TLC=On)` by **`+0.415 dB` (`95% CI [+0.360, +0.472]`, `p=9.8e-57`, `1306W/713L`)**, **`+0.0105` SSIM (`1656W/363L`, `p=2.4e-171`)**, and **`-0.0092` LPIPS (`p=9.0e-64`)**, and also significantly beats `v8.1` (`+0.143 dB`, `p=1.5e-20`) and `v7.5` (`+0.136 dB`, `p=2.1e-13`) on all three metrics. On **LCDMoiré-100**, all three beat `MZNet-M` by `+0.54–0.78 dB` (`v8.2` wins SSIM `100/100`).
> 4. **Honest Trade-offs & Ep 30 Diagnostic:** At 15 epochs, `MZNet-M (TLC=Off)` retains higher `Clean-ID-50` (`24.60` vs `23.96–24.02 dB`, surpassed by `v8.2 Ep30` at `25.05 dB`) and slightly smaller `|dx(Pred) - dx(GT)|` (`0.0085` vs `0.0086–0.0089`). On `MZNet-M 15ep`, TLC's UHDM PSNR drop (`-0.065 dB`, `p=0.23`) is not statistically significant while SSIM (`p=1.4e-6`) and `Clean-ID` (`-0.47 dB`) drop significantly. At `v8.2 Ep 30` (still un-annealed at `lr=3.19e-4`), LCDMoiré dropped `-0.46 dB` (`64/100` images) primarily from conservative global exposure retention on dark-gray synthetic documents (`000065/000075/000080`: uniform `-25..-51/255` RGB offset vs pure-white GT, crisp artifact-free output) plus one isolated localized ringing spot on `000023` — currently being tracked through Ep 60 / 100 cosine annealing.

### B. 15-Epoch Fast Screening Gate Archive (12 Architectures, `Val50-4K` `bf16` Screening Slice)

*Note: Table B records rapid `Val50-4K` (`bf16` reflect-pad) architecture exploration across all 12 iterations; `FHDMi-200` below is a 200-image zero-shot slice from FHDMi-train (NOT official FHDMi-2019 — see Table A above for official paper-grade numbers).*

| Model | Params (M) | Conv+COLA MACs (T) | ONNX FP16 | `Val50-4K` (`bf16`) PSNR / SSIM / LPIPS | `FHDMi-train-200` (Internal Slice) | `LCDMoiré-100` (`bf16`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PMRNet-v8.1 (SpecNotch v2 AFG)`** | **11.33** | 0.697 | **22.39 MB** (30 ops) | **`22.081 dB`** / `0.7712` / `0.2868` | `19.073` / `0.7193` | `20.734` / `0.8580` |
| **`PMRNet-v8.2 (SpecNotch v3 Macro-COLA)`** | 12.16 | **0.694** | **23.97 MB** (30 ops) | `22.068 dB` / `0.7654` / `0.2963` | **`19.322`** / `0.7242` | `20.823` / `0.8534` |
| **`PMRNet-v7.5 (Pure-Spatial Diff-TLC)`** | 12.41 | 0.721 | **24.28 MB** (26 ops) | `22.017 dB` / `0.7676` / `0.2932` | `19.290` / `0.7255` | `20.999` / `0.8528` |
| **MZNet-M (Official, 2025 Anchor)** | 12.61 | 0.735 | Unsupported (`cumsum`/LN) | `21.936 dB` / `0.7501` / `0.2986` | `18.988` / `0.7179` | `20.181` / `0.8051` |
| **PMRNet-v7.1 (Pure Local)** | 16.03 | 0.862 | 31.12 MB (24 ops) | `21.727 dB` / `0.7497` / `0.2871` | `19.006` / `0.7183` | `20.895` / `0.8149` |
| **PMRNet-v7.3 (Solid-2D Full-SCA)** | 12.40 | 0.704 | 24.10 MB (21 ops) | `21.723 dB` / `0.7501` / `0.3075` | `18.669` / `0.7172` | `19.732` / `0.8114` |
| **PMRNet-v7.2 (Hexagon Strip)** | 12.24 | 0.696 | 23.80 MB (24 ops) | `21.679 dB` / `0.7526` / `0.2868` | `18.797` / `0.7184` | `20.968` / `0.8293` |
| **PMRNet-v7 (Global Gates)** | 18.16 | 0.869 | 35.23 MB (28 ops) | `21.657 dB` / `0.7494` / `0.3167` | — | — |
| **PMRNet-v7.4 (Solid-2D Full23 AFG)** | 12.41 | 0.704 | 24.13 MB (24 ops) | `21.508 dB` / `0.7641` / `0.2874` | `18.681` / `0.7222` | `20.532` / `0.8457` |
| **PMRNet-v8.0 (Pure-Local COLA)** | 11.52 | 0.728 | 22.80 MB (31 ops) | `21.149 dB` / `0.7624` / `0.3134` | `19.309` / `0.7215` | **`22.093`** / `0.8678` |
| **PMRNet-v6.1 (Direct)** | 9.53 | 1.297 | 18.30 MB (Native FP16) | `21.005 dB` / **`0.7829`** / **`0.2806`** | `18.546` / **`0.7319`** | `19.983` / **`0.8891`** |
| **ESDNet-Base (ECCV 22)** | 5.93 | 2.221 | 11.40 MB (Native FP16) | `20.599 dB` / `0.7785` / `0.2900` | `18.480` / `0.7282` | `19.785` / `0.8880` |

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

Download [`PMRStudio-v0.3.0-win64.zip`](https://github.com/Abysstree/PMR/releases/tag/v0.3.0), extract anywhere, and double-click `PMRStudio.exe`.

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

# Verify hardware profile & DirectML FP16 ONNX export for PMRNet-v7.5 & PMRNet-v8.2
python pmr_net/verify_v73_v81.py --arch v75_v82

# Standardized 15-Epoch Gate benchmarks (UHDM 4K, Seed=2026; supports lossless --resume & --max-hours!)
python pmr_net/shootout_gate15_v2.py --arch v82 --resume   # PMRNet-v8.2 (12.16M / 0.699T / 4.00GB steady)
python pmr_net/shootout_gate15_v2.py --arch v75 --resume   # PMRNet-v7.5 (12.41M / 0.721T / 4.00GB steady)
python pmr_net/shootout_v81_15ep.py                        # PMRNet-v8.1 (11.33M / 0.710T / 4.00GB steady)
python pmr_net/gate15_backfill.py                          # ESDNet-Base & PMRNet-v6.1 backfill

# Paper-grade unified audit (pure IEEE fp32, official pad, Unseen-450, official FHDMi-2019, LCDMoire-100, 20-iter HW)
python pmr_net/audit_rigorous_paper.py --hw-runs 20 --datasets uhdm,fhdmi,lcdmoire

# Lossless resumable long-run milestones (Ep 30 / 60 / 100)
python pmr_net/train_long_milestones.py --arch v82 --epochs 100 --milestones 30,60,100 --resume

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
├── desktop_app/                  # PMR Studio v0.3.0 (pywebview frameless UI, 3x DirectML FP16 engines, PyInstaller build)
├── pmr_net/                      # PMRNet v3/v4, v6.1, v7–v7.6, v8.0–v8.3 (COLA-LSAN + AFG-Head + Bounded-LKA), 15-ep gate & audits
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
