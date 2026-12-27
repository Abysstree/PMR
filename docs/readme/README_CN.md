<div align="center">

# 照片与视频去摩尔纹（`PMR`）

### 新一代高效神经网络去摩尔纹（`PMRNet v3–v8`）· 开箱即用的 Windows DX12 桌面端工作室

在本地 GPU 或 CPU 上一键消除 **18MP 单反屏摄照片** 与 **1080p/4K 手机屏摄游戏视频** 中的彩虹摩尔纹、LCD 像素点阵与反光灰雾。

[下载 PMR Studio v0.2.0](https://github.com/Abysstree/PMR/releases/tag/v0.2.0) · [视觉效果对比](#1-视觉效果对比公开基准--18mp-跨设备实拍) · [网络架构演进（`v3–v8`）](#2-pmrnet-网络架构演进v3v4--v72--v8) · [15 轮闸门总榜与测速](#3-定量基准15-轮标准闸门总榜与部署测速) · [快速上手](#5-快速上手)

<p>
  <a href="../../README.md">🇬🇧 English</a> · <strong>🇨🇳 简体中文</strong>
</p>

<p>
  <a href="https://github.com/Abysstree/PMR/releases/tag/v0.2.0"><img src="https://img.shields.io/badge/release-v0.2.0-3b82f6?style=flat-square" alt="Release v0.2.0"></a>
  <img src="https://img.shields.io/badge/platform-Windows%20DX12%20%7C%20Linux%20CUDA-0f172a?style=flat-square" alt="Platform">
  <img src="https://img.shields.io/badge/runtime-DirectML%20%7C%20TensorRT%20FP16%20%7C%20CPU-10b981?style=flat-square" alt="Runtime">
  <a href="../../baselines/UHDM/LICENSE.md"><img src="https://img.shields.io/badge/license-Apache--2.0-64748b?style=flat-square" alt="License"></a>
</p>

</div>

---

| 红底音乐 UI + 歌词（`PMRNet-v7.1`） | 深色音乐 UI 同心波纹（`PMRNet-v7.1`） | 白底学术论文 · 纯白零粉偏（`PMRNet-v7.2`） |
| :---: | :---: | :---: |
| ![Red UI wipe](../../assets/showcase/ui_02_02_wipe.gif) | ![Dark UI wipe](../../assets/showcase/ui_01_01_wipe.gif) | ![Paper wipe](../../assets/showcase/text_04_01_wipe.gif) |

| 2D 动画过场云雾（`PMRNet-v7.2`） | 二郎神近景特写（`PMRNet-v7.1`） | 猪八戒雪山画面（`PMRNet-v7.2`） |
| :---: | :---: | :---: |
| ![Game cloud wipe](../../assets/showcase/game_01_01_wipe.gif) | ![Erlang Shen wipe](../../assets/showcase/game_02_02_wipe.gif) | ![Zhu Bajie wipe](../../assets/showcase/game_06_02_wipe.gif) |

---

## PMR Studio v0.2.0 — Windows 独立桌面端软件

无需配置 Python、CUDA 或命令行。前往 GitHub Releases 下载便携包 [`PMRStudio-v0.2.0-win64.zip`](https://github.com/Abysstree/PMR/releases/tag/v0.2.0)，解压后双击 `PMRStudio.exe` 即可在 **任意 NVIDIA / AMD / Intel DX12 显卡** 上本地离线运行（无独显时自动平滑回退至 FP16 CPU）。

![PMR Studio v0.2.0 图片处理界面](../../assets/showcase/pmr_studio_v02_photo.png)

- **内置自研双神经网络引擎**：支持在 **`清透 v3`（`PMRNet v3`）**（游戏屏摄与日常照片清透去纹）与 **`原色 v4`（`ID-PMRNet v4`）**（光照解耦，文档零白晕、星空不压暗、无纹图高保真）之间实时切换*（新一代 `v7.2 / v8` 原生 DirectML FP16 ONNX 引擎计划在 `v0.3` 实装）*。
- **默认 `1.0×` 无压缩原图 + 18MP 自动无损拼块**：默认严格保持原图分辨率处理（`0.75×` / `0.65×` 仅作粗像素点阵手动可选项）；超过 `2560 px` 的单反高像素原图自动走 `2048 px` 羽化重叠拼块（`overlap=128`），8 GB 显存安全。
- **录屏质感增强与手动调色**：支持实时拖拽前后分屏对比、1:1 像素细节放大、显示器四角透视拉平，内置 **曝光 / 对比度 / 色温 / 去反光黑位 / FidelityFX CAS 锐化 / 色彩鲜活度** 滑块以及 4 套一键风格滤镜（**标准**、**电竞通透**、零白晕 **文档洁白**、**柔和胶片**）。
- **硬解硬编视频去摩尔纹**：内置便携版 FFmpeg（自动优先 `NVENC H.264` 硬件编码，无 N 卡自动切 `libx264`）、运动门控时域稳像、保留原帧率与原音轨，可选同步导出左右对比视频。
- **无边框 Win11 氛围玻璃界面**：内置 4 套主题（默认 **暮海蓝调**、**暮夜流光**、**雾灰素雅**、**冰透毛玻璃**）。

---

## 1. 视觉效果对比（公开基准 + 18MP 跨设备实拍）

### A. 公开基准视觉对比（`UHDM 4K` 与 `FHDMi 1080p`）

在未参与训练的官方公开测试/验证集上与真值（Ground Truth）并排对照（实装 DirectML FP16 ONNX 双引擎 `PMRNet v3` & `ID-PMRNet v4`，含 `2.5×` 局部放大）：

![官方 UHDM 4K 测试集视觉对比](../../assets/showcase/public_uhdm_4k_showcase.jpg)

*官方 **UHDM 4K 测试集**：冰场密集弧形摩尔纹（`0080`，`+9.21 dB`）、半透明蜻蜓翅脉（`0060`，`+6.26 dB`）与幼猫细毛彩虹色带（`0020`，曝光对齐 `29.03 / 29.01 dB`）。*

![官方 FHDMi 1080p 验证集视觉对比](../../assets/showcase/public_fhdmi_1080p_showcase.jpg)

*官方 **FHDMi 1080p 验证集**：发布会大屏（`12411`，`+4.31 dB`）、倾斜书页文字（`12202`，直观对比 `PMRNet v3` 提亮靠拢数字真值与 `ID-PMRNet v4` 忠实保留相机纸面曝光）及低照度室内场景（`12256`，`+6.09 dB`）。*

### B. 跨设备 18MP 单反实拍效果（Canon EOS 100D）

下方全部样片均来自我们手持 **佳能 EOS 100D 单反（`5184×3456` / `3456×5184`）** 自采的跨设备屏摄压力测试集（[`samples/manifest.csv`](../../samples/manifest.csv)）。每张图均经 `1:1` 原生像素高清核验，实事求是择优匹配表现最佳的自研模型（`PMRNet-v7.1`、`PMRNet-v7.2` 与 `ID-PMRNet v4`）。

### 局部放大细节对比

| 音乐 UI — 红底渐变与歌词（`PMRNet-v7.1`） | 游戏 UI — 卷轴水墨与书法（`PMRNet-v7.2`） |
| :---: | :---: |
| ![ui_02_02](../../assets/showcase/ui_02_02_collage.jpg) | ![ui_03_01](../../assets/showcase/ui_03_01_collage.jpg) |

| 2D 动画云雾场景（`PMRNet-v7.2`） | 学术论文 — 全页均匀纯白零白晕（`PMRNet-v7.2`） |
| :---: | :---: |
| ![game_01_01](../../assets/showcase/game_01_01_collage.jpg) | ![text_04_01](../../assets/showcase/text_04_01_collage.jpg) |

| 天命人 — 雪地古寺（`ID-PMRNet v4`） | 天命人与亢金龙（`ID-PMRNet v4`） |
| :---: | :---: |
| ![game_u05_01](../../assets/showcase/game_u05_01_collage.jpg) | ![game_u06_01](../../assets/showcase/game_u06_01_collage.jpg) |

| 砖墙建筑高频网格（`PMRNet-v7.2`） | 银河星空 — 亮星细节完整保留（`ID-PMRNet v4`） |
| :---: | :---: |
| ![game_u01_01](../../assets/showcase/game_u01_01_collage.jpg) | ![photo_03_02](../../assets/showcase/photo_03_02_v4_collage.jpg) |

---

## 2. PMRNet 网络架构演进（`v3/v4` → `v7.2` → `v8`）

![PMRNet v7.2 与 v8 架构总览](../../assets/showcase/architecture_v72_v8.svg)

### A. 桌面端实装双引擎（`PMRNet v3` & `ID-PMRNet v4`，`6.08M`）
基于 ECCV 2022 **ESDNet（`5.93M`）** 演进而来（`pmr_net/model.py`），现已内置于 **PMR Studio v0.2.0**：
- **零初始化 `HybridCSAF` + `Zero-DC Haar` 高频细化**：无损融合全局与 `8×8` 局域上下文（导出时 `bake_for_deploy()` 折叠消除全部 FP16 `Tanh` 告警），并严格置零直流项（`dy_ll = 0`）保住细小字体与原片曝光。
- **`PMRNet v3`（UHDM 4K + FHDMi 1080p 联合训练）**：原始 FHDMi 1080p 领先 Baseline **`+1.29 dB` / LPIPS 降 `19.4%`**，无纹图保真提升 **`+5.0–6.2 dB`**。
- **`ID-PMRNet v4`（光照解耦引擎）**：将 18MP 论文局部白晕不均匀度狂降 **4.7 倍**（`+0.1240 → +0.0263`），无纹图保真跃升至 **`31.04 dB`（4K）/ `36.19 dB`（1080p）**，并完整保住银河亮星与雪景无接缝原色。

### B. 新一代纯空间高效 5 级主干（`PMRNet-v7.1` → **`PMRNet-v7.5`**，`pmr_net/model_v7.py`）
面向工程部署的纯空间路线（零 DCT 频域算子），以不到一半显存在**三大公开基准 `9/9` 指标上全面反超官方 2025 SOTA `MZNet-M`**：
- **双向最优序因式分解跳跃连接（`Optimal-Order FactorizedFFSC`）**：上采样支路先降维投影再放大、下采样支路先缩小再升维，与 MZNet 480 通道稠密 `FFSC` 数学恒等，却将 **4K 峰值显存暴降 `-56.9%`（`9.27 GB → 4.00 GB`）**并白捡 `-0.053T` MACs。
- **零空洞实心 2D 条带 `AAMSDABv5` + 完整 `23×23` 瓶颈**：融合固定 4 通道跨色度 `3×3`、零空洞 `7×7` 各向同性（`5×5 + d=3`）与顺序实心 2D 大核（`id + 1×K + K×1 + K×K`），配合 `0.001M` `AFG-Head` 阻断 1-px LCD 像素格漏纹。
- **ONNX 原生可微局域-混合注意力（`PMRNet-v7.5`，`12.41M / 0.721T / 4.00 GB`）**：以 `0.5×` 平滑包络 `_FastLocalSCA (H/2, H/4)` + 有界 `_HybridSpatialSCA (H/8..H/32)` 取代不可导出端侧的 `cumsum` TLC 与 `v7.4` 全局 `SCA`——一举较 `v7.4` 飙升 **`+0.509 dB`**，拿下 **`22.017 dB` UHDM 4K / `19.290 dB` FHDMi / `20.999 dB` LCDMoiré（`9/9` 全胜 `MZNet-M`！）**，原生 DirectML FP16 ONNX 仅 **`24.28 MB`**（26 算子，零 `Tanh/Erf/CumSum`）。

### C. 物理频域解耦前沿旗舰（`PMRNet-v8.0` → **`PMRNet-v8.1` & `PMRNet-v8.2`**，`pmr_net/model_v8.py`）
原创物理频谱-空间解耦架构，实现**参数、MACs、4K 延迟、4K 显存（`-56.9%`）、ONNX 导出与三大公开库 `9/9` 指标的“六边形全胜”超越官方 `MZNet-M`**：
1. **宏观 `COLA-LSAN v3`（`PMRNet-v8.2`）**：解析 50% 重叠汉宁窗 `8×8` 2D-DCT（`stride=4`，`sin² + cos² ≡ 1`，重建误差 `1.43×10⁻⁶`，纯 `Conv2d/ConvTranspose2d` 原生 ONNX）精准聚焦宏观周期层 `H/8, H/16, H/32`（`64–256 px` 窗口），配备 2D 频谱显著度陷波、硬编码零直流保护（`M_AC[0,0]=0`）、窄带初始化（`bias=-2.0`）与温和 `chroma_mix (0.1×)`，同时补回 `H/16` 6×6 深度——**4K 延迟较 `v8.1` 骤降 `-100 ms`（`795 → 695 ms`，直接快过 `MZNet-M 704 ms`！）**并彻底根治 18MP 人脸偏暖问题。
2. **自适应频率门控输出头（`AFG-Head`）**：`out = x_lp + g_hf(f) · (x - x_lp) + Δ`，无监督自发在摩尔纹区关闭高频门（`g_hf → 0`）、在锐利边缘与无纹原图精准开门（`Clean-ID` 达 `24.11 dB`）。
3. **分层尺度不变上下文（`FastLocalWindowSCA` + `HybridLocalGlobalSCAv2`）**：`H/2..H/4` 严格局域 + `H/8..H/32` `0.5×` 平滑包络有界混合调制——拿下 **`22.068 dB` UHDM 4K**（`v8.1: 22.081 dB`）、**全榜历史第一 `19.322 dB` 零样本 FHDMi** 与 **`20.823 dB` 零样本 LCDMoiré**（纯局域 `v8.0` 更高达 **`22.093 dB`，`+1.912 dB`**）。

---

## 3. 定量基准、15 轮标准闸门总榜与部署测速

### 15 轮统一闸门横向总榜（12 模型 × 3 大公开库，Seed=2026）

所有架构均**仅在官方 UHDM 4K** 上从零初始化、采用**完全锁死的同配方 15 轮完整余弦退火轨迹**公平对战（`33,750 steps`、`BS=2`、`768×768` 无 rot90/flip、官方 `1.0*(L1 + VGG224_relu3_3)` 三尺度监督、`Adam 4e-4 → 1e-5 Cosine, betas=(0.9, 0.9), wd=0, warmup=300, clip=5.0, EMA=0.998`），随后同口径评测 **UHDM 4K Val50** 与**零样本 FHDMi 1080p（200 张）及 LCDMoiré AIM19（100 张）**：

| 模型架构 | 参数量 (M) | 4K MACs (T) | 4K `fp32` 耗时 / 显存 | ONNX FP16 | **UHDM Val50 PSNR / SSIM / LPIPS** | **零样本 FHDMi PSNR / SSIM ↑** | **零样本 LCDMoiré PSNR / SSIM ↑** | `ui@18MP` 宏观 12–100px ↓ | `game@18MP` 宏观 12–100px ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PMRNet-v8.1（SpecNotch v2 AFG）`** | **11.33** | 0.697 | 795 ms / **4.00 GB** | **22.39 MB**（30 算子） | **`22.081 dB`** / `0.7712` / `0.2868` | `19.073` / `0.7193` | `20.734` / `0.8580` | `0.599` | — |
| **`PMRNet-v8.2（SpecNotch v3 宏观 COLA）`** | 12.16 | **0.694** | **695 ms** / **4.00 GB** | **23.97 MB**（30 算子） | **`22.068 dB`** / `0.7654` / `0.2963` | **`19.322（+0.33！）`** / `0.7242` | `20.823` / `0.8534` | `0.490` | **`0.480`** |
| **`PMRNet-v7.5（纯空间 Diff-TLC）`** | 12.41 | 0.721 | 755 ms / **4.00 GB** | **24.28 MB**（26 算子） | **`22.017 dB`** / `0.7676` / `0.2932` | `19.290` / `0.7255` | `20.999` / `0.8528` | `0.524` | `0.529` |
| **MZNet-M（官方 2025 锚点）** | 12.61 | 0.735 | 704 ms / 9.27 GB | 不支持（`cumsum`/LN） | `21.936 dB` / `0.7501` / `0.2986` | `18.988` / `0.7179` | `20.181` / `0.8051` | **`0.361`** | `0.604` |
| **PMRNet-v7.1（纯局域）** | 16.03 | 0.862 | 602 ms / 4.66 GB | 31.12 MB（24 算子） | `21.727 dB` / `0.7497` / `0.2871` | `19.006` / `0.7183` | `20.895` / `0.8149` | — | — |
| **PMRNet-v7.3（实心 2D 满秩 SCA）** | 12.40 | 0.704 | 678 ms / 4.63 GB | 24.10 MB（21 算子） | `21.723 dB` / `0.7501` / `0.3075` | `18.669` / `0.7172` | `19.732` / `0.8114` | — | — |
| **PMRNet-v7.2（六边形条带）** | 12.24 | 0.696 | 601 ms / 4.76 GB | 23.80 MB（24 算子） | `21.679 dB` / `0.7526` / `0.2868` | `18.797` / `0.7184` | `20.968` / `0.8293` | — | — |
| **PMRNet-v7（全局门控）** | 18.16 | 0.869 | 624 ms / 4.68 GB | 35.23 MB（28 算子） | `21.657 dB` / `0.7494` / `0.3167` | — | — | — | — |
| **PMRNet-v7.4（实心 2D 全 23 AFG）** | 12.41 | 0.704 | 697 ms / 4.50 GB | 24.13 MB（24 算子） | `21.508 dB` / `0.7641` / `0.2874` | `18.681` / `0.7222` | `20.532` / `0.8457` | `0.477` | — |
| **PMRNet-v8.0（纯局域 COLA）** | 11.52 | 0.728 | 708 ms / 9.97 GB | 22.80 MB（31 算子） | `21.149 dB` / `0.7624` / `0.3134` | `19.309` / `0.7215` | **`22.093（+1.91！）`** / `0.8678` | — | — |
| **PMRNet-v6.1（直出合成）** | 9.53 | 1.297 | 611 ms / 10.41 GB | 18.30 MB（原生 FP16） | `21.005 dB` / **`0.7829`** / **`0.2806`** | `18.546` / **`0.7319`** | `19.983` / **`0.8891`** | — | — |
| **ESDNet-Base（ECCV 22）** | 5.93 | 2.221 | **426 ms** / 13.80 GB | 11.40 MB（原生 FP16） | `20.599 dB` / `0.7785` / `0.2900` | `18.480` / `0.7282` | `19.785` / `0.8880` | — | — |

> **四项经实验实锤的科研发现：**
> 1. **双论文三条路包揽总榜前三（`v8.1` / `v8.2` / `v7.5` 全部 `9/9` 通杀 `MZNet-M`）**：三版自研模型均以更少参数、更低 MACs、**`4.00 GB` 峰值显存（`-56.9%`）**与原生 DirectML FP16 ONNX 正面击穿 15 轮闸门；其中 **`PMRNet-v8.2`** 连 4K 延迟也反超 `MZNet-M`（`695 ms < 704 ms`），创下**零样本 FHDMi 历史第一（`19.322 dB`）**与 18MP `game_02_02` 中性肤色 + 最低宏观波纹（`0.480`），实现真正意义上的六边形全胜。
> 2. **ONNX 原生可微 TLC 实锤（`v7.4` → `v7.5`）**：在 `v7.4` 纯空间底座（`12.41M`，零 DCT）上仅把全局 `SCA` 换成 `0.5×` `_FastLocalSCA (H/2..H/4)` + `_HybridSpatialSCA (H/8..H/32)`，UHDM 4K 暴涨 **`+0.509 dB`（`21.508 → 22.017 dB`，`0440` 飙升 `+6.20 dB → 25.78 dB`）**、FHDMi 暴涨 **`+0.609 dB`（`19.290 dB`）**、LCDMoiré 涨 **`+0.467 dB`（`20.999 dB`）**，实锤 Paper 1 纯空间路线亦可独立破门！
> 3. **宏观 `COLA-LSAN v3` + `H/16` 深度修复（`v8.1` → `v8.2`）**：移除 `H/4` 32 px 窄窗 Zero-DC 盲区并将算力补回 `H/16` 6×6 + `H/8` 白平衡锚后，4K 提速 `-100 ms`、MACs 更低（`0.694 T`）、`ui_02_02` `12–100 px` 交错大波纹直降 `-18%`（`0.599 → 0.490`）、`game_02_02` 偏暖彻底治愈，且 FHDMi（`+0.249 dB → 19.322 dB`）与 LCDMoiré（`+0.089 dB → 20.823 dB`）双双反超 `v8.1`！
> 4. **奈奎斯特残差漏纹定律与 `AFG-Head`**：裸 `x + Δ` 会漏传 1-px LCD 像素格（`MZNet-M 0080 SSIM = 0.744`），无监督 `AFG-Head` 自动在摩尔纹背景关门（`0080 SSIM = 0.857–0.862`）并在清晰边缘与无纹原图精准开门（`Clean-ID = 24.11 dB`）。

### 桌面端双引擎画质对照（自研 `v3` & `v4` vs. Baseline ESDNet）

| 模型（参数量） | 原始 FHDMi PSNR / SSIM / LPIPS | 对齐 UHDM PSNR / SSIM / LPIPS | 对齐 FHDMi PSNR / SSIM / LPIPS | 无纹保真 Clean-ID（4K / 1080p） | 18MP `text_04_01` 白晕 Δ ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline ESDNet（`5.93M`） | `19.52` / `0.7636` / `0.1972` | **`24.81`** / `0.8212` / `0.1328` | `21.50` / `0.7711` / `0.1818` | `22.99` / `22.44 dB` | `+0.0563` |
| **`PMRNet v3`**（`6.08M`，默认） | **`20.81`** / **`0.7844`** / **`0.1590`** | `24.76` / **`0.8227`** / **`0.1301`** | **`22.14`** / **`0.7832`** / **`0.1534`** | `28.00` / `28.61 dB` | `+0.1240` |
| **`ID-PMRNet v4`**（`6.08M`，原色） | `18.35`* / `0.7627` / `0.1743` | `24.51` / `0.8180` / `0.1361` | `21.62` / `0.7782` / `0.1610` | **`31.04`** / **`36.19 dB`** | **`+0.0263`（降 4.7×）** |

*\*注：`ID-PMRNet v4` 刻意保留相机原片曝光而不强行模仿手机提亮，因此原始未对齐 PSNR 包含全局亮度差；在对齐口径、无纹图保真与零白晕上优势显著。*

### 7 套推理后端独立测速（RTX 5070 Ti 16 GB，CUDA 12.8）

独立子进程实测（`PyTorch 2.11.0+cu128`、`ONNX Runtime 1.24.4`、`TensorRT 10.16.1.11`）：

| 后端 | 模型体积 | 1080p（`1920×1088`） | 4K（`3840×2176`） | 18MP（`5184×3456`） | 峰值显存（4K / 18MP） | 4K 数值保真度（对比 PT FP32） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch FP32 | `22.79 MB` | `133.2 ms`（`7.5 fps`） | `550.4 ms`（`1.8 fps`） | OOM（`>16 GB`） | `11.07 GB` / — | 基准参考 |
| PyTorch FP16 | `22.79 MB` | `78.9 ms`（`12.7 fps`） | `326.8 ms`（`3.1 fps`） | `4246 ms`（`0.2 fps`，溢出） | `8.58 GB` / `15.89 GB` | `78.19 dB` |
| ONNX Runtime CUDA（FP32） | `22.79 MB` | `146.3 ms`（`6.8 fps`） | `1035.2 ms`（`1.0 fps`，溢出） | OOM（`>16 GB`） | `15.89 GB` / — | `94.43 dB` |
| TensorRT FP32 | `25.99 MB` | `55.6 ms`（`18.0 fps`） | `206.1 ms`（`4.8 fps`） | — *（4K profile）* | `5.19 GB` / — | `93.60 dB` |
| **TensorRT FP16** | **`15.70 MB`** | **`26.4 ms`（`37.9 fps`，5.0×）** | **`98.3 ms`（`10.2 fps`，5.6×）** | **`213.6 ms`（`4.7 fps`，~20×）** | **`5.45 GB` / `5.77 GB`** | **`72.94 dB`（视觉无损）** |
| **TensorRT BF16** | `15.78 MB` | `28.5 ms`（`35.1 fps`，4.7×） | **`93.8 ms`（`10.7 fps`，5.9×）** | **`203.9 ms`（`4.9 fps`，~21×）** | `5.58 GB` / `5.90 GB` | `56.91 dB`（视觉无损） |
| TensorRT INT8（PTQ） | `19.86 MB` | `60.5 ms`（`16.5 fps`） | `327.0 ms`（`3.1 fps`） | `750.6 ms`（`1.3 fps`） | `6.69 GB` / `7.01 GB` | `25.59 dB` *（劣化）* |

![后端保真度对比](../../assets/showcase/backend_fidelity_1080p.jpg)

---

## 4. 整体流水线与零训练物理先验模块

![Pipeline Overview](../../assets/showcase/pipeline.svg)

除自研神经网络外，`baselines/UHDM/physics_ops.py` 还提供面向极端跨设备场景的零训练物理模块：

1. **FFT 像素网格尺度路由（`--auto-scale`）：** 用 2D FFT 测算屏摄物理点距，当超近拍网格达到 `6–12 px`（`game_u03_04`）时按奈奎斯特准则缩放至网络最优频段（`~2.8 px`），残留网格峰度从 `3.30 → 1.48`，推理提速 **~15×**。
2. **ISP 原色调锚定（`--tone-anchor 0..1`）：** 解耦局域去纹与相机自动曝光曲线，将单反欠曝论文（`text_03_01`）的高光死白面积从 **`91.7% → 0.0%`**。
3. **局域 2D STFT 频谱峰值门控（`--spectral-gate`）：** 在 `256×256` 重叠汉宁窗亮度残差上做频谱尖峰门控，完整保留银河点状亮星（`HF RMS 9.0 → 37.4`）且无全局 FFT 振铃。

| 尺度自适应（`0.25x`）+ 原色锚定（`game_u03_04`） | ISP 原色调锚定（`text_03_01`） | 局域 2D STFT 门控（`photo_03_02`） |
| :---: | :---: | :---: |
| ![Exp AB](../../assets/showcase/expAB_combined_crop.jpg) | ![Exp B](../../assets/showcase/expB_text_03_01_crop.jpg) | ![Exp C2](../../assets/showcase/expC2_stft_photo_03_02.jpg) |

---

## 5. 快速上手

### 方式一：直接下载 Windows 桌面端（普通用户推荐）

前往 [GitHub Releases v0.2.0](https://github.com/Abysstree/PMR/releases/tag/v0.2.0) 下载 `PMRStudio-v0.2.0-win64.zip`，解压后直接运行 `PMRStudio.exe`。

### 方式二：科研训练与命令行推理

```bash
conda env create -f baselines/UHDM/environment-modern.yml
conda activate pmr

# 官方全量 500 张真 4K UHDM 评测（与 ECCV 2022 指标精确对齐）
python -m pmr_net.eval_official_uhdm \
  --arch esdnet \
  --ckpt baselines/UHDM/pretrain_model/uhdm_checkpoint.pth \
  --dataset UHDM \
  --test-dir /path/to/uhdm/test

# 校验 PMRNet-v7.5 / PMRNet-v8.2 硬件算力与原生 DirectML FP16 ONNX 导出
python pmr_net/verify_v73_v81.py --arch v75_v82

# 15 轮统一闸门基准测试（UHDM 4K，Seed=2026；支持每轮原子断点 --resume 与 --max-hours 优雅暂停）
python pmr_net/shootout_gate15_v2.py --arch v82 --resume   # PMRNet-v8.2（12.16M / 0.694T / 695ms / 4.00GB — Paper 2 旗舰！）
python pmr_net/shootout_gate15_v2.py --arch v75 --resume   # PMRNet-v7.5（12.41M / 0.721T / 4.00GB — Paper 1 纯空间破门！）
python pmr_net/shootout_v81_15ep.py                        # PMRNet-v8.1（11.33M / 0.697T / 4.00GB — Val50 22.081 dB）
python pmr_net/gate15_backfill.py                          # ESDNet-Base 与 PMRNet-v6.1 同轨补录

# 跨数据集 FHDMi / LCDMoiré（AIM19）评测
python pmr_net/eval_lcdmoire.py --dataset fhdmi
python pmr_net/eval_lcdmoire.py --dataset lcdmoire --data-dir /path/to/lcdmoire

# ONNX 导出与 TensorRT FP16 引擎构建
python deploy/export_onnx.py --output outputs/deploy/esdnet_base.onnx
python deploy/build_trt.py --onnx outputs/deploy/esdnet_base.onnx --precision fp16 --output outputs/deploy/esdnet_fp16.engine
```

离线静态成果画廊（无需启动服务或 GPU）：直接用浏览器打开 [`gallery/index.html`](../../gallery/index.html)。

---

## 6. 仓库目录结构

```text
PMR/
├── README.md                     # 英文主页
├── docs/readme/README_CN.md      # 简体中文 README
├── desktop_app/                  # PMR Studio v0.2.0（pywebview 无边框前端、DirectML 引擎、PyInstaller 打包）
├── pmr_net/                      # PMRNet v3/v4、v6.1、v7–v7.3、v8.0/v8.1（COLA-LSAN + AFG-Head）、15 轮闸门与评测套件
├── deploy/                       # 动态 ONNX 导出、TensorRT 10.x 构建、零拷贝 IO-Binding 与 7 后端测速
├── baselines/UHDM/               # 上游 ECCV 2022 ESDNet 基线、现代化推理 CLI 与 physics_ops.py
├── scripts/                      # 择优展示图生成、细节拼图、扫线 GIF 与离线 HTML 画廊脚本
├── assets/showcase/              # 主页扫线 GIF、细节拼图、架构与流水线矢量图、PMR Studio 界面截图
├── gallery/index.html            # 自包含离线 HTML 成果画廊
├── samples/manifest.csv          # 精选 16 张跨设备佳能 18MP 单反评测清单
└── app.py                        # 本地 Gradio 6 交互演示网页
```

---

## 7. 致谢与上游基线

- Xin Yu, Peng Dai, Wenbo Li, Lan Ma, Jiajun Shen, Jia Li, and Xiaojuan Qi, *"Towards Efficient and Scale-Robust Ultra-High-Definition Image Demoiréing"*, **ECCV 2022** (`arXiv:2207.09935`). 上游许可与来源见 [baselines/UHDM/UPSTREAM.md](../../baselines/UHDM/UPSTREAM.md) 与 [LICENSE.md](../../baselines/UHDM/LICENSE.md)（Apache-2.0）。
- 官方 2025 `MZNet` 基准（`arXiv:2507.22407`）仅用于同起跑线 15 轮标准闸门公平对比评测。
