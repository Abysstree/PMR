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

### B. 新一代高效 5 级主干（`PMRNet-v7.1` & `PMRNet-v7.2`，`pmr_net/model_v7.py`）
面向 2025 第一 SOTA **MZNet-M（`12.61M / 0.735T`、`9.27 GB` 4K 显存、不支持 ONNX 导出）** 的全面工程与算子重构：
- **双向最优序因式分解跳跃连接（`Optimal-Order FactorizedFFSC`）**：利用双线性缩放与 `1×1` 卷积的线性可交换性——上采样支路（小→大）**先降维投影再放大**，下采样支路（大→小）**先缩小尺寸再升维**。在数学上与 MZNet 480 通道稠密 `FFSC` 100% 等价，却把 4K H/2 跳跃显存带宽暴降 **14×**，**4K 峰值显存直接砍半（`9.27 GB → 4.66–4.76 GB`）**，并白捡 `-0.053T` MACs 算力红利。
- **零空洞超宽正交条带模块 `AAMSDABv2`（`PMRNet-v7.2`，`12.24M / 0.696T`）**：淘汰 MZNet 会引发 18MP `188–293×` FFT 梳状尖峰的稀疏空洞卷积（`d=1, 4, 9`），沿 `SimpleGate` 双路对齐为「固定 4 通道跨色度 `3×3` + 稠密 `5×5`」×「尺度自适应无空洞正交条带 `DW 1×K + DW K×1`（`K = 11, 15, 19, 21`，在 `H/16` 跨度超过 4K 全宽且零空洞）」。
- **100% 原生 DirectML FP16 ONNX**：零 `cumsum` TLC、零自定义 `autograd`、零 `Tanh`、零 `Erf`（`23.80 MB`，仅 24 个原生算子，零 `TracerWarning`）。

### C. 物理频域解耦前沿架构（`PMRNet-v8 / SpecNotch-Net`，`pmr_net/model_v8.py`）
直击我们在真 4K 与 18MP 单反跨设备实测中发现的两条核心物理规律：
1. **发现 1（Train-768 / Test-4K 尺度漂移定律）**：任何全局空间池化（`AdaptiveAvgPool2d(1)`、全局协方差注意力、全局 FFT）在 768 训练→4K 推理时都会产生显式统计漂移，并在 18MP 分块推理时制造肉眼可见的拼接接缝。`PMRNet-v8` 彻底清零全局池化（全网采用固定物理半径 `LocalWindowSCA`，`AdaptiveAvgPool2d = False`），无需 `cumsum` TLC 即可实现严格尺度与分块平移不变。
2. **发现 2（窄带摩尔纹谐波与宽带自然纹理分离 + 跨设备色偏免疫）**：提出 **`COLA-LSAN`**——在全部 5 个金字塔尺度（覆盖 `16 px – 256 px` 物理周期）部署解析精确的 50% 重叠汉宁窗 `8×8` 2D-DCT（`stride=4`，满足 `sin² + cos² ≡ 1`，完美重构误差 `< 3×10⁻⁶`，纯 `Conv2d`/`ConvTranspose2d` 原生 ONNX），通过 2D 频谱显著度 `P(u,v) = ReLU(log(1+F²) - Avg3×3_nbr)` 精准定位窄带周期摩尔纹尖峰，并硬编码**零直流保护掩码（`M_AC[0,0] = 0`）**防止跨相机色偏与无纹图劣化，全网仅 **`11.03M` 参数 / `0.715T` 总 4K MACs（`21.85 MB` FP16 ONNX）**。

---

## 3. 定量基准、15 轮标准闸门总榜与部署测速

### 15 轮统一闸门横向总榜（官方 UHDM 4K，Seed=2026）

所有架构均从零初始化、采用**完全锁死的同配方、同 15 轮完整余弦退火轨迹**公平对战（`33,750 steps`、`BS=2`、`768×768` 官方 UHDM 无 rot90/flip、官方 `1.0*(L1 + VGG224_relu3_3)` 三尺度监督、`Adam 4e-4 → 1e-5 Cosine, betas=(0.9, 0.9), wd=0, warmup=300, clip=5.0, EMA=0.998`）：

| 模型架构 | 参数量 (M) | 4K MACs (T) | 4K `fp32` 耗时 / 显存 | ONNX FP16 | **Val50 PSNR ↑** | **SSIM ↑** | **LPIPS ↓** | `ui@18MP` 色度 / FFT ↓ | `game@18MP` 色度 / FFT ↓ | **零样本 FHDMi PSNR / SSIM ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MZNet-M（官方 2025）** | 12.61 | 0.735 | 704 ms / 9.27 GB | 不支持（`cumsum`/自定义 LN） | **21.936 dB** | 0.7501 | 0.2986 | 0.913 / 91.5 | 1.185 / 188.0 | 18.988 / 0.7179 |
| **PMRNet-v7.1（纯局域）** | 16.03 | 0.862 | 602 ms / **4.66 GB** | **31.12 MB**（24 算子） | 21.727 dB | 0.7497 | 0.2871 | 0.964 / 130.3 | 1.208 / 109.2 | 19.006 / 0.7183 |
| **PMRNet-v7.2（六边形条带）** | 12.24 | **0.696** | 601 ms / 4.76 GB | **23.80 MB**（24 算子） | 21.679 dB | 0.7526 | 0.2868 | 0.902 / 142.9 | 1.218 / 160.6 | 18.797 / 0.7184 |
| **PMRNet-v7（全局门控）** | 18.16 | 0.869 | 624 ms / 4.68 GB | 35.23 MB（28 算子） | 21.657 dB | 0.7494 | 0.3167 | 1.006 / 123.5 | 1.310 / 131.6 | — |
| **PMRNet-v8（SpecNotch COLA）** | **11.52** | 0.728 | 708 ms / 9.97 GB | **22.80 MB**（31 算子） | 21.149 dB | 0.7624 | 0.3134 | 0.946 / 144.8 | 1.204 / 142.0 | **19.309（+0.32 dB！）** / 0.7215 |
| **PMRNet-v6.1（直出合成）** | 9.53 | 1.297 | 611 ms / 10.41 GB | 18.30 MB（原生 FP16） | 21.005 dB | **0.7829** | **0.2806** | **0.693** / 30.7 | 1.391 / 26.5 | 18.546 / **0.7319** |
| **ESDNet-Base（ECCV 22）** | 5.93 | 2.221 | **426 ms** / 13.80 GB | 11.40 MB（原生 FP16） | 20.599 dB | 0.7785 | 0.2900 | 0.868 / **27.6** | 1.607 / **18.6** | 18.480 / 0.7282 |

> **三项经实验实锤的科研发现：**
> 1. **奈奎斯特残差跳跃漏纹定律**：直出合成架构（`ESDNet-Base`、`PMRNet-v6.1`）SSIM 高出 `+0.033` 且 18MP FFT 尖峰骤降 **6–10 倍**，实锤裸 `x + Δ` 会把 1-px LCD 亚像素网格直接漏传。**`PMRNet-v8`** 验证了解析 **`Binomial 3×3` 低通残差跳跃头**（奈奎斯特频率 `π` 增益严格为 0），将极端栅格图 `0080` SSIM 暴拉 **`+0.110`**（`0.744 → 0.854`），并在 `0110`（`21.44 dB`）与 `0120`（`24.69 dB`，领先 `MZNet-M +0.94 dB`）拿下全场第一 PSNR。
> 2. **跨设备泛化 vs 域内曝光过拟合**：在完全未见过的 **零样本跨数据集 FHDMi 1080p**（200 张，零 FHDMi 训练）上，**`PMRNet-v8`（`11.52M / 0.728T`）以 `19.309 dB` 横扫全场第一（领先 `MZNet-M +0.321 dB`、领先 `ESDNet-Base +0.829 dB`）**且 SSIM 反超 `MZNet-M`（`0.7215 vs 0.7179`），证明 `COLA-LSAN` 2D-DCT 频谱陷波 + 零全局池化学到了真正跨设备不变的摩尔纹物理机制，而非过拟合 UHDM 手机自动曝光。
> 3. **5 张极端亚像素栅格取证（`0030–0120`）**：**`PMRNet-v7.2`（`12.24M / 0.696T`、`4.76 GB` 显存）**在 **5/5 全部极端栅格图**上的 SSIM 与残余栅格梯度 `dx` 均正面击败 `MZNet-M`，同时 4K 显存直接砍半（`-49%`）。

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

# 校验 PMRNet-v7.2 / PMRNet-v8 硬件算力与原生 DirectML FP16 ONNX 导出
python pmr_net/verify_v72.py
python pmr_net/verify_v8_cpu.py

# 15 轮统一闸门基准测试（UHDM 4K，Seed=2026）
python pmr_net/shootout_v72_15ep.py     # PMRNet-v7.2（12.24M / 0.696T / 4.76 GB 显存）
python pmr_net/shootout_v8_15ep.py      # PMRNet-v8 SpecNotch-Net（COLA-LSAN，11.03M / 0.715T）
python pmr_net/gate15_backfill.py       # ESDNet-Base 与 PMRNet-v6.1 同轨补录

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
├── pmr_net/                      # PMRNet v3/v4、v6.1、v7/v7.1/v7.2、v8（COLA-LSAN）、15 轮闸门与评测套件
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
