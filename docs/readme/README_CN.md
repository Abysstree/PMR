<div align="center">

# 照片与视频去摩尔纹（`PMR`）

### 新一代高效神经网络去摩尔纹（`PMRNet v3–v8`）· 开箱即用的 Windows DX12 桌面端工作室

在本地 GPU 或 CPU 上一键消除 **18MP 单反屏摄照片** 与 **1080p/4K 手机屏摄游戏视频** 中的彩虹摩尔纹、LCD 像素点阵与反光灰雾。

[下载 PMR Studio v0.3.0](https://github.com/Abysstree/PMR/releases/tag/v0.3.0) · [视觉效果对比](#1-视觉效果对比公开基准--18mp-跨设备实拍) · [网络架构演进（`v3–v8`）](#2-pmrnet-网络架构演进v3v4--v72--v8) · [定量基准与审计](#3-定量基准论文级铁证审计与部署测速) · [快速上手](#5-快速上手)

<p>
  <a href="../../README.md">🇬🇧 English</a> · <strong>🇨🇳 简体中文</strong>
</p>

<p>
  <a href="https://github.com/Abysstree/PMR/releases/tag/v0.3.0"><img src="https://img.shields.io/badge/release-v0.3.0-3b82f6?style=flat-square" alt="Release v0.3.0"></a>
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

## PMR Studio v0.3.0 — Windows 独立桌面端软件

无需配置 Python、CUDA 或命令行。前往 GitHub Releases 下载便携包 [`PMRStudio-v0.3.0-win64.zip`](https://github.com/Abysstree/PMR/releases/tag/v0.3.0)（`188.2 MB`），解压后双击 `PMRStudio.exe` 即可在 **任意 NVIDIA / AMD / Intel DX12 显卡** 上本地离线运行（无独显时自动平滑回退至 FP16 CPU）。

![PMR Studio 图片处理界面](../../assets/showcase/pmr_studio_v02_photo.png)

- **内置三套自研 DirectML FP16 神经网络引擎（`v8.2` 双版本 + `v4` 原色）**：
  - **`v8.2 防爆 Ep 100`（默认主力，`24.16 MB`）**：LKA-only `C¹ Soft-Knee` 防爆长训权重（内置 `±16384` FP16 防 NaN 保护），UHDM-500 `22.79 dB` / 未见 FHDMi-2019 `20.66 dB`，全三库 **`0 / 2,619` 零彩噪爆炸**。
  - **`v8.2 原版 Ep 100`（备用引擎，`24.03 MB`）**：原版无改动 100 轮权重（UHDM-500 `22.80 dB`），DirectML 推理略快。
  - **`v4 原色 ID-PMRNet`（原色保真选项，`11.85 MB`）**：光照解耦引擎，面向极限文档零白晕与银河星空完整星点保留。
- **默认 `1.0×` 无压缩原图 + 18MP 自动无损拼块 + 小图 COLA 保护**：默认严格保持原图分辨率处理（`0.75×` / `0.65×` 仅作粗像素点阵手动可选项）；超过 `2560 px` 的单反高像素原图自动走 `2048 px` 羽化重叠拼块（`overlap=128`），小于 `256 px` 的局部裁片自动反射补齐以保护 `COLA-LSAN`。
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
面向工程部署的纯空间路线（零 DCT 频域算子），以不到一半稳态显存与原生 DirectML ONNX 支持作为 2025 SOTA **`MZNet-M`（`12.61M / 0.735T`，`9.26 GB` 稳态 4K 显存、非 ONNX `cumsum` TLC）** 的高效替代方案：
- **双向最优序因式分解跳跃连接（`Optimal-Order FactorizedFFSC`）**：上采样支路先降维投影再放大、下采样支路先缩小再升维，与 MZNet 480 通道稠密 `FFSC` 数学严格无损等价（`140.84 dB`）。独立子进程显存归因实测证实：仅将此算子无损插入未改动官方 `MZNet-M`，即可把 4K `fp32` 稳态显存压降 **`-65.2%`（`9.26 GB → 3.22 GB`，预留 `11.56 → 3.86 GB`）**；`PMRNet-v7.5` 稳态为 **`4.00 GB`（较原版 `MZNet-M` 降 `-56.8%`）**，额外 `+0.78 GB` 用于换取实心 2D / Diff-TLC 画质提升与原生 ONNX 部署。
- **零空洞实心 2D 条带 `AAMSDABv5` + 完整 `23×23` 瓶颈**：融合固定 4 通道跨色度 `3×3`、零空洞 `7×7` 各向同性（`5×5 + d=3`）与顺序实心 2D 大核（`id + 1×K + K×1 + K×K`），配合 `0.001M` `AFG-Head` 阻断 1-px LCD 像素格漏纹。
- **ONNX 原生可微局域-混合注意力（`PMRNet-v7.5`，`12.41M / 0.721T` 卷积/矩阵乘 MACs / `4.00 GB` 稳态显存）**：以 `0.5×` 平滑包络 `_FastLocalSCA (H/2, H/4)` + 有界 `_HybridSpatialSCA (H/8..H/32)` 取代不可导出端侧的 `cumsum` TLC 与 `v7.4` 全局 `SCA`——在纯 IEEE `fp32` 全量测试中拿下 **15 轮 UHDM Full-500 / Unseen-450 PSNR 第一（`21.341 / 21.268 dB`）**、**`p < 10⁻⁶⁴` SSIM 与 `p < 10⁻¹¹` LPIPS 显著胜出**，并在官方 FHDMi-2019（`+0.279 dB`）与 LCDMoiré-100（`+0.783 dB`）上统计显著超越 `MZNet-M`，原生 DirectML FP16 ONNX 仅 **`24.28 MB`**（26 算子，零 `Tanh/Erf/CumSum`）。

### C. 物理频域解耦前沿旗舰（`PMRNet-v8.0` → **`PMRNet-v8.1` & `PMRNet-v8.2`**，`pmr_net/model_v8.py`）
原创物理频谱-空间解耦架构，统一硬件实锤 **`-56.8%` 稳态 4K 显存（`4.00 vs 9.26 GB`）**、更低卷积/矩阵乘 MACs（`0.699–0.710T vs 0.735T / 0.808T`）、原生 DirectML FP16 ONNX 与统计显著的感知画质及跨库泛化优势：
1. **宏观 `COLA-LSAN`（`v8.1` 覆盖 `H/4..H/32`，`v8.2` 聚焦 `H/8..H/32`）**：解析 50% 重叠汉宁窗 `8×8` 2D-DCT（`stride=4`，`sin² + cos² ≡ 1`，重建误差 `1.43×10⁻⁶`，纯 `Conv2d/ConvTranspose2d` 原生 ONNX），配备 2D 频谱显著度陷波与硬编码零直流保护（`M_AC[0,0]=0`）。
   - **`PMRNet-v8.1`（`11.33M / 0.710T / 4.00 GB`）**：拿下 **15 轮 UHDM Full-500 / Unseen-450 SSIM（`0.7666 / 0.7661`，`416胜/34负`，`p=1.6e-64`）与 LPIPS（`0.2772 / 0.2760`，`322胜/128负`，`p=6.3e-25`）双第一**，并在 Unseen-450 上显著胜过 `v7.5`（LPIPS `p=2.1e-11`）与 `v8.2`（SSIM `p=7.5e-28`、LPIPS `p=2.0e-9`）。
   - **`PMRNet-v8.2`（`12.16M / 0.699T / 703.5 ms` 中位数 / `4.00 GB`）**：4K 延迟与 `MZNet-M (TLC=Off 706.7 ms)` 持平且比官方 `MZNet-M (TLC=On 768.1 ms)` 快 `-8.4%`，根治 `v8.1` 18MP 人像偏暖问题，并在**真正从未见过的官方 2,019 张 FHDMi 测试集上同时显著击败 `MZNet-M`（`+0.415 dB, p=9.8e-57`）、`v8.1`（`+0.143 dB, p=1.5e-20`）与 `v7.5`（`+0.136 dB, p=2.1e-13`）**。
2. **自适应频率门控输出头（`AFG-Head`）**：`out = x_lp + g_hf(f) · (x - x_lp) + Δ`（解析 `Binomial 3×3` 奈奎斯特零点低通跳跃 `H(π)=0`），无监督自动阻断 1-px LCD 像素格漏纹（450 张留出 4K 图上 SSIM 显著提升 `+0.012–0.017`，`p < 10⁻⁵²`）。
3. **分层尺度不变上下文（`FastLocalWindowSCA` + `HybridLocalGlobalSCAv2`）**：`H/2..H/4` 严格局域固定窗口 + `H/8..H/32` `0.5×` 平滑包络有界局域-全局混合调制。

---

## 3. 定量基准、论文级铁证审计与部署测速

### A. 论文级统一铁证审计（纯 IEEE `fp32` · 官方居中补齐 · 20 次中位数统一硬件）

全部模型均在**同一次 GPU 会话、完全一致的代码路径**下实测（`TF32=False`、`autocast=False`、ECCV 2022 官方居中均值补齐 `_pad_official`、PyTorch `FlopCounterMode` 卷积/矩阵乘 MACs、统一 `cudnn.benchmark` 双开关 20 次中位数延迟与预热前/后峰值显存）。UHDM-500 拆分为 **`Val50`（调参筛选子集）**与 **`Unseen-450`（从未用于数值调参；其中约 13/450 与视觉/sub20 检查存在重合）**，并同步在**真正从未见过的官方 FHDMi-2019 测试集（`2,019` 张零样本）**与**官方 LCDMoiré-100 验证集（`100` 张零样本）**上做 10,000 次配对 Bootstrap 95% 置信区间检验（对比同轨最强 15 轮 `MZNet-M` 锚点）：

| 模型（全 15 轮，Seed=2026） | 参数量 / 卷积矩阵乘 MACs | 4K `fp32` 中位耗时 (`bench=T/F`) | 4K 稳态显存（预留） | **UHDM Full-500 PSNR / SSIM / LPIPS** | **UHDM Unseen-450 PSNR / SSIM / LPIPS** | **官方 FHDMi-2019（未见，`N=2019`）** | **官方 LCDMoiré-100（零样本，`N=100`）** | `Clean-ID-50` (`fp32`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PMRNet-v7.5`** *（纯空间）* | `12.41M` / `0.721T` | `718.0` / `725.0 ms` | **`4.00 GB`**‡ (`4.90–5.28G`) | **`21.341`** / `0.7656`\* / `0.2823`\* | **`21.268`** / `0.7653`\* / `0.2810`\* | `20.323`\* / `0.7493`\* / `0.2964` | **`20.961`**\* / `0.8535`\* / `0.2435`\* | `23.97 dB` |
| **`PMRNet-v8.1`** *（COLA H/4..32）* | **`11.33M`** / `0.710T` | `737.5` / `741.6 ms` | **`4.00 GB`** (`5.21–5.72G`) | `21.322` / **`0.7666`**\* / **`0.2772`**\* | `21.244` / **`0.7661`**\* / **`0.2760`**\* | `20.316`\* / `0.7470`\* / `0.2935`\* | `20.721`\* / **`0.8585`**\* / **`0.2337`**\* | `24.02 dB` |
| **`PMRNet-v8.2`** *（宏观 COLA）* | `12.16M` / **`0.699T`** | **`703.5`** / `718.2 ms` | **`4.00 GB`** (`5.47G`) | `21.290` / `0.7624`\* / `0.2864` | `21.200` / `0.7620`\* / `0.2852` | **`20.459`**\* / **`0.7502`**\* / **`0.2876`**\* | `20.757`\* / `0.8546`\* / `0.2492`\* | `23.96 dB` |
| `MZNet-M` *（TLC=关，UHDM 最强）* | `12.61M` / `0.735T` | `706.7` / **`705.6 ms`** | `9.26 GB` (`11.59–11.74G`) | `21.297` / `0.7497` / `0.2880` | `21.211` / `0.7496` / `0.2869` | `20.017` / `0.7404` / `0.2967` | `20.178` / `0.8063` / `0.2830` | **`24.60 dB`** |
| `MZNet-M` *（TLC=开，官方局部）* | `12.61M` / `0.808T` | `768.1` / `760.1 ms` | `9.26 GB` (`11.71G`) | `21.232` / `0.7490` / `0.2882` | `21.162` / `0.7489` / `0.2872` | `20.044` / `0.7398` / `0.2968` | `20.178` / `0.8063` / `0.2830` | `24.13 dB` |
| *长训参考：`PMRNet-v8.2 (Ep 30)`†* | `12.16M` / `0.699T` | `703.5` / `718.2 ms` | `4.00 GB` (`5.47G`) | `21.482` / `0.7724` / `0.2714` | `21.412` / `0.7719` / `0.2705` | `20.423` / `0.7573` / `0.2816` | `20.294` / `0.8451` / `0.2647` | **`25.05 dB`** |

*\* 表示 10,000 次配对 Bootstrap 95% 置信区间严格胜出最强 15 轮 `MZNet-M` 锚点（UHDM/LCDMoiré 对 `TLC=关`，FHDMi 对 `TLC=开`）。†固定里程碑权重 `milestone_ep030.pth`（2× 算力，非 15 轮同轨；论文严禁使用 `best_val50.pth`）。‡PyTorch 开启 `cudnn.benchmark=True` 时 `v7.5` 首次 autotune 预热会瞬时占 `9.98 GB`，随后回落至 `4.00 GB` 稳态（关 `benchmark` 全程 `4.00 GB`；DirectML/ONNX 不受影响）。*

> **实测验证的核心结论与坦诚边界（`exp31_rigorous_paper_audit`）：**
> 1. **统一硬件实锤 `-56.8%` 稳态显存与更低卷积/矩阵乘 MACs；延迟与 `TLC=关` 持平**：同会话双开关实测证实 `MZNet-M` 在 `bench=True/False` 下稳态显存均为 `9.26 GB`（预留 `11.59–11.74 GB`），而 `v7.5 / v8.1 / v8.2` 稳态均为 **`4.00 GB`（预留 `4.90–5.72 GB`）**且 `FlopCounterMode` 卷积/矩阵乘 MACs 更低（`0.699–0.721T` vs `0.735T / 0.808T`）；延迟上 `v8.2`（`703.5 ms`）与 `MZNet-M (TLC=关 706.7 ms)` 统计持平，比官方 `MZNet-M (TLC=开 768.1 ms)` 快 `-8.4%`。
> 2. **UHDM Unseen-450 结构/感知画质碾压 vs. 单 Seed PSNR 边界**：在 450 张留出 UHDM 4K 测试图上，`v7.5`（SSIM `418胜/32负, p=1.1e-65`；LPIPS `304胜/145负, p=1.4e-11`）与 `v8.1`（SSIM `416胜/34负, p=1.6e-64`；LPIPS `322胜/128负, p=6.3e-25`）显著胜出 `MZNet-M`；单 seed PSNR 领先（`v7.5 +0.057 dB`、`v8.1 +0.033 dB`）的 95% 置信区间仍跨零（待补多 seed 验证）。内部两两配对检验显示：`v8.1` 与 `v8.2` 在 Unseen-450 的 PSNR 差距（`0.044 dB, p=0.245`）不显著，但 `v8.1` 在结构/感知画质上显著胜出 `v8.2`（SSIM `p=7.5e-28`、LPIPS `p=2.0e-9`）和 `v7.5`（SSIM `p=0.021`、LPIPS `p=2.1e-11`）。
> 3. **真正未见跨库压倒性胜出（官方 `FHDMi-2019`）**：在 **2,019 张从未见过的官方 FHDMi 测试集**上，`PMRNet-v8.2` 全面显著击败 `MZNet-M` **`+0.415 dB`（95% CI `[+0.360, +0.472]`，`p=9.8e-57`，`1306胜/713负`）**、SSIM **`+0.0105`（`1656胜/363负, p=2.4e-171`）**、LPIPS **`-0.0092`（`p=9.0e-64`）**，且同步显著领先 `v8.1`（`+0.143 dB, p=1.5e-20`）与 `v7.5`（`+0.136 dB, p=2.1e-13`）；在 **LCDMoiré-100** 上三版均以 `+0.54–0.78 dB` 显著胜出（`v8.2` SSIM `100/100` 全胜）。
> 4. **坦诚短板与 Ep 30 诊断**：15 轮阶段 `MZNet-M (TLC=关)` 的 `Clean-ID-50`（`24.60 dB`）高于我们（`23.96–24.02 dB`，至 `v8.2 Ep30` 反超为 `25.05 dB`）且梯度误差 `|dx(Pred) - dx(GT)|` 略低（`0.0085 vs 0.0086–0.0089`）。`MZNet-M 15ep` 开 TLC 的 UHDM PSNR 下降（`-0.065 dB, p=0.23`）本身不显著，显著的是 SSIM（`p=1.4e-6`）与 `Clean-ID`（`-0.47 dB`）。`v8.2 Ep 30`（学习率仍处于 `3.19e-4` 未退火高位）在 LCDMoiré 上整体降 `-0.46 dB`（`64/100` 张下降），逐图诊断证实主因是合成灰底文档图（`000065/000075/000080`）上整体曝光更贴近原输入而非拉爆至纯白 GT（`-25..-51/255` 均匀亮度差，无大面积伪影），另在极端合成 `000023` 存在单点局部振铃，现正续训至 Ep 60/100 跟踪退火收敛表现。

### B. 15 轮快速筛选闸门历史归档（12 架构，`Val50-4K` `bf16` 筛选切片）

*注：表 B 仅保留 12 轮迭代期的快速筛选记录（`Val50-4K` `bf16` 镜像补齐，`FHDMi-train-200` 为内部零样本切片而非官方测试集）；论文级正式对表请以上方表 A 为准。*

| 模型架构 | 参数量 (M) | Conv+COLA MACs (T) | ONNX FP16 | `Val50-4K` (`bf16`) PSNR / SSIM / LPIPS | `FHDMi-train-200`（内部切片） | `LCDMoiré-100` (`bf16`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PMRNet-v8.1（SpecNotch v2 AFG）`** | **11.33** | 0.697 | **22.39 MB**（30 算子） | **`22.081 dB`** / `0.7712` / `0.2868` | `19.073` / `0.7193` | `20.734` / `0.8580` |
| **`PMRNet-v8.2（SpecNotch v3 宏观 COLA）`** | 12.16 | **0.694** | **23.97 MB**（30 算子） | `22.068 dB` / `0.7654` / `0.2963` | **`19.322`** / `0.7242` | `20.823` / `0.8534` |
| **`PMRNet-v7.5（纯空间 Diff-TLC）`** | 12.41 | 0.721 | **24.28 MB**（26 算子） | `22.017 dB` / `0.7676` / `0.2932` | `19.290` / `0.7255` | `20.999` / `0.8528` |
| **MZNet-M（官方 2025 锚点）** | 12.61 | 0.735 | 不支持（`cumsum`/LN） | `21.936 dB` / `0.7501` / `0.2986` | `18.988` / `0.7179` | `20.181` / `0.8051` |
| **PMRNet-v7.1（纯局域）** | 16.03 | 0.862 | 31.12 MB（24 算子） | `21.727 dB` / `0.7497` / `0.2871` | `19.006` / `0.7183` | `20.895` / `0.8149` |
| **PMRNet-v7.3（实心 2D 满秩 SCA）** | 12.40 | 0.704 | 24.10 MB（21 算子） | `21.723 dB` / `0.7501` / `0.3075` | `18.669` / `0.7172` | `19.732` / `0.8114` |
| **PMRNet-v7.2（六边形条带）** | 12.24 | 0.696 | 23.80 MB（24 算子） | `21.679 dB` / `0.7526` / `0.2868` | `18.797` / `0.7184` | `20.968` / `0.8293` |
| **PMRNet-v7（全局门控）** | 18.16 | 0.869 | 35.23 MB（28 算子） | `21.657 dB` / `0.7494` / `0.3167` | — | — |
| **PMRNet-v7.4（实心 2D 全 23 AFG）** | 12.41 | 0.704 | 24.13 MB（24 算子） | `21.508 dB` / `0.7641` / `0.2874` | `18.681` / `0.7222` | `20.532` / `0.8457` |
| **PMRNet-v8.0（纯局域 COLA）** | 11.52 | 0.728 | 22.80 MB（31 算子） | `21.149 dB` / `0.7624` / `0.3134` | `19.309` / `0.7215` | **`22.093`** / `0.8678` |
| **PMRNet-v6.1（直出合成）** | 9.53 | 1.297 | 18.30 MB（原生 FP16） | `21.005 dB` / **`0.7829`** / **`0.2806`** | `18.546` / **`0.7319`** | `19.983` / **`0.8891`** |
| **ESDNet-Base（ECCV 22）** | 5.93 | 2.221 | 11.40 MB（原生 FP16） | `20.599 dB` / `0.7785` / `0.2900` | `18.480` / `0.7282` | `19.785` / `0.8880` |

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

前往 [GitHub Releases v0.3.0](https://github.com/Abysstree/PMR/releases/tag/v0.3.0) 下载 `PMRStudio-v0.3.0-win64.zip`，解压后直接运行 `PMRStudio.exe`。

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
python pmr_net/shootout_gate15_v2.py --arch v82 --resume   # PMRNet-v8.2（12.16M / 0.699T / 4.00GB 稳态显存）
python pmr_net/shootout_gate15_v2.py --arch v75 --resume   # PMRNet-v7.5（12.41M / 0.721T / 4.00GB 稳态显存）
python pmr_net/shootout_v81_15ep.py                        # PMRNet-v8.1（11.33M / 0.710T / 4.00GB 稳态显存）
python pmr_net/gate15_backfill.py                          # ESDNet-Base 与 PMRNet-v6.1 同轨补录

# 论文级统一铁证审计（纯 IEEE fp32、官方居中补齐、Unseen-450、官方 FHDMi-2019、LCDMoiré-100、20 次统一硬件）
python pmr_net/audit_rigorous_paper.py --hw-runs 20 --datasets uhdm,fhdmi,lcdmoire

# 逐轮无损续训长训里程碑（Ep 30 / 60 / 100）
python pmr_net/train_long_milestones.py --arch v82 --epochs 100 --milestones 30,60,100 --resume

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
├── desktop_app/                  # PMR Studio v0.3.0（pywebview 无边框前端、三套 DirectML FP16 引擎、PyInstaller 打包）
├── pmr_net/                      # PMRNet v3/v4、v6.1、v7–v7.6、v8.0–v8.3（COLA-LSAN + AFG-Head + Bounded-LKA）、15 轮闸门与审计套件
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
