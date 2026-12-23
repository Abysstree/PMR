<div align="center">

# 照片与视频去摩尔纹（`PMR`）

### 自研双引擎神经网络去摩尔纹 · 开箱即用的 Windows DX12 桌面端工作室

在本地 GPU 或 CPU 上一键消除 **18MP 单反屏摄照片** 与 **1080p/4K 手机屏摄游戏视频** 中的彩虹摩尔纹、LCD 像素点阵与反光灰雾。

[下载 PMR Studio v0.2.0](https://github.com/Abysstree/PMR/releases/tag/v0.2.0) · [实拍效果展示](#1-跨设备-18mp-单反实拍效果canon-eos-100d) · [自研双引擎模型](#2-自研双引擎模型pmrnet-v3--id-pmrnet-v4) · [指标与部署测速](#3-定量指标与部署基准) · [快速上手](#5-快速上手)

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

| 红底音乐 UI + 歌词（`PMRNet v3`） | 深色音乐 UI 同心波纹（`PMRNet v3`） | 白底学术论文（`ID-PMRNet v4`） |
| :---: | :---: | :---: |
| ![Red UI wipe](../../assets/showcase/ui_02_02_wipe.gif) | ![Dark UI wipe](../../assets/showcase/ui_01_01_wipe.gif) | ![Paper wipe](../../assets/showcase/text_04_01_wipe.gif) |

| 2D 动画过场云雾（`PMRNet v3`） | 二郎神近景特写（`PMRNet v3`） | 猪八戒雪山画面（`PMRNet v3`） |
| :---: | :---: | :---: |
| ![Game cloud wipe](../../assets/showcase/game_01_01_wipe.gif) | ![Erlang Shen wipe](../../assets/showcase/game_02_02_wipe.gif) | ![Zhu Bajie wipe](../../assets/showcase/game_06_02_wipe.gif) |

---

## PMR Studio v0.2.0 — Windows 独立桌面端软件

无需配置 Python、CUDA 或命令行。前往 GitHub Releases 下载便携包 [`PMRStudio-v0.2.0-win64.zip`](https://github.com/Abysstree/PMR/releases/tag/v0.2.0)，解压后双击 `PMRStudio.exe` 即可在 **任意 NVIDIA / AMD / Intel DX12 显卡** 上本地离线运行（无独显时自动平滑回退至 FP16 CPU）。

![PMR Studio v0.2.0 图片处理界面](../../assets/showcase/pmr_studio_v02_photo.png)

- **内置自研双神经网络引擎**：支持在 **`清透 v3`（`PMRNet v3`）**（游戏屏摄与日常照片最干净通透）与 **`原色 v4`（`ID-PMRNet v4`）**（光照解耦，文档零白晕、星空不压暗、无纹图高保真）之间实时切换。
- **默认 `1.0×` 无压缩原图 + 18MP 自动无损拼块**：默认严格保持原图分辨率处理（`0.75×` / `0.65×` 仅作粗像素点阵手动可选项）；超过 `2560 px` 的单反高像素原图自动走 `2048 px` 羽化重叠拼块（`overlap=128`），8 GB 显存安全且肉眼无拼接缝。
- **录屏质感增强与手动调色**：支持实时拖拽前后分屏对比、1:1 像素细节放大、显示器四角透视拉平，内置 **曝光 / 对比度 / 色温 / 去反光黑位 / FidelityFX CAS 锐化 / 色彩鲜活度** 滑块以及 4 套一键风格滤镜（**标准**、**电竞通透**、零白晕 **文档洁白**、**柔和胶片**）。
- **硬解硬编视频去摩尔纹**：内置便携版 FFmpeg（自动优先 `NVENC H.264` 硬件编码，无 N 卡自动切 `libx264`）、运动门控时域稳像、保留原帧率与原音轨，可选同步导出左右对比视频。
- **无边框 Win11 氛围玻璃界面**：内置 4 套主题（默认 **暮海蓝调**、**暮夜流光**、**雾灰素雅**、**冰透毛玻璃**）。

---

## 1. 跨设备 18MP 单反实拍效果（Canon EOS 100D）

下方全部样片均来自我们手持 **佳能 EOS 100D 单反（`5184×3456` / `3456×5184`）** 自采的跨设备屏摄压力测试集（[`samples/manifest.csv`](../../samples/manifest.csv)），由自研 **`PMRNet v3`** 与 **`ID-PMRNet v4`** 分别择优处理。

### 局部放大细节对比

| 音乐 UI — 红底渐变与歌词（`PMRNet v3`） | 游戏 UI — 卷轴水墨与书法（`PMRNet v3`） |
| :---: | :---: |
| ![ui_02_02](../../assets/showcase/ui_02_02_collage.jpg) | ![ui_03_01](../../assets/showcase/ui_03_01_collage.jpg) |

| 2D 动画云雾场景（`PMRNet v3`） | 学术论文 — 全页均匀纯白零白晕（`ID-PMRNet v4`） |
| :---: | :---: |
| ![game_01_01](../../assets/showcase/game_01_01_collage.jpg) | ![text_04_01](../../assets/showcase/text_04_01_collage.jpg) |

| 天命人 — 雪地古寺（`PMRNet v3`） | 天命人与亢金龙（`PMRNet v3`） |
| :---: | :---: |
| ![game_u05_01](../../assets/showcase/game_u05_01_collage.jpg) | ![game_u06_01](../../assets/showcase/game_u06_01_collage.jpg) |

| 砖墙建筑高频网格（`PMRNet v3`） | 银河星空 — 亮星细节完整保留（`ID-PMRNet v4`） |
| :---: | :---: |
| ![game_u01_01](../../assets/showcase/game_u01_01_collage.jpg) | ![photo_03_02](../../assets/showcase/photo_03_02_v4_collage.jpg) |

---

## 2. 自研双引擎模型（`PMRNet v3` & `ID-PMRNet v4`）

基于 ECCV 2022 经典基线 **ESDNet（`5.93M`）**，我们系统性定位了真实场景下的跨设备曝光漂移、4K/1080p 跨尺度泛化、视频压缩劣化、无纹图发糊以及 18MP 论文局部文字白晕问题，自研训练出两套互补的 **`6.08M`** 轻量引擎（`pmr_net/`）：

- **核心结构改进（`pmr_net/model.py`）：**
  - *零初始化 `HybridCSAF`：* 将全局与 `8×8` 局域多尺度注意力以 `ctx_g + tanh(local_alpha) * (ctx_l - ctx_g)` 无损融合，热启动 0 掉点；并通过 `bake_for_deploy()` 导出常量折叠消除全部 FP16 `Tanh` 节点，DirectML GPU 与 CPU 均零告警。
  - *零直流小波高频细化（`Zero-DC Haar`）：* 严格置零低频直流项（`dy_ll = 0`），仅在高频亮度与色度子带精修，保住 1–2 px 细小字体笔画的同时不引入曝光漂移。
  - *训练期梯度与感知修复：* 移除训练期 `torch.clamp` 导致的高光死白梯度截断，并将上游被缩放到 `224×224` 的模糊 VGG 损失替换为原生分辨率 3 尺度 VGG16 感知监督。
- **`PMRNet v3`（UHDM 4K + FHDMi 1080p 联合训练，`pmrnet_v3_fp16.onnx`）：**
  - 在 UHDM（4,500 对 4K）与 FHDMi（9,782 对 1080p）上以 `768×768` 联合训练，耦合 YUV420p/DCT 平台视频压缩模拟与无纹图保真正则。
  - **擅长游戏、UI 与屏摄视频**：原始 FHDMi 1080p 领先 Baseline **`+1.29 dB` / LPIPS 降 `19.4%`**；在无偏全局曝光对齐评估下，UHDM 与 FHDMi 的 SSIM / LPIPS 全面领先，无纹图保真提升 **`+5.0–6.2 dB`**。
- **`ID-PMRNet v4`（光照解耦引擎，`id_pmrnet_fp16.onnx`）：**
  - 引入 Retinex 逐通道仿射 + 超粗 `3×3` 光学晕影对齐目标与 `128 px` 粗光照一致性约束（`--align-illum --w-illum 0.60`）。
  - 将 18MP 论文图局部文字白晕不均匀度狂降 **4.7 倍**（`+0.1240 → +0.0263`，比 Baseline ESDNet 更均匀 **2.1 倍**）；无纹图保真跃升至 **`31.04 dB`（4K）/ `36.19 dB`（1080p）**，并完整保住银河星空亮度（`photo_03_02`）。
- **前沿科研推进中 — `PMRNet-v5`：**
  - 全新 **4 级 `PixelUnshuffle` 高效骨干（`10.05M` 参数、`1.13T` 4K MACs，不到 ESDNet 计算量的一半）**，融合多形状各向异性条状大核（`MSAMB`）、$O(HW)$ 全局 `MDTA` + 全图行列轴向瓶颈、Bayer 绿通道/Haar 高频支路，以及显式双分支全局色调解耦头（单模型实现 `alpha ∈ [0, 1]` 无级切换），正在冲刺官方 UHDM / FHDMi SOTA。

---

## 3. 定量指标与部署基准

### 模型画质对照（自研 `v3` & `v4` vs. Baseline ESDNet）

在 UHDM 测试集（`1920p`）、FHDMi 验证集（`1080p`，200 张）、无偏全局曝光对齐评估（50 UHDM / 50 FHDMi）及佳能单反 18MP `text_04_01` 白晕差值上的对比：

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

# 训练 PMRNet v3 / ID-PMRNet v4（HybridCSAF + Zero-DC Haar）
python -m pmr_net.train --help

# 训练新一代 PMRNet-v5（4 级 MSAMB + 全局 MDTA + 双分支色调解耦）
python -m pmr_net.train_v5 --variant base --dataset uhdm --compile --out-dir outputs/pmrnet_v5_uhdm

# ONNX 导出与 TensorRT FP16 引擎构建
python deploy/export_onnx.py --output outputs/deploy/esdnet_base.onnx
python deploy/build_trt.py --onnx outputs/deploy/esdnet_base.onnx --precision fp16 --output outputs/deploy/esdnet_fp16.engine

# 启动本地 Gradio 6 交互网页
python app.py --host 127.0.0.1 --port 7860
```

离线静态成果画廊（无需启动服务或 GPU）：直接用浏览器打开 [`gallery/index.html`](../../gallery/index.html)。

---

## 6. 仓库目录结构

```text
PMR/
├── README.md                     # 英文主页
├── docs/readme/README_CN.md      # 简体中文 README
├── desktop_app/                  # PMR Studio v0.2.0（pywebview 无边框前端、DirectML 引擎、PyInstaller 打包）
├── pmr_net/                      # 自研 PMRNet v3/v4、新一代 PMRNet-v5、物理损失与全量 4K 官方评测尺子
├── deploy/                       # 动态 ONNX 导出、TensorRT 10.x 构建、零拷贝 IO-Binding 与 7 后端测速
├── baselines/UHDM/               # 上游 ECCV 2022 ESDNet 基线、现代化推理 CLI 与 physics_ops.py
├── scripts/                      # 细节拼图、扫线 GIF 与离线 HTML 画廊生成脚本
├── assets/showcase/              # 主页扫线 GIF、细节对比拼图、PMR Studio 界面截图与验证条
├── gallery/index.html            # 自包含离线 HTML 成果画廊
├── samples/manifest.csv          # 精选 16 张跨设备佳能 18MP 单反评测清单
└── app.py                        # 本地 Gradio 6 交互演示网页
```

---

## 7. 致谢与上游基线

本项目初始基线网络与参考权重源自：

- Xin Yu, Peng Dai, Wenbo Li, Lan Ma, Jiajun Shen, Jia Li, and Xiaojuan Qi, *"Towards Efficient and Scale-Robust Ultra-High-Definition Image Demoiréing"*, **ECCV 2022** (`arXiv:2207.09935`).
- 上游许可与来源记录见 [baselines/UHDM/UPSTREAM.md](../../baselines/UHDM/UPSTREAM.md) 与 [baselines/UHDM/LICENSE.md](../../baselines/UHDM/LICENSE.md)（Apache-2.0）。
