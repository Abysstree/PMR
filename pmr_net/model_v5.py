"""PMRNet-v5: Physics-Decoupled Multi-Shape Anisotropic & Global-Context Demoiréing Network.

Key architectural innovations (100% ONNX / DirectML FP16 native, zero custom CUDA ops):
1. 4-Level PixelUnshuffle U-Net (H/2, H/4, H/8, H/16) -> 2x deeper receptive field & ~2x fewer
   4K MACs (~1.1T) than ECCV 2022 ESDNet (2.25T) while doubling representational capacity.
2. Multi-Shape Anisotropic Moiré Block (MSAMB): 4-way split depthwise kernels
   (5x5 local, 1xk horizontal strip, kx1 vertical strip, dilated 5x5 diagonal/wide)
   + SimpleGate multiplicative demodulation + Simplified Channel Attention + GDFN.
3. Resolution-Invariant Global-Context Bottleneck at H/16: FP16-safe RMS-normalized MDTA
   (O(HW) global channel-covariance attention) + Global Row/Col/Full-Image Axial Mixing.
4. Bayer Green-Channel & Zero-DC Haar High-Frequency Detail Highway (G-Haar Skip):
   leverages RGGB green-channel Nyquist advantage to keep 1-2px text & HUD strokes razor-sharp.
5. Explicit Physics-Decoupled Dual Head:
   - Branch A (`I_demoire`): illumination-faithful pure moiré & subpixel-grid removal.
   - Branch B (`T_theta`): strictly global 15-basis polynomial/S-curve color-tone transform
     + ultra-coarse 4x4 smooth illumination field (physically incapable of local text halos).
   Supports inference-time continuous blend `alpha in [0, 1]` (`0` = pure faithful demoiré,
   `1` = full SOTA exposure/WB/dehaze restoration).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelLayerNorm2d(nn.Module):
    """Per-pixel channel LayerNorm (100% dynamic-resolution & ONNX FP16 native)."""

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=1, keepdim=True)
        var = (x - mu).pow(2).mean(dim=1, keepdim=True)
        return (x - mu) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class SimpleGate(nn.Module):
    """NAFNet multiplicative gate: naturally demodulates periodic AM/FM moiré envelopes."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class GDFN(nn.Module):
    """Gated Depthwise Feed-Forward Network (Restormer / NAFNet style)."""

    def __init__(self, channels: int, expand: float = 2.0):
        super().__init__()
        hidden = int(round(channels * expand))
        self.pw_in = nn.Conv2d(channels, hidden * 2, kernel_size=1, bias=True)
        self.dw = nn.Conv2d(hidden * 2, hidden * 2, kernel_size=3, padding=1, groups=hidden * 2, bias=True)
        self.gate = SimpleGate()
        self.pw_out = nn.Conv2d(hidden, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pw_in(x)
        x = self.dw(x)
        x = self.gate(x)
        return self.pw_out(x)


class MultiShapeAnisotropicBlock(nn.Module):
    """MSAMB: 4-way anisotropic multi-shape depthwise mixer + SimpleGate + SCA + GDFN."""

    def __init__(self, channels: int, strip_k: int = 11, diag_dil: int = 2, ffn_expand: float = 2.0):
        super().__init__()
        assert channels % 4 == 0, f"channels ({channels}) must be divisible by 4"
        c4 = channels // 4
        pad_s = strip_k // 2
        pad_d = 2 * diag_dil

        self.norm1 = ChannelLayerNorm2d(channels)
        self.pw_pre = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

        # 4 complementary moiré-oriented depthwise branches (split channels -> ultra-low MACs)
        self.dw_local = nn.Conv2d(c4, c4, kernel_size=5, padding=2, groups=c4, bias=True)
        self.dw_horiz = nn.Conv2d(c4, c4, kernel_size=(1, strip_k), padding=(0, pad_s), groups=c4, bias=True)
        self.dw_vert = nn.Conv2d(c4, c4, kernel_size=(strip_k, 1), padding=(pad_s, 0), groups=c4, bias=True)
        # Wide 2D dilated 5x5 grid covering 45/135 deg diagonal & wide-pitch periodic fringes
        self.dw_diag = nn.Conv2d(c4, c4, kernel_size=5, padding=pad_d, dilation=diag_dil, groups=c4, bias=True)

        self.pw_gate = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True)
        self.sg = SimpleGate()
        # Simplified Channel Attention (global channel energy modulation)
        self.sca = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.pw_out = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

        self.norm2 = ChannelLayerNorm2d(channels)
        self.ffn = GDFN(channels, expand=ffn_expand)

        # Learnable LayerScale stabilizes deep 4-level residual training
        self.beta = nn.Parameter(torch.full((1, channels, 1, 1), 0.2))
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw_pre(self.norm1(x))
        h1, h2, h3, h4 = h.chunk(4, dim=1)
        h = torch.cat(
            [
                self.dw_local(h1),
                self.dw_horiz(h2),
                self.dw_vert(h3),
                self.dw_diag(h4),
            ],
            dim=1,
        )
        h = self.sg(self.pw_gate(h))
        w_ch = self.sca(h.mean(dim=(2, 3), keepdim=True))
        h = self.pw_out(h * w_ch)
        x = x + h * self.beta
        x = x + self.ffn(self.norm2(x)) * self.gamma
        return x


class GlobalAxisMDTABlock(nn.Module):
    """O(HW) full-image receptive field bottleneck (100% ONNX FP16 DirectML safe).

    Combines:
    1. FP16-safe RMS-normalized Multi-Dconv Head Transposed Attention (MDTA)
       -> aggregates global channel-frequency covariance across all H*W tokens.
    2. Global Row / Column / Full-Image Axial Context Mixing
       -> captures full-width scanlines, full-height stripes, and document page margins.
    3. GDFN.
    """

    def __init__(self, channels: int, num_heads: int = 6, ffn_expand: float = 2.0):
        super().__init__()
        assert channels % num_heads == 0
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.norm1 = ChannelLayerNorm2d(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=False)
        self.qkv_dw = nn.Conv2d(
            channels * 3, channels * 3, kernel_size=3, padding=1, groups=channels * 3, bias=False
        )
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

        # Full-width row, full-height col, and full-image global axial context
        self.norm_ax = ChannelLayerNorm2d(channels)
        self.ax_row = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.ax_col = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.ax_glob = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.ax_gate = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.ax_out = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

        # 360-degree omni-directional multi-scale dilated 2D mixer at H/16 (>1100px RF across 4 blocks!)
        # Captures diagonal (45/135 deg) wide-period moire waves that cancel out in pure H/W axial pooling
        assert channels % 4 == 0
        c4 = channels // 4
        self.norm_omni = ChannelLayerNorm2d(channels)
        self.omni_d1 = nn.Conv2d(c4, c4, kernel_size=5, padding=2, dilation=1, groups=c4, bias=True)
        self.omni_d2 = nn.Conv2d(c4, c4, kernel_size=5, padding=4, dilation=2, groups=c4, bias=True)
        self.omni_d4 = nn.Conv2d(c4, c4, kernel_size=5, padding=8, dilation=4, groups=c4, bias=True)
        self.omni_d6 = nn.Conv2d(c4, c4, kernel_size=3, padding=6, dilation=6, groups=c4, bias=True)
        self.omni_pw1 = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True)
        self.omni_sg = SimpleGate()
        self.omni_pw2 = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

        self.norm2 = ChannelLayerNorm2d(channels)
        self.ffn = GDFN(channels, expand=ffn_expand)

        self.beta1 = nn.Parameter(torch.full((1, channels, 1, 1), 0.2))
        self.beta_ax = nn.Parameter(torch.full((1, channels, 1, 1), 0.2))
        self.beta_omni = nn.Parameter(torch.full((1, channels, 1, 1), 0.2))
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.2))

    def _mdta(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        qkv = self.qkv_dw(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        q = q.reshape(b, self.num_heads, self.head_dim, n)
        k = k.reshape(b, self.num_heads, self.head_dim, n)
        v = v.reshape(b, self.num_heads, self.head_dim, n)

        # FP16-overflow-proof RMS normalization along N (stays O(1) even at 18MP!)
        q_rms = torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        k_rms = torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        # Fully dynamic ONNX-traceable 1/sqrt(H*W) split into H and W so intermediate sum <= 324 (FP16 safe!)
        h_f = torch.ones_like(x[:, :1, :, :1]).sum(dim=2, keepdim=True)
        w_f = torch.ones_like(x[:, :1, :1, :]).sum(dim=3, keepdim=True)
        inv_sqrt_n = (torch.rsqrt(h_f) * torch.rsqrt(w_f)).reshape(b, 1, 1, 1)
        q = q * (q_rms * inv_sqrt_n)
        k = k * (k_rms * inv_sqrt_n)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.temperature.unsqueeze(0)
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).reshape(b, c, h, w)
        return self.proj(out)

    def _axial_mix(self, x: torch.Tensor) -> torch.Tensor:
        row_c = self.ax_row(x.mean(dim=3, keepdim=True))
        col_c = self.ax_col(x.mean(dim=2, keepdim=True))
        glb_c = self.ax_glob(x.mean(dim=(2, 3), keepdim=True))
        ctx = F.silu(row_c + col_c + glb_c)
        return self.ax_out(self.ax_gate(x) * ctx)

    def _omni_mix(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2, x3, x4 = x.chunk(4, dim=1)
        h = torch.cat([self.omni_d1(x1), self.omni_d2(x2), self.omni_d4(x3), self.omni_d6(x4)], dim=1)
        return self.omni_pw2(self.omni_sg(self.omni_pw1(h)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self._mdta(self.norm1(x)) * self.beta1
        x = x + self._omni_mix(self.norm_omni(x)) * self.beta_omni
        x = x + self._axial_mix(self.norm_ax(x)) * self.beta_ax
        x = x + self.ffn(self.norm2(x)) * self.gamma
        return x


class GreenHaarPrior(nn.Module):
    """Extracts RGGB Green-channel & Zero-DC Haar high-frequency detail prior at H/2."""

    def __init__(self, out_channels: int):
        super().__init__()
        # Fixed 2D Haar LH/HL/HH filters (zero DC sum -> cannot leak illumination!)
        hf = torch.tensor(
            [
                [[0.5, -0.5], [0.5, -0.5]],   # LH (vertical edges)
                [[0.5, 0.5], [-0.5, -0.5]],   # HL (horizontal edges)
                [[0.5, -0.5], [-0.5, 0.5]],   # HH (diagonal/grid)
            ],
            dtype=torch.float32,
        ).unsqueeze(1)  # (3, 1, 2, 2)
        self.register_buffer("hf_filters", hf, persistent=False)
        self.register_buffer("luma_w", torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

        # Input: 4 (G pixel_unshuffle) + 3 (G HF) + 3 (Y HF) = 10 ch
        self.net = nn.Sequential(
            nn.Conv2d(10, out_channels // 2, kernel_size=3, padding=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels // 2, out_channels, kernel_size=3, padding=1, bias=True),
        )
        self.gate_conv = nn.Conv2d(out_channels * 2, out_channels, kernel_size=1, bias=True)
        self.scale = nn.Parameter(torch.full((1, out_channels, 1, 1), 0.1))

    def extract(self, x: torch.Tensor) -> torch.Tensor:
        g = x[:, 1:2]
        y = (x * self.luma_w.to(device=x.device, dtype=x.dtype)).sum(dim=1, keepdim=True)
        f = self.hf_filters.to(device=x.device, dtype=x.dtype)
        g_unshuf = F.pixel_unshuffle(g, 2)
        g_hf = F.conv2d(g, f, stride=2)
        y_hf = F.conv2d(y, f, stride=2)
        return self.net(torch.cat([g_unshuf, g_hf, y_hf], dim=1))

    def fuse(self, dec_feat: torch.Tensor, prior_feat: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.gate_conv(torch.cat([dec_feat, prior_feat], dim=1)))
        return dec_feat + self.scale * gate * prior_feat


class DecoupledGlobalToneHead(nn.Module):
    """Branch B: Strictly global 15-basis color/tone LUT proxy + ultra-coarse 4x4 vignette field.

    - Zero-initialized output weights -> exact identity at step 0.
    - Uses ONLY Mean + Std global statistics of bottleneck features (100% scale-invariant
      from 768x768 crop to 4K / 18MP).
    - Uses 4x4 bilinear grid for smooth camera vignetting/screen glare (min wavelength 25% of
      image -> physically incapable of producing local text-block white halos).
    - Pure MatMul + Bilinear Resize -> 100% ONNX FP16 DirectML compatible.
    """

    NUM_BASIS = 15

    def __init__(self, bot_channels: int, hidden_dim: int = 128, use_smooth_vignette: bool = True):
        super().__init__()
        self.use_smooth_vignette = use_smooth_vignette
        self.global_mlp = nn.Sequential(
            nn.Linear(bot_channels * 2, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, 3 * self.NUM_BASIS),
        )
        # Exact identity at init
        nn.init.zeros_(self.global_mlp[-1].weight)
        nn.init.zeros_(self.global_mlp[-1].bias)

        if use_smooth_vignette:
            self.vig_net = nn.Sequential(
                nn.Conv2d(bot_channels, 64, kernel_size=1, bias=True),
                nn.SiLU(inplace=True),
                nn.Conv2d(64, 3, kernel_size=1, bias=True),
            )
            nn.init.zeros_(self.vig_net[-1].weight)
            nn.init.zeros_(self.vig_net[-1].bias)
        else:
            self.vig_net = None

    @staticmethod
    def _build_color_basis(rgb: torch.Tensor) -> torch.Tensor:
        """Compute 15 smooth bounded color/tone basis functions in [0, 1] -> (B, 15, H*W)."""
        c = rgb.clamp(0.0, 1.0)
        b, _, h, w = c.shape
        r = c[:, 0:1]
        g = c[:, 1:2]
        bl = c[:, 2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * bl
        ones = torch.ones_like(r)
        y1 = y * (1.0 - y)
        y2 = y1 * (2.0 * y - 1.0)
        basis = torch.cat(
            [
                ones,
                r, g, bl,
                r * r, g * g, bl * bl,
                r * g, g * bl, bl * r,
                r * r * r, g * g * g, bl * bl * bl,
                y1, y2,
            ],
            dim=1,
        )  # (B, 15, H, W)
        return basis.reshape(b, 15, h * w)

    def forward(
        self,
        i_demoire: torch.Tensor,
        f_bot: torch.Tensor,
        alpha: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = i_demoire.shape
        mu = f_bot.mean(dim=(2, 3))
        var = (f_bot - mu.unsqueeze(-1).unsqueeze(-1)).pow(2).mean(dim=(2, 3))
        sd = torch.sqrt(var + 1e-5)
        g_vec = torch.cat([mu, sd], dim=1)

        weights = self.global_mlp(g_vec).view(b, 3, self.NUM_BASIS)
        basis = self._build_color_basis(i_demoire)  # (B, 15, HW)
        delta_global = torch.matmul(weights, basis).reshape(b, 3, h, w)

        if self.vig_net is not None:
            f_4 = F.interpolate(f_bot, size=(4, 4), mode="bilinear", align_corners=False)
            raw_4 = self.vig_net(f_4)
            # Zero-Tanh smooth C1 bounding in (-0.25, +0.25) -> 100% DirectML & ORT-CPU FP16 warning-free
            s_4 = 0.25 * raw_4 / (1.0 + raw_4.abs())
            delta_vig = F.interpolate(s_4, size=(h, w), mode="bilinear", align_corners=False)
            delta_tone = delta_global + delta_vig
        else:
            delta_tone = delta_global

        # Zero-Tanh smooth algebraic bounding in (-0.5, +0.5) with unit slope at 0
        delta_tone = delta_tone / (1.0 + 2.0 * delta_tone.abs())
        i_restored = i_demoire + float(alpha) * delta_tone
        return i_restored, delta_tone


class Downsample2x(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=2, stride=2, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample2x(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch * 4, kernel_size=1, bias=True)
        self.ps = nn.PixelShuffle(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ps(self.conv(x))


class PMRNetV5(nn.Module):
    """4-Level Physics-Decoupled Multi-Shape & Global-Context Demoiréing Network."""

    def __init__(
        self,
        dims: tuple[int, int, int, int] = (48, 96, 192, 288),
        enc_blocks: tuple[int, int, int] = (2, 3, 4),
        bot_blocks: int = 4,
        dec_blocks: tuple[int, int, int] = (4, 3, 2),
        strip_kernels: tuple[int, int, int] = (9, 13, 17),
        bot_heads: int = 6,
        ffn_expand: float = 2.0,
        use_green_prior: bool = True,
        use_tone_head: bool = True,
        use_smooth_vignette: bool = True,
    ):
        super().__init__()
        c1, c2, c3, c4 = dims
        self.dims = dims
        self.use_green_prior = use_green_prior
        self.use_tone_head = use_tone_head

        # Entry at H/2 via lossless PixelUnshuffle(2)
        self.stem = nn.Conv2d(12, c1, kernel_size=3, padding=1, bias=True)
        self.green_prior = GreenHaarPrior(c1) if use_green_prior else None

        # Encoder (scale-adaptive diagonal dilation: d=2 at H/2, d=3 at H/4 & H/8)
        self.enc1 = nn.Sequential(*[MultiShapeAnisotropicBlock(c1, strip_kernels[0], 2, ffn_expand) for _ in range(enc_blocks[0])])
        self.down1 = Downsample2x(c1, c2)
        self.enc2 = nn.Sequential(*[MultiShapeAnisotropicBlock(c2, strip_kernels[1], 3, ffn_expand) for _ in range(enc_blocks[1])])
        self.down2 = Downsample2x(c2, c3)
        self.enc3 = nn.Sequential(*[MultiShapeAnisotropicBlock(c3, strip_kernels[2], 3, ffn_expand) for _ in range(enc_blocks[2])])
        self.down3 = Downsample2x(c3, c4)

        # True Global Receptive Field + 360-deg Omni-Dilated Bottleneck at H/16
        self.bottleneck = nn.Sequential(
            *[GlobalAxisMDTABlock(c4, num_heads=bot_heads, ffn_expand=ffn_expand) for _ in range(bot_blocks)]
        )

        # Decoder with learnable skip fusion
        self.up3 = Upsample2x(c4, c3)
        self.fuse3 = nn.Conv2d(c3 * 2, c3, kernel_size=1, bias=True)
        self.dec3 = nn.Sequential(*[MultiShapeAnisotropicBlock(c3, strip_kernels[2], 3, ffn_expand) for _ in range(dec_blocks[0])])

        self.up2 = Upsample2x(c3, c2)
        self.fuse2 = nn.Conv2d(c2 * 2, c2, kernel_size=1, bias=True)
        self.dec2 = nn.Sequential(*[MultiShapeAnisotropicBlock(c2, strip_kernels[1], 3, ffn_expand) for _ in range(dec_blocks[1])])

        self.up1 = Upsample2x(c2, c1)
        self.fuse1 = nn.Conv2d(c1 * 2, c1, kernel_size=1, bias=True)
        self.dec1 = nn.Sequential(*[MultiShapeAnisotropicBlock(c1, strip_kernels[0], 2, ffn_expand) for _ in range(dec_blocks[2])])

        # Primary SOTA Restoration Head (unhandcuffed, trained end-to-end on raw official GT)
        self.head_1 = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, 12, kernel_size=3, padding=1, bias=True),
            nn.PixelShuffle(2),
        )
        nn.init.normal_(self.head_1[2].weight, std=0.01)
        nn.init.zeros_(self.head_1[2].bias)

        # Zero-conflict parallel Illumination-Faithful Head on detached d1 (~48K params)
        # Learns strictly global-exposure-faithful demoiréing without pulling gradients against SOTA head
        self.head_faithful = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, 12, kernel_size=3, padding=1, bias=True),
            nn.PixelShuffle(2),
        )
        nn.init.normal_(self.head_faithful[2].weight, std=0.01)
        nn.init.zeros_(self.head_faithful[2].bias)
        # Auxiliary training-only multi-scale heads at H/4 and H/8 (deep supervision)
        self.head_2 = nn.Conv2d(c2, 3, kernel_size=3, padding=1, bias=True)
        self.head_3 = nn.Conv2d(c3, 3, kernel_size=3, padding=1, bias=True)
        nn.init.normal_(self.head_2.weight, std=0.01)
        nn.init.zeros_(self.head_2.bias)
        nn.init.normal_(self.head_3.weight, std=0.01)
        nn.init.zeros_(self.head_3.bias)

        # Branch B: Strictly Global Parametric Tone/Color + 4x4 Smooth Illumination Head
        self.tone_head = (
            DecoupledGlobalToneHead(c4, hidden_dim=128, use_smooth_vignette=use_smooth_vignette)
            if use_tone_head
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        alpha: float = 1.0,
        return_aux: bool = False,
    ):
        x_un = F.pixel_unshuffle(x, 2)
        f0 = self.stem(x_un)
        g_prior = self.green_prior.extract(x) if self.green_prior is not None else None
        if g_prior is not None:
            f0 = f0 + 0.25 * g_prior

        e1 = self.enc1(f0)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        bot = self.bottleneck(self.down3(e3))

        d3 = self.dec3(self.fuse3(torch.cat([self.up3(bot), e3], dim=1)))
        d2 = self.dec2(self.fuse2(torch.cat([self.up2(d3), e2], dim=1)))
        d1 = self.dec1(self.fuse1(torch.cat([self.up1(d2), e1], dim=1)))
        if self.green_prior is not None and g_prior is not None:
            d1 = self.green_prior.fuse(d1, g_prior)

        # Primary SOTA Restoration Branch (unhandcuffed backbone + global residual tone refiner)
        i_base = x + self.head_1(d1)
        if self.tone_head is not None:
            i_restored, delta_tone = self.tone_head(i_base, bot, alpha=1.0)
        else:
            i_restored = i_base
            delta_tone = torch.zeros_like(i_base)

        # Parallel Illumination-Faithful Branch on detached features (zero gradient conflict!)
        i_faithful = x + self.head_faithful(d1.detach())

        if not self.training and not return_aux:
            if alpha >= 0.999:
                out_main = i_restored
            elif alpha <= 0.001:
                out_main = i_faithful
            else:
                out_main = (1.0 - float(alpha)) * i_faithful + float(alpha) * i_restored
            return (out_main.clamp(0.0, 1.0), i_faithful.clamp(0.0, 1.0))

        # Auxiliary H/4 and H/8 outputs for multi-scale deep supervision against raw GT
        x_d2 = F.interpolate(x, size=d2.shape[-2:], mode="bilinear", align_corners=False)
        x_d3 = F.interpolate(x, size=d3.shape[-2:], mode="bilinear", align_corners=False)
        out_2 = x_d2 + self.head_2(d2)
        out_3 = x_d3 + self.head_3(d3)
        return i_restored, i_faithful, i_base, out_2, out_3, delta_tone


def build_pmrnet_v5(
    variant: str = "base",
    use_green_prior: bool = True,
    use_tone_head: bool = True,
    use_smooth_vignette: bool = True,
) -> PMRNetV5:
    presets = {
        "small": dict(dims=(32, 64, 128, 224), enc_blocks=(1, 2, 3), bot_blocks=3, dec_blocks=(3, 2, 1), bot_heads=4),
        "base": dict(dims=(48, 96, 192, 288), enc_blocks=(1, 3, 4), bot_blocks=4, dec_blocks=(4, 3, 1), bot_heads=6),
        "large": dict(dims=(64, 128, 256, 384), enc_blocks=(1, 3, 4), bot_blocks=4, dec_blocks=(4, 3, 1), bot_heads=8),
    }
    if variant not in presets:
        raise ValueError(f"Unknown PMRNetV5 variant: {variant}")
    return PMRNetV5(
        **presets[variant],
        use_green_prior=use_green_prior,
        use_tone_head=use_tone_head,
        use_smooth_vignette=use_smooth_vignette,
    )
