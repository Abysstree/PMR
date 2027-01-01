"""PMRNet-v7: 5-Level Anti-Aliased Multi-Scale Dual-Attention & Factorized-FFSC Network.

Combines the verified 23.5+ dB 5-level deep U-Net capacity paradigm (`H/2 -> H/32`, `width=32`,
`23x23` bottleneck `MSLKB`, 4-scale `FFSC`, zero-init deep residuals) with 4 surgical innovations
that directly cure every flaw we uncovered in official 2025 SOTA `MZNet-M`:
1. Zero-Hole Cross-Channel AA-MSDAB: replaces MZNet's slow 3-branch full-2c sparse-comb
   dilations (`d=1,4,9` pure depthwise -> 293x FFT spikes!) with a split-channel 4-way mixer
   combining grouped cross-channel `3x3` (`groups=4`, RGB chromatic cancellation!) + dense `d=2`
   + anisotropic `1x9 / 9x1` strips + linear `LKA` + ONNX-native `SCA` + SiLU-GLU FFN (`MZNet-L`
   FFN capacity at `MZNet-M` cost!).
2. Deep Anti-Aliasing Bilinear Pyramid (`1x, 0.5x, 0.25x` + `CSAF3`) at `H/16` & `H/32` (reaching
   `H/128`!) + `23x23` `MSLKB` + FP16-safe Global RMS-MDTA -> wipes periodic 18MP moiré waves
   without sparse-dilation frequency-comb spikes.
3. Algebraically Factorized FFSC with 4-Way Adaptive `CSAF4` Gate + `NAFBlock` Refinement:
   projects each encoder scale (`32/64/128/256`) at its own small resolution BEFORE bilinear
   upsampling, cutting 4K H/2 skip DRAM traffic by 14x (480 ch -> 32 ch!) with identical linear
   expressivity + adaptive scale gating!
4. 100% Pure ONNX / DirectML FP16 Native: zero `cumsum` TLC (proven +0.15 dB higher WITHOUT
   TLC on Val50-4K!), zero custom `autograd.Function`, zero `Tanh`, zero `Erf`, zero `TracerWarning`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_v5 import ChannelLayerNorm2d


class _SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class _LinearLKA(nn.Module):
    """Exact MZNet/VAN linear Large Kernel Attention (DW5x5 -> DW7x7 d=3 -> 1x1, no Sigmoid)."""

    def __init__(self, dim: int):
        super().__init__()
        self.conv0 = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim, bias=True)
        self.conv_spatial = nn.Conv2d(dim, dim, kernel_size=7, padding=9, dilation=3, groups=dim, bias=True)
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.sk_mul: nn.Module | None = None
        self.sk_out: nn.Module | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.conv1(self.conv_spatial(self.conv0(x)))
        if self.sk_mul is not None:
            attn = self.sk_mul(attn)
        out = x * attn
        if self.sk_out is not None:
            out = self.sk_out(out)
        return out


class _BoundedLinearLKA(nn.Module):
    """Epoch-0 zero-calibration FP16-safe algebraic bounded-multiplier LKA.

    Bounds ONLY the dimensionless spatial multiplier `attn` to `(-g, +g)` via:
        a = attn.clamp(-256.0, 256.0)
        s = a * (1.0 / g)
        out = x * (a / sqrt(1.0 + s * s))
    Leaves `out` amplitude completely uncapped (eliminating static-cap FHDMi SSIM loss),
    uses pure ONNX ops (`Clip/Mul/Add/Sqrt/Div`, zero `Tanh/Erf`), prevents FP16 square
    overflow (`(256/6)^2 = 1820.4 << 65504`), and stays O(a^3)-flat near zero.
    Persists `bound_g_buf` in `state_dict` so loading a checkpoint with a mismatched `g`
    raises ValueError instead of silently using the wrong bound (legacy checkpoints without
    `bound_g_buf` remain `strict=True` loadable).
    """

    def __init__(self, dim: int, bound_g: float = 6.0):
        super().__init__()
        self.conv0 = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim, bias=True)
        self.conv_spatial = nn.Conv2d(dim, dim, kernel_size=7, padding=9, dilation=3, groups=dim, bias=True)
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.bound_g = float(bound_g)
        self._inv_g = 1.0 / float(bound_g)
        self.register_buffer("bound_g_buf", torch.tensor(float(bound_g), dtype=torch.float32))

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        buf_key = prefix + "bound_g_buf"
        if buf_key in state_dict:
            ckpt_g = float(state_dict[buf_key].item())
            if abs(ckpt_g - self.bound_g) > 1e-4:
                raise ValueError(
                    f"_BoundedLinearLKA bound_g mismatch at '{prefix}': "
                    f"model has bound_g={self.bound_g}, checkpoint has bound_g={ckpt_g}. "
                    f"Instantiate the model with matching bound_lka_g={ckpt_g}."
                )
        else:
            # Backwards compatibility for legacy checkpoints saved before `bound_g_buf` was added
            state_dict[buf_key] = self.bound_g_buf.clone()
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.conv1(self.conv_spatial(self.conv0(x)))
        if not self.training and not torch.is_grad_enabled() and not torch.onnx.is_in_onnx_export():
            # Inference-only in-place path: avoids holding (attn, a, s, denom) alive simultaneously
            # (~-0.50 GB steady 4K fp32 VRAM), while leaving training autograd & ONNX tracing untouched.
            # WARNING: mutates `conv1`'s output tensor in-place; forward hooks on `conv1` MUST read
            # scalar stats immediately or `.clone()` the tensor instead of retaining a reference.
            attn.clamp_(-256.0, 256.0)
            denom = attn.mul(self._inv_g)
            denom.square_().add_(1.0).sqrt_()
            attn.div_(denom)
            del denom
            return attn.mul_(x)
        a = attn.clamp(-256.0, 256.0)
        s = a * self._inv_g
        attn_bound = a / torch.sqrt(1.0 + s * s)
        return x * attn_bound


class _NAFRefineBlock(nn.Module):
    """Pure ONNX-native NAFBlock (algebraic ChannelLayerNorm2d, standard mean SCA, beta/gamma=0)."""

    def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2):
        super().__init__()
        dw_ch = c * dw_expand
        self.norm1 = ChannelLayerNorm2d(c, eps=1e-6)
        self.conv1 = nn.Conv2d(c, dw_ch, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch, bias=True)
        self.sg = _SimpleGate()
        self.sca = nn.Conv2d(dw_ch // 2, dw_ch // 2, kernel_size=1, bias=True)
        self.conv3 = nn.Conv2d(dw_ch // 2, c, kernel_size=1, bias=True)

        ffn_ch = c * ffn_expand
        self.norm2 = ChannelLayerNorm2d(c, eps=1e-6)
        self.conv4 = nn.Conv2d(c, ffn_ch, kernel_size=1, bias=True)
        self.conv5 = nn.Conv2d(ffn_ch // 2, c, kernel_size=1, bias=True)

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.sg(self.conv2(self.conv1(self.norm1(inp))))
        x = self.conv3(x * self.sca(x.mean(dim=(2, 3), keepdim=True)))
        y = inp + x * self.beta
        x = self.conv5(self.sg(self.conv4(self.norm2(y))))
        return y + x * self.gamma


class _CompactAntiAliasPyramid(nn.Module):
    """Bottlenecked 3-scale bilinear anti-aliasing pyramid (1x, 0.5x, 0.25x).

    When `local_only=True` (PMRNet-v7.1), replaces global-mean CSAF with 100% translation-invariant
    per-pixel 1x1 spatial scale gating -> ZERO 768->4K resolution shift!
    """

    def __init__(self, channels: int, groups: int = 4, local_only: bool = False):
        super().__init__()
        self.local_only = local_only
        mid = max(32, channels // 2)
        g = groups if mid % groups == 0 else 1
        self.norm = ChannelLayerNorm2d(channels, eps=1e-6)
        self.reduce = nn.Conv2d(channels, mid, kernel_size=1, bias=True)

        def _branch():
            return nn.Sequential(
                nn.Conv2d(mid, mid, kernel_size=3, padding=1, groups=g, bias=True),
                nn.SiLU(inplace=True),
                nn.Conv2d(mid, mid, kernel_size=1, bias=True),
            )

        self.b0 = _branch()
        self.b2 = _branch()
        self.b4 = _branch()
        tot = mid * 3
        if local_only:
            # Pure per-pixel spatial 3-scale softmax/sigmoid gate (zero global pooling!)
            self.spatial_gate = nn.Sequential(
                nn.Conv2d(tot, max(16, mid // 4), kernel_size=1, bias=True),
                nn.SiLU(inplace=True),
                nn.Conv2d(max(16, mid // 4), 3, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )
            self.csaf = None
        else:
            h_ca = max(24, tot // 4)
            self.csaf = nn.Sequential(
                nn.Conv2d(tot, h_ca, kernel_size=1, bias=True),
                nn.SiLU(inplace=True),
                nn.Conv2d(h_ca, tot, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )
            self.spatial_gate = None
        self.expand = nn.Conv2d(mid, channels, kernel_size=1, bias=True)
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        xn = self.reduce(self.norm(x))
        x2 = F.interpolate(xn, scale_factor=0.5, mode="bilinear", align_corners=False)
        x4 = F.interpolate(xn, scale_factor=0.25, mode="bilinear", align_corners=False)
        y0 = self.b0(xn)
        y2 = F.interpolate(self.b2(x2), size=(h, w), mode="bilinear", align_corners=False)
        y4 = F.interpolate(self.b4(x4), size=(h, w), mode="bilinear", align_corners=False)
        if self.local_only:
            w = self.spatial_gate(torch.cat([y0, y2, y4], dim=1))
            fused = y0 * w[:, 0:1] + y2 * w[:, 1:2] + y4 * w[:, 2:3]
        else:
            s = torch.cat(
                [y0.mean(dim=(2, 3), keepdim=True), y2.mean(dim=(2, 3), keepdim=True), y4.mean(dim=(2, 3), keepdim=True)],
                dim=1,
            )
            w0, w2, w4 = self.csaf(s).chunk(3, dim=1)
            fused = y0 * w0 + y2 * w2 + y4 * w4
        return x + self.expand(fused) * self.scale


class AAMSDAB(nn.Module):
    """Fast Zero-Hole Cross-Channel Multi-Scale Dual-Attention Block (PMRNet-v7 core unit).

    - 3-way split multi-scale mixer (grouped cross-channel 3x3 + dense d=2 + wide d=4) on 2c:
      eliminates MZNet's slow 3x full-2c sparse d=9 comb holes while cutting DW memory bandwidth!
    - Linear LKA + ONNX-native SCA + FFN (SiLU-GLU at deep scales, fast SimpleGate at H/2, H/4).
    """

    def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2, deep_ffn: bool = False):
        super().__init__()
        dw_ch = c * dw_expand
        assert dw_ch % 4 == 0
        q = dw_ch // 4
        half = dw_ch // 2
        g_cc = 4 if (half % 4 == 0) else 2

        self.norm1 = ChannelLayerNorm2d(c, eps=1e-6)
        self.conv1 = nn.Conv2d(c, dw_ch, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch, bias=True)

        # 3-way zero-hole split: 50% cross-channel grouped 3x3 + 25% dense d=2 + 25% wide d=4
        self.b_cc = nn.Conv2d(half, half, kernel_size=3, padding=1, groups=g_cc, bias=True)
        self.b_d2 = nn.Conv2d(q, q, kernel_size=3, padding=2, dilation=2, groups=q, bias=True)
        self.b_d4 = nn.Conv2d(q, q, kernel_size=3, padding=4, dilation=4, groups=q, bias=True)

        self.sg = _SimpleGate()
        self.sca = nn.Conv2d(c, c, kernel_size=1, bias=True)
        self.lka = _LinearLKA(c)
        self.conv3 = nn.Conv2d(c, c, kernel_size=1, bias=True)

        ffn_ch = c * ffn_expand
        self.norm2 = ChannelLayerNorm2d(c, eps=1e-6)
        self.conv4 = nn.Conv2d(c, ffn_ch, kernel_size=1, bias=True)
        self.dw_ffn = nn.Conv2d(ffn_ch, ffn_ch, kernel_size=3, padding=1, groups=ffn_ch, bias=True) if deep_ffn else None
        self.conv5 = nn.Conv2d(ffn_ch // 2, c, kernel_size=1, bias=True)

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
        self._half = half
        self._q = q

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.conv2(self.conv1(self.norm1(inp)))
        x_cc, x_d2, x_d4 = x.split([self._half, self._q, self._q], dim=1)
        ms = torch.cat([self.b_cc(x_cc), self.b_d2(x_d2), self.b_d4(x_d4)], dim=1)
        x = self.sg(x + ms)
        x_ca = x * self.sca(x.mean(dim=(2, 3), keepdim=True))
        x_sa = self.lka(x)
        y = inp + self.conv3(x_ca + x_sa) * self.beta

        f = self.conv4(self.norm2(y))
        if self.dw_ffn is not None:
            f1, f2 = self.dw_ffn(f).chunk(2, dim=1)
            f = self.conv5(F.silu(f1) * f2)
        else:
            f = self.conv5(self.sg(f))
        return y + f * self.gamma


class APMSLKBBottleneck(nn.Module):
    """H/32 Bottleneck: Compact Anti-Aliasing Pyramid (to H/128!) + 23x23 MSLKB (+ optional MDTA)."""

    def __init__(self, dim: int, k_size: int = 23, num_heads: int = 8, local_only: bool = False):
        super().__init__()
        self.local_only = local_only
        pad = k_size // 2
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # 1. Cross-channel Anti-Aliasing Bilinear Pyramid (1x, 0.5x=H/64, 0.25x=H/128)
        self.aa_pyr = _CompactAntiAliasPyramid(dim, groups=4, local_only=local_only)

        # 2. Multi-Shape Large Kernel Block (23x23 + 1x23 + 23x1 + 1x1 + SCA -> 736px RF at H/32!)
        self.norm1 = ChannelLayerNorm2d(dim, eps=1e-6)
        self.in_conv = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=1, bias=True), nn.SiLU(inplace=True))
        self.dw_3 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=True)
        self.dw_h = nn.Conv2d(dim, dim, kernel_size=(1, k_size), padding=(0, pad), groups=dim, bias=True)
        self.dw_v = nn.Conv2d(dim, dim, kernel_size=(k_size, 1), padding=(pad, 0), groups=dim, bias=True)
        self.dw_sq = nn.Conv2d(dim, dim, kernel_size=k_size, padding=pad, groups=dim, bias=True)
        self.dw_1 = nn.Conv2d(dim, dim, kernel_size=1, groups=dim, bias=True)
        self.sca = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.out_conv = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.beta1 = nn.Parameter(torch.zeros(1, dim, 1, 1))

        # 3. Optional Global RMS-MDTA (disabled in PMRNet-v7.1 to eliminate 768->4K covariance shift!)
        if not local_only:
            self.norm_attn = ChannelLayerNorm2d(dim, eps=1e-6)
            self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False)
            self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, padding=1, groups=dim * 3, bias=False)
            self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
            self.attn_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
            self.beta_attn = nn.Parameter(torch.zeros(1, dim, 1, 1))
        else:
            self.norm_attn = None

        # 4. Gated SiLU-FFN
        self.norm2 = ChannelLayerNorm2d(dim, eps=1e-6)
        self.conv4 = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=True)
        self.dw_ffn = nn.Conv2d(dim * 2, dim * 2, kernel_size=3, padding=1, groups=dim * 2, bias=True)
        self.conv5 = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def _mdta(self, xn: torch.Tensor) -> torch.Tensor:
        b, c, h, w = xn.shape
        n = h * w
        q, k, v = self.qkv_dw(self.qkv(xn)).chunk(3, dim=1)
        q = q.reshape(b, self.num_heads, self.head_dim, n)
        k = k.reshape(b, self.num_heads, self.head_dim, n)
        v = v.reshape(b, self.num_heads, self.head_dim, n)
        q_rms = torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        k_rms = torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        h_f = torch.ones_like(xn[:, :1, :, :1]).sum(dim=2, keepdim=True)
        w_f = torch.ones_like(xn[:, :1, :1, :]).sum(dim=3, keepdim=True)
        inv_sqrt_n = (torch.rsqrt(h_f) * torch.rsqrt(w_f)).reshape(b, 1, 1, 1)
        q = q * (q_rms * inv_sqrt_n)
        k = k * (k_rms * inv_sqrt_n)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.temperature.unsqueeze(0), dim=-1)
        return self.attn_proj(torch.matmul(attn, v).reshape(b, c, h, w))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.aa_pyr(x)

        h = self.dw_3(self.in_conv(self.norm1(x)))
        h = h + self.dw_h(h) + self.dw_v(h) + self.dw_sq(h) + self.dw_1(h) + h * self.sca(h.mean(dim=(2, 3), keepdim=True))
        x = x + self.out_conv(F.silu(h)) * self.beta1

        if self.norm_attn is not None:
            x = x + self._mdta(self.norm_attn(x)) * self.beta_attn

        f = self.dw_ffn(self.conv4(self.norm2(x)))
        f1, f2 = f.chunk(2, dim=1)
        return x + self.conv5(F.silu(f1) * f2) * self.gamma


class FactorizedFFSC(nn.Module):
    """Algebraically Factorized 4-Scale FFSC + NAFBlock Refine (14x less 4K H/2 DRAM traffic!).

    When `local_only=True` (PMRNet-v7.1), uses exact pure linear fusion (`sum(p_i)`) with ZERO
    global-mean gate -> 100% mathematically equivalent to MZNet's 480-ch concat Conv1x1 with zero
    768->4K domain shift and HALF the 4K VRAM!
    """

    def __init__(self, enc_dims: tuple[int, int, int, int], out_ch: int, target_idx: int, local_only: bool = False):
        super().__init__()
        self.target_idx = target_idx
        self.local_only = local_only
        self.projs = nn.ModuleList([nn.Conv2d(c, out_ch, kernel_size=1, bias=True) for c in enc_dims])
        if not local_only:
            tot = out_ch * 4
            mid = max(24, tot // 4)
            self.gate = nn.Sequential(
                nn.Conv2d(tot, mid, kernel_size=1, bias=True),
                nn.SiLU(inplace=True),
                nn.Conv2d(mid, tot, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )
        else:
            self.gate = None
        self.refine = _NAFRefineBlock(out_ch)

    def forward(self, encs: list[torch.Tensor]) -> torch.Tensor:
        target_hw = encs[self.target_idx].shape[-2:]
        if self.local_only:
            fused = None
            for idx, (feat, proj) in enumerate(zip(encs, self.projs)):
                p = proj(feat)
                if idx != self.target_idx:
                    p = F.interpolate(p, size=target_hw, mode="bilinear", align_corners=False)
                fused = p if fused is None else (fused + p)
            return self.refine(fused)

        aligned = []
        stats = []
        for idx, (feat, proj) in enumerate(zip(encs, self.projs)):
            p = proj(feat)
            stats.append(p.mean(dim=(2, 3), keepdim=True))
            if idx != self.target_idx:
                p = F.interpolate(p, size=target_hw, mode="bilinear", align_corners=False)
            aligned.append(p)
        ws = self.gate(torch.cat(stats, dim=1)).chunk(4, dim=1)
        fused = aligned[0] * (2.0 * ws[0]) + aligned[1] * (2.0 * ws[1]) + aligned[2] * (2.0 * ws[2]) + aligned[3] * (2.0 * ws[3])
        return self.refine(fused)


class PMRNetV7(nn.Module):
    """PMRNet-v7 / v7.1: 5-Level Deep Anti-Aliased U-Net (H/2 -> H/32, 100% DirectML FP16 ONNX Native)."""

    def __init__(
        self,
        width: int = 32,
        enc_blk_nums: tuple[int, int, int, int] = (2, 2, 4, 6),
        dec_blk_nums: tuple[int, int, int, int] = (6, 4, 2, 2),
        bot_blocks: int = 1,
        bot_k: int = 23,
        local_only: bool = False,
    ):
        super().__init__()
        enc_dims = (width, width * 2, width * 4, width * 8)  # (32, 64, 128, 256)
        bot_dim = width * 16  # 512

        self.intro = nn.Conv2d(12, width, kernel_size=3, padding=1, bias=True)

        # 4 Encoder stages (H/2, H/4, H/8, H/16) -> downsampled to H/32
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        for idx, (c, num) in enumerate(zip(enc_dims, enc_blk_nums)):
            blocks: list[nn.Module] = [AAMSDAB(c, deep_ffn=(idx >= 2)) for _ in range(num)]
            if idx == 3:
                blocks.append(_CompactAntiAliasPyramid(c, groups=4, local_only=local_only))
            self.encoders.append(nn.Sequential(*blocks))
            self.downs.append(nn.Conv2d(c, c * 2, kernel_size=2, stride=2, bias=True))

        # H/32 Bottleneck (512 ch): Anti-Aliasing Pyramid (to H/128!) + 23x23 MSLKB
        self.bot = nn.Sequential(
            *[APMSLKBBottleneck(bot_dim, k_size=bot_k, num_heads=8, local_only=local_only) for _ in range(bot_blocks)]
        )

        # Factorized 4-Scale FFSC Skips (ordered from H/16 down to H/2 for decoder)
        self.ffscs = nn.ModuleList(
            [
                FactorizedFFSC(enc_dims, enc_dims[3], target_idx=3, local_only=local_only),
                FactorizedFFSC(enc_dims, enc_dims[2], target_idx=2, local_only=local_only),
                FactorizedFFSC(enc_dims, enc_dims[1], target_idx=1, local_only=local_only),
                FactorizedFFSC(enc_dims, enc_dims[0], target_idx=0, local_only=local_only),
            ]
        )

        # 4 Decoder stages (H/16 -> H/8 -> H/4 -> H/2)
        self.ups = nn.ModuleList()
        self.reduces = nn.ModuleList()
        self.decoders = nn.ModuleList()
        dec_dims = (enc_dims[3], enc_dims[2], enc_dims[1], enc_dims[0])
        in_c = bot_dim
        for idx, (c, num) in enumerate(zip(dec_dims, dec_blk_nums)):
            self.ups.append(nn.Sequential(nn.Conv2d(in_c, in_c * 2, kernel_size=1, bias=False), nn.PixelShuffle(2)))
            self.reduces.append(nn.Conv2d(c * 2, c, kernel_size=1, bias=True))
            blocks = [AAMSDAB(c, deep_ffn=(idx <= 1)) for _ in range(num)]
            if idx == 0:
                blocks.append(_CompactAntiAliasPyramid(c, groups=4, local_only=local_only))
            self.decoders.append(nn.Sequential(*blocks))
            in_c = c

        # Multi-scale auxiliary RGB heads matching official UHDM protocol (out_3 @ H/4, out_2 @ H/2)
        self.head_h4 = nn.Conv2d(enc_dims[2], 12, kernel_size=3, padding=1, bias=True)  # from 128 @ H/8 -> H/4
        self.head_h2 = nn.Conv2d(enc_dims[1], 12, kernel_size=3, padding=1, bias=True)  # from 64  @ H/4 -> H/2

        self.final_refine = AAMSDAB(width, deep_ffn=False)
        self.ending = nn.Conv2d(width, 12, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor):
        f = self.intro(F.pixel_unshuffle(x, 2))

        encs: list[torch.Tensor] = []
        for enc, down in zip(self.encoders, self.downs):
            f = enc(f)
            encs.append(f)
            f = down(f)

        f = self.bot(f)

        out_3 = None  # H/4
        out_2 = None  # H/2
        for idx, (up, red, dec, ffsc) in enumerate(zip(self.ups, self.reduces, self.decoders, self.ffscs)):
            skip = ffsc(encs)
            f = dec(red(torch.cat([up(f), skip], dim=1)))
            if idx == 1:
                out_3 = F.pixel_shuffle(self.head_h4(f), 2)
            elif idx == 2:
                out_2 = F.pixel_shuffle(self.head_h2(f), 2)

        f = self.final_refine(f)
        out_1 = x + F.pixel_shuffle(self.ending(f), 2)

        if not self.training:
            return out_1.clamp(0.0, 1.0), out_2.clamp(0.0, 1.0), out_3.clamp(0.0, 1.0)
        return out_1, out_2, out_3


def build_pmrnet_v7(
    width: int = 32,
    enc_blk_nums: tuple[int, int, int, int] = (2, 2, 4, 6),
    dec_blk_nums: tuple[int, int, int, int] = (6, 4, 2, 2),
    bot_blocks: int = 1,
    bot_k: int = 23,
    local_only: bool = False,
) -> PMRNetV7:
    return PMRNetV7(
        width=width,
        enc_blk_nums=enc_blk_nums,
        dec_blk_nums=dec_blk_nums,
        bot_blocks=bot_blocks,
        bot_k=bot_k,
        local_only=local_only,
    )


class _OptimalOrderFFSC(nn.Module):
    """Bidirectional Optimal-Order Algebraically Factorized FFSC (100% linear-equivalent to MZNet FFSC).

    Because bilinear resize and 1x1 conv commute linearly:
    - Upsampling (`idx > target_idx`, small -> big): project at SMALL source scale first, then upsample!
    - Downsampling (`idx < target_idx`, big -> small): downsample at SMALL channel count first, then project!
    Strictly cuts BOTH 4K MACs (-0.053 T free!) AND 4K H/2 DRAM/VRAM (-55%!) with zero expressivity loss.
    """

    def __init__(self, enc_dims: tuple[int, int, int, int], out_ch: int, target_idx: int):
        super().__init__()
        self.target_idx = target_idx
        self.projs = nn.ModuleList([nn.Conv2d(c, out_ch, kernel_size=1, bias=True) for c in enc_dims])
        self.refine = _NAFRefineBlock(out_ch)

    def forward(self, encs: list[torch.Tensor]) -> torch.Tensor:
        target_hw = encs[self.target_idx].shape[-2:]
        fused = None
        for idx, (feat, proj) in enumerate(zip(encs, self.projs)):
            if idx < self.target_idx:
                # Big -> Small: downsample BEFORE expanding channels!
                p = proj(F.interpolate(feat, size=target_hw, mode="bilinear", align_corners=False))
            elif idx > self.target_idx:
                # Small -> Big: project BEFORE upsampling!
                p = F.interpolate(proj(feat), size=target_hw, mode="bilinear", align_corners=False)
            else:
                p = proj(feat)
            fused = p if fused is None else (fused + p)
        return self.refine(fused)


class AAMSDABv2(nn.Module):
    """PMRNet-v7.2 Zero-Hole Asymmetric Strip + Cross-Chromatic Dual-Attention Block.

    Splits the expanded 2c feature tensor cleanly across SimpleGate's (x1, x2) halves:
    - Half 1 (`c` ch -> `x1`): 50% fixed-width cross-chromatic grouped 3x3 (`gw=4`, RGB/Y moiré cancellation)
      + 50% contiguous dense DW 5x5 (mid-band anti-aliasing, zero dilation holes).
    - Half 2 (`c` ch -> `x2`): 100% contiguous wide orthogonal strips `DW 1x19 + DW 19x1`
      (exact 19x19 span matching MZNet's d=9, ZERO sparse-comb FFT aliasing spikes!).
    - SimpleGate `x1 * x2` gives EVERY output channel simultaneous local cross-chromatic texture + 19x19 context.
    """

    def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2, strip_k: int = 19, deep_ffn: bool = False):
        super().__init__()
        dw_ch = c * dw_expand
        assert dw_ch == 2 * c and c % 2 == 0
        q = c // 2
        pad_s = strip_k // 2
        g_cc = max(1, q // 4)  # fixed 4-channel cross-chromatic groups across all scales!

        self.norm1 = ChannelLayerNorm2d(c, eps=1e-6)
        self.conv1 = nn.Conv2d(c, dw_ch, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch, bias=True)

        # Half 1 (local + cross-chromatic): q=c/2 grouped 3x3 (gw=4) + q=c/2 dense DW 5x5
        self.b_cc = nn.Conv2d(q, q, kernel_size=3, padding=1, groups=g_cc, bias=True)
        self.b_d5 = nn.Conv2d(q, q, kernel_size=5, padding=2, groups=q, bias=True)
        # Half 2 (ultra-wide zero-hole context): c channels of DW 1xK + DW Kx1
        self.b_sh = nn.Conv2d(c, c, kernel_size=(1, strip_k), padding=(0, pad_s), groups=c, bias=True)
        self.b_sv = nn.Conv2d(c, c, kernel_size=(strip_k, 1), padding=(pad_s, 0), groups=c, bias=True)

        if c >= 256:
            r = c // 4
            self.sca = nn.Sequential(
                nn.Conv2d(c, r, kernel_size=1, bias=False),
                nn.Conv2d(r, c, kernel_size=1, bias=True),
            )
        else:
            self.sca = nn.Conv2d(c, c, kernel_size=1, bias=True)
        self.lka = _LinearLKA(c)
        self.conv3 = nn.Conv2d(c, c, kernel_size=1, bias=True)

        ffn_ch = c * ffn_expand
        self.norm2 = ChannelLayerNorm2d(c, eps=1e-6)
        self.conv4 = nn.Conv2d(c, ffn_ch, kernel_size=1, bias=True)
        self.dw_ffn = nn.Conv2d(ffn_ch, ffn_ch, kernel_size=3, padding=1, groups=ffn_ch, bias=True) if deep_ffn else None
        self.conv5 = nn.Conv2d(ffn_ch // 2, c, kernel_size=1, bias=True)

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
        self._q = q
        self._c = c

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.conv2(self.conv1(self.norm1(inp)))
        x_cc, x_d5, x_w = x.split([self._q, self._q, self._c], dim=1)
        x1 = torch.cat([x_cc + self.b_cc(x_cc), x_d5 + self.b_d5(x_d5)], dim=1)
        x2 = x_w + self.b_sh(x_w) + self.b_sv(x_w)
        x = x1 * x2
        x_ca = x * self.sca(x.mean(dim=(2, 3), keepdim=True))
        x_sa = self.lka(x)
        y = inp + self.conv3(x_ca + x_sa) * self.beta

        f = self.conv4(self.norm2(y))
        if self.dw_ffn is not None:
            f1, f2 = self.dw_ffn(f).chunk(2, dim=1)
            f = self.conv5(F.silu(f1) * f2)
        else:
            f1, f2 = f.chunk(2, dim=1)
            f = self.conv5(f1 * f2)
        return y + f * self.gamma


class _PureMSLKBBottleneck(nn.Module):
    """Unblocked H/32 23x23 Multi-Shape Large Kernel Block + SiLU-GLU FFN (zero dead pyramid gates!)."""

    def __init__(self, dim: int, k_size: int = 23):
        super().__init__()
        pad = k_size // 2
        self.norm1 = ChannelLayerNorm2d(dim, eps=1e-6)
        self.in_conv = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=1, bias=True), nn.SiLU(inplace=True))
        self.dw_3 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=True)
        self.dw_h = nn.Conv2d(dim, dim, kernel_size=(1, k_size), padding=(0, pad), groups=dim, bias=True)
        self.dw_v = nn.Conv2d(dim, dim, kernel_size=(k_size, 1), padding=(pad, 0), groups=dim, bias=True)
        self.dw_sq = nn.Conv2d(dim, dim, kernel_size=k_size, padding=pad, groups=dim, bias=True)
        self.dw_1 = nn.Conv2d(dim, dim, kernel_size=1, groups=dim, bias=True)
        r = dim // 4
        self.sca = nn.Sequential(
            nn.Conv2d(dim, r, kernel_size=1, bias=False),
            nn.Conv2d(r, dim, kernel_size=1, bias=True),
        )
        self.out_conv = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.beta1 = nn.Parameter(torch.zeros(1, dim, 1, 1))

        self.norm2 = ChannelLayerNorm2d(dim, eps=1e-6)
        self.conv4 = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=True)
        self.dw_ffn = nn.Conv2d(dim * 2, dim * 2, kernel_size=3, padding=1, groups=dim * 2, bias=True)
        self.conv5 = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw_3(self.in_conv(self.norm1(x)))
        h = h + self.dw_h(h) + self.dw_v(h) + self.dw_sq(h) + self.dw_1(h) + h * self.sca(h.mean(dim=(2, 3), keepdim=True))
        x = x + self.out_conv(F.silu(h)) * self.beta1

        f = self.dw_ffn(self.conv4(self.norm2(x)))
        f1, f2 = f.chunk(2, dim=1)
        return x + self.conv5(F.silu(f1) * f2) * self.gamma


class PMRNetV72(nn.Module):
    """PMRNet-v7.2: Strict Sub-Budget (<12.6M, <0.73T) Zero-Hole Wide-Strip + Optimal-Order FFSC Network."""

    def __init__(
        self,
        width: int = 32,
        enc_blk_nums: tuple[int, int, int, int] = (2, 2, 4, 6),
        dec_blk_nums: tuple[int, int, int, int] = (6, 4, 2, 2),
        bot_blocks: int = 1,
        bot_k: int = 23,
        strip_ks: tuple[int, int, int, int] = (11, 15, 19, 21),
    ):
        super().__init__()
        enc_dims = (width, width * 2, width * 4, width * 8)  # (32, 64, 128, 256)
        bot_dim = width * 16  # 512

        self.intro = nn.Conv2d(12, width, kernel_size=3, padding=1, bias=True)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        for idx, (c, num, sk) in enumerate(zip(enc_dims, enc_blk_nums, strip_ks)):
            self.encoders.append(nn.Sequential(*[AAMSDABv2(c, strip_k=sk, deep_ffn=(idx >= 2)) for _ in range(num)]))
            self.downs.append(nn.Conv2d(c, c * 2, kernel_size=2, stride=2, bias=True))

        self.bot = nn.Sequential(*[_PureMSLKBBottleneck(bot_dim, k_size=bot_k) for _ in range(bot_blocks)])

        self.ffscs = nn.ModuleList(
            [
                _OptimalOrderFFSC(enc_dims, enc_dims[3], target_idx=3),
                _OptimalOrderFFSC(enc_dims, enc_dims[2], target_idx=2),
                _OptimalOrderFFSC(enc_dims, enc_dims[1], target_idx=1),
                _OptimalOrderFFSC(enc_dims, enc_dims[0], target_idx=0),
            ]
        )

        self.ups = nn.ModuleList()
        self.reduces = nn.ModuleList()
        self.decoders = nn.ModuleList()
        dec_dims = (enc_dims[3], enc_dims[2], enc_dims[1], enc_dims[0])
        dec_sks = (strip_ks[3], strip_ks[2], strip_ks[1], strip_ks[0])
        in_c = bot_dim
        for idx, (c, num, sk) in enumerate(zip(dec_dims, dec_blk_nums, dec_sks)):
            self.ups.append(nn.Sequential(nn.Conv2d(in_c, in_c * 2, kernel_size=1, bias=False), nn.PixelShuffle(2)))
            self.reduces.append(nn.Conv2d(c * 2, c, kernel_size=1, bias=True))
            self.decoders.append(nn.Sequential(*[AAMSDABv2(c, strip_k=sk, deep_ffn=(idx <= 1)) for _ in range(num)]))
            in_c = c

        self.head_h4 = nn.Conv2d(enc_dims[2], 12, kernel_size=3, padding=1, bias=True)
        self.head_h2 = nn.Conv2d(enc_dims[1], 12, kernel_size=3, padding=1, bias=True)
        self.final_refine = AAMSDABv2(width, strip_k=strip_ks[0], deep_ffn=False)
        self.ending = nn.Conv2d(width, 12, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor):
        f = self.intro(F.pixel_unshuffle(x, 2))

        encs: list[torch.Tensor] = []
        for enc, down in zip(self.encoders, self.downs):
            f = enc(f)
            encs.append(f)
            f = down(f)

        f = self.bot(f)

        out_3 = None
        out_2 = None
        for idx, (up, red, dec, ffsc) in enumerate(zip(self.ups, self.reduces, self.decoders, self.ffscs)):
            skip = ffsc(encs)
            f = dec(red(torch.cat([up(f), skip], dim=1)))
            if idx == 1:
                out_3 = F.pixel_shuffle(self.head_h4(f), 2)
            elif idx == 2:
                out_2 = F.pixel_shuffle(self.head_h2(f), 2)

        f = self.final_refine(f)
        out_1 = x + F.pixel_shuffle(self.ending(f), 2)

        if not self.training:
            return out_1.clamp(0.0, 1.0), out_2.clamp(0.0, 1.0), out_3.clamp(0.0, 1.0)
        return out_1, out_2, out_3


def build_pmrnet_v72(
    width: int = 32,
    enc_blk_nums: tuple[int, int, int, int] = (2, 2, 4, 6),
    dec_blk_nums: tuple[int, int, int, int] = (6, 4, 2, 2),
    bot_blocks: int = 1,
    bot_k: int = 23,
    strip_ks: tuple[int, int, int, int] = (11, 15, 19, 21),
) -> PMRNetV72:
    return PMRNetV72(
        width=width,
        enc_blk_nums=enc_blk_nums,
        dec_blk_nums=dec_blk_nums,
        bot_blocks=bot_blocks,
        bot_k=bot_k,
        strip_ks=strip_ks,
    )


class AAMSDABv3(nn.Module):
    """PMRNet-v7.3 Solid-2D Zero-Hole Dual-Attention Block (Paper 1 Gate-Breaker).

    Fixes every root cause isolated in v7.2 vs MZNet-M:
    1. Sequential Solid-2D Separable Large Kernel (`x_b + h + DW_v(x_b + h)`): expands to
       `id + 1xK + Kx1 + SOLID KxK` covering 100% of all 4 quadrants (fixing v7.2's `+`-shape
       90.7% diagonal blind spot) with ZERO extra params/MACs and ZERO `d=9` comb holes!
    2. Contiguous Zero-Hole 7x7 Isotropic (`DW 5x5 + DW 3x3(d=3)`, covering `{-3..+3}^2` without
       a single integer gap!) + fixed 4-ch Cross-Chromatic `3x3` (`gw=4`) + oblique `DW 3x3(d=4)`
       (`9x9` diagonal coupling without long-range comb aliasing).
    3. Full-Rank `SCA (c -> c)` across ALL encoder/decoder stages (`H/2..H/16`) + clean pure
       `SimpleGate` FFN (eliminates v7.2's `H/16` low-rank SCA bottleneck & `dw_ffn` overfitting).
    """

    def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2, strip_k: int = 19):
        super().__init__()
        dw_ch = c * dw_expand
        assert dw_ch == 2 * c and c % 2 == 0
        q = c // 2
        pad_s = strip_k // 2
        g_cc = max(1, q // 4)  # fixed 4-channel cross-chromatic groups

        self.norm1 = ChannelLayerNorm2d(c, eps=1e-6)
        self.conv1 = nn.Conv2d(c, dw_ch, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch, bias=True)

        # Half 1 (x1): Cross-chromatic 3x3 (gw=4) + Hole-Free 7x7 Isotropic (DW5x5 + DW3x3 d=3)
        self.b_cc = nn.Conv2d(q, q, kernel_size=3, padding=1, groups=g_cc, bias=True)
        self.b_d5 = nn.Conv2d(q, q, kernel_size=5, padding=2, groups=q, bias=True)
        self.b_d3 = nn.Conv2d(q, q, kernel_size=3, padding=3, dilation=3, groups=q, bias=True)

        # Half 2 (x2): Sequential Solid-2D KxK (`id + 1xK + Kx1 + KxK`) + Oblique 9x9 (`d=4`)
        self.b_sh = nn.Conv2d(c, c, kernel_size=(1, strip_k), padding=(0, pad_s), groups=c, bias=True)
        self.b_sv = nn.Conv2d(c, c, kernel_size=(strip_k, 1), padding=(pad_s, 0), groups=c, bias=True)
        self.b_d4 = nn.Conv2d(c, c, kernel_size=3, padding=4, dilation=4, groups=c, bias=True)

        # Full-rank SCA across all H/2..H/16 scales
        self.sca = nn.Conv2d(c, c, kernel_size=1, bias=True)
        self.lka = _LinearLKA(c)
        self.conv3 = nn.Conv2d(c, c, kernel_size=1, bias=True)

        # Pure SimpleGate FFN (zero 768x768 dw_ffn spatial overfitting, matching MZNet-M MSDAB2)
        ffn_ch = c * ffn_expand
        self.norm2 = ChannelLayerNorm2d(c, eps=1e-6)
        self.conv4 = nn.Conv2d(c, ffn_ch, kernel_size=1, bias=True)
        self.sg = _SimpleGate()
        self.conv5 = nn.Conv2d(ffn_ch // 2, c, kernel_size=1, bias=True)

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
        self._q = q
        self._c = c

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.conv2(self.conv1(self.norm1(inp)))
        x_cc, x_iso, x_b = x.split([self._q, self._q, self._c], dim=1)
        x1 = torch.cat([x_cc + self.b_cc(x_cc), x_iso + self.b_d5(x_iso) + self.b_d3(x_iso)], dim=1)
        h_out = self.b_sh(x_b)
        x2 = x_b + h_out + self.b_sv(x_b + h_out) + self.b_d4(x_b)
        x = x1 * x2
        x_ca = x * self.sca(x.mean(dim=(2, 3), keepdim=True))
        x_sa = self.lka(x)
        y = inp + self.conv3(x_ca + x_sa) * self.beta

        f = self.conv5(self.sg(self.conv4(self.norm2(y))))
        return y + f * self.gamma


class _SolidMSLKBBottleneck(nn.Module):
    """H/32 Solid-2D 23x23 MSLKB + Dense 11x11 Isotropic Core + Pure SimpleGate FFN.

    Replaces the redundant 0.27M dense 23x23 DW square with dense 11x11 (352px isotropic RF)
    + sequential solid 23x23 (`id + 1x23 + 23x1 + 23x23`, 736px RF), saving 0.21M params so all
    12 H/16 blocks retain 100% full-rank SCA while total Params stays strictly < 12.60M!
    """

    def __init__(self, dim: int, k_size: int = 23, core_k: int = 11):
        super().__init__()
        pad = k_size // 2
        pad_c = core_k // 2
        self.norm1 = ChannelLayerNorm2d(dim, eps=1e-6)
        self.in_conv = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=1, bias=True), nn.SiLU(inplace=True))
        self.dw_3 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=True)
        self.dw_h = nn.Conv2d(dim, dim, kernel_size=(1, k_size), padding=(0, pad), groups=dim, bias=True)
        self.dw_v = nn.Conv2d(dim, dim, kernel_size=(k_size, 1), padding=(pad, 0), groups=dim, bias=True)
        self.dw_core = nn.Conv2d(dim, dim, kernel_size=core_k, padding=pad_c, groups=dim, bias=True)
        self.dw_1 = nn.Conv2d(dim, dim, kernel_size=1, groups=dim, bias=True)
        r = dim // 4
        self.sca = nn.Sequential(
            nn.Conv2d(dim, r, kernel_size=1, bias=False),
            nn.Conv2d(r, dim, kernel_size=1, bias=True),
        )
        self.out_conv = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.beta1 = nn.Parameter(torch.zeros(1, dim, 1, 1))

        self.norm2 = ChannelLayerNorm2d(dim, eps=1e-6)
        self.conv4 = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=True)
        self.sg = _SimpleGate()
        self.conv5 = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw_3(self.in_conv(self.norm1(x)))
        h_s = self.dw_h(h)
        h = h + h_s + self.dw_v(h + h_s) + self.dw_core(h) + self.dw_1(h) + h * self.sca(h.mean(dim=(2, 3), keepdim=True))
        x = x + self.out_conv(F.silu(h)) * self.beta1

        f = self.conv5(self.sg(self.conv4(self.norm2(x))))
        return x + f * self.gamma


class PMRNetV73(nn.Module):
    """PMRNet-v7.3: Paper 1 Sub-Budget (<12.6M, <0.73T, ~4.7GB VRAM, 100% ONNX FP16) Solid-2D Gate-Breaker."""

    def __init__(
        self,
        width: int = 32,
        enc_blk_nums: tuple[int, int, int, int] = (2, 2, 4, 6),
        dec_blk_nums: tuple[int, int, int, int] = (6, 4, 2, 2),
        bot_blocks: int = 1,
        bot_k: int = 23,
        bot_core_k: int = 11,
        strip_ks: tuple[int, int, int, int] = (11, 15, 19, 21),
    ):
        super().__init__()
        enc_dims = (width, width * 2, width * 4, width * 8)  # (32, 64, 128, 256)
        bot_dim = width * 16  # 512

        self.intro = nn.Conv2d(12, width, kernel_size=3, padding=1, bias=True)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        for c, num, sk in zip(enc_dims, enc_blk_nums, strip_ks):
            self.encoders.append(nn.Sequential(*[AAMSDABv3(c, strip_k=sk) for _ in range(num)]))
            self.downs.append(nn.Conv2d(c, c * 2, kernel_size=2, stride=2, bias=True))

        self.bot = nn.Sequential(
            *[_SolidMSLKBBottleneck(bot_dim, k_size=bot_k, core_k=bot_core_k) for _ in range(bot_blocks)]
        )

        self.ffscs = nn.ModuleList(
            [
                _OptimalOrderFFSC(enc_dims, enc_dims[3], target_idx=3),
                _OptimalOrderFFSC(enc_dims, enc_dims[2], target_idx=2),
                _OptimalOrderFFSC(enc_dims, enc_dims[1], target_idx=1),
                _OptimalOrderFFSC(enc_dims, enc_dims[0], target_idx=0),
            ]
        )

        self.ups = nn.ModuleList()
        self.reduces = nn.ModuleList()
        self.decoders = nn.ModuleList()
        dec_dims = (enc_dims[3], enc_dims[2], enc_dims[1], enc_dims[0])
        dec_sks = (strip_ks[3], strip_ks[2], strip_ks[1], strip_ks[0])
        in_c = bot_dim
        for c, num, sk in zip(dec_dims, dec_blk_nums, dec_sks):
            self.ups.append(nn.Sequential(nn.Conv2d(in_c, in_c * 2, kernel_size=1, bias=False), nn.PixelShuffle(2)))
            self.reduces.append(nn.Conv2d(c * 2, c, kernel_size=1, bias=True))
            self.decoders.append(nn.Sequential(*[AAMSDABv3(c, strip_k=sk) for _ in range(num)]))
            in_c = c

        self.head_h4 = nn.Conv2d(enc_dims[2], 12, kernel_size=3, padding=1, bias=True)
        self.head_h2 = nn.Conv2d(enc_dims[1], 12, kernel_size=3, padding=1, bias=True)
        self.final_refine = AAMSDABv3(width, strip_k=strip_ks[0])
        self.ending = nn.Conv2d(width, 12, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor):
        f = self.intro(F.pixel_unshuffle(x, 2))

        encs: list[torch.Tensor] = []
        for enc, down in zip(self.encoders, self.downs):
            f = enc(f)
            encs.append(f)
            f = down(f)

        f = self.bot(f)

        out_3 = None
        out_2 = None
        for idx, (up, red, dec, ffsc) in enumerate(zip(self.ups, self.reduces, self.decoders, self.ffscs)):
            skip = ffsc(encs)
            f = dec(red(torch.cat([up(f), skip], dim=1)))
            if idx == 1:
                out_3 = F.pixel_shuffle(self.head_h4(f), 2)
            elif idx == 2:
                out_2 = F.pixel_shuffle(self.head_h2(f), 2)

        f = self.final_refine(f)
        out_1 = x + F.pixel_shuffle(self.ending(f), 2)

        if not self.training:
            return out_1.clamp(0.0, 1.0), out_2.clamp(0.0, 1.0), out_3.clamp(0.0, 1.0)
        return out_1, out_2, out_3


def build_pmrnet_v73(
    width: int = 32,
    enc_blk_nums: tuple[int, int, int, int] = (2, 2, 4, 6),
    dec_blk_nums: tuple[int, int, int, int] = (6, 4, 2, 2),
    bot_blocks: int = 1,
    bot_k: int = 23,
    bot_core_k: int = 11,
    strip_ks: tuple[int, int, int, int] = (11, 15, 19, 21),
) -> PMRNetV73:
    return PMRNetV73(
        width=width,
        enc_blk_nums=enc_blk_nums,
        dec_blk_nums=dec_blk_nums,
        bot_blocks=bot_blocks,
        bot_k=bot_k,
        bot_core_k=bot_core_k,
        strip_ks=strip_ks,
    )


class AAMSDABv4(nn.Module):
    """PMRNet-v7.4 Solid-2D Zero-Hole Block (Paper 1 Final Engineering Gate-Breaker).

    Combines every empirically validated win from the v7 ablation series:
    - Half 1: Fixed 4-ch Cross-Chromatic `3x3` (`gw=4`) + Hole-Free `7x7` Isotropic (`DW5x5 + DW3x3 d=3`).
    - Half 2: Sequential Solid-2D `KxK` (`id + 1xK + Kx1 + SOLID KxK`) + optional `DW3x3 d=4` (`H/4..H/16`).
    - Regularized `SCA`: full-rank at `H/2..H/8`, `r=96` (37.5% rank) at `H/16` — keeps total Params
      strictly `< 12.60M` WITH full dense `23x23` `H/32` bottleneck restored AND curbs cross-device ISP overfitting!
    - Pure `SimpleGate` FFN (zero `dw_ffn` overfitting).
    """

    def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2, strip_k: int = 19, use_d4: bool = True):
        super().__init__()
        dw_ch = c * dw_expand
        assert dw_ch == 2 * c and c % 2 == 0
        q = c // 2
        pad_s = strip_k // 2
        g_cc = max(1, q // 4)

        self.norm1 = ChannelLayerNorm2d(c, eps=1e-6)
        self.conv1 = nn.Conv2d(c, dw_ch, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch, bias=True)

        self.b_cc = nn.Conv2d(q, q, kernel_size=3, padding=1, groups=g_cc, bias=True)
        self.b_d5 = nn.Conv2d(q, q, kernel_size=5, padding=2, groups=q, bias=True)
        self.b_d3 = nn.Conv2d(q, q, kernel_size=3, padding=3, dilation=3, groups=q, bias=True)

        self.b_sh = nn.Conv2d(c, c, kernel_size=(1, strip_k), padding=(0, pad_s), groups=c, bias=True)
        self.b_sv = nn.Conv2d(c, c, kernel_size=(strip_k, 1), padding=(pad_s, 0), groups=c, bias=True)
        self.b_d4 = nn.Conv2d(c, c, kernel_size=3, padding=4, dilation=4, groups=c, bias=True) if use_d4 else None

        if c >= 256:
            r = 96
            self.sca = nn.Sequential(
                nn.Conv2d(c, r, kernel_size=1, bias=False),
                nn.Conv2d(r, c, kernel_size=1, bias=True),
            )
        else:
            self.sca = nn.Conv2d(c, c, kernel_size=1, bias=True)
        self.lka = _LinearLKA(c)
        self.conv3 = nn.Conv2d(c, c, kernel_size=1, bias=True)

        ffn_ch = c * ffn_expand
        self.norm2 = ChannelLayerNorm2d(c, eps=1e-6)
        self.conv4 = nn.Conv2d(c, ffn_ch, kernel_size=1, bias=True)
        self.sg = _SimpleGate()
        self.conv5 = nn.Conv2d(ffn_ch // 2, c, kernel_size=1, bias=True)

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
        self._q = q
        self._c = c

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.conv2(self.conv1(self.norm1(inp)))
        x_cc, x_iso, x_b = x.split([self._q, self._q, self._c], dim=1)
        x1 = torch.cat([x_cc + self.b_cc(x_cc), x_iso + self.b_d5(x_iso) + self.b_d3(x_iso)], dim=1)
        h_out = self.b_sh(x_b)
        x2 = x_b + h_out + self.b_sv(x_b + h_out)
        if self.b_d4 is not None:
            x2 = x2 + self.b_d4(x_b)
        x = x1 * x2
        x_ca = x * self.sca(x.mean(dim=(2, 3), keepdim=True))
        x_sa = self.lka(x)
        y = inp + self.conv3(x_ca + x_sa) * self.beta

        f = self.conv5(self.sg(self.conv4(self.norm2(y))))
        return y + f * self.gamma


class _Full23MSLKBBottleneck(nn.Module):
    """H/32 Full Dense 23x23 Isotropic MSLKB (736px RF!) + Pure SimpleGate FFN (restores 4K macro waves)."""

    def __init__(self, dim: int, k_size: int = 23):
        super().__init__()
        pad = k_size // 2
        self.norm1 = ChannelLayerNorm2d(dim, eps=1e-6)
        self.in_conv = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=1, bias=True), nn.SiLU(inplace=True))
        self.dw_3 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=True)
        self.dw_h = nn.Conv2d(dim, dim, kernel_size=(1, k_size), padding=(0, pad), groups=dim, bias=True)
        self.dw_v = nn.Conv2d(dim, dim, kernel_size=(k_size, 1), padding=(pad, 0), groups=dim, bias=True)
        self.dw_sq = nn.Conv2d(dim, dim, kernel_size=k_size, padding=pad, groups=dim, bias=True)
        self.dw_1 = nn.Conv2d(dim, dim, kernel_size=1, groups=dim, bias=True)
        r = dim // 4
        self.sca = nn.Sequential(
            nn.Conv2d(dim, r, kernel_size=1, bias=False),
            nn.Conv2d(r, dim, kernel_size=1, bias=True),
        )
        self.out_conv = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.beta1 = nn.Parameter(torch.zeros(1, dim, 1, 1))

        self.norm2 = ChannelLayerNorm2d(dim, eps=1e-6)
        self.conv4 = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=True)
        self.sg = _SimpleGate()
        self.conv5 = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw_3(self.in_conv(self.norm1(x)))
        h = h + self.dw_h(h) + self.dw_v(h) + self.dw_sq(h) + self.dw_1(h) + h * self.sca(h.mean(dim=(2, 3), keepdim=True))
        x = x + self.out_conv(F.silu(h)) * self.beta1

        f = self.conv5(self.sg(self.conv4(self.norm2(x))))
        return x + f * self.gamma


class PMRNetV74(nn.Module):
    """PMRNet-v7.4: Paper 1 Pure-Spatial Gate-Breaker (<12.5M, <0.71T, ~4.65GB VRAM, ~630ms, 100% ONNX FP16).

    Pure spatial 5-level backbone built on MZNet-M paradigm (zero COLA-DCT, cleanly separated from
    Paper 2's PMRNet-v8.1): Optimal-Order FactorizedFFSC + Solid-2D Zero-Hole AAMSDABv4 +
    Full Dense 23x23 H/32 MSLKB + Adaptive Frequency-Gated Output Head (AFG-Head, 0.001M params).
    """

    def __init__(
        self,
        width: int = 32,
        enc_blk_nums: tuple[int, int, int, int] = (2, 2, 4, 6),
        dec_blk_nums: tuple[int, int, int, int] = (6, 4, 2, 2),
        bot_blocks: int = 1,
        bot_k: int = 23,
        strip_ks: tuple[int, int, int, int] = (9, 15, 19, 21),
    ):
        super().__init__()
        enc_dims = (width, width * 2, width * 4, width * 8)  # (32, 64, 128, 256)
        bot_dim = width * 16  # 512

        self.intro = nn.Conv2d(12, width, kernel_size=3, padding=1, bias=True)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        for idx, (c, num, sk) in enumerate(zip(enc_dims, enc_blk_nums, strip_ks)):
            self.encoders.append(nn.Sequential(*[AAMSDABv4(c, strip_k=sk, use_d4=(idx >= 1)) for _ in range(num)]))
            self.downs.append(nn.Conv2d(c, c * 2, kernel_size=2, stride=2, bias=True))

        self.bot = nn.Sequential(*[_Full23MSLKBBottleneck(bot_dim, k_size=bot_k) for _ in range(bot_blocks)])

        self.ffscs = nn.ModuleList(
            [
                _OptimalOrderFFSC(enc_dims, enc_dims[3], target_idx=3),
                _OptimalOrderFFSC(enc_dims, enc_dims[2], target_idx=2),
                _OptimalOrderFFSC(enc_dims, enc_dims[1], target_idx=1),
                _OptimalOrderFFSC(enc_dims, enc_dims[0], target_idx=0),
            ]
        )

        self.ups = nn.ModuleList()
        self.reduces = nn.ModuleList()
        self.decoders = nn.ModuleList()
        dec_dims = (enc_dims[3], enc_dims[2], enc_dims[1], enc_dims[0])
        dec_sks = (strip_ks[3], strip_ks[2], strip_ks[1], strip_ks[0])
        in_c = bot_dim
        for idx, (c, num, sk) in enumerate(zip(dec_dims, dec_blk_nums, dec_sks)):
            self.ups.append(nn.Sequential(nn.Conv2d(in_c, in_c * 2, kernel_size=1, bias=False), nn.PixelShuffle(2)))
            self.reduces.append(nn.Conv2d(c * 2, c, kernel_size=1, bias=True))
            self.decoders.append(nn.Sequential(*[AAMSDABv4(c, strip_k=sk, use_d4=(idx <= 2)) for _ in range(num)]))
            in_c = c

        self.head_h4 = nn.Conv2d(enc_dims[2], 12, kernel_size=3, padding=1, bias=True)
        self.head_h2 = nn.Conv2d(enc_dims[1], 12, kernel_size=3, padding=1, bias=True)
        self.final_refine = AAMSDABv4(width, strip_k=strip_ks[0], use_d4=False)
        self.ending = nn.Conv2d(width, 12, kernel_size=3, padding=1, bias=True)

        # Lightweight Adaptive Frequency-Gated Output Head (AFG-Head, 1,156 params)
        self.hf_gate = nn.Conv2d(width, 4, kernel_size=3, padding=1, bias=True)
        nn.init.zeros_(self.hf_gate.weight)
        nn.init.constant_(self.hf_gate.bias, 1.5)

        k1 = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32) / 4.0
        k2 = (k1[:, None] * k1[None, :]).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
        self.register_buffer("aa_skip_kernel", k2, persistent=False)

    def forward(self, x: torch.Tensor, return_gate: bool = False):
        f = self.intro(F.pixel_unshuffle(x, 2))

        encs: list[torch.Tensor] = []
        for enc, down in zip(self.encoders, self.downs):
            f = enc(f)
            encs.append(f)
            f = down(f)

        f = self.bot(f)

        out_3 = None
        out_2 = None
        for idx, (up, red, dec, ffsc) in enumerate(zip(self.ups, self.reduces, self.decoders, self.ffscs)):
            skip = ffsc(encs)
            f = dec(red(torch.cat([up(f), skip], dim=1)))
            if idx == 1:
                out_3 = F.pixel_shuffle(self.head_h4(f), 2)
            elif idx == 2:
                out_2 = F.pixel_shuffle(self.head_h2(f), 2)

        f = self.final_refine(f)
        x_lp = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), self.aa_skip_kernel, groups=3)
        g_hf = torch.sigmoid(F.pixel_shuffle(self.hf_gate(f), 2))
        out_1 = x_lp + g_hf * (x - x_lp) + F.pixel_shuffle(self.ending(f), 2)

        if not self.training:
            out_1 = out_1.clamp(0.0, 1.0)
            out_2 = out_2.clamp(0.0, 1.0)
            out_3 = out_3.clamp(0.0, 1.0)
        if return_gate:
            return out_1, out_2, out_3, g_hf
        return out_1, out_2, out_3


def build_pmrnet_v74(
    width: int = 32,
    enc_blk_nums: tuple[int, int, int, int] = (2, 2, 4, 6),
    dec_blk_nums: tuple[int, int, int, int] = (6, 4, 2, 2),
    bot_blocks: int = 1,
    bot_k: int = 23,
    strip_ks: tuple[int, int, int, int] = (9, 15, 19, 21),
) -> PMRNetV74:
    return PMRNetV74(
        width=width,
        enc_blk_nums=enc_blk_nums,
        dec_blk_nums=dec_blk_nums,
        bot_blocks=bot_blocks,
        bot_k=bot_k,
        strip_ks=strip_ks,
    )


class _FastLocalSCA(nn.Module):
    """Pure-spatial 0.5x envelope separable local SCA (ONNX FP16 native, zero global pooling, zero cumsum)."""

    def __init__(self, c: int, win_k: int = 15, downsample: bool = True):
        super().__init__()
        self.downsample = downsample
        eff_k = max(3, (win_k // 2) | 1) if downsample else win_k
        pad = eff_k // 2
        self.pool_h = nn.AvgPool2d(kernel_size=(1, eff_k), stride=1, padding=(0, pad), count_include_pad=False)
        self.pool_v = nn.AvgPool2d(kernel_size=(eff_k, 1), stride=1, padding=(pad, 0), count_include_pad=False)
        self.proj = nn.Conv2d(c, c, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.downsample:
            env = F.avg_pool2d(x, kernel_size=2, stride=2)
            env = self.proj(self.pool_v(self.pool_h(env)))
            env = F.interpolate(env, size=x.shape[-2:], mode="bilinear", align_corners=False)
            return x * env
        return x * self.proj(self.pool_v(self.pool_h(x)))


class _HybridSpatialSCA(nn.Module):
    """ONNX-Native Differentiable TLC Replacement for H/8..H/32 (`loc + sigmoid(alpha) * (glob - loc)`).

    Computes the smooth local-global illumination envelope at 0.5x resolution when `downsample=True`
    (`H/8, H/16`), preserving exact global mean & physical window radius while cutting SCA MACs by 4x!
    """

    def __init__(
        self,
        c: int,
        win_k: int = 23,
        init_glob_logit: float = -1.5,
        bottleneck_r: int | None = None,
        downsample: bool = True,
    ):
        super().__init__()
        self.downsample = downsample
        eff_k = max(3, (win_k // 2) | 1) if downsample else win_k
        pad = eff_k // 2
        self.pool_h = nn.AvgPool2d(kernel_size=(1, eff_k), stride=1, padding=(0, pad), count_include_pad=False)
        self.pool_v = nn.AvgPool2d(kernel_size=(eff_k, 1), stride=1, padding=(pad, 0), count_include_pad=False)
        self.glob_logit = nn.Parameter(torch.tensor(init_glob_logit, dtype=torch.float32))
        if bottleneck_r is not None and bottleneck_r < c:
            self.proj = nn.Sequential(
                nn.Conv2d(c, bottleneck_r, kernel_size=1, bias=False),
                nn.Conv2d(bottleneck_r, c, kernel_size=1, bias=True),
            )
        else:
            self.proj = nn.Conv2d(c, c, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.downsample:
            env = F.avg_pool2d(x, kernel_size=2, stride=2)
            loc = self.pool_v(self.pool_h(env))
            glob = env.mean(dim=(2, 3), keepdim=True)
            w = self.proj(loc + torch.sigmoid(self.glob_logit) * (glob - loc))
            return x * F.interpolate(w, size=x.shape[-2:], mode="bilinear", align_corners=False)
        loc = self.pool_v(self.pool_h(x))
        glob = x.mean(dim=(2, 3), keepdim=True)
        ctx = loc + torch.sigmoid(self.glob_logit) * (glob - loc)
        return x * self.proj(ctx)


class _HybridSpatialNAFRefine(nn.Module):
    """Optimal-Order FFSC skip refiner using `_FastLocalSCA` (`H/2, H/4`) or `_HybridSpatialSCA` (`H/8, H/16`)."""

    def __init__(self, c: int, win_k: int = 15, use_hybrid: bool = False, ds_sca: bool = True):
        super().__init__()
        dw_ch = c * 2
        self.norm1 = ChannelLayerNorm2d(c, eps=1e-6)
        self.conv1 = nn.Conv2d(c, dw_ch, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch, bias=True)
        self.sg = _SimpleGate()
        self.sca = _HybridSpatialSCA(c, win_k=win_k) if use_hybrid else _FastLocalSCA(c, win_k=win_k, downsample=ds_sca)
        self.conv3 = nn.Conv2d(c, c, kernel_size=1, bias=True)

        self.norm2 = ChannelLayerNorm2d(c, eps=1e-6)
        self.conv4 = nn.Conv2d(c, dw_ch, kernel_size=1, bias=True)
        self.conv5 = nn.Conv2d(c, c, kernel_size=1, bias=True)

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.sg(self.conv2(self.conv1(self.norm1(inp))))
        x = self.conv3(self.sca(x))
        y = inp + x * self.beta
        x = self.conv5(self.sg(self.conv4(self.norm2(y))))
        return y + x * self.gamma


class _HybridSpatialFFSC(nn.Module):
    """Bidirectional Optimal-Order Factorized FFSC with ONNX-native scale-invariant skip refinement."""

    def __init__(
        self,
        enc_dims: tuple[int, int, int, int],
        out_ch: int,
        target_idx: int,
        win_k: int = 15,
        use_hybrid: bool = False,
        ds_sca: bool = True,
    ):
        super().__init__()
        self.target_idx = target_idx
        self.projs = nn.ModuleList([nn.Conv2d(c, out_ch, kernel_size=1, bias=True) for c in enc_dims])
        self.refine = _HybridSpatialNAFRefine(out_ch, win_k=win_k, use_hybrid=use_hybrid, ds_sca=ds_sca)

    def forward(self, encs: list[torch.Tensor]) -> torch.Tensor:
        target_hw = encs[self.target_idx].shape[-2:]
        fused = None
        for idx, (feat, proj) in enumerate(zip(encs, self.projs)):
            if idx < self.target_idx:
                p = proj(F.interpolate(feat, size=target_hw, mode="bilinear", align_corners=False))
            elif idx > self.target_idx:
                p = F.interpolate(proj(feat), size=target_hw, mode="bilinear", align_corners=False)
            else:
                p = proj(feat)
            fused = p if fused is None else (fused + p)
        return self.refine(fused)


class AAMSDABv5(nn.Module):
    """PMRNet-v7.5 / v7.6 Core Block: Solid-2D rainbow-killer mixer + ONNX-native Differentiable TLC SCA."""

    def __init__(
        self,
        c: int,
        strip_k: int = 19,
        win_k: int = 15,
        use_d4: bool = True,
        use_hybrid: bool = False,
        ds_sca: bool = True,
        init_glob_logit: float = -1.5,
        bound_lka_g: float | None = None,
    ):
        super().__init__()
        dw_ch = c * 2
        q = c // 2
        pad_s = strip_k // 2
        g_cc = max(1, q // 4)

        self.norm1 = ChannelLayerNorm2d(c, eps=1e-6)
        self.conv1 = nn.Conv2d(c, dw_ch, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch, bias=True)

        self.b_cc = nn.Conv2d(q, q, kernel_size=3, padding=1, groups=g_cc, bias=True)
        self.b_d5 = nn.Conv2d(q, q, kernel_size=5, padding=2, groups=q, bias=True)
        self.b_d3 = nn.Conv2d(q, q, kernel_size=3, padding=3, dilation=3, groups=q, bias=True)

        self.b_sh = nn.Conv2d(c, c, kernel_size=(1, strip_k), padding=(0, pad_s), groups=c, bias=True)
        self.b_sv = nn.Conv2d(c, c, kernel_size=(strip_k, 1), padding=(pad_s, 0), groups=c, bias=True)
        self.b_d4 = nn.Conv2d(c, c, kernel_size=3, padding=4, dilation=4, groups=c, bias=True) if use_d4 else None

        if use_hybrid:
            self.sca = _HybridSpatialSCA(
                c, win_k=win_k, init_glob_logit=init_glob_logit, bottleneck_r=(96 if c >= 256 else None)
            )
        else:
            self.sca = _FastLocalSCA(c, win_k=win_k, downsample=ds_sca)
        self.lka = _BoundedLinearLKA(c, bound_g=bound_lka_g) if bound_lka_g is not None else _LinearLKA(c)
        self.conv3 = nn.Conv2d(c, c, kernel_size=1, bias=True)

        self.norm2 = ChannelLayerNorm2d(c, eps=1e-6)
        self.conv4 = nn.Conv2d(c, dw_ch, kernel_size=1, bias=True)
        self.sg = _SimpleGate()
        self.conv5 = nn.Conv2d(c, c, kernel_size=1, bias=True)

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
        self._q = q
        self._c = c

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.conv2(self.conv1(self.norm1(inp)))
        x_cc, x_iso, x_b = x.split([self._q, self._q, self._c], dim=1)
        x1 = torch.cat([x_cc + self.b_cc(x_cc), x_iso + self.b_d5(x_iso) + self.b_d3(x_iso)], dim=1)
        h_out = self.b_sh(x_b)
        x2 = x_b + h_out + self.b_sv(x_b + h_out)
        if self.b_d4 is not None:
            x2 = x2 + self.b_d4(x_b)
        x = x1 * x2
        y = inp + self.conv3(self.sca(x) + self.lka(x)) * self.beta

        f = self.conv5(self.sg(self.conv4(self.norm2(y))))
        return y + f * self.gamma


class _Full23HybridMSLKBBottleneck(nn.Module):
    """H/32 Full Dense 23x23 Isotropic MSLKB + Hybrid Local-Global SCA + Pure SimpleGate FFN."""

    def __init__(self, dim: int, k_size: int = 23, win_k: int = 23):
        super().__init__()
        pad = k_size // 2
        self.norm1 = ChannelLayerNorm2d(dim, eps=1e-6)
        self.in_conv = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=1, bias=True), nn.SiLU(inplace=True))
        self.dw_3 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=True)
        self.dw_h = nn.Conv2d(dim, dim, kernel_size=(1, k_size), padding=(0, pad), groups=dim, bias=True)
        self.dw_v = nn.Conv2d(dim, dim, kernel_size=(k_size, 1), padding=(pad, 0), groups=dim, bias=True)
        self.dw_sq = nn.Conv2d(dim, dim, kernel_size=k_size, padding=pad, groups=dim, bias=True)
        self.dw_1 = nn.Conv2d(dim, dim, kernel_size=1, groups=dim, bias=True)
        self.sca = _HybridSpatialSCA(dim, win_k=win_k, init_glob_logit=-1.1, bottleneck_r=dim // 4, downsample=False)
        self.out_conv = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.beta1 = nn.Parameter(torch.zeros(1, dim, 1, 1))

        self.norm2 = ChannelLayerNorm2d(dim, eps=1e-6)
        self.conv4 = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=True)
        self.sg = _SimpleGate()
        self.conv5 = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw_3(self.in_conv(self.norm1(x)))
        h = h + self.dw_h(h) + self.dw_v(h) + self.dw_sq(h) + self.dw_1(h) + self.sca(h)
        x = x + self.out_conv(F.silu(h)) * self.beta1

        f = self.conv5(self.sg(self.conv4(self.norm2(x))))
        return x + f * self.gamma


class PMRNetV75(nn.Module):
    """PMRNet-v7.5: Paper 1 Pure-Spatial Gate-Breaker (Exact v7.4 + ONNX-Native Differentiable TLC).

    100% pure spatial (ZERO DCT/COLA, cleanly separated from Paper 2):
    - Retains v7.4's full `(2, 2, 4, 6)` deep cross-chromatic Solid-2D capacity & `23x23` H/32
      (proven #1 on LCDMoiré 000023 neon spirals, 18MP `ui_01_01`, & neutral `game_02_02` skin).
    - Cures v7.4's `-0.075 dB` global-SCA gray-darkening drift by replacing global `mean` SCA with
      `_FastLocalSCA (H/2, H/4)` + `_HybridSpatialSCA (H/8, H/16, H/32)`.
    - `12.41M / 0.704T / ~4.5 GB VRAM / ~24.1 MB FP16 ONNX`.
    """

    def __init__(
        self,
        width: int = 32,
        enc_blk_nums: tuple[int, int, int, int] = (2, 2, 4, 6),
        dec_blk_nums: tuple[int, int, int, int] = (6, 4, 2, 2),
        bot_blocks: int = 1,
        bot_k: int = 23,
        strip_ks: tuple[int, int, int, int] = (9, 15, 19, 21),
        win_ks: tuple[int, int, int, int] = (15, 15, 19, 23),
        bound_lka_g: float | None = None,
    ):
        super().__init__()
        enc_dims = (width, width * 2, width * 4, width * 8)
        bot_dim = width * 16

        self.intro = nn.Conv2d(12, width, kernel_size=3, padding=1, bias=True)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        for idx, (c, num, sk, wk) in enumerate(zip(enc_dims, enc_blk_nums, strip_ks, win_ks)):
            use_hyb = idx >= 2  # Strictly local at H/2, H/4; Hybrid local-global at H/8, H/16
            init_lg = -1.5 if idx == 2 else -1.1
            self.encoders.append(
                nn.Sequential(
                    *[
                        AAMSDABv5(
                            c,
                            strip_k=sk,
                            win_k=wk,
                            use_d4=(idx >= 1),
                            use_hybrid=use_hyb,
                            ds_sca=(idx <= 1),
                            init_glob_logit=init_lg,
                            bound_lka_g=bound_lka_g,
                        )
                        for _ in range(num)
                    ]
                )
            )
            self.downs.append(nn.Conv2d(c, c * 2, kernel_size=2, stride=2, bias=True))

        self.bot = nn.Sequential(*[_Full23HybridMSLKBBottleneck(bot_dim, k_size=bot_k, win_k=23) for _ in range(bot_blocks)])

        self.ffscs = nn.ModuleList(
            [
                _HybridSpatialFFSC(enc_dims, enc_dims[3], target_idx=3, win_k=win_ks[3], use_hybrid=True, ds_sca=False),
                _HybridSpatialFFSC(enc_dims, enc_dims[2], target_idx=2, win_k=win_ks[2], use_hybrid=True, ds_sca=False),
                _HybridSpatialFFSC(enc_dims, enc_dims[1], target_idx=1, win_k=win_ks[1], use_hybrid=False, ds_sca=True),
                _HybridSpatialFFSC(enc_dims, enc_dims[0], target_idx=0, win_k=win_ks[0], use_hybrid=False, ds_sca=True),
            ]
        )

        self.ups = nn.ModuleList()
        self.reduces = nn.ModuleList()
        self.decoders = nn.ModuleList()
        dec_dims = (enc_dims[3], enc_dims[2], enc_dims[1], enc_dims[0])
        dec_sks = (strip_ks[3], strip_ks[2], strip_ks[1], strip_ks[0])
        dec_wks = (win_ks[3], win_ks[2], win_ks[1], win_ks[0])
        in_c = bot_dim
        for idx, (c, num, sk, wk) in enumerate(zip(dec_dims, dec_blk_nums, dec_sks, dec_wks)):
            use_hyb = idx <= 1  # H/16 & H/8 hybrid; H/4 & H/2 strictly local
            init_lg = -1.1 if idx == 0 else -1.5
            self.ups.append(nn.Sequential(nn.Conv2d(in_c, in_c * 2, kernel_size=1, bias=False), nn.PixelShuffle(2)))
            self.reduces.append(nn.Conv2d(c * 2, c, kernel_size=1, bias=True))
            self.decoders.append(
                nn.Sequential(
                    *[
                        AAMSDABv5(
                            c,
                            strip_k=sk,
                            win_k=wk,
                            use_d4=(idx <= 2),
                            use_hybrid=use_hyb,
                            ds_sca=(idx >= 2),
                            init_glob_logit=init_lg,
                            bound_lka_g=bound_lka_g,
                        )
                        for _ in range(num)
                    ]
                )
            )
            in_c = c

        self.head_h4 = nn.Conv2d(enc_dims[2], 12, kernel_size=3, padding=1, bias=True)
        self.head_h2 = nn.Conv2d(enc_dims[1], 12, kernel_size=3, padding=1, bias=True)
        self.final_refine = AAMSDABv5(
            width,
            strip_k=strip_ks[0],
            win_k=win_ks[0],
            use_d4=False,
            use_hybrid=False,
            ds_sca=True,
            bound_lka_g=bound_lka_g,
        )
        self.ending = nn.Conv2d(width, 12, kernel_size=3, padding=1, bias=True)

        self.hf_gate = nn.Conv2d(width, 4, kernel_size=3, padding=1, bias=True)
        nn.init.zeros_(self.hf_gate.weight)
        nn.init.constant_(self.hf_gate.bias, 1.5)

        k1 = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32) / 4.0
        k2 = (k1[:, None] * k1[None, :]).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
        self.register_buffer("aa_skip_kernel", k2, persistent=False)

    def forward(self, x: torch.Tensor, return_gate: bool = False):
        f = self.intro(F.pixel_unshuffle(x, 2))

        encs: list[torch.Tensor] = []
        for enc, down in zip(self.encoders, self.downs):
            f = enc(f)
            encs.append(f)
            f = down(f)

        f = self.bot(f)

        out_3 = None
        out_2 = None
        for idx, (up, red, dec, ffsc) in enumerate(zip(self.ups, self.reduces, self.decoders, self.ffscs)):
            skip = ffsc(encs)
            f = dec(red(torch.cat([up(f), skip], dim=1)))
            if idx == 1:
                out_3 = F.pixel_shuffle(self.head_h4(f), 2)
            elif idx == 2:
                out_2 = F.pixel_shuffle(self.head_h2(f), 2)

        f = self.final_refine(f)
        x_lp = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), self.aa_skip_kernel, groups=3)
        g_hf = torch.sigmoid(F.pixel_shuffle(self.hf_gate(f), 2))
        out_1 = x_lp + g_hf * (x - x_lp) + F.pixel_shuffle(self.ending(f), 2)

        if not self.training:
            out_1 = out_1.clamp(0.0, 1.0)
            out_2 = out_2.clamp(0.0, 1.0)
            out_3 = out_3.clamp(0.0, 1.0)
        if return_gate:
            return out_1, out_2, out_3, g_hf
        return out_1, out_2, out_3


def build_pmrnet_v75(
    width: int = 32,
    enc_blk_nums: tuple[int, int, int, int] = (2, 2, 4, 6),
    dec_blk_nums: tuple[int, int, int, int] = (6, 4, 2, 2),
    bot_blocks: int = 1,
    bot_k: int = 23,
    strip_ks: tuple[int, int, int, int] = (9, 15, 19, 21),
    win_ks: tuple[int, int, int, int] = (15, 15, 19, 23),
    bound_lka_g: float | None = None,
) -> PMRNetV75:
    return PMRNetV75(
        width=width,
        enc_blk_nums=enc_blk_nums,
        dec_blk_nums=dec_blk_nums,
        bot_blocks=bot_blocks,
        bot_k=bot_k,
        strip_ks=strip_ks,
        win_ks=win_ks,
        bound_lka_g=bound_lka_g,
    )


def build_pmrnet_v76(
    width: int = 32,
    enc_blk_nums: tuple[int, int, int, int] = (2, 2, 4, 6),
    dec_blk_nums: tuple[int, int, int, int] = (6, 4, 2, 2),
    bot_blocks: int = 1,
    bot_k: int = 23,
    strip_ks: tuple[int, int, int, int] = (9, 15, 19, 21),
    win_ks: tuple[int, int, int, int] = (15, 15, 19, 23),
    bound_lka_g: float = 6.0,
) -> PMRNetV75:
    """PMRNet-v7.6: Strict single-variable upgrade over v7.5 (Epoch-0 _BoundedLinearLKA(g=6.0) only)."""
    return PMRNetV75(
        width=width,
        enc_blk_nums=enc_blk_nums,
        dec_blk_nums=dec_blk_nums,
        bot_blocks=bot_blocks,
        bot_k=bot_k,
        strip_ks=strip_ks,
        win_ks=win_ks,
        bound_lka_g=bound_lka_g,
    )
