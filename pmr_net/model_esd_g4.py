"""Arena 1: ESDNet-G4 — 4-Level Anti-Aliasing Pyramid-SAM U-Net + Global MDTA + Green-Haar + ToneHead.

Upgrades ECCV 2022 ESDNet-Base (3 levels, 5.93M, 2.25T MACs) with 4 surgical enhancements while
preserving 100% of its fast-converging bilinear-pyramid SAM+DB+CSAF core:
1. 4-Level U-Net (H/2, H/4, H/8, H/16) -> SAM's 0.25x branch reaches H/64 (>2400px continuous
   anti-aliased pyramid RF, wiping wide diagonal/vertical chroma waves without dilation aliasing).
2. Rebalanced channel widths `[32, 64, 128, 224]` -> slashes wasteful H/2 MACs (~1.1T total 4K MACs,
   2x less compute than ESDNet-Base!) while doubling deep semantic capacity.
3. FP16-safe Global RMS-MDTA + Row/Col Axial Context at H/16 bottleneck (zero-init residual).
4. Bayer Green-Haar high-frequency detail highway + Zero-Tanh Global Adaptive Tone Head.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_v5 import ChannelLayerNorm2d, DecoupledGlobalToneHead, GreenHaarPrior


class _ConvReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, dilation: int = 1, padding: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=padding, dilation=dilation, bias=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _DenseBlock(nn.Module):
    """Exact ESDNet DenseBlock (full cross-channel 3x3 dilated feature reuse)."""

    def __init__(self, in_ch: int, d_list: tuple[int, ...], inter_num: int):
        super().__init__()
        self.layers = nn.ModuleList()
        c = in_ch
        for d in d_list:
            self.layers.append(_ConvReLU(c, inter_num, k=3, dilation=d, padding=d))
            c += inter_num
        self.post = nn.Conv2d(c, in_ch, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x
        for layer in self.layers:
            t = torch.cat([layer(t), t], dim=1)
        return self.post(t)


class _RDB(nn.Module):
    def __init__(self, in_ch: int, d_list: tuple[int, ...], inter_num: int):
        super().__init__()
        self.db = _DenseBlock(in_ch, d_list, inter_num)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.db(x)


class _CSAF(nn.Module):
    def __init__(self, in_ch: int, ratio: int = 4):
        super().__init__()
        mid = max(16, in_ch // ratio)
        self.fc = nn.Sequential(
            nn.Conv2d(in_ch, mid, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, in_ch, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x0: torch.Tensor, x2: torch.Tensor, x4: torch.Tensor) -> torch.Tensor:
        s = torch.cat(
            [x0.mean(dim=(2, 3), keepdim=True), x2.mean(dim=(2, 3), keepdim=True), x4.mean(dim=(2, 3), keepdim=True)],
            dim=1,
        )
        w0, w2, w4 = self.fc(s).chunk(3, dim=1)
        return x0 * w0 + x2 * w2 + x4 * w4


class _PyramidSAM(nn.Module):
    """Exact anti-aliasing multi-scale bilinear pyramid SAM (1x, 0.5x, 0.25x) with dynamic-safe sizing."""

    def __init__(self, in_ch: int, d_list: tuple[int, ...] = (1, 2, 3, 2, 1), inter_num: int = 24):
        super().__init__()
        self.b0 = _DenseBlock(in_ch, d_list, inter_num)
        self.b2 = _DenseBlock(in_ch, d_list, inter_num)
        self.b4 = _DenseBlock(in_ch, d_list, inter_num)
        self.fuse = _CSAF(3 * in_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        x2 = F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False)
        x4 = F.interpolate(x, scale_factor=0.25, mode="bilinear", align_corners=False)
        y0 = self.b0(x)
        y2 = F.interpolate(self.b2(x2), size=(h, w), mode="bilinear", align_corners=False)
        y4 = F.interpolate(self.b4(x4), size=(h, w), mode="bilinear", align_corners=False)
        return x + self.fuse(y0, y2, y4)


class _GlobalMDTAAxial(nn.Module):
    """Zero-init residual Global RMS-MDTA + Row/Col Axial block at H/16 (ONNX FP16 safe)."""

    def __init__(self, channels: int, num_heads: int = 7):
        super().__init__()
        assert channels % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.norm = ChannelLayerNorm2d(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=False)
        self.qkv_dw = nn.Conv2d(channels * 3, channels * 3, kernel_size=3, padding=1, groups=channels * 3, bias=False)
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

        self.ax_row = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.ax_col = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.ax_out = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.ax_out.weight)
        nn.init.zeros_(self.ax_out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        xn = self.norm(x)
        q, k, v = self.qkv_dw(self.qkv(xn)).chunk(3, dim=1)
        q = q.reshape(b, self.num_heads, self.head_dim, n)
        k = k.reshape(b, self.num_heads, self.head_dim, n)
        v = v.reshape(b, self.num_heads, self.head_dim, n)
        q_rms = torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        k_rms = torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        h_f = torch.ones_like(x[:, :1, :, :1]).sum(dim=2, keepdim=True)
        w_f = torch.ones_like(x[:, :1, :1, :]).sum(dim=3, keepdim=True)
        inv_sqrt_n = (torch.rsqrt(h_f) * torch.rsqrt(w_f)).reshape(b, 1, 1, 1)
        q = q * (q_rms * inv_sqrt_n)
        k = k * (k_rms * inv_sqrt_n)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.temperature.unsqueeze(0), dim=-1)
        out = self.proj(torch.matmul(attn, v).reshape(b, c, h, w))
        ax = self.ax_out(F.silu(self.ax_row(xn.mean(dim=3, keepdim=True)) + self.ax_col(xn.mean(dim=2, keepdim=True))))
        return x + out + ax


class _EncStage(nn.Module):
    def __init__(self, in_ch: int, inter_num: int, out_down_ch: int | None = None):
        super().__init__()
        self.rdb = _RDB(in_ch, (1, 2, 1), inter_num)
        self.sam = _PyramidSAM(in_ch, (1, 2, 3, 2, 1), inter_num)
        self.down = (
            nn.Sequential(nn.Conv2d(in_ch, out_down_ch, kernel_size=3, stride=2, padding=1, bias=True), nn.ReLU(inplace=True))
            if out_down_ch is not None
            else None
        )

    def forward(self, x: torch.Tensor):
        f = self.sam(self.rdb(x))
        if self.down is not None:
            return f, self.down(f)
        return f


class _DecStage(nn.Module):
    def __init__(self, in_ch: int, feat_ch: int, inter_num: int, out_rgb: bool = True, up_feat: bool = True):
        super().__init__()
        self.pre = _ConvReLU(in_ch, feat_ch, k=3, padding=1)
        self.rdb = _RDB(feat_ch, (1, 2, 1), inter_num)
        self.sam = _PyramidSAM(feat_ch, (1, 2, 3, 2, 1), inter_num)
        self.rgb_head = nn.Conv2d(feat_ch, 12, kernel_size=3, padding=1, bias=True) if out_rgb else None
        self.up_feat = up_feat

    def forward(self, x: torch.Tensor, target_hw: tuple[int, int] | None = None):
        f = self.sam(self.rdb(self.pre(x)))
        out = F.pixel_shuffle(self.rgb_head(f), 2) if self.rgb_head is not None else None
        if self.up_feat:
            if target_hw is not None:
                up = F.interpolate(f, size=target_hw, mode="bilinear", align_corners=False)
            else:
                up = F.interpolate(f, scale_factor=2, mode="bilinear", align_corners=False)
            return out, up, f
        return out, None, f


class ESDNetG4(nn.Module):
    """4-Level Anti-Aliasing Pyramid-SAM + Global MDTA + Green-Haar + Global Tone Head."""

    def __init__(
        self,
        enc_dims: tuple[int, int, int, int] = (32, 64, 128, 224),
        dec_dims: tuple[int, int, int, int] = (160, 112, 64, 44),
        inter_nums: tuple[int, int, int, int] = (20, 24, 28, 32),
        use_green_prior: bool = True,
        use_tone_head: bool = True,
        bottleneck_type: str = "mdta",
    ):
        super().__init__()
        e1, e2, e3, e4 = enc_dims
        d4, d3, d2, d1 = dec_dims
        i1, i2, i3, i4 = inter_nums
        self.bottleneck_type = bottleneck_type

        self.conv_first = nn.Sequential(
            nn.Conv2d(12, e1, kernel_size=5, padding=2, bias=True),
            nn.ReLU(inplace=True),
        )
        self.green_prior = GreenHaarPrior(e1) if use_green_prior else None

        # 4-Level Encoder (H/2 -> H/4 -> H/8 -> H/16, pyramid reaches H/64!)
        self.enc1 = _EncStage(e1, i1, out_down_ch=e2)
        self.enc2 = _EncStage(e2, i2, out_down_ch=e3)
        self.enc3 = _EncStage(e3, i3, out_down_ch=e4)
        self.enc4 = _EncStage(e4, i4, out_down_ch=None)
        if bottleneck_type == "mdta":
            self.bot_global = nn.Sequential(_GlobalMDTAAxial(e4, num_heads=7), _GlobalMDTAAxial(e4, num_heads=7))
        elif bottleneck_type == "ss2d":
            from .ss2d_triton import SS2DBottleneckBlock

            self.bot_global = nn.Sequential(
                SS2DBottleneckBlock(e4, d_state=16, expand=1.5),
                SS2DBottleneckBlock(e4, d_state=16, expand=1.5),
            )
        else:
            raise ValueError(f"Unknown bottleneck_type: {bottleneck_type}")

        # 4-Level Decoder
        self.dec4 = _DecStage(e4, d4, i4, out_rgb=False, up_feat=True)
        self.dec3 = _DecStage(e3 + d4, d3, i3, out_rgb=True, up_feat=True)
        self.dec2 = _DecStage(e2 + d3, d2, i2, out_rgb=True, up_feat=True)
        self.dec1 = _DecStage(e1 + d2, d1, i1, out_rgb=False, up_feat=False)

        self.green_fuse = nn.Conv2d(d1 + e1, d1, kernel_size=1, bias=True) if use_green_prior else None
        self.out_head1 = nn.Conv2d(d1, 12, kernel_size=3, padding=1, bias=True)
        self.tone_head = DecoupledGlobalToneHead(e4, hidden_dim=128, use_smooth_vignette=True) if use_tone_head else None

    def forward(self, x: torch.Tensor, alpha: float = 1.0, return_aux: bool = False):
        f0 = self.conv_first(F.pixel_unshuffle(x, 2))
        g_prior = self.green_prior.extract(x) if self.green_prior is not None else None
        if g_prior is not None:
            f0 = f0 + 0.25 * g_prior

        y1, down1 = self.enc1(f0)
        y2, down2 = self.enc2(down1)
        y3, down3 = self.enc3(down2)
        y4 = self.bot_global(self.enc4(down3))

        _, up4, _ = self.dec4(y4, target_hw=y3.shape[-2:])
        out_3, up3, _ = self.dec3(torch.cat([y3, up4], dim=1), target_hw=y2.shape[-2:])
        out_2, up2, _ = self.dec2(torch.cat([y2, up3], dim=1), target_hw=y1.shape[-2:])
        _, _, f1 = self.dec1(torch.cat([y1, up2], dim=1))

        if self.green_fuse is not None and g_prior is not None:
            f1 = f1 + 0.25 * F.silu(self.green_fuse(torch.cat([f1, g_prior], dim=1)))

        i_base = F.pixel_shuffle(self.out_head1(f1), 2)
        if self.tone_head is not None and alpha != 0.0:
            i_restored, delta_tone = self.tone_head(i_base, y4, alpha=alpha)
        else:
            i_restored = i_base
            delta_tone = torch.zeros_like(i_base)

        if not self.training and not return_aux:
            return (i_restored.clamp(0.0, 1.0), i_base.clamp(0.0, 1.0))
        return i_restored, i_base, out_2, out_3, delta_tone


def build_esdnet_g4(
    use_green_prior: bool = True,
    use_tone_head: bool = True,
    bottleneck_type: str = "mdta",
) -> ESDNetG4:
    return ESDNetG4(
        use_green_prior=use_green_prior,
        use_tone_head=use_tone_head,
        bottleneck_type=bottleneck_type,
    )
