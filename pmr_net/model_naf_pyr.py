"""Arena 2: NAFNet-Pyr — Faithful Official NAFBlock (ECCV 2022) + Anti-Aliasing Pyramid Middle + ToneHead.

Strictly preserves official NAFNet's battle-tested block structure (exact LayerNorm2d, 2x-expanded
full-channel DW3x3 -> SimpleGate -> SCA -> zero-init beta/gamma) while adding:
1. PixelUnshuffle(2) lossless entry -> 4-level U-Net `[48, 96, 192, 384]` (~0.62T 4K MACs,
   3.6x LESS compute than ESDNet-Base!).
2. Anti-Aliasing Multi-Scale Pyramid Context (1x, 0.5x, 0.25x bilinear pyramid inside the H/16
   bottleneck reaching H/64) to erase wide diagonal & vertical moiré stripes.
3. Multi-scale deep supervision heads (H/4, H/8) + Zero-Tanh Global Adaptive Tone Head.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_v5 import ChannelLayerNorm2d, DecoupledGlobalToneHead, GreenHaarPrior


class _SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    """100% faithful ECCV 2022 NAFNet block (ONNX FP16 native)."""

    def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2):
        super().__init__()
        dw_ch = c * dw_expand
        self.norm1 = ChannelLayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, dw_ch, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch, bias=True)
        self.sg = _SimpleGate()
        self.sca = nn.Conv2d(dw_ch // 2, dw_ch // 2, kernel_size=1, bias=True)
        self.conv3 = nn.Conv2d(dw_ch // 2, c, kernel_size=1, bias=True)

        ffn_ch = c * ffn_expand
        self.norm2 = ChannelLayerNorm2d(c)
        self.conv4 = nn.Conv2d(c, ffn_ch, kernel_size=1, bias=True)
        self.conv5 = nn.Conv2d(ffn_ch // 2, c, kernel_size=1, bias=True)

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.conv2(self.conv1(self.norm1(inp)))
        x = self.sg(x)
        x = x * self.sca(x.mean(dim=(2, 3), keepdim=True))
        x = self.conv3(x)
        y = inp + x * self.beta

        x = self.conv5(self.sg(self.conv4(self.norm2(y))))
        return y + x * self.gamma


class _PyramidNAFBlock(nn.Module):
    """NAFBlock augmented with 0.5x & 0.25x anti-aliasing bilinear pyramid pooling at H/16."""

    def __init__(self, c: int):
        super().__init__()
        self.core = NAFBlock(c)
        self.norm_p = ChannelLayerNorm2d(c)
        self.p2 = nn.Conv2d(c, c // 2, kernel_size=3, padding=1, bias=True)
        self.p4 = nn.Conv2d(c, c // 2, kernel_size=3, padding=1, bias=True)
        self.fuse = nn.Conv2d(c, c, kernel_size=1, bias=True)
        self.alpha = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.core(x)
        h, w = x.shape[-2:]
        xn = self.norm_p(x)
        y2 = F.interpolate(F.silu(self.p2(F.interpolate(xn, scale_factor=0.5, mode="bilinear", align_corners=False))), size=(h, w), mode="bilinear", align_corners=False)
        y4 = F.interpolate(F.silu(self.p4(F.interpolate(xn, scale_factor=0.25, mode="bilinear", align_corners=False))), size=(h, w), mode="bilinear", align_corners=False)
        return x + self.fuse(torch.cat([y2, y4], dim=1)) * self.alpha


class NAFNetPyr(nn.Module):
    """4-Level Faithful NAFNet U-Net + Pyramid Bottleneck + Green-Haar + Global Tone Head."""

    def __init__(
        self,
        width: int = 48,
        enc_blk_nums: tuple[int, int, int] = (2, 2, 4),
        mid_blk_num: int = 6,
        dec_blk_nums: tuple[int, int, int] = (2, 2, 2),
        use_green_prior: bool = True,
        use_tone_head: bool = True,
    ):
        super().__init__()
        c1, c2, c3, c4 = width, width * 2, width * 4, width * 8
        self.intro = nn.Conv2d(12, c1, kernel_size=3, padding=1, bias=True)
        self.green_prior = GreenHaarPrior(c1) if use_green_prior else None

        self.enc1 = nn.Sequential(*[NAFBlock(c1) for _ in range(enc_blk_nums[0])])
        self.down1 = nn.Conv2d(c1, c2, kernel_size=2, stride=2, bias=True)
        self.enc2 = nn.Sequential(*[NAFBlock(c2) for _ in range(enc_blk_nums[1])])
        self.down2 = nn.Conv2d(c2, c3, kernel_size=2, stride=2, bias=True)
        self.enc3 = nn.Sequential(*[NAFBlock(c3) for _ in range(enc_blk_nums[2])])
        self.down3 = nn.Conv2d(c3, c4, kernel_size=2, stride=2, bias=True)

        # Bottleneck at H/16 with anti-aliasing pyramid reaching H/64
        mids = []
        for i in range(mid_blk_num):
            mids.append(_PyramidNAFBlock(c4) if i % 2 == 1 else NAFBlock(c4))
        self.middle = nn.Sequential(*mids)

        self.up3 = nn.Sequential(nn.Conv2d(c4, c3 * 4, kernel_size=1, bias=False), nn.PixelShuffle(2))
        self.dec3 = nn.Sequential(*[NAFBlock(c3) for _ in range(dec_blk_nums[0])])
        self.up2 = nn.Sequential(nn.Conv2d(c3, c2 * 4, kernel_size=1, bias=False), nn.PixelShuffle(2))
        self.dec2 = nn.Sequential(*[NAFBlock(c2) for _ in range(dec_blk_nums[1])])
        self.up1 = nn.Sequential(nn.Conv2d(c2, c1 * 4, kernel_size=1, bias=False), nn.PixelShuffle(2))
        self.dec1 = nn.Sequential(*[NAFBlock(c1) for _ in range(dec_blk_nums[2])])

        self.ending = nn.Sequential(
            nn.Conv2d(c1, 12, kernel_size=3, padding=1, bias=True),
            nn.PixelShuffle(2),
        )
        self.head_2 = nn.Conv2d(c2, 3, kernel_size=3, padding=1, bias=True)
        self.head_3 = nn.Conv2d(c3, 3, kernel_size=3, padding=1, bias=True)
        self.tone_head = DecoupledGlobalToneHead(c4, hidden_dim=128, use_smooth_vignette=True) if use_tone_head else None

    def forward(self, x: torch.Tensor, alpha: float = 1.0, return_aux: bool = False):
        f0 = self.intro(F.pixel_unshuffle(x, 2))
        g_prior = self.green_prior.extract(x) if self.green_prior is not None else None
        if g_prior is not None:
            f0 = f0 + 0.25 * g_prior

        e1 = self.enc1(f0)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        bot = self.middle(self.down3(e3))

        d3 = self.dec3(self.up3(bot) + e3)
        d2 = self.dec2(self.up2(d3) + e2)
        d1 = self.dec1(self.up1(d2) + e1)
        if self.green_prior is not None and g_prior is not None:
            d1 = self.green_prior.fuse(d1, g_prior)

        i_base = x + self.ending(d1)
        if self.tone_head is not None and alpha != 0.0:
            i_restored, delta_tone = self.tone_head(i_base, bot, alpha=alpha)
        else:
            i_restored = i_base
            delta_tone = torch.zeros_like(i_base)

        if not self.training and not return_aux:
            return (i_restored.clamp(0.0, 1.0), i_base.clamp(0.0, 1.0))

        x_d2 = F.interpolate(x, size=d2.shape[-2:], mode="bilinear", align_corners=False)
        x_d3 = F.interpolate(x, size=d3.shape[-2:], mode="bilinear", align_corners=False)
        out_2 = x_d2 + self.head_2(d2)
        out_3 = x_d3 + self.head_3(d3)
        return i_restored, i_base, out_2, out_3, delta_tone


def build_nafnet_pyr(use_green_prior: bool = True, use_tone_head: bool = True) -> NAFNetPyr:
    return NAFNetPyr(use_green_prior=use_green_prior, use_tone_head=use_tone_head)
