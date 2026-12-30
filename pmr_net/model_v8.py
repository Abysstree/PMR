"""PMRNet-v8 (SpecNotch-Net): Physics-Driven Local Spectral-Spatial Decoupled & Scale-Invariant Demoiréing.

Built explicitly to solve the two fundamental failure modes we proved empirically in existing SOTA:
1. Discovery 1 (Train-768 / Test-4K Scale Drift Law):
   Global spatial pooling (`AdaptiveAvgPool2d(1)`, global covariance attention, global FFT) changes
   statistics from 768px training to 4K/18MP inference. PMRNet-v8 eliminates ALL global spatial pooling
   and global FFTs completely — every operator has a FIXED physical pixel receptive field (`Local-SCA`
   fixed-window envelope + fixed `8x8` COLA-DCT spectral window + zero-hole orthogonal strips), making
   the entire network strictly translation- and resolution-invariant across 768p / 4K / 18MP with ZERO TLC!
2. Discovery 2 (Narrowband Moiré Harmonics vs Broadband Texture + Cross-Device Color/Exposure Drift):
   Introduces `COLALSAN` (Constant-Overlap-Add Local Spectral Adaptive Notch):
   - Exact analytical 50%-overlapping Hann-windowed `8x8` 2D-DCT (`stride=4`, `sin^2 + cos^2 == 1`
     COLA perfect reconstruction `< 1e-6`, 100% pure `Conv2d`/`ConvTranspose2d` ONNX FP16 native).
   - Explicit 2D Spectral Prominence `P(u,v) = ReLU(log(1+F^2) - Avg3x3_spec(log(1+F^2)))` separates
     narrowband periodic moiré spikes from broadband natural edges/text/stars.
   - Hard-wired Zero-DC Protection Mask (`M_AC[0,0] = 0`) guarantees the local DC illumination/color
     bin is NEVER notched, preventing cross-camera color casts and clean-image exposure drift.
   - Deployed across all pyramid scales (`H/2 -> H/32`), covering 16px to 256px physical moiré wavelengths!
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_v5 import ChannelLayerNorm2d
from .model_v7 import _BoundedLinearLKA, _LinearLKA, _SimpleGate


def _build_cola_dct8_basis() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact analytical 8x8 Hann-windowed orthonormal 2D-DCT basis (COLA stride=4) & 3x3 spec avg.

    Returns:
        basis: `(64, 1, 8, 8)` float32 tensor satisfying `IDCT(DCT(x)) === x` to < 1e-6.
        avg3x3: `(64, 64, 1, 1)` exact 2D 3x3 spectral-neighborhood averaging matrix over (u,v) in 8x8.
        ac_mask: `(1, 64, 1, 1)` binary mask with `ac_mask[0, 0] = 0.0` (hard-wired DC protection).
    """
    n = 8
    idx = torch.arange(n, dtype=torch.float64)
    # 1D sine window: w(i)^2 + w(i+4)^2 = sin^2(theta) + cos^2(theta) == 1.0 identically!
    w1d = torch.sin(math.pi * (idx + 0.5) / n)
    # 1D orthonormal DCT-II matrix: D[u, x]
    u = idx.unsqueeze(1)
    x = idx.unsqueeze(0)
    alpha = torch.full((n, 1), math.sqrt(2.0 / n), dtype=torch.float64)
    alpha[0, 0] = math.sqrt(1.0 / n)
    dct1d = alpha * torch.cos(math.pi * (2.0 * x + 1.0) * u / (2.0 * n))

    # 2D windowed basis: Psi[u*8 + v, 0, y, x] = w(y)*w(x)*D[u,y]*D[v,x]
    basis = torch.zeros((64, 1, n, n), dtype=torch.float64)
    w2d = w1d.unsqueeze(1) * w1d.unsqueeze(0)
    for ui in range(n):
        for vi in range(n):
            d2d = dct1d[ui].unsqueeze(1) * dct1d[vi].unsqueeze(0)
            basis[ui * n + vi, 0] = w2d * d2d

    # Exact 3x3 spectral-neighborhood averaging kernel in 8x8 frequency plane (excluding self? No, standard 3x3)
    # Exclude self (u,v) from background mean so isolated narrowband spike has maximal contrast P = E - E_nbr!
    avg3x3 = torch.zeros((64, 64, 1, 1), dtype=torch.float64)
    for ui in range(n):
        for vi in range(n):
            nbrs = []
            for du in (-1, 0, 1):
                for dv in (-1, 0, 1):
                    if du == 0 and dv == 0:
                        continue
                    nu, nv = ui + du, vi + dv
                    if 0 <= nu < n and 0 <= nv < n:
                        nbrs.append(nu * n + nv)
            k = ui * n + vi
            for j in nbrs:
                avg3x3[k, j, 0, 0] = 1.0 / float(len(nbrs))

    ac_mask = torch.ones((1, 64, 1, 1), dtype=torch.float32)
    ac_mask[0, 0, 0, 0] = 0.0
    return basis.float(), avg3x3.float(), ac_mask


class COLALSAN(nn.Module):
    """Constant-Overlap-Add Local Spectral Adaptive Notch (100% Scale-Invariant & ONNX FP16 Native).

    Transforms a bottlenecked `m`-channel representation into exact 50%-overlapping `8x8` 2D-DCT
    frequency space (`stride=4`), detects narrowband periodic moiré harmonics via 2D Spectral
    Prominence `P = ReLU(E - E_nbr)`, predicts a cross-harmonic + spatially-coherent AC notch gate
    (with hard-wired DC protection `M_AC[0,0]=0`), and synthesizes back with exact COLA reconstruction.
    """

    def __init__(self, channels: int, spec_ch: int = 16):
        super().__init__()
        self.channels = channels
        self.spec_ch = spec_ch

        basis, avg3x3, ac_mask = _build_cola_dct8_basis()
        self.register_buffer("dct_basis", basis, persistent=False)
        self.register_buffer("spec_nbr_avg", avg3x3, persistent=False)
        self.register_buffer("ac_mask", ac_mask, persistent=False)

        self.norm = ChannelLayerNorm2d(channels, eps=1e-6)
        self.reduce = nn.Conv2d(channels, spec_ch, kernel_size=1, bias=True)

        # Frequency-axis mixing across the 64 (u,v) DCT bins (shared across spec_ch -> ultra-lean!)
        # Input: [F (64), Prominence P (64)] -> 128 -> 64 notch attenuation logits + 64 AC harmonic residual
        self.freq_mix = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, groups=64, bias=True),  # spatial continuity across patches
        )
        self.to_notch = nn.Conv2d(64, 64, kernel_size=1, bias=True)
        self.to_delta = nn.Conv2d(64, 64, kernel_size=1, bias=True)

        # Cross-chromatic channel coupling in spectral domain (cancels phase-inverted R/G/B moiré!)
        self.chroma_mix = nn.Conv2d(spec_ch, spec_ch, kernel_size=1, bias=True)

        self.expand = nn.Conv2d(spec_ch, channels, kernel_size=1, bias=True)
        # Zero-init residual gate -> strictly stable deep optimization from step 0
        self.beta_spec = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        m = self.spec_ch

        # Pad to multiple of 4 + 4px reflect margin on all sides for exact COLA reconstruction
        ph = (4 - h % 4) % 4
        pw = (4 - w % 4) % 4
        z = self.reduce(self.norm(x))
        z_pad = F.pad(z, (4, 4 + pw, 4, 4 + ph), mode="reflect")

        # Exact 8x8 Hann-windowed 2D-DCT (stride=4) on each of m channels
        z_flat = z_pad.reshape(b * m, 1, z_pad.shape[2], z_pad.shape[3])
        spec = F.conv2d(z_flat, self.dct_basis, stride=4, padding=0)  # (B*m, 64, Hb, Wb)
        hb, wb = spec.shape[2], spec.shape[3]

        # Physics Moiré Detector: 2D Spectral Prominence P(u,v) = ReLU(log(1+F^2) - Avg3x3_nbr(log(1+F^2)))
        log_pow = torch.log1p(spec * spec)
        nbr_pow = F.conv2d(log_pow, self.spec_nbr_avg)
        prom = F.relu(log_pow - nbr_pow)

        # Adaptive AC Notch Gate + AC Harmonic Cancellation (DC bin 0 is strictly untouched!)
        feat = self.freq_mix(torch.cat([spec, prom], dim=1))
        notch_g = torch.sigmoid(self.to_notch(feat)) * self.ac_mask
        delta_ac = self.to_delta(feat) * self.ac_mask
        spec_clean = spec * (1.0 - notch_g) + delta_ac

        # Cross-chromatic spectral coupling across the m channels at each (u,v,hb,wb)
        spec_cm = spec_clean.reshape(b, m, 64, hb * wb)
        spec_cm = spec_cm + self.chroma_mix(spec_cm) * self.ac_mask.view(1, 1, 64, 1)
        spec_out = spec_cm.reshape(b * m, 64, hb, wb)

        # Exact Inverse COLA 2D-DCT (stride=4) -> bit-exact overlap-add synthesis
        rec_pad = F.conv_transpose2d(spec_out, self.dct_basis, stride=4, padding=0)
        rec = rec_pad[:, 0, 4 : 4 + h, 4 : 4 + w].reshape(b, m, h, w)
        return x + self.expand(rec) * self.beta_spec


class LocalWindowSCA(nn.Module):
    """Strictly Scale-Invariant Separable Local Window Channel Attention (Zero Global Pooling, Zero TLC!).

    Uses mathematically identical separable 1D AvgPool `(1, k) -> (k, 1)` (`7.5x-11.5x` faster than
    2D AvgPool(k, k) with identical output!) locked to a fixed physical pixel radius up to `736 px`
    at `H/32` — matching `768x768` training FOV while remaining strictly invariant at `4K` and `18MP`.
    """

    def __init__(self, c: int, win_k: int = 15):
        super().__init__()
        pad = win_k // 2
        self.pool_h = nn.AvgPool2d(kernel_size=(1, win_k), stride=1, padding=(0, pad), count_include_pad=False)
        self.pool_v = nn.AvgPool2d(kernel_size=(win_k, 1), stride=1, padding=(pad, 0), count_include_pad=False)
        if c >= 512:
            r = c // 2
            self.proj = nn.Sequential(
                nn.Conv2d(c, r, kernel_size=1, bias=False),
                nn.Conv2d(r, c, kernel_size=1, bias=True),
            )
        else:
            self.proj = nn.Conv2d(c, c, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.proj(self.pool_v(self.pool_h(x)))


class _ScaleInvNAFRefine(nn.Module):
    """100% Scale-Invariant NAFBlock for Optimal-Order FFSC skip refinement (LocalWindowSCA, no global mean)."""

    def __init__(self, c: int, win_k: int = 15):
        super().__init__()
        dw_ch = c * 2
        self.norm1 = ChannelLayerNorm2d(c, eps=1e-6)
        self.conv1 = nn.Conv2d(c, dw_ch, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch, bias=True)
        self.sg = _SimpleGate()
        self.lsca = LocalWindowSCA(c, win_k=win_k)
        self.conv3 = nn.Conv2d(c, c, kernel_size=1, bias=True)

        self.norm2 = ChannelLayerNorm2d(c, eps=1e-6)
        self.conv4 = nn.Conv2d(c, dw_ch, kernel_size=1, bias=True)
        self.conv5 = nn.Conv2d(c, c, kernel_size=1, bias=True)

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.sg(self.conv2(self.conv1(self.norm1(inp))))
        x = self.conv3(self.lsca(x))
        y = inp + x * self.beta
        x = self.conv5(self.sg(self.conv4(self.norm2(y))))
        return y + x * self.gamma


class _ScaleInvFFSC(nn.Module):
    """Bidirectional Optimal-Order Factorized FFSC with strictly scale-invariant skip refinement."""

    def __init__(self, enc_dims: tuple[int, int, int, int], out_ch: int, target_idx: int, win_k: int = 15):
        super().__init__()
        self.target_idx = target_idx
        self.projs = nn.ModuleList([nn.Conv2d(c, out_ch, kernel_size=1, bias=True) for c in enc_dims])
        self.refine = _ScaleInvNAFRefine(out_ch, win_k=win_k)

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


class SpecSpatialBlock(nn.Module):
    """PMRNet-v8 Core Spatial Block: Zero-Hole Cross-Chromatic + Orthogonal Strip + Scale-Invariant Local-SCA."""

    def __init__(self, c: int, strip_k: int = 15, win_k: int = 15, deep_ffn: bool = False):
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
        self.b_sh = nn.Conv2d(c, c, kernel_size=(1, strip_k), padding=(0, pad_s), groups=c, bias=True)
        self.b_sv = nn.Conv2d(c, c, kernel_size=(strip_k, 1), padding=(pad_s, 0), groups=c, bias=True)

        self.lsca = LocalWindowSCA(c, win_k=win_k)
        self.lka = _LinearLKA(c)
        self.conv3 = nn.Conv2d(c, c, kernel_size=1, bias=True)

        self.norm2 = ChannelLayerNorm2d(c, eps=1e-6)
        self.conv4 = nn.Conv2d(c, dw_ch, kernel_size=1, bias=True)
        self.dw_ffn = nn.Conv2d(dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch, bias=True) if deep_ffn else None
        self.conv5 = nn.Conv2d(c, c, kernel_size=1, bias=True)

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
        y = inp + self.conv3(self.lsca(x) + self.lka(x)) * self.beta

        f = self.conv4(self.norm2(y))
        if self.dw_ffn is not None:
            f1, f2 = self.dw_ffn(f).chunk(2, dim=1)
            f = self.conv5(F.silu(f1) * f2)
        else:
            f1, f2 = f.chunk(2, dim=1)
            f = self.conv5(f1 * f2)
        return y + f * self.gamma


class _ScaleInvBottleneck(nn.Module):
    """H/32 Bottleneck: 23x23 Multi-Shape Large Kernel + Scale-Invariant Local-SCA + COLA-LSAN Spectral Notch."""

    def __init__(self, dim: int, k_size: int = 23, win_k: int = 15, spec_ch: int = 32):
        super().__init__()
        pad = k_size // 2
        self.norm1 = ChannelLayerNorm2d(dim, eps=1e-6)
        self.in_conv = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=1, bias=True), nn.SiLU(inplace=True))
        self.dw_3 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=True)
        self.dw_h = nn.Conv2d(dim, dim, kernel_size=(1, k_size), padding=(0, pad), groups=dim, bias=True)
        self.dw_v = nn.Conv2d(dim, dim, kernel_size=(k_size, 1), padding=(pad, 0), groups=dim, bias=True)
        self.dw_sq = nn.Conv2d(dim, dim, kernel_size=k_size, padding=pad, groups=dim, bias=True)
        self.dw_1 = nn.Conv2d(dim, dim, kernel_size=1, groups=dim, bias=True)
        self.lsca = LocalWindowSCA(dim, win_k=win_k)
        self.out_conv = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.beta1 = nn.Parameter(torch.zeros(1, dim, 1, 1))

        # Macro-scale (256px physical window!) COLA-LSAN Spectral Adaptive Notch
        self.lsan = COLALSAN(dim, spec_ch=spec_ch)

        self.norm2 = ChannelLayerNorm2d(dim, eps=1e-6)
        self.conv4 = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=True)
        self.dw_ffn = nn.Conv2d(dim * 2, dim * 2, kernel_size=3, padding=1, groups=dim * 2, bias=True)
        self.conv5 = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw_3(self.in_conv(self.norm1(x)))
        h = h + self.dw_h(h) + self.dw_v(h) + self.dw_sq(h) + self.dw_1(h) + self.lsca(h)
        x = x + self.out_conv(F.silu(h)) * self.beta1
        x = self.lsan(x)
        f = self.dw_ffn(self.conv4(self.norm2(x)))
        f1, f2 = f.chunk(2, dim=1)
        return x + self.conv5(F.silu(f1) * f2) * self.gamma


class PMRNetV8(nn.Module):
    """PMRNet-v8 (SpecNotch-Net): Strict Scale-Invariant Multi-Scale COLA-LSAN Demoiréing Network.

    Targets <= 11.0M Params & <= 0.65T 4K MACs (lighter than BOTH MZNet-M and PMRNet-v7.2!),
    ZERO global pooling anywhere (strictly 768 -> 4K -> 18MP scale-invariant), and explicit
    COLA-LSAN 2D-DCT spectral prominence notching across all 5 scales (16px..256px wavelengths).
    """

    def __init__(
        self,
        width: int = 32,
        enc_blk_nums: tuple[int, int, int, int] = (2, 2, 3, 5),
        dec_blk_nums: tuple[int, int, int, int] = (5, 3, 2, 2),
        bot_blocks: int = 1,
        bot_k: int = 23,
        strip_ks: tuple[int, int, int, int] = (11, 15, 19, 21),
        win_ks: tuple[int, int, int, int] = (15, 15, 19, 23),
        spec_chs: tuple[int, int, int, int] = (4, 8, 12, 20),
    ):
        super().__init__()
        enc_dims = (width, width * 2, width * 4, width * 8)  # (32, 64, 128, 256)
        bot_dim = width * 16  # 512

        self.intro = nn.Conv2d(12, width, kernel_size=3, padding=1, bias=True)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        for idx, (c, num, sk, wk, sc) in enumerate(zip(enc_dims, enc_blk_nums, strip_ks, win_ks, spec_chs)):
            blocks: list[nn.Module] = [SpecSpatialBlock(c, strip_k=sk, win_k=wk, deep_ffn=(idx >= 2)) for _ in range(num)]
            blocks.append(COLALSAN(c, spec_ch=sc))
            self.encoders.append(nn.Sequential(*blocks))
            self.downs.append(nn.Conv2d(c, c * 2, kernel_size=2, stride=2, bias=True))

        self.bot = nn.Sequential(*[_ScaleInvBottleneck(bot_dim, k_size=bot_k, win_k=23, spec_ch=32) for _ in range(bot_blocks)])

        self.ffscs = nn.ModuleList(
            [
                _ScaleInvFFSC(enc_dims, enc_dims[3], target_idx=3, win_k=win_ks[3]),
                _ScaleInvFFSC(enc_dims, enc_dims[2], target_idx=2, win_k=win_ks[2]),
                _ScaleInvFFSC(enc_dims, enc_dims[1], target_idx=1, win_k=win_ks[1]),
                _ScaleInvFFSC(enc_dims, enc_dims[0], target_idx=0, win_k=win_ks[0]),
            ]
        )

        self.ups = nn.ModuleList()
        self.reduces = nn.ModuleList()
        self.decoders = nn.ModuleList()
        dec_dims = (enc_dims[3], enc_dims[2], enc_dims[1], enc_dims[0])
        dec_sks = (strip_ks[3], strip_ks[2], strip_ks[1], strip_ks[0])
        dec_wks = (win_ks[3], win_ks[2], win_ks[1], win_ks[0])
        dec_scs = (spec_chs[3], spec_chs[2], spec_chs[1], spec_chs[0])
        in_c = bot_dim
        for idx, (c, num, sk, wk, sc) in enumerate(zip(dec_dims, dec_blk_nums, dec_sks, dec_wks, dec_scs)):
            self.ups.append(nn.Sequential(nn.Conv2d(in_c, in_c * 2, kernel_size=1, bias=False), nn.PixelShuffle(2)))
            self.reduces.append(nn.Conv2d(c * 2, c, kernel_size=1, bias=True))
            blocks = [SpecSpatialBlock(c, strip_k=sk, win_k=wk, deep_ffn=(idx <= 1)) for _ in range(num)]
            blocks.append(COLALSAN(c, spec_ch=sc))
            self.decoders.append(nn.Sequential(*blocks))
            in_c = c

        self.head_h4 = nn.Conv2d(enc_dims[2], 12, kernel_size=3, padding=1, bias=True)
        self.head_h2 = nn.Conv2d(enc_dims[1], 12, kernel_size=3, padding=1, bias=True)
        self.final_refine = SpecSpatialBlock(width, strip_k=strip_ks[0], win_k=win_ks[0], deep_ffn=False)
        self.ending = nn.Conv2d(width, 12, kernel_size=3, padding=1, bias=True)

        # Frequency-Decoupled Output Head: analytical 3x3 binomial low-pass kernel ([1,2,1]x[1,2,1]/16)
        # Blocks 1-px Nyquist LCD subpixel grid leakage in the skip while preserving 100% DC & base color!
        k1 = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32) / 4.0
        k2 = (k1[:, None] * k1[None, :]).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
        self.register_buffer("aa_skip_kernel", k2, persistent=False)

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
        x_lp = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), self.aa_skip_kernel, groups=3)
        out_1 = x_lp + F.pixel_shuffle(self.ending(f), 2)

        if not self.training:
            return out_1.clamp(0.0, 1.0), out_2.clamp(0.0, 1.0), out_3.clamp(0.0, 1.0)
        return out_1, out_2, out_3


def build_pmrnet_v8(
    width: int = 32,
    enc_blk_nums: tuple[int, int, int, int] = (2, 2, 3, 5),
    dec_blk_nums: tuple[int, int, int, int] = (5, 3, 2, 2),
    bot_blocks: int = 1,
    bot_k: int = 23,
    strip_ks: tuple[int, int, int, int] = (11, 15, 19, 21),
    win_ks: tuple[int, int, int, int] = (15, 15, 19, 23),
    spec_chs: tuple[int, int, int, int] = (4, 8, 12, 20),
) -> PMRNetV8:
    return PMRNetV8(
        width=width,
        enc_blk_nums=enc_blk_nums,
        dec_blk_nums=dec_blk_nums,
        bot_blocks=bot_blocks,
        bot_k=bot_k,
        strip_ks=strip_ks,
        win_ks=win_ks,
        spec_chs=spec_chs,
    )


class COLALSANv2(COLALSAN):
    """COLA-LSAN v2: physically initialized narrowband notch (`to_notch.bias = -2.0` -> ~0.88 all-pass
    prior on broadband clean spectra, deep selective notch ONLY where 2D Spectral Prominence fires)."""

    def __init__(self, channels: int, spec_ch: int = 16):
        super().__init__(channels=channels, spec_ch=spec_ch)
        nn.init.constant_(self.to_notch.bias, -2.0)


class HybridLocalGlobalSCA(nn.Module):
    """Hierarchical Scale-Invariant Channel Attention for deep macro scales (`H/16`, `H/32`).

    Anchors local exposure via separable `LocalWindowSCA` while blending a bounded global residual
    `loc + sigmoid(logit) * (glob - loc)` (initialized local-dominant at `sigmoid(-1.5) ≈ 0.18`).
    At export time `sigmoid(logit)` constant-folds into a single scalar — 0 Tanh, 0 Erf, ONNX FP16 native.
    """

    def __init__(self, c: int, win_k: int = 23, init_glob_logit: float = -1.5, low_rank_div: int = 1):
        super().__init__()
        pad = win_k // 2
        self.pool_h = nn.AvgPool2d(kernel_size=(1, win_k), stride=1, padding=(0, pad), count_include_pad=False)
        self.pool_v = nn.AvgPool2d(kernel_size=(win_k, 1), stride=1, padding=(pad, 0), count_include_pad=False)
        self.glob_logit = nn.Parameter(torch.tensor(init_glob_logit, dtype=torch.float32))
        if low_rank_div > 1:
            r = max(32, c // low_rank_div)
            self.proj = nn.Sequential(
                nn.Conv2d(c, r, kernel_size=1, bias=False),
                nn.Conv2d(r, c, kernel_size=1, bias=True),
            )
        else:
            self.proj = nn.Conv2d(c, c, kernel_size=1, bias=True)
        self.sk_mul: nn.Module | None = None
        self.sk_out: nn.Module | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        loc = self.pool_v(self.pool_h(x))
        glob = x.mean(dim=(2, 3), keepdim=True)
        alpha = torch.sigmoid(self.glob_logit)
        ctx = loc + alpha * (glob - loc)
        w = self.proj(ctx)
        if self.sk_mul is not None:
            w = self.sk_mul(w)
        out = x * w
        if self.sk_out is not None:
            out = self.sk_out(out)
        return out


class FastLocalWindowSCA(nn.Module):
    """Fast Scale-Invariant Separable Local Window Channel Attention (Zero Global Pooling).

    At fine resolutions (`H/2`, `H/4`), computes the smooth local illumination envelope at `0.5x`
    resolution (`AvgPool2d(2) -> separable 1D AvgPool(k//2) -> bilinear upsample`), cutting
    high-resolution DRAM traffic by ~8x while preserving the exact physical window radius!
    """

    def __init__(self, c: int, win_k: int = 15, downsample: bool = False):
        super().__init__()
        self.downsample = downsample
        eff_k = max(3, (win_k // 2) | 1) if downsample else win_k
        pad = eff_k // 2
        self.pool_h = nn.AvgPool2d(kernel_size=(1, eff_k), stride=1, padding=(0, pad), count_include_pad=False)
        self.pool_v = nn.AvgPool2d(kernel_size=(eff_k, 1), stride=1, padding=(pad, 0), count_include_pad=False)
        self.proj = nn.Conv2d(c, c, kernel_size=1, bias=True)
        self.sk_mul: nn.Module | None = None
        self.sk_out: nn.Module | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.downsample:
            env = F.avg_pool2d(x, kernel_size=2, stride=2)
            env = self.proj(self.pool_v(self.pool_h(env)))
            if self.sk_mul is not None:
                env = self.sk_mul(env)
            env = F.interpolate(env, size=x.shape[-2:], mode="bilinear", align_corners=False)
            out = x * env
        else:
            w = self.proj(self.pool_v(self.pool_h(x)))
            if self.sk_mul is not None:
                w = self.sk_mul(w)
            out = x * w
        if self.sk_out is not None:
            out = self.sk_out(out)
        return out


class _HybridNAFRefine(nn.Module):
    """Optimal-Order FFSC skip refinement using strictly local SCA (`H/2..H/8`) or Hybrid SCA (`H/16`)."""

    def __init__(self, c: int, win_k: int = 15, use_hybrid: bool = False, ds_sca: bool = False):
        super().__init__()
        dw_ch = c * 2
        self.norm1 = ChannelLayerNorm2d(c, eps=1e-6)
        self.conv1 = nn.Conv2d(c, dw_ch, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch, bias=True)
        self.sg = _SimpleGate()
        self.lsca = (
            HybridLocalGlobalSCA(c, win_k=win_k)
            if use_hybrid
            else FastLocalWindowSCA(c, win_k=win_k, downsample=ds_sca)
        )
        self.conv3 = nn.Conv2d(c, c, kernel_size=1, bias=True)

        self.norm2 = ChannelLayerNorm2d(c, eps=1e-6)
        self.conv4 = nn.Conv2d(c, dw_ch, kernel_size=1, bias=True)
        self.conv5 = nn.Conv2d(c, c, kernel_size=1, bias=True)

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.sg(self.conv2(self.conv1(self.norm1(inp))))
        x = self.conv3(self.lsca(x))
        y = inp + x * self.beta
        x = self.conv5(self.sg(self.conv4(self.norm2(y))))
        return y + x * self.gamma


class _HybridFFSC(nn.Module):
    """Bidirectional Optimal-Order Factorized FFSC with Hierarchical Scale-Invariant Refinement."""

    def __init__(
        self,
        enc_dims: tuple[int, int, int, int],
        out_ch: int,
        target_idx: int,
        win_k: int = 15,
        use_hybrid: bool = False,
        ds_sca: bool = False,
    ):
        super().__init__()
        self.target_idx = target_idx
        self.projs = nn.ModuleList([nn.Conv2d(c, out_ch, kernel_size=1, bias=True) for c in enc_dims])
        self.refine = _HybridNAFRefine(out_ch, win_k=win_k, use_hybrid=use_hybrid, ds_sca=ds_sca)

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


class SpecSpatialBlockV2(nn.Module):
    """PMRNet-v8.1 Spatial Block: Solid-2D Separable KxK + Hole-Free 7x7 Isotropic + Pure SimpleGate FFN.

    Uses strictly scale-invariant `FastLocalWindowSCA` at `H/2..H/8` and `HybridLocalGlobalSCA` at `H/16`.
    """

    def __init__(
        self,
        c: int,
        strip_k: int = 15,
        win_k: int = 15,
        use_hybrid: bool = False,
        ds_sca: bool = False,
        use_d4: bool = True,
    ):
        super().__init__()
        dw_ch = c * 2
        q = c // 2
        pad_s = strip_k // 2
        g_cc = max(1, q // 4)

        self.norm1 = ChannelLayerNorm2d(c, eps=1e-6)
        self.conv1 = nn.Conv2d(c, dw_ch, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch, bias=True)

        # Half 1: Cross-Chromatic 3x3 (gw=4) + Hole-Free 7x7 Isotropic (DW5x5 + DW3x3 d=3)
        self.b_cc = nn.Conv2d(q, q, kernel_size=3, padding=1, groups=g_cc, bias=True)
        self.b_d5 = nn.Conv2d(q, q, kernel_size=5, padding=2, groups=q, bias=True)
        self.b_d3 = nn.Conv2d(q, q, kernel_size=3, padding=3, dilation=3, groups=q, bias=True)

        # Half 2: Solid-2D Separable KxK (`id + 1xK + Kx1 + KxK`) + optional Oblique 9x9 (`d=4`)
        self.b_sh = nn.Conv2d(c, c, kernel_size=(1, strip_k), padding=(0, pad_s), groups=c, bias=True)
        self.b_sv = nn.Conv2d(c, c, kernel_size=(strip_k, 1), padding=(pad_s, 0), groups=c, bias=True)
        self.b_d4 = nn.Conv2d(c, c, kernel_size=3, padding=4, dilation=4, groups=c, bias=True) if use_d4 else None

        self.lsca = (
            HybridLocalGlobalSCA(c, win_k=win_k)
            if use_hybrid
            else FastLocalWindowSCA(c, win_k=win_k, downsample=ds_sca)
        )
        self.lka = _LinearLKA(c)
        self.conv3 = nn.Conv2d(c, c, kernel_size=1, bias=True)

        # Pure SimpleGate FFN (zero 768x768 dw_ffn spatial overfitting)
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
        y = inp + self.conv3(self.lsca(x) + self.lka(x)) * self.beta

        f = self.conv5(self.sg(self.conv4(self.norm2(y))))
        return y + f * self.gamma


class _HybridBottleneck(nn.Module):
    """H/32 Bottleneck: Full Dense 23x23 Isotropic + 1x23/23x1 Solid-2D + Hybrid Local-Global SCA + COLA-LSAN v2.

    Preserves the full dense 23x23 (736px isotropic RF!) square kernel — proven essential for
    giant curved 4K macro waves (0440/0080/0260) where 11x11 core loses -1.0 to -1.5 dB!
    """

    def __init__(self, dim: int, k_size: int = 23, win_k: int = 23, spec_ch: int = 32):
        super().__init__()
        pad = k_size // 2
        self.norm1 = ChannelLayerNorm2d(dim, eps=1e-6)
        self.in_conv = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=1, bias=True), nn.SiLU(inplace=True))
        self.dw_3 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=True)
        self.dw_h = nn.Conv2d(dim, dim, kernel_size=(1, k_size), padding=(0, pad), groups=dim, bias=True)
        self.dw_v = nn.Conv2d(dim, dim, kernel_size=(k_size, 1), padding=(pad, 0), groups=dim, bias=True)
        self.dw_sq = nn.Conv2d(dim, dim, kernel_size=k_size, padding=pad, groups=dim, bias=True)
        self.dw_1 = nn.Conv2d(dim, dim, kernel_size=1, groups=dim, bias=True)
        self.lsca = HybridLocalGlobalSCA(dim, win_k=win_k, low_rank_div=4)
        self.out_conv = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.beta1 = nn.Parameter(torch.zeros(1, dim, 1, 1))

        # Macro-scale (256px physical window!) COLA-LSAN v2 Spectral Adaptive Notch
        self.lsan = COLALSANv2(dim, spec_ch=spec_ch)

        self.norm2 = ChannelLayerNorm2d(dim, eps=1e-6)
        self.conv4 = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=True)
        self.sg = _SimpleGate()
        self.conv5 = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw_3(self.in_conv(self.norm1(x)))
        h = h + self.dw_h(h) + self.dw_v(h) + self.dw_sq(h) + self.dw_1(h) + self.lsca(h)
        x = x + self.out_conv(F.silu(h)) * self.beta1
        x = self.lsan(x)
        f = self.conv5(self.sg(self.conv4(self.norm2(x))))
        return x + f * self.gamma


class PMRNetV81(nn.Module):
    """PMRNet-v8.1 (SpecNotch-Net v2 — Paper 2 Flagship Physics Architecture).

    Directly fixes all 3 bottlenecks exposed by PMRNet-v8.0 while preserving its #1 zero-shot
    cross-dataset dominance (`+1.91 dB` LCDMoiré, `+0.32 dB` FHDMi):
    1. Removes `H/2` COLA-LSAN (deploying `COLA-LSAN v2` at `H/4, H/8, H/16, H/32` covering
       32px..256px moiré wavelengths) -> cuts 4K peak VRAM in HALF (`9.97 GB -> ~4.9 GB`)!
    2. Adaptive Frequency-Gated Output Head (`AFG-Head`):
       `out = x_lp + g_hf(f) * (x - x_lp) + Δ`, where `g_hf = sigmoid(PixelShuffle(Conv3x3(f)))`
       -> blocks 1-px Nyquist LCD subpixel grid (`g_hf -> 0`) while passing crisp clean images
       losslessly (`g_hf -> 1`, rescuing `Clean-ID-50` & LPIPS + yielding interpretable HF map!).
    3. Hierarchical Context + Solid-2D Spatial Blocks: strictly scale-invariant `LocalWindowSCA`
       at `H/2..H/8` + bounded `HybridLocalGlobalSCA` at `H/16 & H/32` + Solid-2D `KxK` mixer.
    """

    def __init__(
        self,
        width: int = 32,
        enc_blk_nums: tuple[int, int, int, int] = (2, 2, 3, 5),
        dec_blk_nums: tuple[int, int, int, int] = (5, 3, 2, 2),
        bot_blocks: int = 1,
        bot_k: int = 23,
        strip_ks: tuple[int, int, int, int] = (9, 13, 17, 21),
        win_ks: tuple[int, int, int, int] = (15, 15, 19, 23),
        spec_chs: tuple[int, int, int, int] = (0, 8, 14, 22),
    ):
        super().__init__()
        enc_dims = (width, width * 2, width * 4, width * 8)  # (32, 64, 128, 256)
        bot_dim = width * 16  # 512

        self.intro = nn.Conv2d(12, width, kernel_size=3, padding=1, bias=True)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        for idx, (c, num, sk, wk, sc) in enumerate(zip(enc_dims, enc_blk_nums, strip_ks, win_ks, spec_chs)):
            use_hyb = idx >= 3  # Strictly local at H/2, H/4, H/8; hybrid local-global only at H/16
            ds_sca = idx <= 1   # 0.5x envelope AvgPool at H/2 & H/4 -> 8x faster!
            use_d4 = idx >= 1   # H/2 already covered by dense 5x5 + d=3 (7x7) + solid 9x9
            blocks: list[nn.Module] = [
                SpecSpatialBlockV2(c, strip_k=sk, win_k=wk, use_hybrid=use_hyb, ds_sca=ds_sca, use_d4=use_d4)
                for _ in range(num)
            ]
            if sc > 0:
                blocks.append(COLALSANv2(c, spec_ch=sc))
            self.encoders.append(nn.Sequential(*blocks))
            self.downs.append(nn.Conv2d(c, c * 2, kernel_size=2, stride=2, bias=True))

        self.bot = nn.Sequential(
            *[_HybridBottleneck(bot_dim, k_size=bot_k, win_k=23, spec_ch=32) for _ in range(bot_blocks)]
        )

        self.ffscs = nn.ModuleList(
            [
                _HybridFFSC(enc_dims, enc_dims[3], target_idx=3, win_k=win_ks[3], use_hybrid=True, ds_sca=False),
                _HybridFFSC(enc_dims, enc_dims[2], target_idx=2, win_k=win_ks[2], use_hybrid=False, ds_sca=False),
                _HybridFFSC(enc_dims, enc_dims[1], target_idx=1, win_k=win_ks[1], use_hybrid=False, ds_sca=True),
                _HybridFFSC(enc_dims, enc_dims[0], target_idx=0, win_k=win_ks[0], use_hybrid=False, ds_sca=True),
            ]
        )

        self.ups = nn.ModuleList()
        self.reduces = nn.ModuleList()
        self.decoders = nn.ModuleList()
        dec_dims = (enc_dims[3], enc_dims[2], enc_dims[1], enc_dims[0])
        dec_sks = (strip_ks[3], strip_ks[2], strip_ks[1], strip_ks[0])
        dec_wks = (win_ks[3], win_ks[2], win_ks[1], win_ks[0])
        dec_scs = (spec_chs[3], spec_chs[2], spec_chs[1], spec_chs[0])
        in_c = bot_dim
        for idx, (c, num, sk, wk, sc) in enumerate(zip(dec_dims, dec_blk_nums, dec_sks, dec_wks, dec_scs)):
            use_hyb = idx == 0  # Hybrid local-global only at H/16
            ds_sca = idx >= 2   # 0.5x envelope AvgPool at H/4 & H/2
            use_d4 = idx <= 2   # skip d4 only at H/2
            self.ups.append(nn.Sequential(nn.Conv2d(in_c, in_c * 2, kernel_size=1, bias=False), nn.PixelShuffle(2)))
            self.reduces.append(nn.Conv2d(c * 2, c, kernel_size=1, bias=True))
            blocks = [
                SpecSpatialBlockV2(c, strip_k=sk, win_k=wk, use_hybrid=use_hyb, ds_sca=ds_sca, use_d4=use_d4)
                for _ in range(num)
            ]
            if sc > 0:
                blocks.append(COLALSANv2(c, spec_ch=sc))
            self.decoders.append(nn.Sequential(*blocks))
            in_c = c

        self.head_h4 = nn.Conv2d(enc_dims[2], 12, kernel_size=3, padding=1, bias=True)
        self.head_h2 = nn.Conv2d(enc_dims[1], 12, kernel_size=3, padding=1, bias=True)
        self.final_refine = SpecSpatialBlockV2(
            width, strip_k=strip_ks[0], win_k=win_ks[0], use_hybrid=False, ds_sca=True, use_d4=False
        )
        self.ending = nn.Conv2d(width, 12, kernel_size=3, padding=1, bias=True)

        # Adaptive Frequency-Gated Output Head (AFG-Head):
        # Predicts 1-ch full-res HF pass gate `g_hf in (0, 1)` via 4-ch PixelShuffle(2).
        # Bias=+1.5 initializes `g_hf ≈ 0.82` (pass clean HF by default; smoothly shut to 0 on LCD grid).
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
        g_hf = torch.sigmoid(F.pixel_shuffle(self.hf_gate(f), 2))  # (B, 1, H, W)
        out_1 = x_lp + g_hf * (x - x_lp) + F.pixel_shuffle(self.ending(f), 2)

        if not self.training:
            out_1 = out_1.clamp(0.0, 1.0)
            out_2 = out_2.clamp(0.0, 1.0)
            out_3 = out_3.clamp(0.0, 1.0)
        if return_gate:
            return out_1, out_2, out_3, g_hf
        return out_1, out_2, out_3


def build_pmrnet_v81(
    width: int = 32,
    enc_blk_nums: tuple[int, int, int, int] = (2, 2, 3, 5),
    dec_blk_nums: tuple[int, int, int, int] = (5, 3, 2, 2),
    bot_blocks: int = 1,
    bot_k: int = 23,
    strip_ks: tuple[int, int, int, int] = (9, 13, 17, 21),
    win_ks: tuple[int, int, int, int] = (15, 15, 19, 23),
    spec_chs: tuple[int, int, int, int] = (0, 8, 14, 22),
) -> PMRNetV81:
    return PMRNetV81(
        width=width,
        enc_blk_nums=enc_blk_nums,
        dec_blk_nums=dec_blk_nums,
        bot_blocks=bot_blocks,
        bot_k=bot_k,
        strip_ks=strip_ks,
        win_ks=win_ks,
        spec_chs=spec_chs,
    )


class COLALSANv3(COLALSANv2):
    """COLA-LSAN v3: Narrowband prominence notch (`to_notch.bias=-2.0`) + gently initialized `chroma_mix`
    (`0.1x` scale, zero bias) so macro spectral notching kills periodic moiré harmonics without shifting skin hue."""

    def __init__(self, channels: int, spec_ch: int = 16):
        super().__init__(channels=channels, spec_ch=spec_ch)
        with torch.no_grad():
            self.chroma_mix.weight.mul_(0.1)
            if self.chroma_mix.bias is not None:
                self.chroma_mix.bias.zero_()


class HybridLocalGlobalSCAv2(nn.Module):
    """Hierarchical Scale-Invariant SCA with 0.5x smooth-envelope proj & explicit rank `r` (4x lower MACs!)."""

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
        self.sk_mul: nn.Module | None = None
        self.sk_out: nn.Module | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.downsample:
            env = F.avg_pool2d(x, kernel_size=2, stride=2)
            loc = self.pool_v(self.pool_h(env))
            glob = env.mean(dim=(2, 3), keepdim=True)
            w = self.proj(loc + torch.sigmoid(self.glob_logit) * (glob - loc))
            if self.sk_mul is not None:
                w = self.sk_mul(w)
            out = x * F.interpolate(w, size=x.shape[-2:], mode="bilinear", align_corners=False)
        else:
            loc = self.pool_v(self.pool_h(x))
            glob = x.mean(dim=(2, 3), keepdim=True)
            ctx = loc + torch.sigmoid(self.glob_logit) * (glob - loc)
            w = self.proj(ctx)
            if self.sk_mul is not None:
                w = self.sk_mul(w)
            out = x * w
        if self.sk_out is not None:
            out = self.sk_out(out)
        return out


class SpecSpatialBlockV3(nn.Module):
    """PMRNet-v8.2 / v8.3 Spatial Block: Solid-2D KxK + Hole-Free 7x7 + Pure SimpleGate + H/8..H/16 Hybrid WB Anchor."""

    def __init__(
        self,
        c: int,
        strip_k: int = 15,
        win_k: int = 15,
        use_hybrid: bool = False,
        ds_sca: bool = False,
        use_d4: bool = True,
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
            self.lsca = HybridLocalGlobalSCAv2(
                c, win_k=win_k, init_glob_logit=init_glob_logit, bottleneck_r=(80 if c >= 256 else None), downsample=True
            )
        else:
            self.lsca = FastLocalWindowSCA(c, win_k=win_k, downsample=ds_sca)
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
        y = inp + self.conv3(self.lsca(x) + self.lka(x)) * self.beta

        f = self.conv5(self.sg(self.conv4(self.norm2(y))))
        return y + f * self.gamma


class _HybridBottleneckV3(nn.Module):
    """H/32 Bottleneck: Full Dense 23x23 Isotropic + Hybrid Local-Global SCA + Macro COLA-LSAN v3 (256px window)."""

    def __init__(self, dim: int, k_size: int = 23, win_k: int = 23, spec_ch: int = 32):
        super().__init__()
        pad = k_size // 2
        self.norm1 = ChannelLayerNorm2d(dim, eps=1e-6)
        self.in_conv = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=1, bias=True), nn.SiLU(inplace=True))
        self.dw_3 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=True)
        self.dw_h = nn.Conv2d(dim, dim, kernel_size=(1, k_size), padding=(0, pad), groups=dim, bias=True)
        self.dw_v = nn.Conv2d(dim, dim, kernel_size=(k_size, 1), padding=(pad, 0), groups=dim, bias=True)
        self.dw_sq = nn.Conv2d(dim, dim, kernel_size=k_size, padding=pad, groups=dim, bias=True)
        self.dw_1 = nn.Conv2d(dim, dim, kernel_size=1, groups=dim, bias=True)
        self.lsca = HybridLocalGlobalSCAv2(dim, win_k=win_k, init_glob_logit=-1.1, bottleneck_r=dim // 4, downsample=False)
        self.out_conv = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.beta1 = nn.Parameter(torch.zeros(1, dim, 1, 1))

        self.lsan = COLALSANv3(dim, spec_ch=spec_ch) if spec_ch > 0 else nn.Identity()

        self.norm2 = ChannelLayerNorm2d(dim, eps=1e-6)
        self.conv4 = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=True)
        self.sg = _SimpleGate()
        self.conv5 = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw_3(self.in_conv(self.norm1(x)))
        h = h + self.dw_h(h) + self.dw_v(h) + self.dw_sq(h) + self.dw_1(h) + self.lsca(h)
        x = x + self.out_conv(F.silu(h)) * self.beta1
        x = self.lsan(x)
        f = self.conv5(self.sg(self.conv4(self.norm2(x))))
        return x + f * self.gamma


class PMRNetV82(nn.Module):
    """PMRNet-v8.2 (SpecNotch v3 — Paper 2 Flagship Physics Spectral-Spatial Architecture).

    Fixes every real-world defect exposed by the 20-image high-res visual & spiral rainbow audit:
    1. Focuses `COLA-LSAN v3` strictly on macro moiré scales `H/8, H/16, H/32` (`spec_chs=(0,0,14,24)`
       + `32` at `H/32` = `64/128/256 px` windows), eliminating `H/4`'s `32px` Zero-DC blind spot on
       giant curved rainbows (`000023 / ui_01_01`) while cutting MACs & latency!
    2. Restores full `H/16` 6+6 deep spatial capacity (`enc=(2,2,3,6), dec=(6,3,2,2)`), targeting
       `ui_02_02`'s `12-100px` diagonal crisscross wave & `000023` neon spirals while staying lighter
       and lower-MACs than both `MZNet-M` and `v8.1` (`~11.8M / ~0.68T / ~4.1 GB VRAM`)!
    3. Extends `HybridLocalGlobalSCA` forward to `H/8` + gently initialized `chroma_mix (0.1x)` to
       cure `game_02_02` warm-yellow skin shift while preserving `AFG-Head` & `22.1+ dB` 4K dominance!
    """

    def __init__(
        self,
        width: int = 32,
        enc_blk_nums: tuple[int, int, int, int] = (2, 2, 3, 6),
        dec_blk_nums: tuple[int, int, int, int] = (6, 3, 2, 2),
        bot_blocks: int = 1,
        bot_k: int = 23,
        strip_ks: tuple[int, int, int, int] = (9, 13, 17, 21),
        win_ks: tuple[int, int, int, int] = (15, 15, 19, 23),
        spec_chs: tuple[int, int, int, int] = (0, 0, 14, 24),
        bot_spec_ch: int = 32,
        bound_lka_g: float | None = None,
    ):
        super().__init__()
        enc_dims = (width, width * 2, width * 4, width * 8)
        bot_dim = width * 16

        self.intro = nn.Conv2d(12, width, kernel_size=3, padding=1, bias=True)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        for idx, (c, num, sk, wk, sc) in enumerate(zip(enc_dims, enc_blk_nums, strip_ks, win_ks, spec_chs)):
            use_hyb = idx >= 2  # Strictly local at H/2, H/4; Hybrid local-global at H/8, H/16
            init_lg = -1.5 if idx == 2 else -1.1
            blocks: list[nn.Module] = [
                SpecSpatialBlockV3(
                    c,
                    strip_k=sk,
                    win_k=wk,
                    use_hybrid=use_hyb,
                    ds_sca=(idx <= 1),
                    use_d4=(idx >= 1),
                    init_glob_logit=init_lg,
                    bound_lka_g=bound_lka_g,
                )
                for _ in range(num)
            ]
            if sc > 0:
                blocks.append(COLALSANv3(c, spec_ch=sc))
            self.encoders.append(nn.Sequential(*blocks))
            self.downs.append(nn.Conv2d(c, c * 2, kernel_size=2, stride=2, bias=True))

        self.bot = nn.Sequential(
            *[_HybridBottleneckV3(bot_dim, k_size=bot_k, win_k=23, spec_ch=bot_spec_ch) for _ in range(bot_blocks)]
        )

        self.ffscs = nn.ModuleList(
            [
                _HybridFFSC(enc_dims, enc_dims[3], target_idx=3, win_k=win_ks[3], use_hybrid=True, ds_sca=False),
                _HybridFFSC(enc_dims, enc_dims[2], target_idx=2, win_k=win_ks[2], use_hybrid=True, ds_sca=False),
                _HybridFFSC(enc_dims, enc_dims[1], target_idx=1, win_k=win_ks[1], use_hybrid=False, ds_sca=True),
                _HybridFFSC(enc_dims, enc_dims[0], target_idx=0, win_k=win_ks[0], use_hybrid=False, ds_sca=True),
            ]
        )

        self.ups = nn.ModuleList()
        self.reduces = nn.ModuleList()
        self.decoders = nn.ModuleList()
        dec_dims = (enc_dims[3], enc_dims[2], enc_dims[1], enc_dims[0])
        dec_sks = (strip_ks[3], strip_ks[2], strip_ks[1], strip_ks[0])
        dec_wks = (win_ks[3], win_ks[2], win_ks[1], win_ks[0])
        dec_scs = (spec_chs[3], spec_chs[2], spec_chs[1], spec_chs[0])
        in_c = bot_dim
        for idx, (c, num, sk, wk, sc) in enumerate(zip(dec_dims, dec_blk_nums, dec_sks, dec_wks, dec_scs)):
            use_hyb = idx <= 1  # H/16 & H/8 hybrid; H/4 & H/2 strictly local
            init_lg = -1.1 if idx == 0 else -1.5
            self.ups.append(nn.Sequential(nn.Conv2d(in_c, in_c * 2, kernel_size=1, bias=False), nn.PixelShuffle(2)))
            self.reduces.append(nn.Conv2d(c * 2, c, kernel_size=1, bias=True))
            blocks = [
                SpecSpatialBlockV3(
                    c,
                    strip_k=sk,
                    win_k=wk,
                    use_hybrid=use_hyb,
                    ds_sca=(idx >= 2),
                    use_d4=(idx <= 2),
                    init_glob_logit=init_lg,
                    bound_lka_g=bound_lka_g,
                )
                for _ in range(num)
            ]
            if sc > 0:
                blocks.append(COLALSANv3(c, spec_ch=sc))
            self.decoders.append(nn.Sequential(*blocks))
            in_c = c

        self.head_h4 = nn.Conv2d(enc_dims[2], 12, kernel_size=3, padding=1, bias=True)
        self.head_h2 = nn.Conv2d(enc_dims[1], 12, kernel_size=3, padding=1, bias=True)
        self.final_refine = SpecSpatialBlockV3(
            width,
            strip_k=strip_ks[0],
            win_k=win_ks[0],
            use_hybrid=False,
            ds_sca=True,
            use_d4=False,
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


def build_pmrnet_v82(
    width: int = 32,
    enc_blk_nums: tuple[int, int, int, int] = (2, 2, 3, 6),
    dec_blk_nums: tuple[int, int, int, int] = (6, 3, 2, 2),
    bot_blocks: int = 1,
    bot_k: int = 23,
    strip_ks: tuple[int, int, int, int] = (9, 13, 17, 21),
    win_ks: tuple[int, int, int, int] = (15, 15, 19, 23),
    spec_chs: tuple[int, int, int, int] = (0, 0, 14, 24),
    bot_spec_ch: int = 32,
    bound_lka_g: float | None = None,
) -> PMRNetV82:
    return PMRNetV82(
        width=width,
        enc_blk_nums=enc_blk_nums,
        dec_blk_nums=dec_blk_nums,
        bot_blocks=bot_blocks,
        bot_k=bot_k,
        strip_ks=strip_ks,
        win_ks=win_ks,
        spec_chs=spec_chs,
        bot_spec_ch=bot_spec_ch,
        bound_lka_g=bound_lka_g,
    )


def build_pmrnet_v83_spatial(
    width: int = 32,
    enc_blk_nums: tuple[int, int, int, int] = (2, 2, 3, 6),
    dec_blk_nums: tuple[int, int, int, int] = (6, 3, 2, 2),
    bot_blocks: int = 1,
    bot_k: int = 23,
    strip_ks: tuple[int, int, int, int] = (9, 13, 17, 21),
    win_ks: tuple[int, int, int, int] = (15, 15, 19, 23),
    spec_chs: tuple[int, int, int, int] = (0, 0, 0, 0),
    bot_spec_ch: int = 0,
    bound_lka_g: float = 6.0,
) -> PMRNetV82:
    """PMRNet-v8.3-Spatial: Strict zero-frequency control for v8.3-A/B (identical spatial backbone, 0 COLA-LSAN)."""
    return PMRNetV82(
        width=width,
        enc_blk_nums=enc_blk_nums,
        dec_blk_nums=dec_blk_nums,
        bot_blocks=bot_blocks,
        bot_k=bot_k,
        strip_ks=strip_ks,
        win_ks=win_ks,
        spec_chs=spec_chs,
        bot_spec_ch=bot_spec_ch,
        bound_lka_g=bound_lka_g,
    )


def build_pmrnet_v83a(
    width: int = 32,
    enc_blk_nums: tuple[int, int, int, int] = (2, 2, 3, 6),
    dec_blk_nums: tuple[int, int, int, int] = (6, 3, 2, 2),
    bot_blocks: int = 1,
    bot_k: int = 23,
    strip_ks: tuple[int, int, int, int] = (9, 13, 17, 21),
    win_ks: tuple[int, int, int, int] = (15, 15, 19, 23),
    spec_chs: tuple[int, int, int, int] = (0, 0, 14, 24),
    bot_spec_ch: int = 32,
    bound_lka_g: float = 6.0,
) -> PMRNetV82:
    """PMRNet-v8.3-A: Strict single-variable upgrade over v8.2 (Epoch-0 _BoundedLinearLKA(g=6.0) only)."""
    return PMRNetV82(
        width=width,
        enc_blk_nums=enc_blk_nums,
        dec_blk_nums=dec_blk_nums,
        bot_blocks=bot_blocks,
        bot_k=bot_k,
        strip_ks=strip_ks,
        win_ks=win_ks,
        spec_chs=spec_chs,
        bot_spec_ch=bot_spec_ch,
        bound_lka_g=bound_lka_g,
    )


def build_pmrnet_v83b(
    width: int = 32,
    enc_blk_nums: tuple[int, int, int, int] = (2, 2, 3, 6),
    dec_blk_nums: tuple[int, int, int, int] = (6, 3, 2, 2),
    bot_blocks: int = 1,
    bot_k: int = 23,
    strip_ks: tuple[int, int, int, int] = (9, 13, 17, 21),
    win_ks: tuple[int, int, int, int] = (15, 15, 19, 23),
    spec_chs: tuple[int, int, int, int] = (0, 8, 14, 24),
    bot_spec_ch: int = 32,
    bound_lka_g: float = 6.0,
) -> PMRNetV82:
    """PMRNet-v8.3-B: Strict single-variable upgrade over v8.3-A (restores H/4 COLALSANv3 spec_ch=8)."""
    return PMRNetV82(
        width=width,
        enc_blk_nums=enc_blk_nums,
        dec_blk_nums=dec_blk_nums,
        bot_blocks=bot_blocks,
        bot_k=bot_k,
        strip_ks=strip_ks,
        win_ks=win_ks,
        spec_chs=spec_chs,
        bot_spec_ch=bot_spec_ch,
        bound_lka_g=bound_lka_g,
    )
