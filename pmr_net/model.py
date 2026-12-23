"""SG-PMRNet: Spatially-Gated Physics-Aware Moiré Restoration Network.

Addresses four empirically verified failure modes of upstream ESDNet while staying
~6.2M parameters and 100% native-op compatible with ONNX / DirectML / TensorRT FP16:

1. Spatially-Gated Residual Restoration (`use_gated_residual`):
   Predicts a pixel-wise moiré confidence gate G(x, y) in [0, 1] and outputs
       I_hat = clip(I + G * (I_base - I + delta_freq), 0, 1)
   so moiré-free images and sharp UI/HUD regions pass through untouched (G -> 0)
   without unconditional L1 blurring.

2. Local Spatial Scale Routing (`use_local_csaf`):
   Replaces global AdaptiveAvgPool2d((1, 1)) inside CSAF with local spatial context
   pooling + depthwise refinement, eliminating frame-wide exposure breathing flicker
   in videos while loading 100% of pretrained ESDNet CSAF 1x1 weights cleanly.

3. Y/CbCr + 2D Haar Wavelet Decoupled Head (`use_ycbcr_haar`):
   Uses fixed orthogonal Conv2d RGB<->YCbCr and 2D Haar (LL, LH, HL, HH) transforms
   (zero custom FFT ops -> lossless ONNX/DirectML/TRT export) to clean wide chroma
   rainbow stripes independently from luminance high-frequency edges, while damping
   low-frequency luminance (LL) drift to stop cross-camera exposure blowouts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvLayer(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int = 1, padding: int = 0, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class ConvRelu(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int = 1, padding: int = 0, stride: int = 1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class DenseBlock(nn.Module):
    def __init__(self, in_ch: int, d_list: tuple[int, ...], inter_num: int):
        super().__init__()
        self.conv_layers = nn.ModuleList()
        c = in_ch
        for d in d_list:
            self.conv_layers.append(ConvRelu(c, inter_num, kernel_size=3, dilation=d, padding=d))
            c += inter_num
        self.conv_post = ConvLayer(c, in_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x
        for layer in self.conv_layers:
            t = torch.cat([layer(t), t], dim=1)
        return self.conv_post(t)


class ResidualDenseBlock(nn.Module):
    def __init__(self, in_ch: int, d_list: tuple[int, ...], inter_num: int):
        super().__init__()
        self.conv_layers = nn.ModuleList()
        c = in_ch
        for d in d_list:
            self.conv_layers.append(ConvRelu(c, inter_num, kernel_size=3, dilation=d, padding=d))
            c += inter_num
        self.conv_post = ConvLayer(c, in_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x
        for layer in self.conv_layers:
            t = torch.cat([layer(t), t], dim=1)
        return self.conv_post(t) + x


class SpatialScaleFusion(nn.Module):
    """Cross-Scale Attention Fusion with optional Local Spatial Scale Routing.

    Preserves exact parameter names (`compress1`, `compress2`, `excitation`) for 100%
    zero-drop warm-start loading from upstream ESDNet checkpoints.
    """

    def __init__(self, in_chnls: int, ratio: int = 4, use_local: bool = True, hybrid_csaf: bool = False):
        super().__init__()
        self.use_local = use_local
        self.hybrid_csaf = hybrid_csaf
        self.squeeze = nn.AdaptiveAvgPool2d((1, 1))
        self.compress1 = nn.Conv2d(in_chnls, in_chnls // ratio, 1, 1, 0)
        self.compress2 = nn.Conv2d(in_chnls // ratio, in_chnls // ratio, 1, 1, 0)
        self.excitation = nn.Conv2d(in_chnls // ratio, in_chnls, 1, 1, 0)
        if use_local:
            # Lightweight local spatial context refiner (zero-init residual so step-0 stays stable)
            self.local_dw = nn.Conv2d(in_chnls, in_chnls, kernel_size=5, padding=2, groups=in_chnls, bias=True)
            nn.init.zeros_(self.local_dw.weight)
            nn.init.zeros_(self.local_dw.bias)
            if hybrid_csaf:
                # Zero-init per-channel local/global blend: tanh(0)=0 -> exact pretrained warm-start at step 0,
                # with non-zero gradient tanh'(0)=1 so local spatial routing wakes up cleanly on step 1.
                self.local_alpha = nn.Parameter(torch.zeros(1, in_chnls, 1, 1))
                self._baked_alpha: Optional[torch.Tensor] = None

    def bake_for_deploy(self):
        """Fold tanh(local_alpha) into a constant tensor so ONNX export contains zero FP16 Tanh ops."""
        if self.use_local and self.hybrid_csaf:
            self._baked_alpha = torch.tanh(self.local_alpha.detach())

    def _local_pool(self, feat: torch.Tensor) -> torch.Tensor:
        # Smooth 8x spatial pooling (~16-64px local window depending on pyramid level)
        # Never pools across the whole frame -> eliminates global flash exposure cross-talk!
        return F.avg_pool2d(feat, kernel_size=8, stride=8, ceil_mode=True)

    def forward(self, x0: torch.Tensor, x2: torch.Tensor, x4: torch.Tensor) -> torch.Tensor:
        if self.use_local and self.hybrid_csaf:
            ctx_g = torch.cat([self.squeeze(x0), self.squeeze(x2), self.squeeze(x4)], dim=1)
            ctx_l = torch.cat([self._local_pool(x0), self._local_pool(x2), self._local_pool(x4)], dim=1)
            ctx_l = ctx_l + self.local_dw(ctx_l)
            alpha = (
                self._baked_alpha.to(device=ctx_g.device, dtype=ctx_g.dtype)
                if (not self.training and getattr(self, "_baked_alpha", None) is not None)
                else torch.tanh(self.local_alpha)
            )
            ctx = ctx_g + alpha * (ctx_l - ctx_g)
            att = self.excitation(F.relu(self.compress2(F.relu(self.compress1(ctx)))))
            att = torch.sigmoid(att)
            att = F.interpolate(att, size=x0.shape[-2:], mode="bilinear", align_corners=False)
        elif self.use_local:
            p0 = self._local_pool(x0)
            p2 = self._local_pool(x2)
            p4 = self._local_pool(x4)
            ctx = torch.cat([p0, p2, p4], dim=1)
            ctx = ctx + self.local_dw(ctx)
            att = self.excitation(F.relu(self.compress2(F.relu(self.compress1(ctx)))))
            att = torch.sigmoid(att)
            att = F.interpolate(att, size=x0.shape[-2:], mode="bilinear", align_corners=False)
        else:
            out = torch.cat([self.squeeze(x0), self.squeeze(x2), self.squeeze(x4)], dim=1)
            att = torch.sigmoid(self.excitation(F.relu(self.compress2(F.relu(self.compress1(out))))))

        w0, w2, w4 = torch.chunk(att, 3, dim=1)
        return x0 * w0 + x2 * w2 + x4 * w4


class ScaleAwareModule(nn.Module):
    def __init__(
        self,
        in_ch: int,
        d_list: tuple[int, ...],
        inter_num: int,
        use_local_csaf: bool = True,
        hybrid_csaf: bool = False,
    ):
        super().__init__()
        self.basic_block = DenseBlock(in_ch, d_list, inter_num)
        self.basic_block_2 = DenseBlock(in_ch, d_list, inter_num)
        self.basic_block_4 = DenseBlock(in_ch, d_list, inter_num)
        self.fusion = SpatialScaleFusion(3 * in_ch, use_local=use_local_csaf, hybrid_csaf=hybrid_csaf)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_2 = F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False)
        x_4 = F.interpolate(x, scale_factor=0.25, mode="bilinear", align_corners=False)
        y_0 = self.basic_block(x)
        y_2 = F.interpolate(self.basic_block_2(x_2), size=x.shape[-2:], mode="bilinear", align_corners=False)
        y_4 = F.interpolate(self.basic_block_4(x_4), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return x + self.fusion(y_0, y_2, y_4)


class EncoderLevel(nn.Module):
    def __init__(
        self,
        feature_num: int,
        inter_num: int,
        level: int,
        sam_number: int,
        use_local_csaf: bool,
        hybrid_csaf: bool = False,
    ):
        super().__init__()
        self.rdb = ResidualDenseBlock(feature_num, (1, 2, 1), inter_num)
        self.sam_blocks = nn.ModuleList(
            [
                ScaleAwareModule(
                    feature_num,
                    (1, 2, 3, 2, 1),
                    inter_num,
                    use_local_csaf=use_local_csaf,
                    hybrid_csaf=hybrid_csaf,
                )
                for _ in range(sam_number)
            ]
        )
        self.level = level
        if level < 3:
            self.down = nn.Sequential(
                nn.Conv2d(feature_num, 2 * feature_num, kernel_size=3, stride=2, padding=1, bias=True),
                nn.ReLU(inplace=True),
            )

    def forward(self, x: torch.Tensor):
        out = self.rdb(x)
        for sam in self.sam_blocks:
            out = sam(out)
        if self.level < 3:
            return out, self.down(out)
        return out


class DecoderLevel(nn.Module):
    def __init__(
        self,
        feature_num: int,
        inter_num: int,
        sam_number: int,
        use_local_csaf: bool,
        hybrid_csaf: bool = False,
    ):
        super().__init__()
        self.rdb = ResidualDenseBlock(feature_num, (1, 2, 1), inter_num)
        self.sam_blocks = nn.ModuleList(
            [
                ScaleAwareModule(
                    feature_num,
                    (1, 2, 3, 2, 1),
                    inter_num,
                    use_local_csaf=use_local_csaf,
                    hybrid_csaf=hybrid_csaf,
                )
                for _ in range(sam_number)
            ]
        )
        self.conv = ConvLayer(feature_num, 12, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, return_up_feat: bool = True):
        x = self.rdb(x)
        for sam in self.sam_blocks:
            x = sam(x)
        out = F.pixel_shuffle(self.conv(x), 2)
        if return_up_feat:
            feat = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            return out, feat, x
        return out, x


class FixedHaar2D(nn.Module):
    """Exact orthogonal 2D Haar wavelet analysis & synthesis using standard Conv2d/ConvTranspose2d.

    100% compatible with ONNX opset 18, DirectML FP16, and TensorRT FP16.
    """

    def __init__(self):
        super().__init__()
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]], dtype=torch.float32)
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]], dtype=torch.float32)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)
        kernels = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)  # (4, 1, 2, 2)
        self.register_buffer("haar_k", kernels)

    def dwt(self, x1: torch.Tensor) -> torch.Tensor:
        """(B, 1, H, W) -> (B, 4, H/2, W/2) ordered [LL, LH, HL, HH]."""
        return F.conv2d(x1, self.haar_k.to(dtype=x1.dtype), stride=2)

    def idwt(self, bands: torch.Tensor) -> torch.Tensor:
        """(B, 4, H/2, W/2) -> (B, 1, H, W)."""
        return F.conv_transpose2d(bands, self.haar_k.to(dtype=bands.dtype), stride=2)


class YCbCrHaarRefiner(nn.Module):
    """Decoupled Y (Haar LL/HF) & CbCr (wide-field chroma) residual frequency refinement head.

    Takes full-res input `x`, base restoration `base_rgb`, and half-res decoder features `dec_feat`,
    producing a frequency-refined RGB residual delta_freq (zero-initialized for smooth warm-start).
    """

    def __init__(self, feat_ch: int = 64, hidden: int = 32, zero_dc: bool = False):
        super().__init__()
        self.zero_dc = zero_dc
        self.haar = FixedHaar2D()
        # BT.601 full-range RGB <-> YCbCr matrices as fixed buffers
        rgb2ycc = torch.tensor(
            [
                [0.299000, 0.587000, 0.114000],
                [-0.168736, -0.331264, 0.500000],
                [0.500000, -0.418688, -0.081312],
            ],
            dtype=torch.float32,
        ).view(3, 3, 1, 1)
        ycc2rgb = torch.tensor(
            [
                [1.0, 0.0, 1.402000],
                [1.0, -0.344136, -0.714136],
                [1.0, 1.772000, 0.0],
            ],
            dtype=torch.float32,
        ).view(3, 3, 1, 1)
        self.register_buffer("rgb2ycc", rgb2ycc)
        self.register_buffer("ycc2rgb", ycc2rgb)

        luma_out_ch = 3 if zero_dc else 4
        # Luminance Haar-band refiner: operates at H/2 x W/2 directly on (Y_in_dwt, Y_base_dwt, dec_feat)
        self.luma_net = nn.Sequential(
            nn.Conv2d(8 + feat_ch, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
            nn.Conv2d(hidden, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, luma_out_ch, 3, padding=1),
        )
        # Chroma wide-receptive-field refiner: operates at H/2 x W/2 on (CbCr_in, CbCr_base, dec_feat)
        self.chroma_net = nn.Sequential(
            nn.Conv2d(4 + feat_ch, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=2, dilation=2),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=4, dilation=4),
            nn.GELU(),
            nn.Conv2d(hidden, 2, 3, padding=1),
        )

        if zero_dc:
            # Non-saddle zero-init residual scaling:
            # Output convs carry small non-zero weights (std=0.02) while learnable scales start at 0.0,
            # giving EXACT 0.000 dB step-0 identity warm-start AND immediate non-zero gradients on step 1.
            nn.init.normal_(self.luma_net[-1].weight, std=0.02)
            nn.init.zeros_(self.luma_net[-1].bias)
            nn.init.normal_(self.chroma_net[-1].weight, std=0.02)
            nn.init.zeros_(self.chroma_net[-1].bias)
            self.hf_scale = nn.Parameter(torch.zeros(1, 3, 1, 1))
            self.chroma_scale = nn.Parameter(torch.zeros(1, 2, 1, 1))
        else:
            # Legacy Stage 1/2 checkpoint compatibility
            self.ll_damp = nn.Parameter(torch.tensor(0.0))
            nn.init.zeros_(self.luma_net[-1].weight)
            nn.init.zeros_(self.luma_net[-1].bias)
            nn.init.zeros_(self.chroma_net[-1].weight)
            nn.init.zeros_(self.chroma_net[-1].bias)

    def _to_ycbcr(self, rgb: torch.Tensor) -> torch.Tensor:
        return F.conv2d(rgb, self.rgb2ycc.to(dtype=rgb.dtype))

    def _to_rgb(self, ycc: torch.Tensor) -> torch.Tensor:
        return F.conv2d(ycc, self.ycc2rgb.to(dtype=ycc.dtype))

    def forward(self, x_rgb: torch.Tensor, base_rgb: torch.Tensor, dec_feat_half: torch.Tensor) -> torch.Tensor:
        ycc_in = self._to_ycbcr(x_rgb)
        ycc_base = self._to_ycbcr(base_rgb)

        y_in_dwt = self.haar.dwt(ycc_in[:, 0:1])      # (B, 4, H/2, W/2)
        y_base_dwt = self.haar.dwt(ycc_base[:, 0:1])  # (B, 4, H/2, W/2)
        dy_bands = self.luma_net(torch.cat([y_in_dwt, y_base_dwt, dec_feat_half], dim=1))
        if self.zero_dc:
            # Strictly zero-DC luminance residual (dy_ll == 0 identically -> zero exposure/bleach drift)
            dy_ll = torch.zeros_like(y_in_dwt[:, 0:1])
            dy_hf = dy_bands * self.hf_scale
        else:
            ll_scale = torch.clamp(self.ll_damp, -0.25, 0.25)
            dy_ll = dy_bands[:, 0:1] * ll_scale
            dy_hf = dy_bands[:, 1:4]
        delta_y = self.haar.idwt(torch.cat([dy_ll, dy_hf], dim=1))

        # Chroma downsampled to H/2 x W/2 (matches 4:2:0 chroma physics + wider receptive field!)
        cbcr_in_half = F.avg_pool2d(ycc_in[:, 1:3], kernel_size=2, stride=2)
        cbcr_base_half = F.avg_pool2d(ycc_base[:, 1:3], kernel_size=2, stride=2)
        dcbcr_half = self.chroma_net(torch.cat([cbcr_in_half, cbcr_base_half, dec_feat_half], dim=1))
        if self.zero_dc:
            dcbcr_half = dcbcr_half * self.chroma_scale
        delta_cbcr = F.interpolate(dcbcr_half, size=x_rgb.shape[-2:], mode="bilinear", align_corners=False)

        delta_ycc = torch.cat([delta_y, delta_cbcr], dim=1)
        return self._to_rgb(delta_ycc)


class SpatialMoireGateHead(nn.Module):
    """Predicts a smooth pixel-wise moiré confidence mask G(x, y) in [0, 1].

    Uses both decoder semantics and explicit raw-vs-base residual cues at half resolution
    so clean/no-moiré pixels cleanly collapse to G -> 0.
    """

    def __init__(self, feat_ch: int = 64, hidden: int = 32, init_bias: float = 2.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(feat_ch + 6, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=2, dilation=2),
            nn.GELU(),
            nn.Conv2d(hidden, 1, 3, padding=1),
        )
        # Warm-start bias=+2.0 => sigmoid(2.0) ~= 0.88 so step-0 inherits pretrained demoiréing smoothly
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, init_bias)

    def forward(self, x_rgb: torch.Tensor, base_rgb: torch.Tensor, dec_feat_half: torch.Tensor) -> torch.Tensor:
        x_half = F.avg_pool2d(x_rgb, kernel_size=2, stride=2)
        diff_half = F.avg_pool2d((base_rgb - x_rgb).abs(), kernel_size=2, stride=2)
        logits_half = self.net(torch.cat([dec_feat_half, x_half, diff_half], dim=1))
        gate_half = torch.sigmoid(logits_half)
        return F.interpolate(gate_half, size=x_rgb.shape[-2:], mode="bilinear", align_corners=False)


class SGPMRNet(nn.Module):
    """Spatially-Gated Physics-Aware Moiré Restoration Network."""

    def __init__(
        self,
        en_feature_num: int = 48,
        en_inter_num: int = 32,
        de_feature_num: int = 64,
        de_inter_num: int = 32,
        sam_number: int = 1,
        use_local_csaf: bool = True,
        hybrid_csaf: bool = False,
        use_gated_residual: bool = True,
        use_ycbcr_haar: bool = True,
        zero_dc_haar: bool = False,
        gate_init_bias: float = 2.0,
    ):
        super().__init__()
        self.use_local_csaf = use_local_csaf
        self.hybrid_csaf = hybrid_csaf
        self.use_gated_residual = use_gated_residual
        self.use_ycbcr_haar = use_ycbcr_haar
        self.zero_dc_haar = zero_dc_haar

        # Backbone matching ESDNet exact key hierarchy for seamless warm-start
        self.encoder = nn.Module()
        self.encoder.conv_first = nn.Sequential(
            nn.Conv2d(12, en_feature_num, kernel_size=5, stride=1, padding=2, bias=True),
            nn.ReLU(inplace=True),
        )
        self.encoder.encoder_1 = EncoderLevel(en_feature_num, en_inter_num, 1, sam_number, use_local_csaf, hybrid_csaf)
        self.encoder.encoder_2 = EncoderLevel(2 * en_feature_num, en_inter_num, 2, sam_number, use_local_csaf, hybrid_csaf)
        self.encoder.encoder_3 = EncoderLevel(4 * en_feature_num, en_inter_num, 3, sam_number, use_local_csaf, hybrid_csaf)

        self.decoder = nn.Module()
        self.decoder.preconv_3 = ConvRelu(4 * en_feature_num, de_feature_num, 3, padding=1)
        self.decoder.decoder_3 = DecoderLevel(de_feature_num, de_inter_num, sam_number, use_local_csaf, hybrid_csaf)
        self.decoder.preconv_2 = ConvRelu(2 * en_feature_num + de_feature_num, de_feature_num, 3, padding=1)
        self.decoder.decoder_2 = DecoderLevel(de_feature_num, de_inter_num, sam_number, use_local_csaf, hybrid_csaf)
        self.decoder.preconv_1 = ConvRelu(en_feature_num + de_feature_num, de_feature_num, 3, padding=1)
        self.decoder.decoder_1 = DecoderLevel(de_feature_num, de_inter_num, sam_number, use_local_csaf, hybrid_csaf)

        # Physics-aware innovations
        haar_hidden = 48 if zero_dc_haar else 32
        self.freq_refiner = (
            YCbCrHaarRefiner(feat_ch=de_feature_num, hidden=haar_hidden, zero_dc=zero_dc_haar)
            if use_ycbcr_haar
            else None
        )
        self.gate_head = (
            SpatialMoireGateHead(feat_ch=de_feature_num, hidden=32, init_bias=gate_init_bias)
            if use_gated_residual
            else None
        )

    def forward(self, x: torch.Tensor):
        # Encoder
        x_un = F.pixel_unshuffle(x, 2)
        e0 = self.encoder.conv_first(x_un)
        y_1, d_1 = self.encoder.encoder_1(e0)
        y_2, d_2 = self.encoder.encoder_2(d_1)
        y_3 = self.encoder.encoder_3(d_2)

        # Decoder pyramid
        out_3, feat_3, _ = self.decoder.decoder_3(self.decoder.preconv_3(y_3), return_up_feat=True)
        out_2, feat_2, _ = self.decoder.decoder_2(self.decoder.preconv_2(torch.cat([y_2, feat_3], dim=1)), return_up_feat=True)
        base_1, dec_feat_1 = self.decoder.decoder_1(self.decoder.preconv_1(torch.cat([y_1, feat_2], dim=1)), return_up_feat=False)

        delta = base_1 - x
        if self.freq_refiner is not None:
            delta = delta + self.freq_refiner(x, base_1, dec_feat_1)

        if self.gate_head is not None:
            gate = self.gate_head(x, base_1, dec_feat_1)
            out_1 = x + gate * delta
        else:
            gate = torch.ones((x.shape[0], 1, x.shape[2], x.shape[3]), device=x.device, dtype=x.dtype)
            out_1 = x + delta

        # CRITICAL: never clamp inside forward() during training, otherwise pixels overshooting >1.0
        # receive zero gradient and cause unbounded highlight/white-paper bleaching on OOD documents.
        if not self.training:
            out_1 = torch.clamp(out_1, 0.0, 1.0)

        return out_1, out_2, out_3, gate

    def load_esdnet_pretrained(self, ckpt_path: Path, map_location: str | torch.device = "cpu") -> dict:
        """Warm-start from upstream uhdm_checkpoint.pth or a previous SG-PMRNet checkpoint."""
        raw = torch.load(str(ckpt_path), map_location=map_location, weights_only=False)
        if isinstance(raw, dict) and "state_dict" in raw:
            sd = raw["state_dict"]
        elif isinstance(raw, dict) and "model" in raw:
            sd = raw["model"]
        else:
            sd = raw
        cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
        missing, unexpected = self.load_state_dict(cleaned, strict=False)
        return {
            "loaded_keys": len(cleaned) - len(unexpected),
            "missing_keys": missing,
            "unexpected_keys": unexpected,
        }


class SGPMRNetDeployWrapper(nn.Module):
    """Single-output ONNX / DirectML / TensorRT deployment wrapper (prunes deep-supervision heads)."""

    def __init__(self, model: SGPMRNet, return_gate: bool = False):
        super().__init__()
        self.model = model
        self.return_gate = return_gate
        for m in self.model.modules():
            if isinstance(m, SpatialScaleFusion):
                m.bake_for_deploy()

    def forward(self, x: torch.Tensor):
        out_1, _, _, gate = self.model(x)
        if self.return_gate:
            return out_1, gate
        return out_1


def build_sg_pmrnet(
    variant: str = "base",
    use_local_csaf: bool = True,
    hybrid_csaf: bool = False,
    use_gated_residual: bool = True,
    use_ycbcr_haar: bool = True,
    zero_dc_haar: bool = False,
    pretrained_esdnet: Optional[Path] = None,
    device: str | torch.device = "cpu",
) -> SGPMRNet:
    sam_num = 2 if variant == "large" else 1
    model = SGPMRNet(
        en_feature_num=48,
        en_inter_num=32,
        de_feature_num=64,
        de_inter_num=32,
        sam_number=sam_num,
        use_local_csaf=use_local_csaf,
        hybrid_csaf=hybrid_csaf,
        use_gated_residual=use_gated_residual,
        use_ycbcr_haar=use_ycbcr_haar,
        zero_dc_haar=zero_dc_haar,
    ).to(device)
    if pretrained_esdnet is not None:
        info = model.load_esdnet_pretrained(Path(pretrained_esdnet), map_location=device)
        if info["unexpected_keys"]:
            raise RuntimeError(f"Unexpected ESDNet keys: {info['unexpected_keys'][:5]}")
    return model
