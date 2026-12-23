"""Composite physics-aware losses for SG-PMRNet.

Fixes two major defects identified in upstream UHDM loss_util.py:
1. Upstream VGGPerceptualLoss downscaled every 768x768 patch to 224x224 (3.4x blur),
   blinding perceptual supervision to 1-3px HUD text strokes, AND loaded 4 redundant VGG16 copies.
2. Upstream training had zero clean-image identity preservation or spatial moiré gating loss.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import VGG16_Weights, vgg16

from .model import FixedHaar2D


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    diff = pred - target
    return torch.sqrt(diff * diff + eps * eps).mean()


class NativeVGGPerceptualLoss(nn.Module):
    """Single-copy VGG16 perceptual loss evaluated at NATIVE crop resolution (no 224x224 downscale)."""

    def __init__(self, layer_indices: tuple[int, ...] = (3, 8, 15)):
        super().__init__()
        feats = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        max_idx = max(layer_indices) + 1
        self.backbone = nn.Sequential(*list(feats.children())[:max_idx]).eval()
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.layer_indices = set(layer_indices)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Run VGG in float32 for numerical stability under bf16 autocast
        with torch.amp.autocast(device_type=pred.device.type, enabled=False):
            p = (pred.float() - self.mean) / self.std
            t = (target.float() - self.mean) / self.std
            loss = pred.new_zeros((), dtype=torch.float32)
            for idx, layer in enumerate(self.backbone):
                p = layer(p)
                with torch.no_grad():
                    t = layer(t)
                if idx in self.layer_indices:
                    loss = loss + F.l1_loss(p, t)
            return loss / len(self.layer_indices)


class HaarLumaHighFreqLoss(nn.Module):
    """Preserves sharp 1-2px text strokes & edges by supervising luminance Haar LH/HL/HH subbands."""

    def __init__(self):
        super().__init__()
        self.haar = FixedHaar2D()
        self.register_buffer("y_w", torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        y_p = (pred * self.y_w.to(dtype=pred.dtype)).sum(dim=1, keepdim=True)
        y_t = (target * self.y_w.to(dtype=target.dtype)).sum(dim=1, keepdim=True)
        bp = self.haar.dwt(y_p)
        bt = self.haar.dwt(y_t)
        # Emphasize high-frequency bands (LH, HL, HH) 3x over LL
        loss_hf = charbonnier_loss(bp[:, 1:4], bt[:, 1:4])
        loss_ll = charbonnier_loss(bp[:, 0:1], bt[:, 0:1])
        return loss_hf + 0.25 * loss_ll


class SGPMRLoss(nn.Module):
    """Unified multi-scale reconstruction + Haar HF + Native VGG + Spatial Gate & Identity loss."""

    def __init__(
        self,
        w_charb: float = 1.0,
        w_haar: float = 0.20,
        w_vgg: float = 0.12,
        w_gate: float = 0.25,
        w_identity: float = 1.5,
        w_illum: float = 0.0,
        use_vgg: bool = True,
        vgg_layers: tuple[int, ...] = (3, 8, 15),
        multi_scale_vgg: bool = False,
    ):
        super().__init__()
        self.w_charb = w_charb
        self.w_haar = w_haar
        self.w_vgg = w_vgg
        self.w_gate = w_gate
        self.w_identity = w_identity
        self.w_illum = w_illum
        self.multi_scale_vgg = multi_scale_vgg
        self.haar_loss = HaarLumaHighFreqLoss()
        self.vgg_loss = NativeVGGPerceptualLoss(layer_indices=vgg_layers) if (use_vgg and w_vgg > 0) else None

    @staticmethod
    def _build_soft_gate_target(
        in_img: torch.Tensor,
        gt_img: torch.Tensor,
        gate_target_mask: torch.Tensor,
        is_clean: torch.Tensor,
    ) -> torch.Tensor:
        """Construct smooth soft gate supervision in [0, 1].

        - Clean samples (`is_clean == 1`): strictly 0 everywhere.
        - Moiré / CutMix samples: normalized smoothed |in - gt| energy masked by `gate_target_mask`.
        """
        with torch.no_grad():
            diff = (in_img - gt_img).abs().mean(dim=1, keepdim=True)
            # Smooth over local 15x15 neighborhood so gate forms clean spatial blobs, not noisy pixels
            smooth = F.avg_pool2d(F.pad(diff, (7, 7, 7, 7), mode="reflect"), kernel_size=15, stride=1)
            # Threshold: diff >= 0.06 (~15/255) maps smoothly toward 1.0; tiny noise maps near 0.0
            soft = torch.clamp((smooth - 0.006) / 0.055, 0.0, 1.0)
            soft = soft * gate_target_mask
            clean_mult = (1.0 - is_clean.view(-1, 1, 1, 1).to(dtype=soft.dtype))
            return soft * clean_mult

    def forward(
        self,
        out_1: torch.Tensor,
        out_2: torch.Tensor,
        out_3: torch.Tensor,
        gate: torch.Tensor,
        in_img: torch.Tensor,
        gt_img: torch.Tensor,
        gate_mask: torch.Tensor,
        is_clean: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        gt_2 = F.interpolate(gt_img, size=out_2.shape[-2:], mode="bilinear", align_corners=False)
        gt_3 = F.interpolate(gt_img, size=out_3.shape[-2:], mode="bilinear", align_corners=False)

        l_rec = (
            charbonnier_loss(out_1, gt_img)
            + 0.5 * charbonnier_loss(out_2, gt_2)
            + 0.25 * charbonnier_loss(out_3, gt_3)
        )
        l_haar = self.haar_loss(out_1, gt_img)
        if self.vgg_loss is not None:
            l_vgg = self.vgg_loss(out_1, gt_img)
            if self.multi_scale_vgg:
                l_vgg = l_vgg + 0.50 * self.vgg_loss(out_2, gt_2) + 0.25 * self.vgg_loss(out_3, gt_3)
        else:
            l_vgg = out_1.new_zeros(())

        # Spatial gate supervision + strict clean-image identity preservation
        soft_gate = self._build_soft_gate_target(in_img, gt_img, gate_mask, is_clean)
        l_gate = F.l1_loss(gate, soft_gate)

        # Extra identity penalty specifically on clean-image samples so clean PSNR stays >45 dB
        clean_mask = is_clean.view(-1, 1, 1, 1).to(dtype=out_1.dtype)
        clean_count = clean_mask.sum().clamp_min(1.0)
        l_id = ((out_1 - gt_img).abs() * clean_mask).mean(dim=(1, 2, 3)).sum() / clean_count
        l_clean_gate = (gate * clean_mask).mean(dim=(1, 2, 3)).sum() / clean_count

        # Ultra-low-frequency coarse illumination consistency (~128px blocks): forbids local text halos!
        if self.w_illum > 0.0:
            k = max(32, min(out_1.shape[-2], out_1.shape[-1]) // 6)
            l_illum = F.l1_loss(F.avg_pool2d(out_1, k, stride=k), F.avg_pool2d(gt_img, k, stride=k))
        else:
            l_illum = out_1.new_zeros(())

        total = (
            self.w_charb * l_rec
            + self.w_haar * l_haar
            + self.w_vgg * l_vgg
            + self.w_gate * (l_gate + l_clean_gate)
            + self.w_identity * l_id
            + self.w_illum * l_illum
        )
        stats = {
            "total": float(total.detach().item()),
            "rec": float(l_rec.detach().item()),
            "haar": float(l_haar.detach().item()),
            "vgg": float(l_vgg.detach().item()),
            "gate": float(l_gate.detach().item()),
            "id": float(l_id.detach().item()),
            "illum": float(l_illum.detach().item()),
        }
        return total, stats
