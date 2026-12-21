"""Zero-training physics-aware inference utilities for cross-device UHD demoiréing.

Implements three composable, physically motivated modules observed on real DSLR captures:
1. FFT dominant grid period estimation & scale-adaptive routing (Nyquist-guided scaling
   for ultra-close physical LCD grids outside UHDM's phone-distance training distribution).
2. Ultra-low-frequency ISP tone/white-balance anchoring (decoupling local moiré removal
   from cross-camera exposure and color-style shifts).
3. Local patch-wise 2D STFT spectral-peak gating on luminance residuals (removing periodic
   and perspective-chirped moiré harmonics while preserving broadband aperiodic details
   such as pinpoint stars and fine typography).
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def rgb_to_ycbcr(arr):
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    return y, cb, cr


def ycbcr_to_rgb(y, cb, cr):
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)


@torch.inference_mode()
def _blur_batch_2d(tensor_bchw, sigma):
    """Fast separable Gaussian blur on tensor [B, C, H, W]."""
    h, w = tensor_bchw.shape[-2:]
    scale = 1
    while sigma / scale > 12.0 and min(h, w) // (scale * 2) >= 32:
        scale *= 2
    if scale > 1:
        x = F.interpolate(tensor_bchw, size=(h // scale, w // scale), mode="bilinear", align_corners=False)
        sig = sigma / scale
    else:
        x = tensor_bchw
        sig = sigma

    rad = max(3, int(round(3.0 * sig)))
    rad = min(rad, max(1, min(x.shape[-2], x.shape[-1]) - 1))
    xs = torch.arange(-rad, rad + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-0.5 * (xs / sig) ** 2)
    k = k / k.sum()
    c = x.shape[1]
    kx = k.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    ky = k.view(1, 1, -1, 1).expand(c, 1, -1, 1)

    out = F.pad(x, (rad, rad, 0, 0), mode="reflect")
    out = F.conv2d(out, kx, groups=c)
    out = F.pad(out, (0, 0, rad, rad), mode="reflect")
    out = F.conv2d(out, ky, groups=c)
    if scale > 1:
        out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
    return out


@torch.inference_mode()
def estimate_grid_scale(pil_image, device, target_period_px=2.8, trigger_period_px=4.5, min_prominence=2.0):
    """Estimate dominant periodic LCD grid spacing via 2D FFT and suggest an inference scale."""
    arr = np.asarray(pil_image, dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    side = min(1024, h, w)
    if side < 128:
        return {"scale": 1.0, "period_px": None, "prominence": 0.0, "triggered": False}

    y0, x0 = (h - side) // 2, (w - side) // 2
    patch = torch.from_numpy(arr[y0 : y0 + side, x0 : x0 + side].mean(axis=2)).to(device)
    patch = patch - patch.mean()
    win_1d = torch.hann_window(side, periodic=True, device=device)
    win = torch.outer(win_1d, win_1d)

    spec = torch.abs(torch.fft.fftshift(torch.fft.fft2(patch * win)))
    log_spec = torch.log1p(spec)
    bg = _blur_batch_2d(log_spec[None, None], sigma=7.0)[0, 0]

    cy, cx = side // 2, side // 2
    yy = torch.arange(side, device=device, dtype=torch.float32) - cy
    xx = torch.arange(side, device=device, dtype=torch.float32) - cx
    rr = torch.sqrt(yy[:, None] ** 2 + xx[None, :] ** 2)
    mask = (rr >= 25.0) & (rr <= side * 0.45)

    prominence = (log_spec - bg) * mask
    flat_idx = int(torch.argmax(prominence).item())
    py, px = divmod(flat_idx, side)
    peak_prom = float(prominence[py, px].item())
    freq_r = float(np.hypot(py - cy, px - cx))
    period_px = side / max(freq_r, 1e-6)

    triggered = (period_px >= trigger_period_px) and (peak_prom >= min_prominence)
    scale = float(np.clip(target_period_px / period_px, 0.25, 1.0)) if triggered else 1.0
    return {
        "scale": round(scale, 3),
        "period_px": round(period_px, 2),
        "prominence": round(peak_prom, 2),
        "triggered": triggered,
    }


@torch.inference_mode()
def apply_isp_tone_anchor(arr_in, arr_esd, device, strength=1.0, sigma=200.0):
    """Anchor ultra-low-frequency exposure and white-balance envelope back to input camera ISP."""
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0.0:
        return arr_esd
    h, w = arr_in.shape[:2]
    eff_sigma = min(float(sigma), max(12.0, min(h, w) * 0.08))
    t_in = torch.from_numpy(arr_in).permute(2, 0, 1)[None].to(device)
    t_esd = torch.from_numpy(arr_esd).permute(2, 0, 1)[None].to(device)
    low_in = _blur_batch_2d(t_in, sigma=eff_sigma)
    low_esd = _blur_batch_2d(t_esd, sigma=eff_sigma)
    anchored = torch.clamp(t_esd + strength * (low_in - low_esd), 0.0, 1.0)
    return anchored[0].permute(1, 2, 0).cpu().numpy()


@torch.inference_mode()
def apply_local_stft_gate(arr_in, arr_esd, device, patch=256, stride=128, peak_z=1.7, low_cutoff=0.08):
    """Apply 2D overlapping Hann-windowed STFT spectral-peak gating on luminance residual."""
    y_in, _, _ = rgb_to_ycbcr(arr_in)
    y_esd, cb_esd, cr_esd = rgb_to_ycbcr(arr_esd)
    delta_y = torch.from_numpy(y_in - y_esd).float().to(device)
    h, w = delta_y.shape

    patch = min(patch, max(64, (min(h, w) // 2) * 2))
    stride = max(32, patch // 2)
    pad_h = (stride - (h - patch) % stride) % stride if h > patch else (patch - h)
    pad_w = (stride - (w - patch) % stride) % stride if w > patch else (patch - w)
    dy_pad = F.pad(delta_y[None, None], (0, pad_w, 0, pad_h), mode="reflect")[0, 0]
    hp, wp = dy_pad.shape

    patches = dy_pad.unfold(0, patch, stride).unfold(1, patch, stride)
    nh, nw = patches.shape[0], patches.shape[1]
    patches = patches.contiguous().view(-1, patch, patch)

    h1 = torch.hann_window(patch, periodic=True, device=device)
    win = torch.outer(h1, h1)
    swin = torch.sqrt(win + 1e-12)

    c = patch // 2
    yy = torch.arange(patch, device=device, dtype=torch.float32) - c
    xx = torch.arange(patch, device=device, dtype=torch.float32) - c
    rr = torch.sqrt((yy[:, None] / c) ** 2 + (xx[None, :] / c) ** 2)
    low_m = torch.exp(-0.5 * (rr / low_cutoff) ** 4)[None, :, :]
    hf_idx = rr > low_cutoff

    out_patches = torch.empty_like(patches)
    bs = 128
    for i in range(0, patches.shape[0], bs):
        blk = patches[i : i + bs] * swin[None]
        f_blk = torch.fft.fftshift(torch.fft.fft2(blk), dim=(-2, -1))
        mag = torch.log1p(torch.abs(f_blk))
        bg = _blur_batch_2d(mag[:, None], sigma=5.0)[:, 0]
        excess = mag - bg

        hf_vals = excess[:, hf_idx]
        med = torch.median(hf_vals, dim=1, keepdim=True).values[:, :, None]
        mad = torch.median(torch.abs(hf_vals - med[:, :, 0]), dim=1, keepdim=True).values[:, :, None] * 1.4826 + 1e-6
        z = (excess - med) / mad

        peak_m = torch.sigmoid((z - peak_z) * 2.5)
        keep = torch.clamp(torch.maximum(low_m, peak_m), 0.0, 1.0)
        keep = _blur_batch_2d(keep[:, None], sigma=1.5)[:, 0]

        filt_blk = torch.fft.ifft2(torch.fft.ifftshift(f_blk * keep, dim=(-2, -1))).real
        out_patches[i : i + bs] = filt_blk * swin[None]

    cols = out_patches.view(nh * nw, patch * patch).transpose(0, 1).unsqueeze(0)
    w_cols = win.view(1, patch * patch, 1).expand(1, patch * patch, nh * nw)
    rec = F.fold(cols, output_size=(hp, wp), kernel_size=patch, stride=stride)[0, 0]
    wsum = F.fold(w_cols, output_size=(hp, wp), kernel_size=patch, stride=stride)[0, 0]
    filt_full = (rec / torch.clamp(wsum, min=1e-6))[:h, :w].cpu().numpy()

    y_out = np.clip(y_in - filt_full, 0.0, 1.0)
    return ycbcr_to_rgb(y_out, cb_esd, cr_esd)


def resize_pil_by_scale(pil_image, scale):
    if scale >= 0.999:
        return pil_image
    sw = max(64, int(round(pil_image.width * scale)))
    sh = max(64, int(round(pil_image.height * scale)))
    return pil_image.resize((sw, sh), Image.Resampling.BOX)
