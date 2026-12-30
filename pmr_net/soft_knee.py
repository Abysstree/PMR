"""ONNX- & FP16-Native Thresholded C1 Soft-Knee Activation Limiter.

Strictly identity for |x| <= T, C1-smooth hyperbola bounded by (T + m) for |x| > T:
    x_safe = clamp(x, -16384.0, 16384.0)
    u = ReLU(|x_safe| - T)
    scale = (T + m * (u / (m + u))) / (T + u)
    y = x_safe * scale

Properties:
- |x| <= T   -> u = 0 -> scale = T / T = 1.0 (bit-exact identity in fp32, bf16, and fp16)
- |x| = T+   -> dy/dx = 1.0 (C1 continuous derivative, zero gradient kink)
- |x| -> inf -> x_safe = +/-16384.0 -> finite output strictly < (T + m), ZERO inf/inf=NaN in FP16!
- Uses ONLY Clip, Abs, Sub, Relu, Add, Mul, Div (zero Where/Sign/Tanh/Erf -> 100% DirectML native)
- Zero trainable parameters (register_buffer only) -> preserves optimizer parameter list 1:1
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_v7 import _LinearLKA


class ThresholdedSoftKnee(nn.Module):
    def __init__(self, t: float, m: float, max_input: float = 16384.0):
        super().__init__()
        if t <= 0.0 or m <= 0.0:
            raise ValueError(f"ThresholdedSoftKnee requires t > 0 and m > 0, got t={t}, m={m}")
        if t >= max_input:
            raise ValueError(f"Threshold t={t} must be < max_input={max_input}")
        self.max_input = float(max_input)
        self.register_buffer("t", torch.tensor(float(t), dtype=torch.float32))
        self.register_buffer("m", torch.tensor(float(m), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Clamp first so FP16 +/-inf (e.g. |x| > 65504) becomes finite +/-16384 instead of inf/inf=NaN
        x_safe = x.clamp(-self.max_input, self.max_input)
        t = self.t.to(dtype=x_safe.dtype)
        m = self.m.to(dtype=x_safe.dtype)
        u = F.relu(x_safe.abs() - t)
        scale = (t + m * (u / (m + u))) / (t + u)
        return x_safe * scale


def attach_soft_knee(
    model: nn.Module,
    q_out: dict[str, float],
    q_mul: dict[str, float],
    t_mult: float = 1.5,
    m_mult: float = 0.5,
    scope: str = "both",
    target: str = "lka",
) -> dict[str, int]:
    """Attach per-module ThresholdedSoftKnee buffers to _LinearLKA (target='lka') or LKA+SCA (target='all').

    Does NOT add any nn.Parameter, so existing optimizer state dicts match 1:1.
    """
    if target not in ("lka", "all"):
        raise ValueError(f"Unsupported soft-knee target={target!r}; expected 'lka' or 'all'")
    n_lka_out = 0
    n_lka_mul = 0
    n_sca_out = 0
    n_sca_mul = 0
    device = next(model.parameters()).device
    for nm, mod in model.named_modules():
        if not hasattr(mod, "sk_out"):
            continue
        is_lka = isinstance(mod, _LinearLKA)
        if target == "lka" and not is_lka:
            continue
        if nm in q_out:
            q_val = max(1e-3, float(q_out[nm]))
            mod.sk_out = ThresholdedSoftKnee(q_val * t_mult, q_val * m_mult).to(device)
            if is_lka:
                n_lka_out += 1
            else:
                n_sca_out += 1
        if scope == "both" and hasattr(mod, "sk_mul"):
            mul_key = f"{nm}.conv1" if f"{nm}.conv1" in q_mul else (f"{nm}.proj" if f"{nm}.proj" in q_mul else None)
            if mul_key is not None:
                qm_val = max(1e-3, float(q_mul[mul_key]))
                mod.sk_mul = ThresholdedSoftKnee(qm_val * t_mult, qm_val * m_mult).to(device)
                if is_lka:
                    n_lka_mul += 1
                else:
                    n_sca_mul += 1
    return {
        "n_out": n_lka_out + n_sca_out,
        "n_mul": n_lka_mul + n_sca_mul,
        "n_lka_out": n_lka_out,
        "n_lka_mul": n_lka_mul,
        "n_sca_out": n_sca_out,
        "n_sca_mul": n_sca_mul,
    }


def save_soft_knee_spec(
    path: Path,
    q_out: dict[str, float],
    q_mul: dict[str, float],
    t_mult: float,
    m_mult: float,
    scope: str = "both",
    target: str = "lka",
    meta: dict | None = None,
) -> dict:
    spec = {
        "target": target,
        "t_mult": float(t_mult),
        "m_mult": float(m_mult),
        "scope": scope,
        "q_out": {k: round(float(v), 6) for k, v in sorted(q_out.items())},
        "q_mul": {k: round(float(v), 6) for k, v in sorted(q_mul.items())},
        "meta": meta or {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return spec


def load_soft_knee_spec(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
