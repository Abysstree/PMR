"""15-Epoch Standardized Gate & Strict IEEE fp32 Audit Runner for PMRNet-v7.6, v8.3-A, and v8.3-B.

Implements the complete single-variable ablation chain:
  - Paper 1 (Pure-Spatial):       v7.5 -> v7.6  (ONLY adds Epoch-0 _BoundedLinearLKA(g=6.0); keeps strip_ks=(9,15,19,21))
  - Paper 2 (Spectral-Spatial):   v8.2 -> v8.3-A (ONLY adds Epoch-0 _BoundedLinearLKA(g=6.0))
                                       -> v8.3-B (ONLY restores lightweight H/4 COLALSANv3 spec_ch=8)

Modes:
  --preflight : Runs full hardware (FlopCounterMode MACs, cudnn.benchmark=True/False VRAM & latency,
                v7.6 cuDNN first-run spike attribution), FP16 ONNX export + extreme-input finite check,
                and 2-step torch.compile bf16 training smoke test (~2 min total, NO 15ep training).
  --arch v76|v83a|v83b|all : Runs locked 15ep standard gate (`seed=2026`, 33,750 steps, BS=2, 768px,
                no flip/rot, Adam 4e-4 -> 1e-5 Cosine, wd=0, EMA=0.998) followed by exact `exp31`
                strict IEEE fp32 (`TF32=False`, `autocast=False`, `_pad_official`) evaluation across
                UHDM Full-500 (Val50 + Unseen-450), official unseen FHDMi-2019 (2,019), LCDMoire-100,
                and Clean-ID-50, exporting per-image CSVs with `ending_max_abs / all_lka_max /
                raw_attn_max / all_sca_max`, 10,000-iter paired Bootstrap 95% CIs + Wilcoxon tests vs
                MZNet-M (15ep), v7.5, v8.1, v8.2 (and intra-ablation pairs), and leaderboard cards.
  --eval-only : Skip training and run strict IEEE fp32 eval & cross-model paired stats on saved ckpts.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import subprocess
import sys
import time
from pathlib import Path

import lpips
import numpy as np
import onnx
import torch
import torch.nn as nn
from PIL import Image
from scipy import stats
from torch.utils.flop_counter import FlopCounterMode

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from pmr_net.audit_rigorous_paper import (  # noqa: E402
    OUT_DIR as EXP31_AUDIT_DIR,
    _discover_fhdmi_official_test,
    _residual_band_metrics,
    _summarize_split,
)
from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.eval_lcdmoire import discover_lcdmoire_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr, _pad_official, _unpad_official  # noqa: E402
from pmr_net.gate15_card import save_card  # noqa: E402
from pmr_net.model_v7 import _BoundedLinearLKA, _LinearLKA, build_pmrnet_v75, build_pmrnet_v76  # noqa: E402
from pmr_net.model_v8 import COLALSANv3, build_pmrnet_v82, build_pmrnet_v83_spatial, build_pmrnet_v83a, build_pmrnet_v83b  # noqa: E402
from pmr_net.shootout_v7_15ep import OUT_DIR as GATE15_CKPT_DIR, OfficialMultiScaleVGG, train_15ep  # noqa: E402
from pmr_net.train_g4_sota import atomic_torch_save, seed_all  # noqa: E402
from pmr_net.verify_v73_v81 import count_conv_macs_4k  # noqa: E402

EXP_ROOT = Path("/mnt/d/abyss/Projects/PMoireR/experiments")
PREFLIGHT_OUT = EXP_ROOT / "exp35_v76_v83_preflight"
FORBIDDEN_OPS = {"Tanh", "Erf", "CumSum"}

ARCH_SPECS: dict[str, dict] = {
    "v75_repro": {
        "prefix": "pmrnet_v75_repro",
        "card_id": "pmrnet_v75_repro_15ep",
        "card_name": "PMRNet-v7.5 (Repro Unbounded-LKA Control)",
        "short_label": "PMRNet-v7.5-Repro",
        "exp_rel": "experiments/exp40_v75_repro_15ep",
        "cfg": {
            "enc_blk_nums": (2, 2, 4, 6),
            "dec_blk_nums": (6, 4, 2, 2),
            "strip_ks": (9, 15, 19, 21),  # Bit-identical to v7.6 except unbounded _LinearLKA
            "win_ks": (15, 15, 19, 23),
        },
        "builder": build_pmrnet_v75,
    },
    "v76": {
        "prefix": "pmrnet_v76",
        "card_id": "pmrnet_v76_15ep",
        "card_name": "PMRNet-v7.6 (Pure-Spatial Bounded-LKA g=6)",
        "short_label": "PMRNet-v7.6",
        "exp_rel": "experiments/exp35_v76_bounded_lka_15ep",
        "cfg": {
            "enc_blk_nums": (2, 2, 4, 6),
            "dec_blk_nums": (6, 4, 2, 2),
            "strip_ks": (9, 15, 19, 21),  # Strictly identical to v7.5!
            "win_ks": (15, 15, 19, 23),
            "bound_lka_g": 6.0,
        },
        "builder": build_pmrnet_v76,
    },
    "v76_g12": {
        "prefix": "pmrnet_v76_g12",
        "card_id": "pmrnet_v76_g12_15ep",
        "card_name": "PMRNet-v7.6-g12 (Pure-Spatial Bounded-LKA g=12)",
        "short_label": "PMRNet-v7.6-g12",
        "exp_rel": "experiments/exp42_v76_g12_15ep",
        "cfg": {
            "enc_blk_nums": (2, 2, 4, 6),
            "dec_blk_nums": (6, 4, 2, 2),
            "strip_ks": (9, 15, 19, 21),  # Bit-identical to v7.5-Repro & v7.6; ONLY g: 6 -> 12
            "win_ks": (15, 15, 19, 23),
            "bound_lka_g": 12.0,
        },
        "builder": build_pmrnet_v76,
    },
    "v83s": {
        "prefix": "pmrnet_v83s",
        "card_id": "pmrnet_v83s_15ep",
        "card_name": "PMRNet-v8.3-Spatial (0-COLA Control, Bounded-LKA g=6)",
        "short_label": "PMRNet-v8.3-Spatial",
        "exp_rel": "experiments/exp36_v83s_spatial_ctrl_15ep",
        "cfg": {
            "enc_blk_nums": (2, 2, 3, 6),
            "dec_blk_nums": (6, 3, 2, 2),
            "strip_ks": (9, 13, 17, 21),
            "win_ks": (15, 15, 19, 23),
            "spec_chs": (0, 0, 0, 0),
            "bot_spec_ch": 0,
            "bound_lka_g": 6.0,
        },
        "builder": build_pmrnet_v83_spatial,
    },
    "v83a": {
        "prefix": "pmrnet_v83a",
        "card_id": "pmrnet_v83a_15ep",
        "card_name": "PMRNet-v8.3-A (Macro-COLA Bounded-LKA g=6)",
        "short_label": "PMRNet-v8.3-A",
        "exp_rel": "experiments/exp37_v83a_bounded_lka_15ep",
        "cfg": {
            "enc_blk_nums": (2, 2, 3, 6),
            "dec_blk_nums": (6, 3, 2, 2),
            "strip_ks": (9, 13, 17, 21),
            "win_ks": (15, 15, 19, 23),
            "spec_chs": (0, 0, 14, 24),  # Strictly identical to v8.2!
            "bot_spec_ch": 32,
            "bound_lka_g": 6.0,
        },
        "builder": build_pmrnet_v83a,
    },
    "v83b": {
        "prefix": "pmrnet_v83b",
        "card_id": "pmrnet_v83b_15ep",
        "card_name": "PMRNet-v8.3-B (H/4+Macro-COLA Bounded-LKA g=6)",
        "short_label": "PMRNet-v8.3-B",
        "exp_rel": "experiments/exp38_v83b_h4cola_bounded_15ep",
        "cfg": {
            "enc_blk_nums": (2, 2, 3, 6),
            "dec_blk_nums": (6, 3, 2, 2),
            "strip_ks": (9, 13, 17, 21),
            "win_ks": (15, 15, 19, 23),
            "spec_chs": (0, 8, 14, 24),  # Strictly v8.3-A + H/4 COLALSANv3(spec_ch=8)
            "bot_spec_ch": 32,
            "bound_lka_g": 6.0,
        },
        "builder": build_pmrnet_v83b,
    },
}


def _build_model(arch_key: str) -> nn.Module:
    sp = ARCH_SPECS[arch_key]
    return sp["builder"](**sp["cfg"])


def _state_dict_sha256(model: nn.Module) -> str:
    """Compute deterministic SHA-256 fingerprint of a model's initial parameters & structural buffers.

    Excludes `_BoundedLinearLKA.bound_g_buf` so identical-seed weight parity checks between
    unbounded `_LinearLKA` (`v7.5-Repro`) and bounded `_BoundedLinearLKA` (`v7.6` / `v7.6-g12`)
    remain comparable to archived `init_weight_sha256` fingerprints.
    """
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(sd.keys()):
        if k.endswith(".bound_g_buf"):
            continue
        t = sd[k].detach().cpu().contiguous().numpy()
        h.update(k.encode("utf-8"))
        h.update(t.tobytes())
    return h.hexdigest()


def _psnr_mean_aligned(pred: torch.Tensor, gt: torch.Tensor) -> float:
    shift = (gt - pred).mean(dim=(2, 3), keepdim=True)
    aligned = (pred + shift).clamp(0.0, 1.0)
    return _official_psnr(aligned, gt)


class _ActivationProbe:
    """Zero-overhead inference hook tracking ending, LKA output, raw LKA attn (conv1), and SCA maxima."""

    def __init__(self, model: nn.Module):
        self.handles: list = []
        self.reset()
        for nm, mod in model.named_modules():
            if nm == "ending":
                self.handles.append(mod.register_forward_hook(self._make_hook("ending")))
            elif isinstance(mod, (_BoundedLinearLKA, _LinearLKA)):
                self.handles.append(mod.register_forward_hook(self._make_hook("lka")))
                self.handles.append(mod.conv1.register_forward_hook(self._make_hook("raw_attn")))
            elif nm.endswith(".sca") or nm.endswith(".lsca"):
                self.handles.append(mod.register_forward_hook(self._make_hook("sca")))

    def reset(self):
        self.max_vals = {"ending": 0.0, "lka": 0.0, "raw_attn": 0.0, "sca": 0.0}

    def _make_hook(self, key: str):
        def _hook(_mod, _inp, out):
            if isinstance(out, torch.Tensor):
                v = float(out.detach().abs().max().item())
                if v > self.max_vals[key]:
                    self.max_vals[key] = v
        return _hook

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


@torch.inference_mode()
def _diagnose_cudnn_spike(model: nn.Module, device: torch.device) -> list[dict]:
    """Read-only layer-by-layer VRAM delta probe on the very first cudnn.benchmark=True 4K pass."""
    torch.backends.cudnn.benchmark = True
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    events = []
    handles = []

    def _pre_hook(name):
        def _fn(_mod, _inp):
            torch.cuda.reset_peak_memory_stats()
            _mod._vram_base = torch.cuda.memory_allocated()
        return _fn

    def _post_hook(name):
        def _fn(_mod, _inp, _out):
            peak = torch.cuda.max_memory_allocated()
            base = getattr(_mod, "_vram_base", 0)
            delta_gb = (peak - base) / (1024**3)
            if peak / (1024**3) > 4.2 or delta_gb > 1.0:
                events.append(
                    {
                        "layer": name,
                        "type": _mod.__class__.__name__,
                        "peak_GB": round(peak / (1024**3), 3),
                        "delta_GB": round(delta_gb, 3),
                    }
                )
        return _fn

    for nm, mod in model.named_modules():
        if len(list(mod.children())) == 0:  # leaf ops only
            handles.append(mod.register_forward_pre_hook(_pre_hook(nm)))
            handles.append(mod.register_forward_hook(_post_hook(nm)))

    x4k = torch.randn(1, 3, 2176, 3840, device=device)
    _ = model(x4k)
    torch.cuda.synchronize()
    for h in handles:
        h.remove()
    del x4k
    torch.cuda.empty_cache()
    events.sort(key=lambda d: d["peak_GB"], reverse=True)
    return events[:8]


@torch.inference_mode()
def _bench_4k_worker(arch_key: str, bench_flag: bool, n_warmup: int = 3, n_runs: int = 20) -> dict:
    """Isolated-subprocess 4K IEEE fp32 latency & cold/steady VRAM measurement (zero cache/leak contamination)."""
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = bench_flag

    m = _build_model(arch_key).to(device).eval()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    x4k = torch.randn(1, 3, 2176, 3840, device=device)
    for _ in range(n_warmup):
        _ = m(x4k)
    torch.cuda.synchronize()
    vram_pre_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    vram_pre_res_gb = round(torch.cuda.max_memory_reserved() / (1024**3), 3)

    torch.cuda.reset_peak_memory_stats()
    times_ms = []
    for _ in range(n_runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = m(x4k)
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    vram_steady_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    vram_steady_res_gb = round(torch.cuda.max_memory_reserved() / (1024**3), 3)
    return {
        "median_ms": round(float(np.median(times_ms)), 1),
        "mean_ms": round(float(np.mean(times_ms)), 1),
        "p10_ms": round(float(np.percentile(times_ms, 10)), 1),
        "p90_ms": round(float(np.percentile(times_ms, 90)), 1),
        "vram_pre_warmup_GB": vram_pre_gb,
        "vram_pre_reserved_GB": vram_pre_res_gb,
        "vram_steady_GB": vram_steady_gb,
        "vram_steady_reserved_GB": vram_steady_res_gb,
    }


@torch.inference_mode()
def _profile_single_model(arch_key: str, device: torch.device, n_warmup: int = 3, n_runs: int = 10, save_onnx_dir: Path | None = None) -> dict:
    sp = ARCH_SPECS[arch_key]

    # Measure 4K bench=True and bench=False in completely ISOLATED fresh subprocesses
    # so process-global cuDNN benchmark caches and prior training tensors NEVER contaminate VRAM/latency.
    torch.cuda.empty_cache()
    modes = {}
    py = sys.executable
    for bench_flag in (True, False):
        raw = subprocess.check_output(
            [
                py,
                "-m",
                "pmr_net.shootout_v76_v83_15ep",
                "--hw-worker",
                arch_key,
                "--hw-bench",
                "1" if bench_flag else "0",
                "--hw-warmup",
                str(n_warmup),
                "--hw-runs",
                str(n_runs),
            ],
            cwd=str(REPO_ROOT),
            text=True,
        )
        jline = [ln for ln in raw.strip().splitlines() if ln.strip().startswith("{")][-1]
        modes[f"cudnn_bench_{bench_flag}"] = json.loads(jline)

    m = _build_model(arch_key).to(device).eval()

    params_exact = sum(p.numel() for p in m.parameters())
    params_m = round(params_exact / 1e6, 3)
    n_bounded_lka = sum(1 for mod in m.modules() if isinstance(mod, _BoundedLinearLKA))
    n_unbounded_lka = sum(1 for mod in m.modules() if isinstance(mod, _LinearLKA))
    n_cola = sum(1 for mod in m.modules() if isinstance(mod, COLALSANv3))

    # Exact conv/matmul MACs via FlopCounterMode (1088x1920 x4 = 2176x3840) + Conv+COLA hook breakdown
    conv_t, conv_cola_t = count_conv_macs_4k(m)
    x_half = torch.randn(1, 3, 1088, 1920, device=device)
    with FlopCounterMode(display=False) as fc:
        _ = m(x_half)
    total_macs_4k_t = round((fc.get_total_flops() / 2.0) * 4.0 / 1e12, 4)
    del x_half
    torch.cuda.empty_cache()

    # Optional cuDNN first-run spike localization for v76 (run AFTER isolated benchmarks)
    spike_layers = _diagnose_cudnn_spike(m, device) if arch_key == "v76" else []

    # FP16 extreme-input stability stress test directly on LKA & full model
    m_half = m.half().eval()
    if n_bounded_lka > 0:
        lka_mod = next(mod for mod in m_half.modules() if isinstance(mod, _BoundedLinearLKA))
        x_ext = torch.randn(1, lka_mod.conv0.in_channels, 32, 32, device=device, dtype=torch.float16) * 200.0
        y_lka_ext = lka_mod(x_ext)
        lka_fp16_finite = bool(torch.isfinite(y_lka_ext).all().item())
        # Also check raw extreme attn -> bound directly
        attn_extreme = torch.tensor([-1e4, -256.0, -6.0, -1.0, 0.0, 1.0, 6.0, 256.0, 1e4], device=device, dtype=torch.float16)
        a = attn_extreme.clamp(-256.0, 256.0)
        s = a * lka_mod._inv_g
        ab = a / torch.sqrt(1.0 + s * s)
        attn_bound_finite = bool(torch.isfinite(ab).all().item())
        attn_bound_max = round(float(ab.abs().max().item()), 4)
        del x_ext, y_lka_ext
    else:
        lka_mod = next(mod for mod in m_half.modules() if isinstance(mod, _LinearLKA))
        x_ext = torch.randn(1, lka_mod.conv0.in_channels, 32, 32, device=device, dtype=torch.float16) * 20.0
        y_lka_ext = lka_mod(x_ext)
        lka_fp16_finite = bool(torch.isfinite(y_lka_ext).all().item())
        attn_bound_finite = True
        attn_bound_max = None
        del x_ext, y_lka_ext

    x_full_ext = torch.randn(1, 3, 256, 256, device=device, dtype=torch.float16) * 25.0
    y_full_ext = m_half(x_full_ext)[0]
    full_fp16_finite = bool(torch.isfinite(y_full_ext).all().item())
    del x_full_ext, y_full_ext

    # FP16 ONNX export & op verification
    class _Wrap(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            return self.net(x)[0]

    buf = io.BytesIO()
    m_cpu_fp16 = m_half.cpu().eval()
    torch.onnx.export(
        _Wrap(m_cpu_fp16),
        torch.randn(1, 3, 256, 256, dtype=torch.float16),
        buf,
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "h", 3: "w"}},
        dynamo=False,
    )
    onnx_bytes = buf.getvalue()
    if save_onnx_dir is not None:
        save_onnx_dir.mkdir(parents=True, exist_ok=True)
        (save_onnx_dir / f"{sp['prefix']}_preflight_fp16.onnx").write_bytes(onnx_bytes)

    om = onnx.load_from_string(onnx_bytes)
    ops_set = sorted({n.op_type for n in om.graph.node})
    forbidden = sorted(FORBIDDEN_OPS & set(ops_set))
    mb = round(len(onnx_bytes) / (1024 * 1024), 2)
    del m, m_half, m_cpu_fp16
    torch.cuda.empty_cache()

    return {
        "arch": arch_key,
        "label": sp["short_label"],
        "params_exact": params_exact,
        "params_M": params_m,
        "n_bounded_lka": n_bounded_lka,
        "n_unbounded_lka": n_unbounded_lka,
        "n_cola_v3": n_cola,
        "flop_counter_macs_4k_T": total_macs_4k_t,
        "conv_hook_macs_4k_T": conv_t,
        "conv_plus_cola_macs_4k_T": conv_cola_t,
        **modes,
        "onnx_fp16": {
            "size_MB": mb,
            "n_unique_ops": len(ops_set),
            "forbidden_ops": forbidden,
            "has_sqrt_div_clip": all(op in ops_set for op in ("Clip", "Sqrt", "Div")),
        },
        "fp16_stress": {
            "lka_ext_finite": lka_fp16_finite,
            "attn_bound_finite": attn_bound_finite,
            "attn_bound_max_abs": attn_bound_max,
            "full_ext_finite": full_fp16_finite,
        },
        "v76_cudnn_spike_layers": spike_layers,
    }


def _train_smoke_2steps(arch_key: str, device: torch.device) -> dict:
    """Verify 2-step torch.compile bf16 forward + OfficialMultiScaleVGG backward + grad norm + step."""
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    m = _build_model(arch_key).to(device).train()
    opt = torch.optim.Adam(m.parameters(), lr=4e-4, betas=(0.9, 0.9), weight_decay=0.0)
    loss_fn = OfficialMultiScaleVGG(lam=1.0, lam_p=1.0).to(device)
    cm = torch.compile(m)

    losses = []
    gnorms = []
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for step_i in range(3):  # step 0 compiles, steps 1..2 measure steady train step time
        x_in = torch.rand(2, 3, 768, 768, device=device)
        x_gt = torch.rand(2, 3, 768, 768, device=device)
        opt.zero_grad(set_to_none=True)
        t_s = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o1, o2, o3 = cm(x_in)
            loss, _, _ = loss_fn(o1, o2, o3, x_gt)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0).item())
        opt.step()
        torch.cuda.synchronize()
        if step_i >= 1:
            losses.append(round(float(loss.item()), 5))
            gnorms.append(round(gn, 4))
            step_ms = (time.perf_counter() - t_s) * 1000.0
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    # Verify non-zero grad reached LKA conv1 weights
    lka_grads = [
        float(mod.conv1.weight.grad.abs().max().item())
        for mod in m.modules()
        if isinstance(mod, (_BoundedLinearLKA, _LinearLKA)) and mod.conv1.weight.grad is not None
    ]
    del m, cm, opt, loss_fn
    torch.cuda.empty_cache()
    return {
        "compile_ok": True,
        "losses": losses,
        "grad_norms": gnorms,
        "all_finite": all(np.isfinite(losses)) and all(np.isfinite(gnorms)),
        "n_lka_with_nonzero_grad": sum(1 for g in lka_grads if g > 0.0),
        "steady_step_ms": round(step_ms, 1),
        "est_15ep_hours": round(step_ms * 33750.0 / 3600000.0, 2),
        "train_peak_vram_GB": peak_gb,
        "smoke_wall_s": round(time.perf_counter() - t0, 1),
    }


def run_preflight(arches: list[str], device: torch.device, save_onnx_dir: Path | None = None):
    PREFLIGHT_OUT.mkdir(parents=True, exist_ok=True)
    # Strict single-variable param count parity check vs baseline v7.5 and v8.2
    p_v75 = sum(p.numel() for p in build_pmrnet_v75().parameters())
    p_v82 = sum(p.numel() for p in build_pmrnet_v82().parameters())

    out_p = PREFLIGHT_OUT / "preflight_summary.json"
    if out_p.is_file():
        report = json.loads(out_p.read_text(encoding="utf-8"))
        report.setdefault("baseline_params_exact", {})["v75"] = p_v75
        report["baseline_params_exact"]["v82"] = p_v82
        report.setdefault("models", {})
    else:
        report = {
            "baseline_params_exact": {"v75": p_v75, "v82": p_v82},
            "models": {},
        }
    print("\n================ PREFLIGHT: v7.6 / v8.3-Spatial / v8.3-A / v8.3-B ================", flush=True)
    for k in arches:
        print(f"\n--- Preflighting {ARCH_SPECS[k]['short_label']} ({k}) ---", flush=True)
        # Strict IEEE fp32 for hardware profiling
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        hw = _profile_single_model(k, device, n_warmup=3, n_runs=10, save_onnx_dir=save_onnx_dir)
        if k == "v75_repro":
            assert hw["params_exact"] == p_v75, f"v75_repro params {hw['params_exact']} != v75 {p_v75}"
            assert hw["n_bounded_lka"] == 0 and hw["n_unbounded_lka"] == 29 and hw["n_cola_v3"] == 0
        elif k in ("v76", "v76_g12"):
            assert hw["params_exact"] == p_v75, f"{k} params {hw['params_exact']} != v75 {p_v75}"
            assert hw["n_bounded_lka"] == 29 and hw["n_unbounded_lka"] == 0 and hw["n_cola_v3"] == 0
        elif k == "v83s":
            assert hw["params_exact"] < p_v82, f"v83s params {hw['params_exact']} should be < v82 {p_v82}"
            assert hw["n_bounded_lka"] == 27 and hw["n_unbounded_lka"] == 0 and hw["n_cola_v3"] == 0
        elif k == "v83a":
            assert hw["params_exact"] == p_v82, f"v83a params {hw['params_exact']} != v82 {p_v82}"
            assert hw["n_bounded_lka"] == 27 and hw["n_unbounded_lka"] == 0 and hw["n_cola_v3"] == 5
        elif k == "v83b":
            assert hw["n_bounded_lka"] == 27 and hw["n_unbounded_lka"] == 0 and hw["n_cola_v3"] == 7
        assert not hw["onnx_fp16"]["forbidden_ops"], f"Forbidden ONNX ops: {hw['onnx_fp16']['forbidden_ops']}"
        assert hw["fp16_stress"]["lka_ext_finite"] and hw["fp16_stress"]["attn_bound_finite"] and hw["fp16_stress"]["full_ext_finite"], f"FP16 stress failed: {hw['fp16_stress']}"
        if hw["n_bounded_lka"] > 0:
            expected_g = float(ARCH_SPECS[k]["cfg"].get("bound_lka_g", 6.0))
            amax = hw["fp16_stress"]["attn_bound_max_abs"]
            assert expected_g * 0.99 <= amax <= expected_g + 1e-4, (
                f"Bounded-LKA saturation mismatch for {k}: got {amax:.4f}, expected ~{expected_g:.4f}"
            )

        smoke = _train_smoke_2steps(k, device)
        assert smoke["all_finite"] and smoke["n_lka_with_nonzero_grad"] == (hw["n_bounded_lka"] + hw["n_unbounded_lka"])

        report["models"][k] = {"hardware": hw, "train_smoke": smoke}
        b_on = hw["cudnn_bench_True"]
        b_off = hw["cudnn_bench_False"]
        print(
            f"  [PASS] {hw['label']:14s} | {hw['params_M']:.3f}M ({hw['params_exact']:,}) | "
            f"BoundedLKA={hw['n_bounded_lka']} COLAv3={hw['n_cola_v3']} | "
            f"MACs={hw['flop_counter_macs_4k_T']:.4f}T | "
            f"bench=T: {b_on['median_ms']}ms (pre={b_on['vram_pre_warmup_GB']}G, steady={b_on['vram_steady_GB']}G) | "
            f"bench=F: {b_off['median_ms']}ms (steady={b_off['vram_steady_GB']}G) | "
            f"ONNX={hw['onnx_fp16']['size_MB']}MB ({hw['onnx_fp16']['n_unique_ops']} ops, 0 forbidden) | "
            f"Train={smoke['steady_step_ms']}ms/step (~{smoke['est_15ep_hours']}h/15ep, {smoke['train_peak_vram_GB']}G)",
            flush=True,
        )
        if hw["v76_cudnn_spike_layers"]:
            print(f"  [v7.6 cuDNN first-run top VRAM layers]: {hw['v76_cudnn_spike_layers'][:4]}", flush=True)

    out_p = PREFLIGHT_OUT / "preflight_summary.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[ALL PREFLIGHT CHECKS PASSED] Saved to {out_p}", flush=True)


@torch.inference_mode()
def _run_official_fp32_with_probe(model: nn.Module, x: torch.Tensor, probe: _ActivationProbe) -> tuple[torch.Tensor, dict]:
    probe.reset()
    xp, pad = _pad_official(x, mult=32)
    with torch.amp.autocast("cuda", enabled=False):
        out = model(xp)[0]
    y = _unpad_official(out.float(), pad).clamp(0.0, 1.0)
    return y, dict(probe.max_vals)


@torch.inference_mode()
def _eval_dataset_strict_fp32(
    model: nn.Module,
    pairs: list[tuple[Path, Path]],
    ds_name: str,
    device: torch.device,
    ssim_fn: OfficialUHDMSSIM,
    lpips_fn,
    csv_path: Path,
    val50_names: set[str] | None = None,
    with_bands: bool = False,
) -> list[dict]:
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if len(rows) == len(pairs) and "all_lka_max" in rows[0]:
            print(f"  [Cached {ds_name}] Loaded {csv_path.name} ({len(rows)} images)", flush=True)
            parsed = []
            for r in rows:
                d = {"image": r["image"]}
                for k, v in r.items():
                    if k == "image":
                        continue
                    d[k] = (v == "1") if k == "is_val50" else float(v)
                parsed.append(d)
            return parsed

    probe = _ActivationProbe(model)
    rows = []
    t0 = time.perf_counter()
    print(f"  [Strict IEEE fp32 {ds_name} (N={len(pairs)})] Evaluating...", flush=True)
    for i, (mp, gp) in enumerate(pairs, 1):
        with Image.open(mp) as im:
            x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        with Image.open(gp) as im:
            g = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        y, act = _run_official_fp32_with_probe(model, x, probe)
        row = {"image": mp.name}
        if val50_names is not None:
            row["is_val50"] = mp.name in val50_names
        row.update(
            {
                "psnr": round(_official_psnr(y, g), 5),
                "psnr_mean_aligned": round(_psnr_mean_aligned(y, g), 5),
                "ssim": round(float(ssim_fn(y, g).item()), 5),
                "lpips": round(float(lpips_fn.forward(y, g, normalize=True).item()), 5),
                "ending_max_abs": round(act["ending"], 4),
                "all_lka_max": round(act["lka"], 3),
                "raw_attn_max": round(act["raw_attn"], 3),
                "all_sca_max": round(act["sca"], 3),
            }
        )
        if with_bands:
            row.update(_residual_band_metrics(y, g))
        rows.append(row)
        if i % 200 == 0 or i == len(pairs):
            print(
                f"    {i:4d}/{len(pairs)} | PSNR={np.mean([r['psnr'] for r in rows]):.3f} "
                f"SSIM={np.mean([r['ssim'] for r in rows]):.4f} LPIPS={np.mean([r['lpips'] for r in rows]):.4f} | "
                f"max_end={max(r['ending_max_abs'] for r in rows):.2f} max_lka={max(r['all_lka_max'] for r in rows):.1f} "
                f"({time.perf_counter() - t0:.0f}s)",
                flush=True,
            )
    probe.close()

    fieldnames = list(rows[0].keys())
    tmp = csv_path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            rr = dict(r)
            if "is_val50" in rr:
                rr["is_val50"] = 1 if rr["is_val50"] else 0
            w.writerow(rr)
    tmp.replace(csv_path)
    return rows


def _load_csv_by_image(csv_path: Path) -> dict[str, dict]:
    out = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = {"image": r["image"]}
            for k, v in r.items():
                if k == "image":
                    continue
                d[k] = (v == "1") if k == "is_val50" else float(v)
            out[r["image"]] = d
    return out


def _paired_stats_by_image(map_a: dict[str, dict], map_b: dict[str, dict], metrics: list[tuple[str, bool]], key_filter=None) -> dict:
    keys = sorted(set(map_a) & set(map_b))
    if key_filter is not None:
        keys = [k for k in keys if key_filter(map_a[k])]
    rng = np.random.default_rng(2026)
    res = {"n": len(keys)}
    for m, higher_better in metrics:
        if m not in map_a[keys[0]] or m not in map_b[keys[0]]:
            continue
        a = np.array([map_a[k][m] for k in keys], dtype=np.float64)
        b = np.array([map_b[k][m] for k in keys], dtype=np.float64)
        diff = a - b
        idx = rng.integers(0, len(diff), size=(10000, len(diff)))
        boot_means = diff[idx].mean(axis=1)
        ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
        try:
            _, p_wilc = stats.wilcoxon(diff, alternative="two-sided")
        except ValueError:
            p_wilc = 1.0
        wins = int((diff > 0).sum()) if higher_better else int((diff < 0).sum())
        losses = int((diff < 0).sum()) if higher_better else int((diff > 0).sum())
        res[m] = {
            "a_mean": round(float(a.mean()), 4),
            "b_mean": round(float(b.mean()), 4),
            "mean_diff": round(float(diff.mean()), 4),
            "median_diff": round(float(np.median(diff)), 4),
            "boot95_ci": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
            "wilcoxon_p": float(f"{p_wilc:.3e}"),
            "wins": wins,
            "losses": losses,
            "significant_95": bool((ci_lo > 0) if higher_better else (ci_hi < 0)),
        }
    return res


def _summarize_activation(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "psnr": round(float(np.mean([r["psnr"] for r in rows])), 4),
        "psnr_mean_aligned": round(float(np.mean([r["psnr_mean_aligned"] for r in rows])), 4),
        "ssim": round(float(np.mean([r["ssim"] for r in rows])), 4),
        "lpips": round(float(np.mean([r["lpips"] for r in rows])), 4),
        "n_ending_gt1p4": sum(1 for r in rows if r["ending_max_abs"] > 1.4),
        "n_ending_gt2p5": sum(1 for r in rows if r["ending_max_abs"] > 2.5),
        "max_ending_abs": round(max(r["ending_max_abs"] for r in rows), 3),
        "max_lka_abs": round(max(r["all_lka_max"] for r in rows), 2),
        "p99_lka_abs": round(float(np.percentile([r["all_lka_max"] for r in rows], 99)), 2),
        "max_raw_attn_abs": round(max(r["raw_attn_max"] for r in rows), 2),
        "max_sca_abs": round(max(r["all_sca_max"] for r in rows), 2),
    }


def evaluate_arch_strict(arch_key: str, device: torch.device, seed_suffix: str = "") -> dict:
    sp = ARCH_SPECS[arch_key]
    run_prefix = f"{sp['prefix']}{seed_suffix}"
    run_card_id = f"{sp['prefix']}{seed_suffix}_15ep"
    ckpt_p = GATE15_CKPT_DIR / f"{run_prefix}_15ep.pth"
    mirror_dir = Path("/mnt/d/abyss/Projects/PMoireR") / f"{sp['exp_rel']}{seed_suffix}"
    mirror_dir.mkdir(parents=True, exist_ok=True)

    # Strict IEEE fp32 (exact exp31 protocol!)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    hw_info = _profile_single_model(arch_key, device, n_warmup=3, n_runs=20)
    ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    repro_meta = ck.get("repro_meta", {})
    m = _build_model(arch_key).to(device).eval()
    m.load_state_dict(ck["ema"])

    ssim_fn = OfficialUHDMSSIM().to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    all_val = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))
    val50_pairs = all_val[::10][:50]
    val50_names = {mp.name for mp, _ in val50_pairs}
    fhdmi_pairs = _discover_fhdmi_official_test(Path("/home/abyss/datasets/fhdmi_data/official_test"))
    lcd_pairs = discover_lcdmoire_pairs(Path("/home/abyss/datasets/lcdmoire"))

    rows_uhdm = _eval_dataset_strict_fp32(
        m, all_val, "UHDM-500", device, ssim_fn, lpips_fn,
        mirror_dir / f"per_image_uhdm500_{run_card_id}.csv",
        val50_names=val50_names, with_bands=True,
    )
    rows_fhdmi = _eval_dataset_strict_fp32(
        m, fhdmi_pairs, "FHDMi-2019", device, ssim_fn, lpips_fn,
        mirror_dir / f"per_image_fhdmi_official_2019_{run_card_id}.csv",
    )
    rows_lcd = _eval_dataset_strict_fp32(
        m, lcd_pairs, "LCDMoire-100", device, ssim_fn, lpips_fn,
        mirror_dir / f"per_image_lcdmoire_val_100_{run_card_id}.csv",
    )

    # Clean-ID-50 strict IEEE fp32
    probe = _ActivationProbe(m)
    cid_psnrs = []
    with torch.inference_mode():
        for _, gp in val50_pairs:
            with Image.open(gp) as im:
                g = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            y, _ = _run_official_fp32_with_probe(m, g, probe)
            cid_psnrs.append(_official_psnr(y, g))
    probe.close()
    clean_id_50 = round(float(np.mean(cid_psnrs)), 3)

    # Paired Bootstrap/Wilcoxon vs exp31 anchors (MZNet-M, v7.5, v8.1, v8.2)
    map_uhdm = {r["image"]: r for r in rows_uhdm}
    map_fhdmi = {r["image"]: r for r in rows_fhdmi}
    map_lcd = {r["image"]: r for r in rows_lcd}

    anchors = [
        ("mznet_m_15ep_notlc", "per_image_mznet_m_15ep_notlc.csv", "per_image_fhdmi_official_2019_mznet_m_15ep_notlc.csv", "per_image_lcdmoire_val_100_mznet_m_15ep_notlc.csv"),
        ("mznet_m_15ep_tlc", "per_image_mznet_m_15ep_tlc.csv", "per_image_fhdmi_official_2019_mznet_m_15ep_tlc.csv", "per_image_lcdmoire_val_100_mznet_m_15ep_tlc.csv"),
        ("pmrnet_v75_15ep", "per_image_pmrnet_v75_15ep.csv", "per_image_fhdmi_official_2019_pmrnet_v75_15ep.csv", "per_image_lcdmoire_val_100_pmrnet_v75_15ep.csv"),
        ("pmrnet_v81_15ep", "per_image_pmrnet_v81_15ep.csv", "per_image_fhdmi_official_2019_pmrnet_v81_15ep.csv", "per_image_lcdmoire_val_100_pmrnet_v81_15ep.csv"),
        ("pmrnet_v82_15ep", "per_image_pmrnet_v82_15ep.csv", "per_image_fhdmi_official_2019_pmrnet_v82_15ep.csv", "per_image_lcdmoire_val_100_pmrnet_v82_15ep.csv"),
    ]
    # Also include same-RNG MZNet-M Repro (exp39) anchors when available
    exp39_dir = EXP_ROOT / "exp39_mznet_m_repro_15ep"
    for mode_tag in ("notlc", "tlc"):
        aid = f"mznet_m_repro_15ep_{mode_tag}"
        if (exp39_dir / f"per_image_uhdm500_{aid}.csv").is_file():
            anchors.append(
                (
                    aid,
                    str(exp39_dir / f"per_image_uhdm500_{aid}.csv"),
                    str(exp39_dir / f"per_image_fhdmi_official_2019_{aid}.csv"),
                    str(exp39_dir / f"per_image_lcdmoire_val_100_{aid}.csv"),
                )
            )
    # Also compare intra-ablation pairs (v75_repro, v76, v76_g12, v83s, v83a) whenever their CSVs already exist
    for prev_k in ("v75_repro", "v76", "v76_g12", "v83s", "v83a"):
        if prev_k == arch_key:
            continue
        psp = ARCH_SPECS[prev_k]
        p_id = f"{psp['prefix']}{seed_suffix}_15ep"
        p_dir = Path("/mnt/d/abyss/Projects/PMoireR") / f"{psp['exp_rel']}{seed_suffix}"
        if (p_dir / f"per_image_uhdm500_{p_id}.csv").is_file():
            anchors.append(
                (
                    p_id,
                    str(p_dir / f"per_image_uhdm500_{p_id}.csv"),
                    str(p_dir / f"per_image_fhdmi_official_2019_{p_id}.csv"),
                    str(p_dir / f"per_image_lcdmoire_val_100_{p_id}.csv"),
                )
            )

    paired = {}
    metrics_uhdm = [("psnr", True), ("psnr_mean_aligned", True), ("ssim", True), ("lpips", False), ("res_macro_12_100px_rms", False), ("dx_abs_err", False)]
    metrics_cross = [("psnr", True), ("psnr_mean_aligned", True), ("ssim", True), ("lpips", False)]
    for aid, f_u, f_f, f_l in anchors:
        pu = Path(f_u) if Path(f_u).is_absolute() else (EXP31_AUDIT_DIR / f_u)
        pf = Path(f_f) if Path(f_f).is_absolute() else (EXP31_AUDIT_DIR / f_f)
        pl = Path(f_l) if Path(f_l).is_absolute() else (EXP31_AUDIT_DIR / f_l)
        if not (pu.is_file() and pf.is_file() and pl.is_file()):
            continue
        bu, bf, bl = _load_csv_by_image(pu), _load_csv_by_image(pf), _load_csv_by_image(pl)
        paired[aid] = {
            "uhdm_full500": _paired_stats_by_image(map_uhdm, bu, metrics_uhdm),
            "uhdm_unseen450": _paired_stats_by_image(map_uhdm, bu, metrics_uhdm, key_filter=lambda r: not r["is_val50"]),
            "uhdm_val50": _paired_stats_by_image(map_uhdm, bu, metrics_uhdm, key_filter=lambda r: r["is_val50"]),
            "fhdmi_official_2019": _paired_stats_by_image(map_fhdmi, bf, metrics_cross),
            "lcdmoire_val_100": _paired_stats_by_image(map_lcd, bl, metrics_cross),
        }

    r_v50 = [r for r in rows_uhdm if r["is_val50"]]
    r_un450 = [r for r in rows_uhdm if not r["is_val50"]]
    report = {
        "protocol": "Exact IEEE fp32 (TF32=False, autocast=False) + Official ECCV22 Centered Mean Pad (_pad_official)",
        "card_id": run_card_id,
        "label": sp["short_label"],
        "model_cfg": sp["cfg"],
        "repro_meta": repro_meta,
        "hardware": hw_info,
        "uhdm_splits": {
            "full500": {**_summarize_split(rows_uhdm), **_summarize_activation(rows_uhdm)},
            "unseen450": {**_summarize_split(r_un450), **_summarize_activation(r_un450)},
            "val50": {**_summarize_split(r_v50), **_summarize_activation(r_v50)},
        },
        "fhdmi_official_2019": _summarize_activation(rows_fhdmi),
        "lcdmoire_val_100": _summarize_activation(rows_lcd),
        "clean_id_50_fp32": clean_id_50,
        "paired_bootstrap_wilcoxon": paired,
    }
    (mirror_dir / f"{arch_key}_15ep_strict_fp32_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Save standardized 15ep leaderboard card (only for default seed=2026 run to keep leaderboard clean)
    if not seed_suffix:
        ep_logs = ck.get("ep_logs", [])
        val50_bf16 = ep_logs[-1].get("eval") if (ep_logs and isinstance(ep_logs[-1], dict)) else None
        card = {
            "id": sp["card_id"],
            "name": sp["card_name"],
            "status": "completed",
            "exp_dir": sp["exp_rel"],
            "ckpt": f"outputs/shootout_v7_15ep/{run_prefix}_15ep.pth",
            "repro_meta": repro_meta,
            "hardware": {
                "params_M": hw_info["params_M"],
                "macs_4k_T": round(hw_info["flop_counter_macs_4k_T"], 3),
                "conv_plus_cola_macs_4k_T": round(hw_info["conv_plus_cola_macs_4k_T"], 3),
                "infer_4k_ms": hw_info["cudnn_bench_True"]["median_ms"],
                "infer_4k_bench_false_ms": hw_info["cudnn_bench_False"]["median_ms"],
                "vram_4k_GB": hw_info["cudnn_bench_True"]["vram_steady_GB"],
                "vram_pre_warmup_GB": hw_info["cudnn_bench_True"]["vram_pre_warmup_GB"],
                "vram_bench_false_GB": hw_info["cudnn_bench_False"]["vram_steady_GB"],
                "onnx_fp16": f"{hw_info['onnx_fp16']['size_MB']:.2f} MB ({hw_info['onnx_fp16']['n_unique_ops']} ops, 0 Tanh)",
            },
            # Keep val50_4k strictly consistent with legacy bf16 screening Val50 (from ep_logs[-1]["eval"])
            # and expose strict IEEE fp32 Val50 in its own dedicated field so protocols NEVER mix!
            "val50_4k": val50_bf16 if val50_bf16 is not None else {
                "psnr": report["uhdm_splits"]["val50"]["psnr"],
                "ssim": report["uhdm_splits"]["val50"]["ssim"],
                "lpips": report["uhdm_splits"]["val50"]["lpips"],
            },
            "val50_4k_ieee_fp32": {
                "psnr": report["uhdm_splits"]["val50"]["psnr"],
                "ssim": report["uhdm_splits"]["val50"]["ssim"],
                "lpips": report["uhdm_splits"]["val50"]["lpips"],
            },
            "uhdm_full500_ieee_fp32": report["uhdm_splits"]["full500"],
            "uhdm_unseen450_ieee_fp32": report["uhdm_splits"]["unseen450"],
            "fhdmi_official_2019_ieee_fp32": report["fhdmi_official_2019"],
            "lcdmoire_val_100_ieee_fp32": report["lcdmoire_val_100"],
            "clean_id_50": {sp["card_id"]: clean_id_50, "mznet_m_15ep_notlc": 24.597},
        }
        save_card(card)
    del m
    torch.cuda.empty_cache()
    print(f"\n[STRICT EVAL DONE: {sp['short_label']}] UHDM-500={report['uhdm_splits']['full500']['psnr']:.4f} "
          f"(Unseen={report['uhdm_splits']['unseen450']['psnr']:.4f}) | "
          f"FHDMi-2019={report['fhdmi_official_2019']['psnr']:.4f} | "
          f"LCD-100={report['lcdmoire_val_100']['psnr']:.4f} | Clean-ID={clean_id_50:.3f}", flush=True)
    return report


def reprofile_hw_isolated(arches: list[str], device: torch.device, n_runs: int = 20):
    """Re-run clean isolated-subprocess 4K IEEE fp32 HW profiling and patch saved preflight/report/card JSONs."""
    preflight_p = PREFLIGHT_OUT / "preflight_summary.json"
    pre_data = json.loads(preflight_p.read_text(encoding="utf-8")) if preflight_p.is_file() else {"models": {}}

    for k in arches:
        sp = ARCH_SPECS[k]
        hw = _profile_single_model(k, device, n_warmup=3, n_runs=n_runs)
        b_on = hw["cudnn_bench_True"]
        b_off = hw["cudnn_bench_False"]
        print(
            f"  [CLEAN HW {hw['label']:18s}] {hw['params_M']:.3f}M | MACs={hw['flop_counter_macs_4k_T']:.4f}T | "
            f"bench=T: {b_on['median_ms']:5.1f}ms (pre={b_on['vram_pre_warmup_GB']:.3f}G, steady={b_on['vram_steady_GB']:.3f}G, res={b_on['vram_steady_reserved_GB']:.3f}G) | "
            f"bench=F: {b_off['median_ms']:5.1f}ms (pre={b_off['vram_pre_warmup_GB']:.3f}G, steady={b_off['vram_steady_GB']:.3f}G)",
            flush=True,
        )
        # 1. Patch preflight_summary.json
        pre_data.setdefault("models", {}).setdefault(k, {})["hardware"] = hw
        # 2. Patch strict fp32 report JSON if present
        rep_p = Path("/mnt/d/abyss/Projects/PMoireR") / sp["exp_rel"] / f"{k}_15ep_strict_fp32_report.json"
        if rep_p.is_file():
            rep = json.loads(rep_p.read_text(encoding="utf-8"))
            rep["hardware"] = hw
            rep_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        # 3. Patch leaderboard card JSON (also fixing legacy bf16 Val50 vs strict fp32 Val50 separation!)
        ckpt_p = GATE15_CKPT_DIR / f"{sp['prefix']}_15ep.pth"
        card_p = Path("/mnt/d/abyss/Projects/PMoireR/experiments/gate_15ep_leaderboard/cards") / f"{sp['card_id']}.json"
        if card_p.is_file():
            card = json.loads(card_p.read_text(encoding="utf-8"))
            card["hardware"].update(
                {
                    "params_M": hw["params_M"],
                    "macs_4k_T": round(hw["flop_counter_macs_4k_T"], 3),
                    "conv_plus_cola_macs_4k_T": round(hw["conv_plus_cola_macs_4k_T"], 3),
                    "infer_4k_ms": b_on["median_ms"],
                    "infer_4k_bench_false_ms": b_off["median_ms"],
                    "vram_4k_GB": b_on["vram_steady_GB"],
                    "vram_pre_warmup_GB": b_on["vram_pre_warmup_GB"],
                    "vram_bench_false_GB": b_off["vram_steady_GB"],
                    "onnx_fp16": f"{hw['onnx_fp16']['size_MB']:.2f} MB ({hw['onnx_fp16']['n_unique_ops']} ops, 0 Tanh)",
                }
            )
            if rep_p.is_file():
                rep = json.loads(rep_p.read_text(encoding="utf-8"))
                card["val50_4k_ieee_fp32"] = {
                    "psnr": rep["uhdm_splits"]["val50"]["psnr"],
                    "ssim": rep["uhdm_splits"]["val50"]["ssim"],
                    "lpips": rep["uhdm_splits"]["val50"]["lpips"],
                }
            if ckpt_p.is_file():
                ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
                ep_logs = ck.get("ep_logs", [])
                if ep_logs and isinstance(ep_logs[-1], dict) and "eval" in ep_logs[-1]:
                    card["val50_4k"] = ep_logs[-1]["eval"]
            save_card(card)

    preflight_p.write_text(json.dumps(pre_data, indent=2), encoding="utf-8")
    print(f"Updated clean isolated HW -> {preflight_p}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--arch",
        type=str,
        default="all",
        help="Target arch(es): 'all' or comma-separated subset of {v76,v83s,v83a,v83b} (e.g. 'v76,v83s')",
    )
    ap.add_argument("--preflight", action="store_true", help="Run HW + FP16 ONNX + 2-step compile smoke only")
    ap.add_argument("--save-preflight-onnx", type=str, default=None, help="Optional dir to save preflight FP16 ONNX files")
    ap.add_argument("--eval-only", action="store_true", help="Skip 15ep training and run strict IEEE fp32 eval only")
    ap.add_argument("--reprofile-hw-only", action="store_true", help="Re-run clean isolated-subprocess HW profiling and update JSONs/cards")
    ap.add_argument("--hw-worker", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--hw-bench", type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument("--hw-warmup", type=int, default=3, help=argparse.SUPPRESS)
    ap.add_argument("--hw-runs", type=int, default=20, help=argparse.SUPPRESS)
    ap.add_argument("--resume", action="store_true", help="Resume from per-epoch lossless checkpoint if present")
    ap.add_argument("--max-hours", type=float, default=None, help="Gracefully pause after N hours")
    ap.add_argument("--seed", type=int, default=2026, help="Model initialization RNG seed (set BEFORE building model)")
    ap.add_argument("--data-seed", type=int, default=2026, help="Independent DataLoader shuffle & crop RNG seed")
    args = ap.parse_args()

    if args.hw_worker is not None:
        print(json.dumps(_bench_4k_worker(args.hw_worker, bool(args.hw_bench), args.hw_warmup, args.hw_runs)), flush=True)
        return

    if args.arch == "all":
        arches = ["v76", "v83s", "v83a", "v83b"]
    else:
        arches = [a.strip() for a in args.arch.split(",") if a.strip()]
        bad = [a for a in arches if a not in ARCH_SPECS]
        if bad:
            raise SystemExit(f"Unknown --arch value(s): {bad}. Valid: {list(ARCH_SPECS.keys())} or 'all'")
    device = torch.device("cuda")
    seed_suffix = "" if (args.seed == 2026 and args.data_seed == 2026) else f"_s{args.seed}_d{args.data_seed}"

    if args.reprofile_hw_only:
        reprofile_hw_isolated(arches, device, n_runs=args.hw_runs)
        return

    if args.preflight:
        save_dir = Path(args.save_preflight_onnx) if args.save_preflight_onnx else None
        run_preflight(arches, device, save_onnx_dir=save_dir)
        return

    train_pairs = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/train/train"))
    all_val = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))
    val50_pairs = all_val[::10][:50]

    for k in arches:
        sp = ARCH_SPECS[k]
        run_prefix = f"{sp['prefix']}{seed_suffix}"
        ckpt_p = GATE15_CKPT_DIR / f"{run_prefix}_15ep.pth"
        if not args.eval_only:
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

            # P0 Reproducibility: seed BEFORE constructing model so weights & biases are deterministically initialized,
            # then separate data-sampling RNG inside train_15ep(data_seed=..., deterministic_loader=True).
            seed_all(args.seed)
            model = _build_model(k)
            init_sha = _state_dict_sha256(model)
            repro_meta = {
                "init_seed": args.seed,
                "data_seed": args.data_seed,
                "init_weight_sha256": init_sha,
                "deterministic_loader": True,
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "gpu_name": torch.cuda.get_device_name(device),
            }
            print(f"[Repro {sp['short_label']}] init_seed={args.seed} data_seed={args.data_seed} init_sha256={init_sha[:16]}...", flush=True)

            _, res_train = train_15ep(
                run_prefix,
                model,
                False,
                train_pairs,
                val50_pairs,
                device,
                epochs=15,
                resume=args.resume,
                max_hours=args.max_hours,
                data_seed=args.data_seed,
                deterministic_loader=True,
            )
            if res_train.get("paused"):
                print(f"[{sp['short_label']}] Paused cleanly at Ep {res_train['completed_epoch']}/15.", flush=True)
                return
            # Fix P0 leak: release training model weights + last-step grads (~92 MB) before strict eval!
            model.zero_grad(set_to_none=True)
            model.cpu()
            del model
            gc.collect()
            torch.cuda.empty_cache()

            ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
            ck["arch"] = sp["prefix"]
            ck["model_cfg"] = sp["cfg"]
            ck["repro_meta"] = repro_meta
            atomic_torch_save(ck, ckpt_p)

        evaluate_arch_strict(k, device, seed_suffix=seed_suffix)


if __name__ == "__main__":
    main()
