"""Reproducible 15-Epoch Gate & Plug-and-Play Runner for MZNet-S (exp43) and MZNet-M+FactorizedFFSC+COLA-LSAN (exp44).

Also evaluates the official 700ep `MZNet_S_UHDM.pth` checkpoint under strict IEEE fp32 (`TLC=Off/On`).

Variants:
  - `mznet_s` (`exp43_mznet_s_repro_15ep`): Official MZNet-S (`UHDM_s.yml`, `7.46M / ~0.596T`),
    exact `init_seed=2026 / data_seed=2026 / deterministic_loader=True`.
  - `mznet_m_ffsc_cola` (`exp44_mznet_m_ffsc_cola_15ep`): Official MZNet-M (`UHDM_m.yml`) wrapped
    with algebraically lossless `FactorizedFFSC` (`lazy_skip=True`, `9.26 -> ~3.3 GB` 4K VRAM) +
    5 zero-init `COLALSANv3` modules at macro scales `H/8, H/16, H/32` (`spec_chs=(0,0,14,24)`,
    `bot_spec_ch=32`). Under `seed_all(2026)`, base `MZNet-M` weights are bit-identical to `exp39`
    (`ad0fce35...`) and Step-0 forward output matches `exp39` to ~140.8 dB!
"""

from __future__ import annotations

import argparse
import csv
import gc
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.flop_counter import FlopCounterMode

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from pmr_net.audit_rigorous_paper import (  # noqa: E402
    _discover_fhdmi_official_test,
    _residual_band_metrics,
    _summarize_split,
)
from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.eval_lcdmoire import discover_lcdmoire_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr, _pad_official, _unpad_official  # noqa: E402
from pmr_net.gate15_card import save_card  # noqa: E402
from pmr_net.model_v8 import COLALSANv3  # noqa: E402
from pmr_net.shootout_v7_15ep import MZNET_DIR, OUT_DIR as GATE15_CKPT_DIR, train_15ep  # noqa: E402
from pmr_net.shootout_v76_v83_15ep import (  # noqa: E402
    _load_csv_by_image,
    _paired_stats_by_image,
    _psnr_mean_aligned,
    _state_dict_sha256,
    _summarize_activation,
)
from pmr_net.train_g4_sota import atomic_torch_save, seed_all  # noqa: E402
from pmr_net.verify_v73_v81 import count_conv_macs_4k  # noqa: E402

SLICE_BOUNDS = [(0, 32), (32, 96), (96, 224), (224, 480)]
EXPS_ROOT = Path("/mnt/d/abyss/Projects/PMoireR/experiments")
OFFICIAL_MZNET_S_CKPT = MZNET_DIR / "checkpoints" / "MZNet_S_UHDM.pth"

VARIANT_SPECS = {
    "mznet_s": {
        "cfg_yml": "UHDM_s.yml",
        "prefix": "mznet_s_repro",
        "card_id": "mznet_s_15ep_repro",
        "label": "MZNet-S (Official, Repro)",
        "exp_dir": EXPS_ROOT / "exp43_mznet_s_repro_15ep",
        "exp_rel": "experiments/exp43_mznet_s_repro_15ep",
        "use_ffsc_cola": False,
    },
    "mznet_m_ffsc_cola": {
        "cfg_yml": "UHDM_m.yml",
        "prefix": "mznet_m_ffsc_cola",
        "card_id": "mznet_m_ffsc_cola_15ep",
        "label": "MZNet-M + FactorizedFFSC + COLA-LSAN",
        "exp_dir": EXPS_ROOT / "exp44_mznet_m_ffsc_cola_15ep",
        "exp_rel": "experiments/exp44_mznet_m_ffsc_cola_15ep",
        "use_ffsc_cola": True,
        "spec_chs": (0, 0, 14, 24),
        "bot_spec_ch": 32,
    },
}


def _load_mznet_module():
    spec = importlib.util.spec_from_file_location("mznet_mod_variants", str(MZNET_DIR / "models" / "mznet.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_yaml_ns(yml_name: str):
    def d2n(d):
        ns = argparse.Namespace()
        for k, v in d.items():
            setattr(ns, k, d2n(v) if isinstance(v, dict) else v)
        return ns

    return d2n(yaml.safe_load((MZNET_DIR / "configs" / yml_name).read_text(encoding="utf-8")))


class MZNetFactorizedCOLA(nn.Module):
    """Plug-and-play wrapper: Lossless FactorizedFFSC (lazy_skip) + Zero-Init Macro COLA-LSAN v3 on MZNet.

    - Slices MZNet's 480-ch `combine_conv_level{3,2,1,0}` into exact optimal-order 1x1 projections
      (project coarse before upsample, downsample fine before project), slashing 4K fp32 VRAM ~63-65%
      with exact 140.8 dB mathematical equivalence.
    - Attaches 5 zero-init `COLALSANv3` modules (`beta_spec=0`) at macro scales `H/8, H/16, H/32`
      (`spec_chs=(0,0,14,24)`, `bot_spec_ch=32`), matching `PMRNet-v8.3-A` (+0.159M params, +0.013T MACs).
    - Supports both `TLC=Off` (`MZNet`) and `TLC=On` (`MZNetLocal`) with `strict=True` weight loading.
    """

    def __init__(
        self,
        mz: nn.Module,
        lazy_skip: bool = True,
        spec_chs: tuple[int, int, int, int] = (0, 0, 14, 24),
        bot_spec_ch: int = 32,
    ):
        super().__init__()
        self.mz = mz
        self.lazy_skip = lazy_skip
        self.spec_chs = tuple(spec_chs)
        self.bot_spec_ch = int(bot_spec_ch)

        # 1. Algebraically exact FactorizedFFSC projection slicing
        self.projs = nn.ModuleList()
        self.refines = nn.ModuleList(
            [
                mz.combine_refine_level3,
                mz.combine_refine_level2,
                mz.combine_refine_level1,
                mz.combine_refine_level0,
            ]
        )
        self.reduces = nn.ModuleList(
            [
                mz.reduce_chan_level3,
                mz.reduce_chan_level2,
                mz.reduce_chan_level1,
                mz.reduce_chan_level0,
            ]
        )
        convs = [
            mz.combine_conv_level3,
            mz.combine_conv_level2,
            mz.combine_conv_level1,
            mz.combine_conv_level0,
        ]
        for conv, target_idx in zip(convs, (3, 2, 1, 0)):
            out_ch = conv.out_channels
            lvl_projs = nn.ModuleList()
            for idx, (s0, s1) in enumerate(SLICE_BOUNDS):
                has_bias = (idx == target_idx) and (conv.bias is not None)
                p = nn.Conv2d(s1 - s0, out_ch, kernel_size=1, bias=has_bias)
                with torch.no_grad():
                    p.weight.copy_(conv.weight[:, s0:s1, :, :])
                    if has_bias:
                        p.bias.copy_(conv.bias)
                lvl_projs.append(p)
            self.projs.append(lvl_projs)
        del mz.combine_conv_level3
        del mz.combine_conv_level2
        del mz.combine_conv_level1
        del mz.combine_conv_level0

        # 2. Zero-init macro COLA-LSAN v3 plug-in modules (enc H/8, H/16; bot H/32; dec H/16, H/8)
        enc_dims = (32, 64, 128, 256)
        dec_dims = (256, 128, 64, 32)
        dec_scs = tuple(reversed(self.spec_chs))
        self.enc_colas = nn.ModuleList(
            [COLALSANv3(c, spec_ch=sc) if sc > 0 else nn.Identity() for c, sc in zip(enc_dims, self.spec_chs)]
        )
        self.bot_cola = COLALSANv3(512, spec_ch=self.bot_spec_ch) if self.bot_spec_ch > 0 else nn.Identity()
        self.dec_colas = nn.ModuleList(
            [COLALSANv3(c, spec_ch=sc) if sc > 0 else nn.Identity() for c, sc in zip(dec_dims, dec_scs)]
        )

    def _compute_skip(self, encs: list[torch.Tensor], lvl_i: int, target_idx: int) -> torch.Tensor:
        target_hw = encs[target_idx].shape[-2:]
        fused = None
        for idx, (feat, proj) in enumerate(zip(encs, self.projs[lvl_i])):
            if idx < target_idx:
                p = proj(F.interpolate(feat, size=target_hw, mode="bilinear", align_corners=False))
            elif idx > target_idx:
                p = F.interpolate(proj(feat), size=target_hw, mode="bilinear", align_corners=False)
            else:
                p = proj(feat)
            fused = p if fused is None else (fused + p)
        return self.refines[lvl_i](fused)

    def forward(self, inp: torch.Tensor):
        B, C, H, W = inp.shape
        inp_pad = self.mz.check_image_size(inp)
        x = self.mz.intro(torch.pixel_unshuffle(inp_pad, 2))

        encs = []
        for encoder, enc_cola, down in zip(self.mz.encoders, self.enc_colas, self.mz.downs):
            x = encoder(x)
            x = enc_cola(x)
            encs.append(x)
            x = down(x)

        x = self.mz.middle_blks(x)
        x = self.bot_cola(x)

        target_indices = (3, 2, 1, 0)
        combined_list = None
        if not self.lazy_skip:
            combined_list = [self._compute_skip(encs, i, tidx) for i, tidx in enumerate(target_indices)]
            del encs

        out2 = out3 = None
        for i, (decoder, dec_cola, up, red) in enumerate(zip(self.mz.decoders, self.dec_colas, self.mz.ups, self.reduces)):
            skip = self._compute_skip(encs, i, target_indices[i]) if self.lazy_skip else combined_list[i]
            x = up(x)
            x = torch.cat([x, skip], dim=1)
            del skip
            x = red(x)
            x = decoder(x)
            x = dec_cola(x)
            if i == 1:
                out2 = torch.pixel_shuffle(self.mz.decoder_out2(x), 2)
            elif i == 2:
                out3 = torch.pixel_shuffle(self.mz.decoder_out1(x), 2)
        if self.lazy_skip:
            del encs

        x = self.mz.final_refine(x)
        x = torch.pixel_shuffle(self.mz.ending(x), 2) + inp_pad
        return out2, out3, x[:, :, :H, :W]


def build_variant(variant: str, use_tlc: bool = False) -> tuple[nn.Module, str]:
    """Build MZNet variant; returns (model, base_mznet_init_sha256)."""
    sp = VARIANT_SPECS[variant]
    mod = _load_mznet_module()
    cfg = _load_yaml_ns(sp["cfg_yml"])
    mz = mod.MZNetLocal(cfg) if use_tlc else mod.MZNet(cfg)
    base_sha = _state_dict_sha256(mz)
    if sp["use_ffsc_cola"]:
        m = MZNetFactorizedCOLA(
            mz,
            lazy_skip=True,
            spec_chs=sp["spec_chs"],
            bot_spec_ch=sp["bot_spec_ch"],
        )
        return m, base_sha
    return mz, base_sha


def load_variant_ckpt(variant: str, use_tlc: bool, ckpt_path: Path, device: torch.device) -> nn.Module:
    m, _ = build_variant(variant, use_tlc=use_tlc)
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = (
        raw["ema"]
        if isinstance(raw, dict) and "ema" in raw
        else (raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw)
    )
    clean = {}
    for k, v in sd.items():
        nk = k
        if nk.startswith("module."):
            nk = nk[7:]
        if variant == "mznet_s" and nk.startswith("mznet."):
            nk = nk[6:]
        clean[nk] = v
    missing, unexpected = m.load_state_dict(clean, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Unexpected load_state_dict mismatch: missing={missing}, unexpected={unexpected}")
    return m.to(device).eval()


class _VariantActivationProbe:
    """Hooks ending, LKA output, raw LKA conv1 attn, and SCA output maxima (supports wrapped `.mz.`)."""

    def __init__(self, model: nn.Module):
        self.handles: list = []
        self.reset()
        for nm, mod in model.named_modules():
            if nm == "ending" or nm.endswith(".ending"):
                self.handles.append(mod.register_forward_hook(self._make_hook("ending")))
            elif nm.endswith(".LKA"):
                self.handles.append(mod.register_forward_hook(self._make_hook("lka")))
                if hasattr(mod, "conv1"):
                    self.handles.append(mod.conv1.register_forward_hook(self._make_hook("raw_attn")))
            elif nm.endswith(".SCA") or nm.endswith(".sca"):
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
def _run_fp32_with_probe(model: nn.Module, x: torch.Tensor, probe: _VariantActivationProbe) -> tuple[torch.Tensor, dict]:
    xp, pad_info = _pad_official(x)
    probe.reset()
    with torch.amp.autocast("cuda", enabled=False):
        out = model(xp)[2]
    y = _unpad_official(out.float(), pad_info).clamp(0.0, 1.0)
    return y, dict(probe.max_vals)


@torch.inference_mode()
def _eval_dataset_strict_fp32(
    model: nn.Module,
    pairs: list[tuple[Path, Path]],
    split_name: str,
    device: torch.device,
    ssim_fn: OfficialUHDMSSIM,
    lpips_fn,
    csv_path: Path,
    val50_names: set[str] | None = None,
    with_bands: bool = False,
) -> list[dict]:
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8") as f:
            raw_rows = list(csv.DictReader(f))
        if len(raw_rows) == len(pairs) and "ending_max_abs" in raw_rows[0]:
            print(f"  [Cached] {csv_path.name} ({len(raw_rows)} imgs)", flush=True)
            parsed = []
            for r in raw_rows:
                d = {"image": r["image"]}
                for k, v in r.items():
                    if k == "image":
                        continue
                    d[k] = (v == "1") if k == "is_val50" else float(v)
                parsed.append(d)
            return parsed

    print(f"  [Strict IEEE fp32 Eval] {split_name} ({len(pairs)} imgs) -> {csv_path.name}", flush=True)
    probe = _VariantActivationProbe(model)
    rows = []
    t0 = time.perf_counter()
    for i, (mp, gp) in enumerate(pairs, 1):
        with Image.open(mp) as im:
            x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        with Image.open(gp) as im:
            g = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        y, act = _run_fp32_with_probe(model, x, probe)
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


@torch.inference_mode()
def _bench_4k_worker(variant: str, use_tlc: bool, bench_flag: bool, n_warmup: int = 3, n_runs: int = 10) -> dict:
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = bench_flag

    m, _ = build_variant(variant, use_tlc=use_tlc)
    m = m.to(device).eval()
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
def _profile_variant_isolated(variant: str, use_tlc: bool, device: torch.device, n_runs: int = 10) -> dict:
    torch.cuda.empty_cache()
    modes = {}
    py = sys.executable
    for bench_flag in (True, False):
        raw = subprocess.check_output(
            [
                py,
                "-m",
                "pmr_net.run_mznet_variants_15ep",
                "--hw-worker",
                f"{variant}:{'tlc' if use_tlc else 'notlc'}",
                "--hw-bench",
                "1" if bench_flag else "0",
                "--hw-runs",
                str(n_runs),
            ],
            cwd=str(REPO_ROOT),
            text=True,
        )
        jline = [ln for ln in raw.strip().splitlines() if ln.strip().startswith("{")][-1]
        modes[f"cudnn_bench_{bench_flag}"] = json.loads(jline)

    m, _ = build_variant(variant, use_tlc=use_tlc)
    m = m.to(device).eval()
    params_exact = sum(p.numel() for p in m.parameters())
    n_cola = sum(1 for mod in m.modules() if isinstance(mod, COLALSANv3))
    conv_t, conv_cola_t = count_conv_macs_4k(m)
    x_half = torch.randn(1, 3, 1088, 1920, device=device)
    with FlopCounterMode(display=False) as fcm:
        _ = m(x_half)
    fc_macs_4k_t = round((fcm.get_total_flops() / 2.0) * 4.0 / 1e12, 4)
    del m, x_half
    torch.cuda.empty_cache()
    sp = VARIANT_SPECS[variant]
    return {
        "label": f"{sp['label']} (TLC={'On' if use_tlc else 'Off'})",
        "params_exact": params_exact,
        "params_M": round(params_exact / 1e6, 3),
        "n_cola_v3": n_cola,
        "flop_counter_macs_4k_T": fc_macs_4k_t,
        "conv_hook_macs_4k_T": round(conv_t, 4),
        "conv_plus_cola_macs_4k_T": round(conv_cola_t, 4),
        **modes,
    }


def _train_smoke_2steps(variant: str, device: torch.device) -> dict:
    from pmr_net.train_g4_ft20 import OfficialMultiScaleVGG

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    seed_all(2026)
    m, base_sha = build_variant(variant, use_tlc=False)
    m = m.to(device).train()
    opt = torch.optim.Adam(m.parameters(), lr=4e-4, betas=(0.9, 0.9), weight_decay=0.0)
    loss_fn = OfficialMultiScaleVGG(lam=1.0, lam_p=1.0).to(device)

    x_in = torch.rand(2, 3, 768, 768, device=device)
    x_gt = torch.rand(2, 3, 768, 768, device=device)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    step_ms = 0.0
    losses = []
    for i in range(4):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o3, o2, o1 = m(x_in)
            loss, _, _ = loss_fn(o1, o2, o3, x_gt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
        opt.step()
        torch.cuda.synchronize()
        if i >= 1:
            losses.append(round(float(loss.item()), 5))
            step_ms = (time.perf_counter() - t0) * 1000.0
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    cola_grads = [
        float(mod.beta_spec.grad.abs().max().item())
        for mod in m.modules()
        if isinstance(mod, COLALSANv3) and mod.beta_spec.grad is not None
    ]
    del m, opt, loss_fn, x_in, x_gt
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "base_mznet_init_sha256": base_sha,
        "all_finite": all(np.isfinite(losses)),
        "losses": losses,
        "n_cola_with_grad": sum(1 for g in cola_grads if g > 0.0),
        "steady_step_ms": round(step_ms, 1),
        "est_15ep_hours": round(step_ms * 33750.0 / 3600000.0, 2),
        "train_peak_vram_GB": peak_gb,
    }


def run_preflight(variants: list[str], device: torch.device):
    print("\n================ PREFLIGHT: MZNet-S & MZNet-M+FactorizedFFSC+COLA-LSAN ================", flush=True)
    # 1. Verify exact Step-0 mathematical equivalence of MZNetFactorizedCOLA vs raw MZNet-M!
    if "mznet_m_ffsc_cola" in variants:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        seed_all(2026)
        mod = _load_mznet_module()
        mz_ref = mod.MZNet(_load_yaml_ns("UHDM_m.yml")).to(device).eval()
        ref_sha = _state_dict_sha256(mz_ref)
        seed_all(2026)
        m_wrap, base_sha = build_variant("mznet_m_ffsc_cola", use_tlc=False)
        m_wrap = m_wrap.to(device).eval()
        assert base_sha == ref_sha, f"Base MZNet-M init SHA mismatch: {base_sha} != {ref_sha}"
        with torch.inference_mode():
            x = torch.rand(1, 3, 544, 960, device=device)
            _, _, y_ref = mz_ref(x)
            _, _, y_wrap = m_wrap(x)
            diff = (y_ref - y_wrap).abs()
            psnr_eq = -10.0 * np.log10(max(1e-16, float((diff**2).mean().item())))
        print(
            f"  [STEP-0 EQUIV PASS] base_sha={base_sha[:16]}... | "
            f"max_diff={float(diff.max().item()):.2e} | PSNR_equiv={psnr_eq:.2f} dB",
            flush=True,
        )
        assert psnr_eq > 120.0, f"Step-0 equivalence too low: {psnr_eq:.2f} dB"
        del mz_ref, m_wrap, x
        torch.cuda.empty_cache()

    for v in variants:
        hw_off = _profile_variant_isolated(v, use_tlc=False, device=device, n_runs=10)
        hw_on = _profile_variant_isolated(v, use_tlc=True, device=device, n_runs=10)
        smoke = _train_smoke_2steps(v, device)
        assert smoke["all_finite"], f"Smoke failed for {v}: {smoke}"
        if VARIANT_SPECS[v]["use_ffsc_cola"]:
            assert smoke["n_cola_with_grad"] == 5, f"Expected 5 COLA modules with nonzero grad, got {smoke['n_cola_with_grad']}"
        bt_off = hw_off["cudnn_bench_True"]
        bf_off = hw_off["cudnn_bench_False"]
        bt_on = hw_on["cudnn_bench_True"]
        print(
            f"  [PASS] {v:18s} | {hw_off['params_M']:.3f}M ({hw_off['params_exact']:,}) | COLA={hw_off['n_cola_v3']} | "
            f"MACs(Off/On)={hw_off['flop_counter_macs_4k_T']:.4f}T/{hw_on['flop_counter_macs_4k_T']:.4f}T | "
            f"4K Off bench=T: {bt_off['median_ms']}ms ({bt_off['vram_steady_GB']}G, pre={bt_off['vram_pre_warmup_GB']}G) "
            f"bench=F: {bf_off['median_ms']}ms ({bf_off['vram_steady_GB']}G) | "
            f"On bench=T: {bt_on['median_ms']}ms ({bt_on['vram_steady_GB']}G) | "
            f"Train: {smoke['steady_step_ms']}ms/step (~{smoke['est_15ep_hours']}h/15ep, {smoke['train_peak_vram_GB']}G)",
            flush=True,
        )


def _compute_paired_vs_anchors(csv_maps: dict, mode_key: str) -> dict:
    metrics_uhdm = [
        ("psnr", True),
        ("psnr_mean_aligned", True),
        ("ssim", True),
        ("lpips", False),
        ("res_macro_12_100px_rms", False),
        ("dx_abs_err", False),
    ]
    metrics_cross = [("psnr", True), ("psnr_mean_aligned", True), ("ssim", True), ("lpips", False)]
    anchors = {
        "mznet_m_repro_15ep_notlc": (
            EXPS_ROOT / "exp39_mznet_m_repro_15ep" / "per_image_uhdm500_mznet_m_repro_15ep_notlc.csv",
            EXPS_ROOT / "exp39_mznet_m_repro_15ep" / "per_image_fhdmi_official_2019_mznet_m_repro_15ep_notlc.csv",
            EXPS_ROOT / "exp39_mznet_m_repro_15ep" / "per_image_lcdmoire_val_100_mznet_m_repro_15ep_notlc.csv",
        ),
        "mznet_m_repro_15ep_tlc": (
            EXPS_ROOT / "exp39_mznet_m_repro_15ep" / "per_image_uhdm500_mznet_m_repro_15ep_tlc.csv",
            EXPS_ROOT / "exp39_mznet_m_repro_15ep" / "per_image_fhdmi_official_2019_mznet_m_repro_15ep_tlc.csv",
            EXPS_ROOT / "exp39_mznet_m_repro_15ep" / "per_image_lcdmoire_val_100_mznet_m_repro_15ep_tlc.csv",
        ),
        "mznet_s_repro_15ep_notlc": (
            EXPS_ROOT / "exp43_mznet_s_repro_15ep" / "per_image_uhdm500_mznet_s_repro_15ep_notlc.csv",
            EXPS_ROOT / "exp43_mznet_s_repro_15ep" / "per_image_fhdmi_official_2019_mznet_s_repro_15ep_notlc.csv",
            EXPS_ROOT / "exp43_mznet_s_repro_15ep" / "per_image_lcdmoire_val_100_mznet_s_repro_15ep_notlc.csv",
        ),
        "pmrnet_v76_g12_15ep": (
            EXPS_ROOT / "exp42_v76_g12_15ep" / "per_image_uhdm500_pmrnet_v76_g12_15ep.csv",
            EXPS_ROOT / "exp42_v76_g12_15ep" / "per_image_fhdmi_official_2019_pmrnet_v76_g12_15ep.csv",
            EXPS_ROOT / "exp42_v76_g12_15ep" / "per_image_lcdmoire_val_100_pmrnet_v76_g12_15ep.csv",
        ),
        "pmrnet_v75_repro_15ep": (
            EXPS_ROOT / "exp40_v75_repro_15ep" / "per_image_uhdm500_pmrnet_v75_repro_15ep.csv",
            EXPS_ROOT / "exp40_v75_repro_15ep" / "per_image_fhdmi_official_2019_pmrnet_v75_repro_15ep.csv",
            EXPS_ROOT / "exp40_v75_repro_15ep" / "per_image_lcdmoire_val_100_pmrnet_v75_repro_15ep.csv",
        ),
        "pmrnet_v83a_15ep": (
            EXPS_ROOT / "exp37_v83a_bounded_lka_15ep" / "per_image_uhdm500_pmrnet_v83a_15ep.csv",
            EXPS_ROOT / "exp37_v83a_bounded_lka_15ep" / "per_image_fhdmi_official_2019_pmrnet_v83a_15ep.csv",
            EXPS_ROOT / "exp37_v83a_bounded_lka_15ep" / "per_image_lcdmoire_val_100_pmrnet_v83a_15ep.csv",
        ),
        "pmrnet_v83s_15ep": (
            EXPS_ROOT / "exp36_v83s_spatial_ctrl_15ep" / "per_image_uhdm500_pmrnet_v83s_15ep.csv",
            EXPS_ROOT / "exp36_v83s_spatial_ctrl_15ep" / "per_image_fhdmi_official_2019_pmrnet_v83s_15ep.csv",
            EXPS_ROOT / "exp36_v83s_spatial_ctrl_15ep" / "per_image_lcdmoire_val_100_pmrnet_v83s_15ep.csv",
        ),
    }
    out = {}
    cur = csv_maps[mode_key]
    for aname, (pu, pf, pl) in anchors.items():
        if not (pu.is_file() and pf.is_file() and pl.is_file()):
            continue
        au, af, al = _load_csv_by_image(pu), _load_csv_by_image(pf), _load_csv_by_image(pl)
        out[aname] = {
            "uhdm_full500": _paired_stats_by_image(cur["uhdm"], au, metrics_uhdm),
            "uhdm_unseen450": _paired_stats_by_image(cur["uhdm"], au, metrics_uhdm, key_filter=lambda r: not r["is_val50"]),
            "uhdm_val50": _paired_stats_by_image(cur["uhdm"], au, metrics_uhdm, key_filter=lambda r: r["is_val50"]),
            "fhdmi_official_2019": _paired_stats_by_image(cur["fhdmi"], af, metrics_cross),
            "lcdmoire_val_100": _paired_stats_by_image(cur["lcd"], al, metrics_cross),
        }
    return out


def evaluate_variant_strict(
    variant: str,
    ckpt_p: Path,
    device: torch.device,
    out_dir: Path,
    tag_prefix: str,
    label_override: str | None = None,
    save_leaderboard_card: bool = True,
) -> dict:
    sp = VARIANT_SPECS[variant]
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    repro_meta = ck.get("repro_meta", {}) if isinstance(ck, dict) else {}

    all_val = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))
    val50_pairs = all_val[::10][:50]
    val50_names = {mp.name for mp, _ in val50_pairs}
    fhdmi_pairs = _discover_fhdmi_official_test(Path("/home/abyss/datasets/fhdmi_data/official_test"))
    lcd_pairs = discover_lcdmoire_pairs(Path("/home/abyss/datasets/lcdmoire"))

    ssim_fn = OfficialUHDMSSIM().to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    modes_out = {}
    csv_maps = {}
    for mode_key, use_tlc in (("notlc", False), ("tlc", True)):
        tag = f"{tag_prefix}_{mode_key}"
        hw_info = _profile_variant_isolated(variant, use_tlc, device, n_runs=15)
        m = load_variant_ckpt(variant, use_tlc, ckpt_p, device)

        rows_uhdm = _eval_dataset_strict_fp32(
            m, all_val, f"{tag} UHDM-500 (TLC={use_tlc})", device, ssim_fn, lpips_fn,
            out_dir / f"per_image_uhdm500_{tag}.csv",
            val50_names=val50_names, with_bands=True,
        )
        rows_fhdmi = _eval_dataset_strict_fp32(
            m, fhdmi_pairs, f"{tag} FHDMi-2019 (TLC={use_tlc})", device, ssim_fn, lpips_fn,
            out_dir / f"per_image_fhdmi_official_2019_{tag}.csv",
        )
        rows_lcd = _eval_dataset_strict_fp32(
            m, lcd_pairs, f"{tag} LCDMoire-100 (TLC={use_tlc})", device, ssim_fn, lpips_fn,
            out_dir / f"per_image_lcdmoire_val_100_{tag}.csv",
        )

        # Clean-ID-50 strict IEEE fp32
        probe = _VariantActivationProbe(m)
        cid_psnrs = []
        with torch.inference_mode():
            for _, gp in val50_pairs:
                with Image.open(gp) as im:
                    g = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
                y, _ = _run_fp32_with_probe(m, g, probe)
                cid_psnrs.append(_official_psnr(y, g))
        probe.close()
        clean_id_50 = round(float(np.mean(cid_psnrs)), 3)

        # Also record learned COLA beta_spec norms if present
        cola_betas = {}
        for nm, mod in m.named_modules():
            if isinstance(mod, COLALSANv3):
                b = mod.beta_spec.detach().abs()
                cola_betas[nm] = {"mean": round(float(b.mean().item()), 5), "max": round(float(b.max().item()), 5)}

        r_v50 = [r for r in rows_uhdm if r["is_val50"]]
        r_un450 = [r for r in rows_uhdm if not r["is_val50"]]
        modes_out[mode_key] = {
            "hardware": hw_info,
            "uhdm_splits": {
                "full500": {**_summarize_split(rows_uhdm), **_summarize_activation(rows_uhdm)},
                "unseen450": {**_summarize_split(r_un450), **_summarize_activation(r_un450)},
                "val50": {**_summarize_split(r_v50), **_summarize_activation(r_v50)},
            },
            "fhdmi_official_2019": _summarize_activation(rows_fhdmi),
            "lcdmoire_val_100": _summarize_activation(rows_lcd),
            "clean_id_50_fp32": clean_id_50,
            "cola_beta_spec_abs": cola_betas,
        }
        csv_maps[mode_key] = {
            "uhdm": {r["image"]: r for r in rows_uhdm},
            "fhdmi": {r["image"]: r for r in rows_fhdmi},
            "lcd": {r["image"]: r for r in rows_lcd},
        }
        del m
        gc.collect()
        torch.cuda.empty_cache()

    paired = {
        "notlc_minus_anchors": _compute_paired_vs_anchors(csv_maps, "notlc"),
        "tlc_minus_anchors": _compute_paired_vs_anchors(csv_maps, "tlc"),
    }
    report = {
        "protocol": "Exact IEEE fp32 (TF32=False, autocast=False) + Official ECCV22 Centered Mean Pad (_pad_official)",
        "card_id": sp["card_id"] if save_leaderboard_card else tag_prefix,
        "label": label_override or sp["label"],
        "ckpt": str(ckpt_p),
        "repro_meta": repro_meta,
        "modes": modes_out,
        "paired_bootstrap_wilcoxon": paired,
    }
    rep_p = out_dir / f"{tag_prefix}_strict_fp32_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if save_leaderboard_card:
        ep_logs = ck.get("ep_logs", []) if isinstance(ck, dict) else []
        val50_bf16 = ep_logs[-1].get("eval") if (ep_logs and isinstance(ep_logs[-1], dict)) else None
        m_no = modes_out["notlc"]
        hw = m_no["hardware"]
        card = {
            "id": sp["card_id"],
            "name": f"{sp['label']} (TLC=Off)",
            "status": "completed",
            "exp_dir": sp["exp_rel"],
            "ckpt": f"outputs/shootout_v7_15ep/{sp['prefix']}_15ep.pth",
            "repro_meta": repro_meta,
            "hardware": {
                "params_M": hw["params_M"],
                "macs_4k_T": round(hw["flop_counter_macs_4k_T"], 3),
                "conv_plus_cola_macs_4k_T": round(hw["conv_plus_cola_macs_4k_T"], 3),
                "infer_4k_ms": hw["cudnn_bench_True"]["median_ms"],
                "infer_4k_bench_false_ms": hw["cudnn_bench_False"]["median_ms"],
                "vram_4k_GB": hw["cudnn_bench_True"]["vram_steady_GB"],
                "vram_pre_warmup_GB": hw["cudnn_bench_True"]["vram_pre_warmup_GB"],
                "vram_bench_false_GB": hw["cudnn_bench_False"]["vram_steady_GB"],
                "onnx_fp16": "Unsupported (MZNet custom LN)",
            },
            "val50_4k": val50_bf16 if val50_bf16 is not None else {
                "psnr": m_no["uhdm_splits"]["val50"]["psnr"],
                "ssim": m_no["uhdm_splits"]["val50"]["ssim"],
                "lpips": m_no["uhdm_splits"]["val50"]["lpips"],
            },
            "val50_4k_ieee_fp32": {
                "psnr": m_no["uhdm_splits"]["val50"]["psnr"],
                "ssim": m_no["uhdm_splits"]["val50"]["ssim"],
                "lpips": m_no["uhdm_splits"]["val50"]["lpips"],
            },
            "uhdm_full500_ieee_fp32": m_no["uhdm_splits"]["full500"],
            "uhdm_unseen450_ieee_fp32": m_no["uhdm_splits"]["unseen450"],
            "fhdmi_official_2019_ieee_fp32": m_no["fhdmi_official_2019"],
            "lcdmoire_val_100_ieee_fp32": m_no["lcdmoire_val_100"],
            "clean_id_50": {sp["card_id"]: m_no["clean_id_50_fp32"]},
        }
        save_card(card)

    print(
        f"\n[STRICT EVAL DONE: {report['label']}]\n"
        f"  TLC=Off: UHDM-500={modes_out['notlc']['uhdm_splits']['full500']['psnr']:.4f} "
        f"(Unseen={modes_out['notlc']['uhdm_splits']['unseen450']['psnr']:.4f} / "
        f"SSIM={modes_out['notlc']['uhdm_splits']['unseen450']['ssim']:.4f} / "
        f"LPIPS={modes_out['notlc']['uhdm_splits']['unseen450']['lpips']:.4f}) | "
        f"FHDMi={modes_out['notlc']['fhdmi_official_2019']['psnr']:.4f} | "
        f"LCD={modes_out['notlc']['lcdmoire_val_100']['psnr']:.4f} | "
        f"Clean-ID={modes_out['notlc']['clean_id_50_fp32']:.3f} | "
        f"4K VRAM={modes_out['notlc']['hardware']['cudnn_bench_True']['vram_steady_GB']}G\n"
        f"  TLC=On : UHDM-500={modes_out['tlc']['uhdm_splits']['full500']['psnr']:.4f} "
        f"(Unseen={modes_out['tlc']['uhdm_splits']['unseen450']['psnr']:.4f} / "
        f"SSIM={modes_out['tlc']['uhdm_splits']['unseen450']['ssim']:.4f} / "
        f"LPIPS={modes_out['tlc']['uhdm_splits']['unseen450']['lpips']:.4f}) | "
        f"FHDMi={modes_out['tlc']['fhdmi_official_2019']['psnr']:.4f} | "
        f"LCD={modes_out['tlc']['lcdmoire_val_100']['psnr']:.4f} | "
        f"Clean-ID={modes_out['tlc']['clean_id_50_fp32']:.3f}",
        flush=True,
    )
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", type=str, default="mznet_s", help="mznet_s, mznet_m_ffsc_cola, or both (comma-separated)")
    ap.add_argument("--preflight", action="store_true", help="Run Step-0 equiv + HW + 2-step smoke only")
    ap.add_argument("--eval-official-mznet-s", action="store_true", help="Evaluate official 700ep MZNet_S_UHDM.pth (strict fp32)")
    ap.add_argument("--eval-only", action="store_true", help="Skip 15ep training and run strict IEEE fp32 eval only")
    ap.add_argument("--resume", action="store_true", help="Resume from lossless per-epoch checkpoint if present")
    ap.add_argument("--max-hours", type=float, default=None, help="Gracefully pause after N hours")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--data-seed", type=int, default=2026)
    ap.add_argument("--hw-worker", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--hw-bench", type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument("--hw-runs", type=int, default=10, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.hw_worker is not None:
        v_name, tlc_str = args.hw_worker.split(":")
        print(json.dumps(_bench_4k_worker(v_name, tlc_str == "tlc", bool(args.hw_bench), 3, args.hw_runs)), flush=True)
        return

    device = torch.device("cuda")
    variants = [x.strip() for x in args.variant.split(",") if x.strip()]
    for v in variants:
        if v not in VARIANT_SPECS:
            raise SystemExit(f"Unknown variant: {v}. Valid: {list(VARIANT_SPECS.keys())}")

    if args.preflight:
        run_preflight(variants, device)
        return

    if args.eval_official_mznet_s:
        evaluate_variant_strict(
            "mznet_s",
            OFFICIAL_MZNET_S_CKPT,
            device,
            VARIANT_SPECS["mznet_s"]["exp_dir"],
            tag_prefix="mznet_s_official_700ep",
            label_override="MZNet-S (Official 700ep)",
            save_leaderboard_card=False,
        )
        if args.eval_only:
            return

    seed_suffix = "" if (args.seed == 2026 and args.data_seed == 2026) else f"_s{args.seed}_d{args.data_seed}"
    train_pairs = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/train/train"))
    all_val = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))
    val50_pairs = all_val[::10][:50]

    for v in variants:
        sp = VARIANT_SPECS[v]
        run_prefix = f"{sp['prefix']}{seed_suffix}"
        ckpt_p = GATE15_CKPT_DIR / f"{run_prefix}_15ep.pth"

        if not args.eval_only:
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

            seed_all(args.seed)
            model, base_sha = build_variant(v, use_tlc=False)
            init_sha = _state_dict_sha256(model)
            repro_meta = {
                "init_seed": args.seed,
                "data_seed": args.data_seed,
                "init_weight_sha256": init_sha,
                "base_mznet_init_sha256": base_sha,
                "deterministic_loader": True,
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "gpu_name": torch.cuda.get_device_name(device),
            }
            print(
                f"[Repro {sp['label']}] init_seed={args.seed} data_seed={args.data_seed} "
                f"base_sha={base_sha[:16]}... init_sha={init_sha[:16]}...",
                flush=True,
            )

            _, res_train = train_15ep(
                run_prefix,
                model,
                True,  # is_mz=True -> eager bf16 + (o3, o2, o1) unpack!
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
                print(f"[{sp['label']}] Paused cleanly at Ep {res_train['completed_epoch']}/15.", flush=True)
                return

            model.zero_grad(set_to_none=True)
            model.cpu()
            del model
            gc.collect()
            torch.cuda.empty_cache()

            ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
            ck["arch"] = v
            ck["repro_meta"] = repro_meta
            atomic_torch_save(ck, ckpt_p)

        out_dir = Path(f"{sp['exp_dir']}{seed_suffix}")
        evaluate_variant_strict(
            v,
            ckpt_p,
            device,
            out_dir,
            tag_prefix=f"{run_prefix}_15ep",
            save_leaderboard_card=(not seed_suffix),
        )


if __name__ == "__main__":
    main()
