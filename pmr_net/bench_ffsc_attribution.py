"""Exact Lossless Mathematical Attribution of Factorized FFSC on Official MZNet-M vs PMRNet-v7.5/v7.6.

Answers Paper 1's key reviewer question:
  "If you apply the exact same bidirectional optimal-order Factorized FFSC (project-then-upsample +
   on-demand skip evaluation) to raw MZNet-M, how much of the 9.26 -> 4.00 GB 4K fp32 VRAM reduction
   comes from Factorized FFSC vs. the new spatial backbone?"

Because `F.interpolate(..., mode='bilinear')` and `1x1 Conv2d` are both linear operators, slicing
official `MZNet-M`'s `combine_conv_level{0..3}` weights by encoder channel group `(32, 64, 128, 256)`
and projecting coarse features BEFORE upsampling is algebraically IDENTICAL (zero retraining, zero
accuracy loss, ~1e-6 float32 rounding diff only).

Each variant is profiled in an ISOLATED fresh subprocess so cuDNN process-global workspace caches
and CUDA allocator pools cannot cross-contaminate measurements.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))

from pmr_net.audit_rigorous_paper import GATE15_DIR, _load_mznet  # noqa: E402
from pmr_net.model_v7 import build_pmrnet_v75, build_pmrnet_v76  # noqa: E402

OUT_JSON = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp35_v76_v83_preflight/ffsc_vram_attribution.json")
ENC_DIMS = (32, 64, 128, 256)
SLICE_BOUNDS = [(0, 32), (32, 96), (96, 224), (224, 480)]


class _FactorizedMZNetWrapper(nn.Module):
    """Exact weight-equivalent wrapper around an already-loaded MZNet replacing 480-ch concat FFSC."""

    def __init__(self, mz: nn.Module, lazy_skip: bool = False):
        super().__init__()
        self.mz = mz
        self.lazy_skip = lazy_skip
        # Pre-slice each combine_conv_level{3,2,1,0} weight into 4 exact contiguous Conv2d projections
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
        for lvl_i, (conv, target_idx) in enumerate(zip(convs, (3, 2, 1, 0))):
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
        # Remove unused monolithic 480-ch combine_convs so parameter/memory count stays exact
        del mz.combine_conv_level3
        del mz.combine_conv_level2
        del mz.combine_conv_level1
        del mz.combine_conv_level0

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
        for encoder, down in zip(self.mz.encoders, self.mz.downs):
            x = encoder(x)
            encs.append(x)
            x = down(x)

        x = self.mz.middle_blks(x)

        target_indices = (3, 2, 1, 0)
        combined_list = None
        if not self.lazy_skip:
            combined_list = [self._compute_skip(encs, i, tidx) for i, tidx in enumerate(target_indices)]
            del encs

        out2 = out3 = None
        for i, (decoder, up, red) in enumerate(zip(self.mz.decoders, self.mz.ups, self.reduces)):
            skip = self._compute_skip(encs, i, target_indices[i]) if self.lazy_skip else combined_list[i]
            x = up(x)
            x = torch.cat([x, skip], dim=1)
            del skip
            x = red(x)
            x = decoder(x)
            if i == 1:
                out2 = torch.pixel_shuffle(self.mz.decoder_out2(x), 2)
            elif i == 2:
                out3 = torch.pixel_shuffle(self.mz.decoder_out1(x), 2)

        x = self.mz.final_refine(x)
        x = torch.pixel_shuffle(self.mz.ending(x), 2) + inp_pad
        return out2, out3, x[:, :, :H, :W]


def _build_variant(variant: str, device: torch.device) -> nn.Module:
    ckpt = GATE15_DIR / "mznet_m_15ep.pth"
    if variant == "mznet_orig":
        return _load_mznet(False, ckpt, device).eval()
    if variant == "mznet_ffsc_eager":
        mz = _load_mznet(False, ckpt, torch.device("cpu")).eval()
        return _FactorizedMZNetWrapper(mz, lazy_skip=False).to(device).eval()
    if variant == "mznet_ffsc_lazy":
        mz = _load_mznet(False, ckpt, torch.device("cpu")).eval()
        return _FactorizedMZNetWrapper(mz, lazy_skip=True).to(device).eval()
    if variant == "pmrnet_v75":
        return build_pmrnet_v75(
            enc_blk_nums=(2, 2, 4, 6),
            dec_blk_nums=(6, 4, 2, 2),
            strip_ks=(9, 15, 19, 21),
            win_ks=(15, 15, 19, 23),
        ).to(device).eval()
    if variant == "pmrnet_v76":
        return build_pmrnet_v76(
            enc_blk_nums=(2, 2, 4, 6),
            dec_blk_nums=(6, 4, 2, 2),
            strip_ks=(9, 15, 19, 21),
            win_ks=(15, 15, 19, 23),
            bound_lka_g=6.0,
        ).to(device).eval()
    raise ValueError(f"Unknown variant: {variant}")


@torch.inference_mode()
def _profile_worker(variant: str, bench_flag: bool, n_warmup: int = 3, n_runs: int = 10) -> dict:
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = bench_flag

    m = _build_variant(variant, device)
    params_m = round(sum(p.numel() for p in m.parameters()) / 1e6, 3)

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    x4k = torch.randn(1, 3, 2176, 3840, device=device)
    for _ in range(n_warmup):
        _ = m(x4k)
    torch.cuda.synchronize()
    pre_alloc = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    pre_res = round(torch.cuda.max_memory_reserved() / (1024**3), 3)

    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(n_runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = m(x4k)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    steady_alloc = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    steady_res = round(torch.cuda.max_memory_reserved() / (1024**3), 3)

    return {
        "variant": variant,
        "params_M": params_m,
        "cudnn_benchmark": bench_flag,
        "vram_pre_warmup_GB": pre_alloc,
        "vram_pre_reserved_GB": pre_res,
        "vram_steady_GB": steady_alloc,
        "vram_steady_reserved_GB": steady_res,
        "median_ms": round(float(np.median(times)), 1),
        "p10_ms": round(float(np.percentile(times, 10)), 1),
        "p90_ms": round(float(np.percentile(times, 90)), 1),
    }


@torch.inference_mode()
def _verify_equivalence() -> dict:
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(2026)

    ckpt = GATE15_DIR / "mznet_m_15ep.pth"
    x = torch.rand(1, 3, 544, 960, device=device)
    m_orig = _load_mznet(False, ckpt, device).eval()
    _, _, y_orig = m_orig(x)
    del m_orig
    torch.cuda.empty_cache()

    res = {}
    for lazy in (False, True):
        key = "mznet_ffsc_lazy" if lazy else "mznet_ffsc_eager"
        mz = _load_mznet(False, ckpt, torch.device("cpu")).eval()
        mw = _FactorizedMZNetWrapper(mz, lazy_skip=lazy).to(device).eval()
        _, _, y_w = mw(x)
        diff = (y_orig - y_w).abs()
        res[key] = {
            "max_abs_diff": float(diff.max().item()),
            "mean_abs_diff": float(diff.mean().item()),
            "psnr_equiv_dB": round(float(-10.0 * np.log10(max(1e-16, float((diff**2).mean().item())))), 2),
        }
        del mw
        torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--bench", type=int, default=1)
    ap.add_argument("--verify-eq", action="store_true")
    args = ap.parse_args()

    if args.verify_eq:
        print(json.dumps(_verify_equivalence()), flush=True)
        return
    if args.worker is not None:
        print(json.dumps(_profile_worker(args.worker, bool(args.bench))), flush=True)
        return

    # Orchestrator mode: run each measurement in an isolated subprocess for uncontaminated VRAM stats
    py = sys.executable
    eq_raw = subprocess.check_output(
        [py, "-m", "pmr_net.bench_ffsc_attribution", "--verify-eq"], cwd=str(REPO_ROOT), text=True
    )
    eq_line = [ln for ln in eq_raw.strip().splitlines() if ln.strip().startswith("{")][-1]
    equiv = json.loads(eq_line)

    variants = ["mznet_orig", "mznet_ffsc_eager", "mznet_ffsc_lazy", "pmrnet_v75", "pmrnet_v76"]
    results: dict[str, dict] = {}
    for v in variants:
        results[v] = {}
        for bf in (True, False):
            out = subprocess.check_output(
                [py, "-m", "pmr_net.bench_ffsc_attribution", "--worker", v, "--bench", "1" if bf else "0"],
                cwd=str(REPO_ROOT),
                text=True,
            )
            jline = [ln for ln in out.strip().splitlines() if ln.strip().startswith("{")][-1]
            row = json.loads(jline)
            results[v]["params_M"] = row["params_M"]
            results[v][f"cudnn_bench_{bf}"] = {
                "vram_pre_warmup_GB": row["vram_pre_warmup_GB"],
                "vram_pre_reserved_GB": row["vram_pre_reserved_GB"],
                "vram_steady_GB": row["vram_steady_GB"],
                "vram_steady_reserved_GB": row["vram_steady_reserved_GB"],
                "median_ms": row["median_ms"],
                "p10_ms": row["p10_ms"],
                "p90_ms": row["p90_ms"],
            }
            print(
                f"  [{v:16s}] bench={str(bf):5s} | pre={row['vram_pre_warmup_GB']:5.3f} GB | "
                f"steady={row['vram_steady_GB']:5.3f} GB (res {row['vram_steady_reserved_GB']:5.3f}) | "
                f"med={row['median_ms']:6.1f} ms",
                flush=True,
            )

    orig_st = results["mznet_orig"]["cudnn_bench_True"]["vram_steady_GB"]
    eager_st = results["mznet_ffsc_eager"]["cudnn_bench_True"]["vram_steady_GB"]
    lazy_st = results["mznet_ffsc_lazy"]["cudnn_bench_True"]["vram_steady_GB"]
    v75_st = results["pmrnet_v75"]["cudnn_bench_True"]["vram_steady_GB"]
    v76_st = results["pmrnet_v76"]["cudnn_bench_True"]["vram_steady_GB"]

    attribution = {
        "protocol": "Exact IEEE fp32 (TF32=False, autocast=False), 4K (1,3,2176,3840), isolated subprocess per row",
        "numerical_equivalence_544x960": equiv,
        "models": results,
        "steady_vram_attribution_bench_True_GB": {
            "mznet_orig_GB": orig_st,
            "mznet_ffsc_eager_GB": eager_st,
            "mznet_ffsc_lazy_GB": lazy_st,
            "pmrnet_v75_GB": v75_st,
            "pmrnet_v76_GB": v76_st,
            "saving_factorized_ffsc_eager_GB": round(orig_st - eager_st, 3),
            "saving_factorized_ffsc_lazy_GB": round(orig_st - lazy_st, 3),
            "saving_remaining_backbone_to_v75_GB": round(lazy_st - v75_st, 3),
            "delta_bounded_lka_v75_to_v76_GB": round(v76_st - v75_st, 3),
            "pct_of_v75_total_saving_from_ffsc_lazy": round(
                100.0 * (orig_st - lazy_st) / max(1e-6, (orig_st - v75_st)), 1
            ),
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(attribution, indent=2), encoding="utf-8")
    print(f"\nSaved FFSC attribution -> {OUT_JSON}", flush=True)
    print(json.dumps(attribution["steady_vram_attribution_bench_True_GB"], indent=2), flush=True)


if __name__ == "__main__":
    main()
