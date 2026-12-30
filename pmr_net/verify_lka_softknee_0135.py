"""Pre-flight verification before launching 9.5h Soft-Knee Ep59->100 fork:
1. Verify ThresholdedSoftKnee FP16 +/-inf safety (ZERO NaN/Inf) & LKA-only attach count (27/27, SCA=0)
   & FP16 ONNX export (0 forbidden ops).
2. Calibrate 30 full-4K UHDM train images on Ep 59 EMA checkpoint (strict IEEE fp32) and save
   `softknee_thresholds_4k.json` into the forked dir & Windows mirror.
3. Evaluate ONLY-LKA Soft-Knee (T=1.5Q m=0.5Q, T=2.0Q m=0.5Q, T=1.0Q m=0.5Q) vs ALL (LKA+SCA T=1.5Q m=0.5Q)
   vs unclamped on BOTH Ep 60 and Ep 100 weights over:
   - UHDM 0135_moire.jpg (+ UHDM-Spikes-5)
   - FHDMi src_09852, src_11030, src_02568
   - LCDMoire 000023, 000096, 000049
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "baselines" / "UHDM"))

from pmr_net.audit_rigorous_paper import _discover_fhdmi_official_test  # noqa: E402
from pmr_net.data import discover_uhdm_pairs  # noqa: E402
from pmr_net.diag_softknee_and_v75_scan import (  # noqa: E402
    UHDM_SPIKES_5,
    _load_rgb_np,
    _load_v82,
    _np_to_tensor,
    calibrate_quantiles,
)
from pmr_net.eval_lcdmoire import discover_lcdmoire_pairs  # noqa: E402
from pmr_net.eval_official_uhdm import _official_psnr, _pad_official, _unpad_official  # noqa: E402
from pmr_net.model_v7 import _LinearLKA  # noqa: E402
from pmr_net.model_v8 import build_pmrnet_v82  # noqa: E402
from pmr_net.soft_knee import ThresholdedSoftKnee, attach_soft_knee, save_soft_knee_spec  # noqa: E402
from pmr_net.train_long_milestones import ARCH_SPECS, export_single_fp16_onnx  # noqa: E402

FORK_DIR = REPO_ROOT / "outputs" / "long_v82_softknee_ep59to100"
WIN_FORK_DIR = Path("/mnt/d/abyss/Projects/PMoireR/experiments/exp34_v82_softknee_ep59to100")
EP59_CKPT = FORK_DIR / "resume_latest.pth"
EP60_CKPT = REPO_ROOT / "outputs" / "long_v82_100ep" / "milestone_ep060.pth"
EP100_CKPT = REPO_ROOT / "outputs" / "long_v82_100ep" / "milestone_ep100.pth"


def verify_fp16_inf_and_lka_attach() -> None:
    sk = ThresholdedSoftKnee(t=50.0, m=25.0)
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        xs = torch.tensor([float("-inf"), -1e5, -50.0, -10.0, 0.0, 10.0, 50.0, 1e5, float("inf")], dtype=dt)
        ys = sk(xs)
        assert torch.isfinite(ys).all(), f"Non-finite output in {dt}: {ys}"
        inside = xs.abs() <= 50.0
        assert torch.equal(ys[inside], xs[inside]), f"Identity failed in {dt}"
        assert float(ys.abs().max().item()) <= 75.1, f"Ceiling exceeded in {dt}: {ys.abs().max()}"
    print("[OK] ThresholdedSoftKnee FP16/BF16/FP32 +/-inf safety verified (0 NaN, 0 Inf, exact identity <= T)", flush=True)


@torch.inference_mode()
def run_probe_eval(ckpt_path: Path, q_out: dict[str, float], q_mul: dict[str, float], target_pairs: list[tuple[str, Path, Path]], device: torch.device) -> dict:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ck.get("model_cfg", ARCH_SPECS["v82"]["cfg"])

    configs = [
        ("unclamped", None, 0.0, 0.0),
        ("lka_T1.0_m0.5", "lka", 1.0, 0.5),
        ("lka_T1.5_m0.5", "lka", 1.5, 0.5),
        ("lka_T2.0_m0.5", "lka", 2.0, 0.5),
        ("all_T1.5_m0.5", "all", 1.5, 0.5),
    ]
    out = {}
    for cname, target, tm, mm in configs:
        m = build_pmrnet_v82(**cfg).to(device).eval()
        m.load_state_dict(ck["ema"], strict=True)
        cnt = None
        if target is not None:
            cnt = attach_soft_knee(m, q_out, q_mul, t_mult=tm, m_mult=mm, scope="both", target=target)
            if target == "lka":
                assert cnt["n_lka_out"] == 27 and cnt["n_lka_mul"] == 27 and cnt["n_sca_out"] == 0 and cnt["n_sca_mul"] == 0, f"Unexpected LKA count: {cnt}"

        probe = {"end": 0.0, "lka": 0.0}
        hs = []
        for nm, mod in m.named_modules():
            if nm == "ending":
                hs.append(mod.register_forward_hook(lambda _m, _i, o: probe.__setitem__("end", max(probe["end"], float(o.detach().float().abs().max().item())))))
            elif isinstance(mod, _LinearLKA):
                hs.append(mod.register_forward_hook(lambda _m, _i, o: probe.__setitem__("lka", max(probe["lka"], float(o.detach().float().abs().max().item())))))

        rows = {}
        try:
            for tag, mp, gp in target_pairs:
                probe["end"] = probe["lka"] = 0.0
                x = _np_to_tensor(_load_rgb_np(mp), device)
                g = _np_to_tensor(_load_rgb_np(gp), device)
                xp, pad = _pad_official(x, 32)
                with torch.amp.autocast("cuda", enabled=False):
                    y = _unpad_official(m(xp)[0].float(), pad).clamp(0.0, 1.0)
                pv = _official_psnr(y, g)
                y_al = (y - (y - g).mean(dim=(0, 2, 3), keepdim=True)).clamp(0.0, 1.0)
                pal = _official_psnr(y_al, g)
                rows[tag] = {
                    "psnr": round(pv, 3),
                    "psnr_aligned": round(pal, 3),
                    "ending_max": round(probe["end"], 2),
                    "lka_max": round(probe["lka"], 1),
                }
        finally:
            for h in hs:
                h.remove()

        # Verify FP16 ONNX export once on lka_T1.5_m0.5
        if cname == "lka_T1.5_m0.5" and ckpt_path == EP60_CKPT:
            tmp_onnx = Path("/tmp/verify_v82_lka_only_fp16.onnx")
            info = export_single_fp16_onnx(m.cpu(), tmp_onnx)
            tmp_onnx.unlink(missing_ok=True)
            assert len(info["forbidden_ops"]) == 0, f"Forbidden ONNX ops: {info['forbidden_ops']}"
            print(f"[OK] LKA-only (27/27, SCA=0) FP16 ONNX export: {info['size_MB']} MB, {info['n_ops']} ops, 0 forbidden", flush=True)

        del m
        torch.cuda.empty_cache()
        u5_psnr = round(float(np.mean([rows[f"UHDM:{nm}"]["psnr"] for nm in UHDM_SPIKES_5])), 3)
        out[cname] = {"attach_counts": cnt, "uhdm_spikes_5_mean_psnr": u5_psnr, "images": rows}
        r0135 = rows["UHDM:0135_moire.jpg"]
        r09852 = rows["FHDMi:src_09852.png"]
        r11030 = rows["FHDMi:src_11030.png"]
        r02568 = rows["FHDMi:src_02568.png"]
        r023 = rows["LCD:000023.png"]
        print(
            f"  [{ckpt_path.stem:16s} | {cname:14s}] "
            f"0135={r0135['psnr']:6.3f}(e={r0135['ending_max']:4.2f}) | U5={u5_psnr:6.3f} | "
            f"09852={r09852['psnr']:5.2f}(e={r09852['ending_max']:5.2f}) | "
            f"11030={r11030['psnr']:5.2f}(e={r11030['ending_max']:4.2f}) | "
            f"02568={r02568['psnr']:5.2f}(e={r02568['ending_max']:4.2f}) | "
            f"000023={r023['psnr']:5.2f}(e={r023['ending_max']:5.2f})",
            flush=True,
        )
    return out


def main():
    verify_fp16_inf_and_lka_attach()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True

    uhdm_train = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/train/train"))
    uhdm_val = discover_uhdm_pairs(Path("/home/abyss/datasets/uhdm_data/extracted/test/test"))
    fhdmi_pairs = _discover_fhdmi_official_test(Path("/home/abyss/datasets/fhdmi_data/official_test"))
    lcd_pairs = discover_lcdmoire_pairs(Path("/home/abyss/datasets/lcdmoire"))

    uhdm_map = {mp.name: (mp, gp) for mp, gp in uhdm_val}
    fhdmi_map = {mp.name: (mp, gp) for mp, gp in fhdmi_pairs}
    lcd_map = {mp.name: (mp, gp) for mp, gp in lcd_pairs}

    # Calibrate ONCE on Ep 59 EMA (exact fork starting point) using 30 full-4K UHDM train images
    print("\n=== Calibrating 30 Full-4K UHDM Train Images on Ep 59 EMA (fork starting checkpoint) ===", flush=True)
    m59 = _load_v82(EP59_CKPT, device)
    q_out_4k, q_mul_4k, _, _ = calibrate_quantiles(m59, uhdm_train, device, full_4k=True, n_imgs=30)
    del m59
    torch.cuda.empty_cache()

    for dst in (FORK_DIR / "softknee_thresholds_4k.json", WIN_FORK_DIR / "softknee_thresholds_4k.json"):
        save_soft_knee_spec(
            dst,
            q_out_4k,
            q_mul_4k,
            t_mult=1.5,
            m_mult=0.5,
            scope="both",
            target="lka",
            meta={"n_train_4k_imgs": 30, "calibrated_from": "outputs/long_v82_softknee_ep59to100/resume_latest.pth (Ep59 EMA)"},
        )
    print(f"  Saved 4K calibration JSON to {FORK_DIR / 'softknee_thresholds_4k.json'} & Windows mirror", flush=True)

    target_pairs = (
        [(f"UHDM:{nm}", *uhdm_map[nm]) for nm in UHDM_SPIKES_5]
        + [(f"FHDMi:{nm}", *fhdmi_map[nm]) for nm in ("src_09852.png", "src_11030.png", "src_02568.png")]
        + [(f"LCD:{nm}", *lcd_map[nm]) for nm in ("000023.png", "000096.png", "000049.png")]
    )

    print("\n=== Pre-Flight Verification on Ep 60 & Ep 100 Checkpoints (ONLY-LKA vs ALL) ===", flush=True)
    res_ep60 = run_probe_eval(EP60_CKPT, q_out_4k, q_mul_4k, target_pairs, device)
    res_ep100 = run_probe_eval(EP100_CKPT, q_out_4k, q_mul_4k, target_pairs, device)

    out_json = WIN_FORK_DIR / "preflight_lka_only_0135_check.json"
    out_json.write_text(json.dumps({"ep60": res_ep60, "ep100": res_ep100}, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved preflight check to {out_json}", flush=True)


if __name__ == "__main__":
    main()
