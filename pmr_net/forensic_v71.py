import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

ROOT = Path('/home/abyss/workspace/PMR-code')
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p != _SCRIPT_DIR]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'baselines' / 'UHDM'))

from pmr_net.data import discover_uhdm_pairs
from pmr_net.eval_official_uhdm import OfficialUHDMSSIM, _official_psnr
from pmr_net.gate15_card import save_card
from pmr_net.model_v7 import build_pmrnet_v7
from pmr_net.shootout_v7_15ep import OUT_DIR, build_official_mznet_m, run_pad32


def load_rgb_tensor(p: Path) -> torch.Tensor:
    arr = np.asarray(Image.open(p).convert('RGB'), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def grid_dx(t: torch.Tensor) -> float:
    return float((t[:, :, :, 1:] - t[:, :, :, :-1]).abs().mean().item())


def main():
    device = torch.device('cuda')
    ssim_fn = OfficialUHDMSSIM().to(device)

    mzm = build_official_mznet_m().to(device).eval()
    mzm.load_state_dict(
        torch.load(str(OUT_DIR / 'mznet_m_15ep.pth'), map_location=device, weights_only=False)['ema']
    )

    v71 = build_pmrnet_v7(local_only=True).to(device).eval()
    v71.load_state_dict(
        torch.load(str(OUT_DIR / 'pmrnet_v71_15ep.pth'), map_location=device, weights_only=False)['ema']
    )

    all_val = discover_uhdm_pairs(Path('/home/abyss/datasets/uhdm_data/extracted/test/test'))
    val50_pairs = all_val[::10][:50]

    grid_names = {'0030_moire.jpg', '0070_moire.jpg', '0080_moire.jpg', '0110_moire.jpg', '0120_moire.jpg'}
    grid_5 = {}
    rows = []

    with torch.no_grad():
        for src_p, gt_p in val50_pairs:
            name = src_p.name
            x = load_rgb_tensor(src_p).to(device)
            g = load_rgb_tensor(gt_p).to(device)
            ym = run_pad32(mzm, x, True).clamp(0, 1)
            yv = run_pad32(v71, x, False).clamp(0, 1)

            pm = float(_official_psnr(ym, g))
            pv = float(_official_psnr(yv, g))
            sm = float(ssim_fn(ym, g))
            sv = float(ssim_fn(yv, g))

            # DC-aligned PSNR (removes pure global RGB mean offset)
            ym_dc = (ym - ym.mean(dim=(2, 3), keepdim=True) + g.mean(dim=(2, 3), keepdim=True)).clamp(0, 1)
            yv_dc = (yv - yv.mean(dim=(2, 3), keepdim=True) + g.mean(dim=(2, 3), keepdim=True)).clamp(0, 1)
            pm_nodc = float(_official_psnr(ym_dc, g))
            pv_nodc = float(_official_psnr(yv_dc, g))

            # Separate low-freq (64x64 pooled) vs high-freq residual MSE
            lf_m = float(F.mse_loss(F.avg_pool2d(ym, 64), F.avg_pool2d(g, 64)).item())
            lf_v = float(F.mse_loss(F.avg_pool2d(yv, 64), F.avg_pool2d(g, 64)).item())
            tot_m = float(F.mse_loss(ym, g).item())
            tot_v = float(F.mse_loss(yv, g).item())
            dc_m = float((ym.mean(dim=(2, 3)) - g.mean(dim=(2, 3))).abs().mean().item())
            dc_v = float((yv.mean(dim=(2, 3)) - g.mean(dim=(2, 3))).abs().mean().item())

            rows.append({
                'name': name,
                'src': str(src_p),
                'gt': str(gt_p),
                'mzm_psnr': round(pm, 3),
                'v71_psnr': round(pv, 3),
                'delta': round(pv - pm, 3),
                'mzm_nodc': round(pm_nodc, 3),
                'v71_nodc': round(pv_nodc, 3),
                'delta_nodc': round(pv_nodc - pm_nodc, 3),
                'mzm_ssim': round(sm, 4),
                'v71_ssim': round(sv, 4),
                'dc_m': round(dc_m, 4),
                'dc_v': round(dc_v, 4),
                'lf_frac_m': round(lf_m / max(tot_m, 1e-10), 3),
                'lf_frac_v': round(lf_v / max(tot_v, 1e-10), 3),
                'in_mean': round(float(x.mean()), 3),
                'gt_mean': round(float(g.mean()), 3),
                'mzm_mean': round(float(ym.mean()), 3),
                'v71_mean': round(float(yv.mean()), 3),
                'h': int(x.shape[2]),
                'w': int(x.shape[3]),
            })
            if name in grid_names:
                grid_5[name] = {
                    'psnr': round(pv, 3),
                    'ssim': round(sv, 4),
                    'dx': round(grid_dx(yv), 4),
                }
                if name == '0030_moire.jpg':
                    print(f"[Sanity] 0030 mzm dx={grid_dx(ym):.4f} (card=0.0204) psnr={pm:.3f} (card=19.979)", flush=True)

    rows_sorted = sorted(rows, key=lambda r: r['delta'])
    wins = sum(1 for r in rows if r['delta'] > 0)
    wins_nodc = sum(1 for r in rows if r['delta_nodc'] > 0)
    wins_ssim = sum(1 for r in rows if r['v71_ssim'] > r['mzm_ssim'])
    mean_m = float(np.mean([r['mzm_psnr'] for r in rows]))
    mean_v = float(np.mean([r['v71_psnr'] for r in rows]))
    med_delta = float(np.median([r['delta'] for r in rows]))
    trim3_delta = float(np.mean([r['delta'] for r in rows_sorted[3:-3]]))
    mean_nodc_m = float(np.mean([r['mzm_nodc'] for r in rows]))
    mean_nodc_v = float(np.mean([r['v71_nodc'] for r in rows]))

    print(
        f'Val50-4K: mzm={mean_m:.3f} vs v7.1={mean_v:.3f} (d={mean_v - mean_m:+.3f}) | '
        f'PSNR wins={wins}/50 | SSIM wins={wins_ssim}/50 | median_d={med_delta:+.3f} | trim3_d={trim3_delta:+.3f}',
        flush=True,
    )
    print(
        f'DC-aligned PSNR: mzm={mean_nodc_m:.3f} vs v7.1={mean_nodc_v:.3f} '
        f'(delta_nodc={mean_nodc_v - mean_nodc_m:+.3f}, wins={wins_nodc}/50)',
        flush=True,
    )
    print('--- WORST 10 for v7.1 vs MZNet-M ---', flush=True)
    for r in rows_sorted[:10]:
        print(
            f"{r['name']} ({r['w']}x{r['h']}): mzm={r['mzm_psnr']:.2f} v71={r['v71_psnr']:.2f} "
            f"(d={r['delta']:+.2f}, nodc_d={r['delta_nodc']:+.2f}) | ssim {r['mzm_ssim']:.3f}->{r['v71_ssim']:.3f} | "
            f"dc {r['dc_m']:.4f}->{r['dc_v']:.4f} | lf_frac {r['lf_frac_m']:.2f}->{r['lf_frac_v']:.2f} | "
            f"mean in/gt/mzm/v71={r['in_mean']}/{r['gt_mean']}/{r['mzm_mean']}/{r['v71_mean']}",
            flush=True,
        )
    print('--- BEST 8 for v7.1 vs MZNet-M ---', flush=True)
    for r in rows_sorted[-8:][::-1]:
        print(
            f"{r['name']} ({r['w']}x{r['h']}): mzm={r['mzm_psnr']:.2f} v71={r['v71_psnr']:.2f} "
            f"(d={r['delta']:+.2f}, nodc_d={r['delta_nodc']:+.2f}) | ssim {r['mzm_ssim']:.3f}->{r['v71_ssim']:.3f} | "
            f"dc {r['dc_m']:.4f}->{r['dc_v']:.4f} | lf_frac {r['lf_frac_m']:.2f}->{r['lf_frac_v']:.2f}",
            flush=True,
        )

    # Check 768-crop vs 4K-at-center768 on the 5 worst images to see if it's scale shift OR intrinsic content error!
    print('--- WORST 5: 768-CROP vs 4K@CENTER768 CHECK ---', flush=True)
    out_dir = Path('/mnt/d/abyss/Projects/PMoireR/experiments/exp19_v71_local_15ep')
    for idx_w, r in enumerate(rows_sorted[:5]):
        x = load_rgb_tensor(Path(r['src'])).to(device)
        g = load_rgb_tensor(Path(r['gt'])).to(device)
        _, _, h, w = x.shape
        y0, x0 = (h - 768) // 2, (w - 768) // 2
        xc = x[:, :, y0:y0 + 768, x0:x0 + 768]
        gc = g[:, :, y0:y0 + 768, x0:x0 + 768]
        with torch.no_grad():
            ym_full = run_pad32(mzm, x, True).clamp(0, 1)
            yv_full = run_pad32(v71, x, False).clamp(0, 1)
            ym_c = run_pad32(mzm, xc, True).clamp(0, 1)
            yv_c = run_pad32(v71, xc, False).clamp(0, 1)
        pm_c = float(_official_psnr(ym_c, gc))
        pv_c = float(_official_psnr(yv_c, gc))
        pm_fc = float(_official_psnr(ym_full[:, :, y0:y0 + 768, x0:x0 + 768], gc))
        pv_fc = float(_official_psnr(yv_full[:, :, y0:y0 + 768, x0:x0 + 768], gc))
        print(
            f"  {r['name']}: c768 mzm={pm_c:.2f} v71={pv_c:.2f} (d={pv_c - pm_c:+.2f}) | "
            f"4K@c mzm={pm_fc:.2f} v71={pv_fc:.2f} (d={pv_fc - pm_fc:+.2f}) | "
            f"4K_full mzm={r['mzm_psnr']:.2f} v71={r['v71_psnr']:.2f} (d={r['delta']:+.2f})",
            flush=True,
        )
        if idx_w < 3:
            def to_pil(t):
                return Image.fromarray((t[0].cpu().permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8))
            panels = [
                (f"Input {r['name']}", to_pil(x)),
                ('GT (4K)', to_pil(g)),
                (f"MZNet-M {r['mzm_psnr']:.2f}dB (SSIM {r['mzm_ssim']:.3f})", to_pil(ym_full)),
                (f"v7.1 {r['v71_psnr']:.2f}dB ({r['delta']:+.2f}, SSIM {r['v71_ssim']:.3f})", to_pil(yv_full)),
            ]
            tw, th = 640, 360
            strip = Image.new('RGB', (tw * 2, th * 2 + 60), (20, 20, 20))
            draw = ImageDraw.Draw(strip)
            for k, (lbl, im) in enumerate(panels):
                cx, cy = (k % 2) * tw, (k // 2) * (th + 30)
                strip.paste(im.resize((tw, th), Image.BICUBIC), (cx, cy + 30))
                draw.text((cx + 10, cy + 6), lbl, fill=(255, 255, 255))
            strip.save(out_dir / f"forensic_{r['name'].split('_')[0]}.jpg", quality=95)

    (out_dir / 'val50_per_image_forensic.json').write_text(json.dumps({
        'wins': wins,
        'wins_nodc': wins_nodc,
        'wins_ssim': wins_ssim,
        'mean_mzm': round(mean_m, 4),
        'mean_v71': round(mean_v, 4),
        'mean_delta': round(mean_v - mean_m, 4),
        'median_delta': round(med_delta, 4),
        'trim3_delta': round(trim3_delta, 4),
        'mean_nodc_mzm': round(mean_nodc_m, 4),
        'mean_nodc_v71': round(mean_nodc_v, 4),
        'grid_5': grid_5,
        'rows': rows_sorted,
    }, indent=2), encoding='utf-8')

    v71_sum = json.loads((out_dir / 'v71_15ep_summary.json').read_text(encoding='utf-8'))
    sp = v71_sum['stripe_probe']
    sc = v71_sum['scale_consistency_sub20']
    card = {
        'id': 'pmrnet_v71_15ep',
        'name': 'PMRNet-v7.1 (Pure Local)',
        'status': 'completed',
        'exp_dir': 'experiments/exp19_v71_local_15ep',
        'ckpt': 'outputs/shootout_v7_15ep/pmrnet_v71_15ep.pth',
        'hardware': {
            'params_M': 16.031,
            'macs_4k_T': 0.862,
            'infer_4k_ms': 602,
            'vram_4k_GB': 4.66,
            'train_wall_s': v71_sum['pmrnet_v71_15ep']['train_wall_s'],
            'onnx_fp16': '31.12 MB (24 ops, 0 Tanh)',
        },
        'val50_4k': v71_sum['pmrnet_v71_15ep']['final_eval'],
        'scale_consistency_sub20': {
            'c768': sc['v71_c768'],
            'f_at_c': sc['v71_f_at_c'],
            'full': sc['v71_full'],
        },
        'grid_forensic_5img': grid_5,
        'stripe_probe_18mp': {
            'ui_02_02': sp['ui_02_02_native18mp']['pmrnet_v71_15ep'],
            'game_02_02': sp['game_02_02_native18mp']['pmrnet_v71_15ep'],
        },
        'stripe_probe_1920p': {
            'ui_02_02': sp['ui_02_02_1920p']['pmrnet_v71_15ep'],
            'game_02_02': sp['game_02_02_1920p']['pmrnet_v71_15ep'],
        },
        'final_train_loss': v71_sum['pmrnet_v71_15ep']['ep_logs'][-1]['loss'],
    }
    save_card(card)
    print('Saved standardized card pmrnet_v71_15ep and updated LEADERBOARD.md', flush=True)


if __name__ == '__main__':
    main()
