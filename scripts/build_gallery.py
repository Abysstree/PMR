"""Generate a self-contained static HTML result gallery from samples/manifest.csv and showcase assets.

The generated gallery works completely offline (no server or model inference needed)
and displays both strong showcase cases, labeled honest failure/limitation cases,
physics-aware ablation comparisons, and TensorRT deployment benchmarks.
"""

import argparse
import csv
import html
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


GALLERY_CARDS = [
    {
        "id": "ui_02_02",
        "title": "Red Gradient Music UI + Chinese Lyrics",
        "tag": "Strong",
        "tag_cls": "tag-good",
        "collage": "../assets/showcase/ui_02_02_collage.jpg",
        "gif": "../assets/showcase/ui_02_02_wipe.gif",
        "summary": "Severe diagonal red/purple moiré waves across a flat gradient are completely eliminated while preserving crisp Chinese typography.",
    },
    {
        "id": "ui_03_01",
        "title": "Game Journal UI (Scroll Ink Illustration)",
        "tag": "Strong",
        "tag_cls": "tag-good",
        "collage": "../assets/showcase/ui_03_01_collage.jpg",
        "gif": None,
        "summary": "Heavy rainbow moiré stripes over an antique scroll illustration and vertical calligraphy are cleanly removed with every fine brushstroke preserved.",
    },
    {
        "id": "game_01_01",
        "title": "Stylized 2D Game Cutscene Clouds",
        "tag": "Strong",
        "tag_cls": "tag-good",
        "collage": "../assets/showcase/game_01_01_collage.jpg",
        "gif": "../assets/showcase/game_01_01_wipe.gif",
        "summary": "Harsh cyan/magenta aliasing bands across cream stylized clouds are wiped away without blurring delicate red ink contours.",
    },
    {
        "id": "text_04_01",
        "title": "Light-Mode Academic Paper (Attention Is All You Need)",
        "tag": "Strong",
        "tag_cls": "tag-good",
        "collage": "../assets/showcase/text_04_01_collage.jpg",
        "gif": "../assets/showcase/text_04_01_wipe.gif",
        "summary": "Vertical green/magenta moiré waves and subpixel mesh disappear while tiny serif body text and emails remain razor-sharp.",
    },
    {
        "id": "game_u05_01",
        "title": "Destined One — Snowy Temple (FFT Auto-Scale 0.33x)",
        "tag": "Physics-Aware",
        "tag_cls": "tag-good",
        "collage": "../assets/showcase/game_u05_01_collage.jpg",
        "gif": None,
        "summary": "Close-up screen capture with 8.46 px physical LCD pixel pitch; FFT auto-scale (0.33x) + tone anchor cleanly removes the coarse subpixel grid across the snow and golden crown.",
    },
    {
        "id": "game_u06_01",
        "title": "Destined One & Kang-Jin Loong (FFT Auto-Scale 0.46x)",
        "tag": "Physics-Aware",
        "tag_cls": "tag-good",
        "collage": "../assets/showcase/game_u06_01_collage.jpg",
        "gif": None,
        "summary": "Close-up 6.09 px screen mesh across Kang-Jin Loong's cyan eye and iridescent scales is eliminated in 0.175 s via FFT auto-scale (0.46x) while keeping fine scale highlights sharp.",
    },
    {
        "id": "game_u01_01",
        "title": "Brick Architecture (Grid & Color Aliasing)",
        "tag": "Strong",
        "tag_cls": "tag-good",
        "collage": "../assets/showcase/game_u01_01_collage.jpg",
        "gif": None,
        "summary": "Dense screen subpixel grid and purple/blue color aliasing across fine masonry and window mullions are cleanly restored.",
    },
    {
        "id": "photo_03_02",
        "title": "Milky Way Night Sky — Star Over-Smoothing",
        "tag": "Limitation",
        "tag_cls": "tag-warn",
        "collage": "../assets/showcase/photo_03_02_limitation_collage.jpg",
        "gif": None,
        "summary": "Honest failure mode: baseline ESDNet removes blue color cast & grid, but suppresses dense pinpoint stars (HF RMS 42.3 -> 9.0). Recovered to 37.4 via our local 2D STFT spectral gate below.",
    },
]

PHYSICS_CARDS = [
    {
        "title": "Exp A + B: FFT Scale Router (0.25x) + ISP Tone Anchor (game_u03_04)",
        "img": "../assets/showcase/expAB_combined_crop.jpg",
        "desc": "Baseline ESDNet fails on 11.9 px ultra-close LCD pixel dots (peak prom 3.30) and shifts color brown. FFT Nyquist-guided 0.25x scaling erases the grid (prom 1.48) in 0.050 s (~15x faster) while Tone Anchor restores native green-bronze color.",
    },
    {
        "title": "Exp B: ISP-Preserving Tone Anchoring (text_03_01)",
        "img": "../assets/showcase/expB_text_03_01_crop.jpg",
        "desc": "Baseline ESDNet applies smartphone auto-exposure prior and clips 91.7% of pixels to pure white (mean 126.7 -> 249.0). Ultra-low-frequency tone anchoring keeps moiré removal intact with 0.00% highlight clipping.",
    },
    {
        "title": "Exp C: Local 256×256 2D STFT Spectral-Peak Gating (photo_03_02)",
        "img": "../assets/showcase/expC2_stft_photo_03_02.jpg",
        "desc": "Preserves ESDNet's chrominance cleaning while gating luminance residuals via overlapping Hann-windowed 2D STFT peaks—keeping Milky Way stars sparkling (HF RMS 37.4 vs baseline 9.0) without global-FFT edge ringing.",
    },
    {
        "title": "Deployment Fidelity: PyTorch vs ONNX Runtime vs TensorRT FP16/BF16/INT8",
        "img": "../assets/showcase/backend_fidelity_1080p.jpg",
        "desc": "TensorRT FP16 delivers 26.4 ms (1080p), 98.3 ms (4K, 5.6x speedup), and 213.6 ms (18MP, 5.77 GB VRAM) at 72.9 dB lossless fidelity. Naive INT8 PTQ shows highlight graying (25.1 dB) and Q/DQ slowdown (60.5 ms).",
    },
]


def build_html(manifest_path: Path, out_html: Path, asset_prefix: str = "../assets/showcase"):
    meta_by_id = {}
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                meta_by_id[r["id"]] = r

    def asset_url(rel: str):
        return f"{asset_prefix}/{Path(rel).name}"

    cards_html = []
    for c in GALLERY_CARDS:
        m = meta_by_id.get(c["id"], {})
        res = m.get("resolution", "5184x3456")
        inf = m.get("baseline_inf_s", "")
        inf_str = f"{float(inf):.2f}s (FP16)" if inf else "FP16"
        scale = m.get("moire_scale", "-")
        gif_block = (
            f'<div class="gif-wrap"><div class="subcap">Interactive Wipe Loop (Before → After)</div>'
            f'<img src="{asset_url(c["gif"])}" alt="{html.escape(c["title"])} wipe" loading="lazy"/></div>'
            if c["gif"]
            else ""
        )
        cards_html.append(f"""
        <article class="card">
          <div class="card-head">
            <div>
              <h3>{html.escape(c["title"])}</h3>
              <div class="meta">ID: <code>{c["id"]}</code> · Resolution: <code>{res}</code> · Moiré Scale: <code>{scale}</code> · ESDNet Base: <code>{inf_str}</code></div>
            </div>
            <span class="tag {c['tag_cls']}">{c["tag"]}</span>
          </div>
          <p class="desc">{html.escape(c["summary"])}</p>
          <img class="collage" src="{asset_url(c['collage'])}" alt="{html.escape(c['title'])}" loading="lazy"/>
          {gif_block}
        </article>
        """)

    phys_html = []
    for p in PHYSICS_CARDS:
        phys_html.append(f"""
        <article class="card">
          <h3>{html.escape(p["title"])}</h3>
          <p class="desc">{html.escape(p["desc"])}</p>
          <img class="collage" src="{asset_url(p['img'])}" alt="{html.escape(p['title'])}" loading="lazy"/>
        </article>
        """)

    manifest_rows = []
    for sid, m in meta_by_id.items():
        manifest_rows.append(
            f"<tr><td><code>{html.escape(sid)}</code></td>"
            f"<td>{html.escape(m.get('content_type',''))}</td>"
            f"<td><code>{html.escape(m.get('resolution',''))}</code></td>"
            f"<td>{html.escape(m.get('moire_scale',''))}</td>"
            f"<td><code>{html.escape(m.get('review_label',''))}</code></td>"
            f"<td><code>{html.escape(m.get('baseline_inf_s',''))}s</code></td>"
            f"<td>{html.escape(m.get('notes',''))}</td></tr>"
        )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Photo Moiré Removal (PMR) — Offline Result Gallery</title>
  <style>
    :root {{ --bg:#0f1117; --card:#171a23; --border:#272c3a; --text:#e8ecf4; --muted:#9aa4b8; --accent:#4ea1ff; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.55; }}
    header {{ max-width:1280px; margin:0 auto; padding:36px 24px 16px; border-bottom:1px solid var(--border); }}
    header h1 {{ margin:0 0 8px; font-size:28px; }}
    header p {{ margin:0; color:var(--muted); max-width:920px; }}
    .pills {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:14px; }}
    .pill {{ background:#1f2534; border:1px solid var(--border); padding:4px 10px; border-radius:999px; font-size:12px; color:#cbd5e1; }}
    main {{ max-width:1280px; margin:0 auto; padding:24px; }}
    h2 {{ margin:28px 0 14px; font-size:20px; border-left:4px solid var(--accent); padding-left:10px; }}
    .grid {{ display:grid; grid-template-columns:1fr; gap:20px; }}
    .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; }}
    .card-head {{ display:flex; justify-content:space-between; align-items:flex-start; gap:12px; flex-wrap:wrap; }}
    .card h3 {{ margin:0 0 4px; font-size:17px; }}
    .meta {{ font-size:12px; color:var(--muted); }}
    .desc {{ margin:10px 0 14px; color:#c8d0e0; font-size:14px; }}
    .tag {{ padding:3px 10px; border-radius:999px; font-size:12px; font-weight:600; }}
    .tag-good {{ background:#123726; color:#5eead4; border:1px solid #1f5f45; }}
    .tag-warn {{ background:#3d2611; color:#fbbf24; border:1px solid #6b4219; }}
    img.collage {{ width:100%; height:auto; border-radius:8px; border:1px solid var(--border); display:block; }}
    .gif-wrap {{ margin-top:12px; text-align:center; }}
    .gif-wrap img {{ max-width:760px; width:100%; border-radius:8px; border:1px solid var(--border); }}
    .subcap {{ font-size:12px; color:var(--muted); margin-bottom:6px; }}
    table {{ width:100%; border-collapse:collapse; font-size:13px; background:var(--card); border-radius:10px; overflow:hidden; border:1px solid var(--border); }}
    th, td {{ padding:9px 11px; border-bottom:1px solid var(--border); text-align:left; vertical-align:top; }}
    th {{ background:#1d2230; color:#cbd5e1; font-weight:600; }}
    code {{ background:#222838; padding:1px 5px; border-radius:4px; font-size:12px; }}
    footer {{ max-width:1280px; margin:32px auto; padding:0 24px 36px; color:var(--muted); font-size:12px; }}
  </style>
</head>
<body>
  <header>
    <h1>Photo Moiré Removal (PMR) — Offline Result Gallery</h1>
    <p>Cross-device 18MP Canon EOS 100D real-world evaluation of UHDM/ESDNet, zero-training physics-aware inference modules (FFT scale routing, ISP tone anchor, local 2D STFT spectral gating), and TensorRT FP16 deployment benchmarks on RTX 5070 Ti.</p>
    <div class="pills">
      <span class="pill">Baseline: UHDM / ESDNet (5.93M params)</span>
      <span class="pill">Dataset: 69 Handheld Canon 18MP Captures</span>
      <span class="pill">TensorRT FP16: 26.4 ms @ 1080p · 98.3 ms @ 4K · 213.6 ms @ 18MP</span>
      <span class="pill">5.6× Faster @ 4K · 64% Lower VRAM @ 18MP</span>
    </div>
  </header>
  <main>
    <h2>1. Cross-Device 18MP Showcase &amp; Honest Limitations</h2>
    <div class="grid">{"".join(cards_html)}</div>

    <h2>2. Zero-Training Physics-Aware Ablations &amp; TensorRT Fidelity</h2>
    <div class="grid">{"".join(phys_html)}</div>

    <h2>3. Curated Evaluation Manifest (16 Samples)</h2>
    <table>
      <thead><tr><th>ID</th><th>Content</th><th>Resolution</th><th>Moiré Scale</th><th>Review</th><th>ESDNet FP16</th><th>Notes</th></tr></thead>
      <tbody>{"".join(manifest_rows)}</tbody>
    </table>
  </main>
  <footer>Generated by <code>scripts/build_gallery.py</code> · Repository: <code>https://github.com/Abysstree/PMR</code></footer>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page, encoding="utf-8", newline="\n")
    print(f"Wrote static gallery: {out_html} ({out_html.stat().st_size} bytes)")


def main():
    parser = argparse.ArgumentParser(description="Build offline static HTML gallery for PMR.")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "samples" / "manifest.csv")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "gallery" / "index.html")
    parser.add_argument("--asset-prefix", default="../assets/showcase")
    args = parser.parse_args()
    build_html(args.manifest, args.output, asset_prefix=args.asset_prefix)


if __name__ == "__main__":
    main()
