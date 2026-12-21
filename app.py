"""Lightweight local Gradio demo for UHDM / ESDNet photo demoiréing.

Usage:
    python app.py --host 127.0.0.1 --port 7860
"""

import argparse
import sys
from pathlib import Path

import gradio as gr
import torch
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent
UHDM_DIR = REPO_ROOT / "baselines" / "UHDM"
sys.path.insert(0, str(UHDM_DIR))

from demo_test import (  # noqa: E402
    build_model,
    infer_pil_image,
    load_checkpoint,
    resolve_device,
    warmup_model,
)


class DemoEngine:
    def __init__(self, checkpoint: Path, variant: str = "base", device_name: str = "auto"):
        self.device = resolve_device(device_name)
        self.variant = variant
        self.checkpoint = checkpoint
        self.gpu_name = torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "cpu"
        self.model = build_model(variant).to(self.device)
        load_checkpoint(self.model, checkpoint, self.device)
        self.model.eval()
        warmup_model(self.model, self.device, "fp16" if self.device.type == "cuda" else "fp32", runs=1)
        self.last_shape = None

    def run(self, image: Image.Image, precision: str, auto_scale: bool, tone_anchor: float, spectral_gate: bool):
        if image is None:
            raise gr.Error("Please upload or select a moiré photo first.")
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        if self.device.type != "cuda":
            precision = "fp32"
        out_pil, meta = infer_pil_image(
            self.model,
            rgb,
            self.device,
            precision=precision,
            auto_scale=auto_scale,
            tone_anchor=tone_anchor,
            spectral_gate=spectral_gate,
            last_shape=self.last_shape,
        )
        self.last_shape = meta["padded_shape"]
        return rgb, out_pil, meta


def make_crop_pair(before_im: Image.Image, after_im: Image.Image, cx_pct: float, cy_pct: float, size_pct: float):
    if before_im is None or after_im is None:
        return None, None
    w, h = before_im.size
    side = max(64, int(round(min(w, h) * (size_pct / 100.0))))
    cx = int(round(w * (cx_pct / 100.0)))
    cy = int(round(h * (cy_pct / 100.0)))
    x0 = max(0, min(w - side, cx - side // 2))
    y0 = max(0, min(h - side, cy - side // 2))
    box = (x0, y0, min(w, x0 + side), min(h, y0 + side))
    return before_im.crop(box), after_im.crop(box)


def format_metrics(meta: dict, gpu_name: str, precision: str, auto_scale: bool, tone_anchor: float, spectral_gate: bool):
    w, h = meta["input_size"]
    sc = meta["scale_info"]
    scale_str = (
        f"triggered `scale={sc['scale']}x` (detected LCD period `{sc['period_px']} px`, prom `{sc['prominence']}`)"
        if sc["triggered"]
        else (f"native `1.0x` (period `{sc['period_px']} px`, prom `{sc['prominence']}`)" if auto_scale else "off (`1.0x`)")
    )
    return (
        f"**Resolution:** `{w} × {h}` | **Device:** `{gpu_name}` (`{precision}`)  \n"
        f"**Inference:** `{meta['inference_s']:.3f} s` | **Preprocess:** `{meta['preprocess_s']:.3f} s` | "
        f"**Postprocess:** `{meta['postprocess_s']:.3f} s` | **Peak VRAM:** `{meta['peak_vram_gb']:.2f} GB`  \n"
        f"**Physics Modules:** Auto-Scale={scale_str} · Tone-Anchor=`{tone_anchor:.2f}` · Local-STFT-Gate=`{spectral_gate}`"
    )


def build_demo(engine: DemoEngine):
    sample_qr = UHDM_DIR / "figures" / "QR.jpg"
    examples = [[str(sample_qr)]] if sample_qr.is_file() else None

    with gr.Blocks(title="Photo Moiré Removal — ESDNet Demo") as demo:
        gr.Markdown(
            "# Photo Moiré Removal (`ESDNet` + Physics-Aware Inference)\n"
            "Upload a moiré-corrupted screen photo, run local GPU inference, drag the before/after slider, "
            "and inspect synchronized 1:1 detail crops."
        )

        state_before = gr.State(None)
        state_after = gr.State(None)

        with gr.Row():
            with gr.Column(scale=1):
                inp_img = gr.Image(type="pil", label="Input Moiré Photo")
                precision = gr.Radio(["fp16", "fp32"], value="fp16", label="Precision (CUDA)")
                with gr.Accordion("Optional Zero-Training Physics-Aware Controls", open=True):
                    auto_scale = gr.Checkbox(
                        value=False,
                        label="FFT Auto-Scale (for ultra-close coarse LCD pixel grids >= 4.5 px)",
                    )
                    tone_anchor = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        step=0.1,
                        value=0.0,
                        label="ISP Tone Anchor (0 = pure ESDNet, 1 = preserve camera exposure/WB)",
                    )
                    spectral_gate = gr.Checkbox(
                        value=False,
                        label="Local 2D STFT Spectral Gate (protects pinpoint stars / broadband HF)",
                    )
                run_btn = gr.Button("Run Demoiréing", variant="primary")
                if examples:
                    gr.Examples(examples=examples, inputs=[inp_img], label="Sample Image")

            with gr.Column(scale=2):
                slider_out = gr.ImageSlider(label="Before (Left) / After (Right) Interactive Comparison", type="pil")
                metrics_md = gr.Markdown("Upload an image and click **Run Demoiréing**.")

                with gr.Row():
                    crop_x = gr.Slider(10, 90, value=50, step=2, label="Zoom Center X (%)")
                    crop_y = gr.Slider(10, 90, value=50, step=2, label="Zoom Center Y (%)")
                    crop_sz = gr.Slider(8, 40, value=18, step=2, label="Zoom Window (% of short side)")
                with gr.Row():
                    crop_before = gr.Image(type="pil", label="Zoom Crop — Input (1:1)")
                    crop_after = gr.Image(type="pil", label="Zoom Crop — Restored (1:1)")

        def on_run(img, prec, a_scale, t_anc, s_gate, cx, cy, csz):
            before_im, after_im, meta = engine.run(img, prec, a_scale, t_anc, s_gate)
            cb, ca = make_crop_pair(before_im, after_im, cx, cy, csz)
            md = format_metrics(meta, engine.gpu_name, prec, a_scale, t_anc, s_gate)
            return (before_im, after_im), md, before_im, after_im, cb, ca

        run_btn.click(
            fn=on_run,
            inputs=[inp_img, precision, auto_scale, tone_anchor, spectral_gate, crop_x, crop_y, crop_sz],
            outputs=[slider_out, metrics_md, state_before, state_after, crop_before, crop_after],
        )

        for ctrl in (crop_x, crop_y, crop_sz):
            ctrl.change(
                fn=make_crop_pair,
                inputs=[state_before, state_after, crop_x, crop_y, crop_sz],
                outputs=[crop_before, crop_after],
            )

    return demo


def parse_args():
    parser = argparse.ArgumentParser(description="Launch local Gradio photo demoiréing demo.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=UHDM_DIR / "pretrain_model" / "uhdm_checkpoint.pth",
    )
    parser.add_argument("--variant", choices=("base", "large"), default="base")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    return parser.parse_args()


def main():
    args = parse_args()
    engine = DemoEngine(args.checkpoint, variant=args.variant, device_name=args.device)
    demo = build_demo(engine)
    demo.launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()
