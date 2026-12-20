"""Interactive demo: upload an old photo, see what the analyzer decides, compare before/after.

    python app.py            # then open http://127.0.0.1:7860
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from restore import Pipeline, load_config
from restore.config import STAGE_ORDER, ROOT
from restore.utils import list_images

BASE_CFG = load_config()
STAGE_LABELS = {
    "scratch": "1 · Scratch & dust detection", "inpaint": "2 · Inpainting", "denoise": "3 · Denoising",
    "tone": "4 · Tone (fading / sepia)", "sr": "5 · Super-resolution", "face": "6 · Face enhancement",
    "colorize": "7 · Colorization",
}


def restore(image, mask, detector, scale, sr_denoise, face_strength, k_sigma, *modes):
    if image is None:
        raise gr.Error("Upload an image first.")
    overrides = {f"stages.{s}.mode": m for s, m in zip(STAGE_ORDER, modes)}
    overrides.update({"stages.sr.scale": int(scale), "stages.sr.denoise_strength": sr_denoise,
                      "stages.face.strength": face_strength, "stages.scratch.k_sigma": k_sigma,
                      "stages.scratch.method": detector})
    pipe = Pipeline(BASE_CFG, overrides)

    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    user_mask = None
    if mask is not None:
        m = mask if mask.ndim == 2 else mask[..., :3].max(axis=2)
        user_mask = cv2.resize(m, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    out, report, inter = pipe.run(bgr, mask=user_mask, keep_intermediates=True)

    out_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    before = cv2.resize(image, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_CUBIC)
    overlay = image.copy()
    overlay[inter["mask"] > 0] = (255, 40, 40)
    stages = [(cv2.cvtColor(v, cv2.COLOR_BGR2RGB), k) for k, v in inter.items() if k != "mask"]

    summary = (f"**{image.shape[1]}×{image.shape[0]} → {out.shape[1]}×{out.shape[0]}** · "
               f"{report.total_ms:.0f} ms on `{report.device}` · "
               f"{report.active_params / 1e6:.1f} M parameters used\n\n{report.table()}")
    return (before, out_rgb), overlay, stages, summary, json.dumps(report.analysis, indent=2)


def build() -> gr.Blocks:
    with gr.Blocks(title="Historical photo restoration") as demo:
        gr.Markdown("# Lightweight multi-stage restoration of historical photos\n"
                    "Stage 0 measures the photo (noise, fading, colour cast, damage, faces, size) and only "
                    "runs the stages it needs. Set a stage to **on/off** to override the decision.")
        with gr.Row():
            with gr.Column(scale=2):
                image = gr.Image(label="Old photo", type="numpy", height=320)
                with gr.Accordion("Damage mask (optional)", open=False):
                    mask = gr.Image(label="White = damaged; replaces automatic detection",
                                    type="numpy", image_mode="L", height=200)
                with gr.Accordion("Stages", open=True):
                    modes = [gr.Radio(["auto", "on", "off"], value=str(BASE_CFG["stages"][s]["mode"]),
                                      label=STAGE_LABELS[s]) for s in STAGE_ORDER]
                detector = gr.Radio(["auto", "learned", "morphology"],
                                    value=BASE_CFG["stages"]["scratch"].get("method", "auto"),
                                    label="Damage detector (auto = learned U-Net if trained)")
                with gr.Accordion("Parameters", open=False):
                    k_sigma = gr.Slider(2.0, 6.0, value=BASE_CFG["stages"]["scratch"]["k_sigma"], step=0.25,
                                        label="Morphology sensitivity (lower = detect more)")
                    scale = gr.Radio([2, 4], value=BASE_CFG["stages"]["sr"]["scale"], label="Upscale factor")
                    sr_denoise = gr.Slider(0, 1, value=BASE_CFG["stages"]["sr"]["denoise_strength"], step=0.05,
                                           label="Super-resolution denoise strength (0 keeps grain)")
                    face_strength = gr.Slider(0, 1, value=BASE_CFG["stages"]["face"]["strength"], step=0.05,
                                              label="Face restoration strength (lower = more faithful)")
                run = gr.Button("Restore", variant="primary")
                examples = []
                for folder, n in ((ROOT / "data" / "real", 4), (ROOT / "data" / "synthetic" / "input", 7)):
                    if folder.exists():
                        examples += [[str(p)] for p in list_images(folder)[:n]]
                if examples:
                    gr.Examples(examples, inputs=[image])
            with gr.Column(scale=3):
                slider = gr.ImageSlider(label="Before / after", type="numpy", height=520)
                with gr.Tabs():
                    with gr.Tab("Detected damage"):
                        overlay = gr.Image(label="Damage mask (red)", type="numpy", height=360)
                    with gr.Tab("After each stage"):
                        gallery = gr.Gallery(label="Intermediate results", columns=4, height=360)
                    with gr.Tab("Analysis"):
                        analysis = gr.Code(language="json")
        with gr.Row():
            report_md = gr.Markdown("Run a restoration to see which stages ran, why, and what they cost.")
        run.click(restore, inputs=[image, mask, detector, scale, sr_denoise, face_strength, k_sigma, *modes],
                  outputs=[slider, overlay, gallery, report_md, analysis])
    return demo


if __name__ == "__main__":
    build().launch()
