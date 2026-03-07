#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

# Avoid proxy-related socks dependency issues in headless servers.
for _k in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
    os.environ.pop(_k, None)

import gradio as gr
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slice_volume import load_gaussian_fields, rasterize_multi_slice

_CACHE = {
    "ply": None,
    "fields": None,
}


def _load_cached_fields(ply_path: Path):
    if _CACHE["ply"] == ply_path and _CACHE["fields"] is not None:
        return _CACHE["fields"]

    fields = load_gaussian_fields(ply_path)
    _CACHE["ply"] = ply_path
    _CACHE["fields"] = fields
    return fields


def _render_slice(
    ply_path: str,
    z_min: float,
    z_max: float,
    num_slices: int,
    pixel_size: float,
    cutoff_power2: float,
    opacity_threshold: float,
    max_gaussians: int,
    backend: str,
    cuda_batch_size: int,
):
    path = Path(ply_path).expanduser().resolve()
    if not path.exists():
        raise gr.Error(f"PLY not found: {path}")

    x, y, z, sx, sy, sz, opacity = _load_cached_fields(path)

    mask, meta = rasterize_multi_slice(
        x=x,
        y=y,
        z=z,
        sx=sx,
        sy=sy,
        sz=sz,
        opacity=opacity,
        z_min=min(float(z_min), float(z_max)),
        z_max=max(float(z_min), float(z_max)),
        num_slices=int(num_slices),
        pixel_size=float(pixel_size),
        cutoff_power_2=float(cutoff_power2),
        opacity_threshold=float(opacity_threshold),
        bounds=None,
        max_gaussians=int(max_gaussians),
        backend=str(backend),
        cuda_batch_size=int(cuda_batch_size),
    )

    img = (mask.astype(np.uint8) * 255)

    tmp_png = Path(tempfile.gettempdir()) / "slice_map_latest.png"
    plt.imsave(str(tmp_png), img, cmap="gray", vmin=0, vmax=255)

    coverage = float(mask.mean()) * 100.0
    info = (
        f"Render done | size: {mask.shape[1]}x{mask.shape[0]} | occupied: {coverage:.2f}% | "
        f"backend: {backend} | z_range: [{meta['slice']['z_min']:.4f}, {meta['slice']['z_max']:.4f}]"
    )

    return img, str(tmp_png), info


def build_ui(default_ply: str):
    with gr.Blocks(title="3DGS Slice Web UI") as demo:
        gr.Markdown("# 3DGS Slice Renderer (Headless Server)\nRender slice map and download PNG.")

        with gr.Row():
            with gr.Column(scale=1):
                ply_path = gr.Textbox(label="PLY Path", value=default_ply)
                z_min = gr.Number(label="z_min", value=0.5)
                z_max = gr.Number(label="z_max", value=1.5)
                num_slices = gr.Number(label="num_slices", value=5, precision=0)
                pixel_size = gr.Number(label="pixel_size", value=0.05)
                cutoff_power2 = gr.Number(label="cutoff_power2", value=9.0)
                opacity_threshold = gr.Number(label="opacity_threshold", value=0.05)
                max_gaussians = gr.Number(label="max_gaussians", value=100000, precision=0)
                backend = gr.Dropdown(
                    label="backend",
                    choices=["auto", "cpu", "cuda", "cuda_torch", "cuda_kernel", "cuda_cpp"],
                    value="auto",
                )
                cuda_batch_size = gr.Number(label="cuda_batch_size", value=32, precision=0)
                render_btn = gr.Button("Render", variant="primary")

            with gr.Column(scale=2):
                out_image = gr.Image(label="Slice Map", type="numpy")
                out_file = gr.File(label="Save PNG (download)")
                out_text = gr.Textbox(label="Status", interactive=False)

        render_btn.click(
            fn=_render_slice,
            inputs=[
                ply_path,
                z_min,
                z_max,
                num_slices,
                pixel_size,
                cutoff_power2,
                opacity_threshold,
                max_gaussians,
                backend,
                cuda_batch_size,
            ],
            outputs=[out_image, out_file, out_text],
        )

    return demo


def parse_args():
    p = argparse.ArgumentParser(description="Headless Web UI for slice renderer")
    p.add_argument("--host", default="0.0.0.0", help="Bind host for web server")
    p.add_argument("--port", type=int, default=7860, help="Bind port for web server")
    p.add_argument("--default-ply", default="python_slice_extractor/point_cloud.ply", help="Default PLY path in UI")
    return p.parse_args()


def main():
    args = parse_args()
    demo = build_ui(args.default_ply)
    demo.launch(server_name=args.host, server_port=args.port, share=False)


if __name__ == "__main__":
    main()
