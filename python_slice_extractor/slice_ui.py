#!/usr/bin/env python3
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import sys

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slice_volume import load_gaussian_fields, rasterize_multi_slice


class SliceUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("3DGS Slice Renderer")
        self.geometry("1200x760")

        self.cached_ply: Path | None = None
        self.cached_fields = None
        self.last_mask = None

        self._build_widgets()

    def _build_widgets(self):
        control = ttk.Frame(self, padding=10)
        control.pack(side=tk.LEFT, fill=tk.Y)

        view = ttk.Frame(self, padding=10)
        view.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.vars = {
            "ply": tk.StringVar(value="python_slice_extractor/point_cloud.ply"),
            "z_min": tk.StringVar(value="0.5"),
            "z_max": tk.StringVar(value="1.5"),
            "num_slices": tk.StringVar(value="5"),
            "pixel_size": tk.StringVar(value="0.05"),
            "cutoff_power2": tk.StringVar(value="9.0"),
            "opacity_threshold": tk.StringVar(value="0.05"),
            "max_gaussians": tk.StringVar(value="100000"),
            "backend": tk.StringVar(value="auto"),
            "cuda_batch_size": tk.StringVar(value="32"),
        }

        r = 0
        ttk.Label(control, text="PLY File").grid(row=r, column=0, sticky="w")
        ttk.Entry(control, textvariable=self.vars["ply"], width=36).grid(row=r + 1, column=0, sticky="ew")
        ttk.Button(control, text="Browse", command=self._browse_ply).grid(row=r + 1, column=1, padx=4)
        r += 2

        for key, label in [
            ("z_min", "Z Min"),
            ("z_max", "Z Max"),
            ("num_slices", "Num Slices"),
            ("pixel_size", "Pixel Size"),
            ("cutoff_power2", "Cutoff Power2"),
            ("opacity_threshold", "Opacity Threshold"),
            ("max_gaussians", "Max Gaussians"),
            ("cuda_batch_size", "CUDA Batch Size"),
        ]:
            ttk.Label(control, text=label).grid(row=r, column=0, sticky="w", pady=(8, 0))
            ttk.Entry(control, textvariable=self.vars[key], width=18).grid(row=r + 1, column=0, sticky="w")
            r += 2

        ttk.Label(control, text="Backend").grid(row=r, column=0, sticky="w", pady=(8, 0))
        ttk.Combobox(
            control,
            textvariable=self.vars["backend"],
            values=["auto", "cpu", "cuda", "cuda_torch", "cuda_kernel", "cuda_cpp"],
            state="readonly",
            width=16,
        ).grid(row=r + 1, column=0, sticky="w")
        r += 2

        ttk.Button(control, text="Render", command=self._render).grid(row=r, column=0, sticky="ew", pady=(12, 4))
        ttk.Button(control, text="Save PNG", command=self._save_png).grid(row=r + 1, column=0, sticky="ew", pady=4)

        self.status = tk.StringVar(value="Ready")
        ttk.Label(control, textvariable=self.status, wraplength=260).grid(row=r + 2, column=0, columnspan=2, sticky="w", pady=(12, 0))

        self.fig, self.ax = plt.subplots(figsize=(7.5, 7.0), dpi=100)
        self.ax.set_title("Slice Map")
        self.ax.axis("off")
        self.canvas = FigureCanvasTkAgg(self.fig, master=view)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _browse_ply(self):
        path = filedialog.askopenfilename(title="Select PLY", filetypes=[("PLY Files", "*.ply"), ("All Files", "*")])
        if path:
            self.vars["ply"].set(path)

    def _parse_inputs(self):
        ply = Path(self.vars["ply"].get()).expanduser().resolve()
        if not ply.exists():
            raise FileNotFoundError(f"PLY not found: {ply}")

        return {
            "ply": ply,
            "z_min": float(self.vars["z_min"].get()),
            "z_max": float(self.vars["z_max"].get()),
            "num_slices": int(self.vars["num_slices"].get()),
            "pixel_size": float(self.vars["pixel_size"].get()),
            "cutoff_power2": float(self.vars["cutoff_power2"].get()),
            "opacity_threshold": float(self.vars["opacity_threshold"].get()),
            "max_gaussians": int(self.vars["max_gaussians"].get()),
            "backend": self.vars["backend"].get(),
            "cuda_batch_size": int(self.vars["cuda_batch_size"].get()),
        }

    def _load_fields(self, ply: Path):
        if self.cached_ply == ply and self.cached_fields is not None:
            return self.cached_fields

        fields = load_gaussian_fields(ply)
        self.cached_ply = ply
        self.cached_fields = fields
        return fields

    def _render(self):
        try:
            args = self._parse_inputs()
            self.status.set("Loading point cloud...")
            self.update_idletasks()

            x, y, z, sx, sy, sz, opacity = self._load_fields(args["ply"])

            self.status.set("Rendering slice map...")
            self.update_idletasks()

            mask, _ = rasterize_multi_slice(
                x=x,
                y=y,
                z=z,
                sx=sx,
                sy=sy,
                sz=sz,
                opacity=opacity,
                z_min=min(args["z_min"], args["z_max"]),
                z_max=max(args["z_min"], args["z_max"]),
                num_slices=args["num_slices"],
                pixel_size=args["pixel_size"],
                cutoff_power_2=args["cutoff_power2"],
                opacity_threshold=args["opacity_threshold"],
                bounds=None,
                max_gaussians=args["max_gaussians"],
                backend=args["backend"],
                cuda_batch_size=args["cuda_batch_size"],
            )

            self.last_mask = mask
            self.ax.clear()
            self.ax.imshow(mask.astype("uint8") * 255, cmap="gray", vmin=0, vmax=255, origin="upper")
            self.ax.set_title(f"Slice Map ({mask.shape[1]}x{mask.shape[0]})")
            self.ax.axis("off")
            self.canvas.draw_idle()

            coverage = float(mask.mean()) * 100.0
            self.status.set(f"Render done. Occupied ratio: {coverage:.2f}%")
        except Exception as e:
            messagebox.showerror("Render Failed", str(e))
            self.status.set("Render failed")

    def _save_png(self):
        if self.last_mask is None:
            messagebox.showwarning("No Image", "Please click Render first.")
            return

        path = filedialog.asksaveasfilename(
            title="Save PNG",
            defaultextension=".png",
            filetypes=[("PNG", "*.png")],
        )
        if not path:
            return

        try:
            plt.imsave(path, self.last_mask.astype("uint8") * 255, cmap="gray", vmin=0, vmax=255)
            self.status.set(f"Saved: {path}")
        except Exception as e:
            messagebox.showerror("Save Failed", str(e))


def main():
    app = SliceUI()
    app.mainloop()


if __name__ == "__main__":
    main()
