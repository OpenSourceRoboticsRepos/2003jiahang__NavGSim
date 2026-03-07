from __future__ import annotations

import importlib
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


def _import_ext():
    ext_dir = Path(__file__).resolve().parents[1] / "cuda_cpp_ext"
    if str(ext_dir) not in sys.path:
        sys.path.insert(0, str(ext_dir))

    importlib.invalidate_caches()
    try:
        return importlib.import_module("slice_cuda_ext")
    except Exception as first_exc:
        # Common case: extension built in another Python ABI (e.g. cp311 vs cp38),
        # or not built in current environment. Try build-in-place automatically.
        build_cmd = [sys.executable, "setup.py", "build_ext", "--inplace"]
        try:
            subprocess.check_call(build_cmd, cwd=str(ext_dir), env=os.environ.copy())
            importlib.invalidate_caches()
            sys.modules.pop("slice_cuda_ext", None)
            return importlib.import_module("slice_cuda_ext")
        except Exception as build_exc:
            raise RuntimeError(
                "Failed to import/build slice_cuda_ext in current environment.\n"
                f"python={sys.executable}\n"
                f"ext_dir={ext_dir}\n"
                "Please run manually in the same env as gradio:\n"
                "  cd python_slice_extractor/cuda_cpp_ext\n"
                "  python setup.py build_ext --inplace\n"
                "If build fails, install dependency:\n"
                "  pip install pybind11\n"
                f"Original import error: {first_exc}\n"
                f"Build error: {build_exc}"
            ) from build_exc


def rasterize_multi_slice_cuda_cpp(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    opacity: np.ndarray,
    z_min: float,
    z_max: float,
    num_slices: int,
    pixel_size: float,
    cutoff_power_2: float,
    opacity_threshold: float,
    bounds: Optional[Tuple[float, float, float, float]],
    max_gaussians: int,
):
    ext = _import_ext()

    valid = opacity > opacity_threshold
    if not np.any(valid):
        raise ValueError("No gaussians passed opacity threshold.")

    x = x[valid]
    y = y[valid]
    z = z[valid]
    sx = sx[valid]
    sy = sy[valid]
    sz = sz[valid]

    if max_gaussians > 0 and x.shape[0] > max_gaussians:
        idx = np.random.default_rng(42).choice(x.shape[0], size=max_gaussians, replace=False)
        x, y, z, sx, sy, sz = x[idx], y[idx], z[idx], sx[idx], sy[idx], sz[idx]

    sigma_factor = math.sqrt(cutoff_power_2)

    if bounds is None:
        rx = sigma_factor * sx
        ry = sigma_factor * sy
        min_x = float(np.min(x - rx))
        max_x = float(np.max(x + rx))
        min_y = float(np.min(y - ry))
        max_y = float(np.max(y + ry))
    else:
        min_x, max_x, min_y, max_y = bounds

    width = max(1, int(math.ceil((max_x - min_x) / pixel_size)))
    height = max(1, int(math.ceil((max_y - min_y) / pixel_size)))

    mask_u8 = ext.rasterize_union_cuda(
        np.ascontiguousarray(x, dtype=np.float32),
        np.ascontiguousarray(y, dtype=np.float32),
        np.ascontiguousarray(z, dtype=np.float32),
        np.ascontiguousarray(sx, dtype=np.float32),
        np.ascontiguousarray(sy, dtype=np.float32),
        np.ascontiguousarray(sz, dtype=np.float32),
        float(z_min),
        float(z_max),
        int(num_slices),
        float(min_x),
        float(min_y),
        float(pixel_size),
        int(width),
        int(height),
        float(cutoff_power_2),
    )

    mask = np.asarray(mask_u8, dtype=np.uint8) > 0
    slices = np.linspace(z_min, z_max, num_slices, dtype=np.float32)

    meta = {
        "bounds_world": {
            "min_x": float(min_x),
            "max_x": float(max_x),
            "min_y": float(min_y),
            "max_y": float(max_y),
        },
        "image": {
            "width": int(width),
            "height": int(height),
            "pixel_size": float(pixel_size),
        },
        "slice": {
            "z_min": float(z_min),
            "z_max": float(z_max),
            "num_slices": int(num_slices),
            "z_values": [float(v) for v in slices.tolist()],
        },
        "coordinate_convention": {
            "pixel_origin": "top_left",
            "x_direction": "right",
            "y_direction": "down",
            "world_x_from_col_center": "x = min_x + (col + 0.5) * pixel_size",
            "world_y_from_row_center": "y = min_y + (row + 0.5) * pixel_size",
            "col_from_world_x": "col = floor((x - min_x) / pixel_size)",
            "row_from_world_y": "row = floor((y - min_y) / pixel_size)",
        },
    }

    return mask, meta
