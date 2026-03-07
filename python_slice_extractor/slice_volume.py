#!/usr/bin/env python3
"""Simple multi-plane slicer for 3DGS PLY point clouds.

This is a lightweight Python extraction of the C++ slice idea:
- Load gaussian centers/scales/opacities from a PLY file.
- Slice between z_min and z_max using multiple planes.
- For each plane, intersect anisotropic gaussian ellipsoids with the plane.
- Merge all plane occupancies into one 2D map image.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

try:
    import torch
except Exception:  # pragma: no cover - optional dependency path
    torch = None


def _sigmoid(x: np.ndarray) -> np.ndarray:
    # Matches opacity_activation(opacity) = 1/(1+exp(-opacity)).
    x = np.clip(x, -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-x))


def _exp_activation(x: np.ndarray) -> np.ndarray:
    # Matches scale_activation(scale) = exp(scale).
    x = np.clip(x, -80.0, 80.0)
    return np.exp(x)


def load_gaussian_fields(ply_path: Path):
    try:
        from plyfile import PlyData
    except Exception as exc:  # pragma: no cover - runtime dependency path
        raise RuntimeError(
            "Missing dependency: plyfile. Install with `pip install plyfile`."
        ) from exc

    ply = PlyData.read(str(ply_path))
    if "vertex" not in ply:
        raise ValueError("PLY has no 'vertex' element.")

    v = ply["vertex"].data
    names = set(v.dtype.names or [])

    required = {"x", "y", "z"}
    if not required.issubset(names):
        raise ValueError("PLY vertex must include x,y,z fields.")

    x = np.asarray(v["x"], dtype=np.float32)
    y = np.asarray(v["y"], dtype=np.float32)
    z = np.asarray(v["z"], dtype=np.float32)

    # Fallbacks let the script run on generic point-cloud PLYs.
    if {"scale_0", "scale_1", "scale_2"}.issubset(names):
        sx = _exp_activation(np.asarray(v["scale_0"], dtype=np.float32))
        sy = _exp_activation(np.asarray(v["scale_1"], dtype=np.float32))
        sz = _exp_activation(np.asarray(v["scale_2"], dtype=np.float32))
    else:
        sx = np.full_like(x, 0.05, dtype=np.float32)
        sy = np.full_like(y, 0.05, dtype=np.float32)
        sz = np.full_like(z, 0.05, dtype=np.float32)

    if "opacity" in names:
        opacity = _sigmoid(np.asarray(v["opacity"], dtype=np.float32))
    else:
        opacity = np.ones_like(x, dtype=np.float32)

    return x, y, z, sx, sy, sz, opacity


def rasterize_multi_slice_cpu(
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
    bounds: tuple[float, float, float, float] | None,
    max_gaussians: int,
):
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
        # Conservative 2D bounds using max XY support (roughly 4 sigma when cutoff_power_2=16).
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

    occ_union = np.zeros((height, width), dtype=np.bool_)
    slices = np.linspace(z_min, z_max, num_slices, dtype=np.float32)

    for z_plane in tqdm(slices):
        dz = z_plane - z
        inside = cutoff_power_2 - (dz * dz) / np.maximum(sz * sz, 1e-12)
        active = inside > 0
        if not np.any(active):
            continue

        i_idx = np.nonzero(active)[0]
        gain = np.sqrt(inside[i_idx])
        a = sx[i_idx] * gain
        b = sy[i_idx] * gain
        cx = x[i_idx]
        cy = y[i_idx]

        for j in range(i_idx.shape[0]):
            aj = float(a[j])
            bj = float(b[j])
            if aj <= 0 or bj <= 0:
                continue

            x0 = int(max(0, math.floor((cx[j] - aj - min_x) / pixel_size)))
            x1 = int(min(width - 1, math.ceil((cx[j] + aj - min_x) / pixel_size)))
            y0 = int(max(0, math.floor((cy[j] - bj - min_y) / pixel_size)))
            y1 = int(min(height - 1, math.ceil((cy[j] + bj - min_y) / pixel_size)))
            if x1 < x0 or y1 < y0:
                continue

            xs = min_x + (np.arange(x0, x1 + 1, dtype=np.float32) + 0.5) * pixel_size
            ys = min_y + (np.arange(y0, y1 + 1, dtype=np.float32) + 0.5) * pixel_size
            xx, yy = np.meshgrid(xs, ys)

            norm = ((xx - cx[j]) ** 2) / (aj * aj) + ((yy - cy[j]) ** 2) / (bj * bj)
            occ_union[y0 : y1 + 1, x0 : x1 + 1] |= norm <= 1.0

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

    return occ_union, meta


def rasterize_multi_slice(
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
    bounds: tuple[float, float, float, float] | None,
    max_gaussians: int,
    backend: str = "auto",
    cuda_batch_size: int = 32,
):
    backend = backend.lower()
    if backend not in {"auto", "cpu", "cuda", "cuda_torch", "cuda_kernel", "cuda_cpp"}:
        raise ValueError("--backend must be one of: auto,cpu,cuda,cuda_torch,cuda_kernel,cuda_cpp")

    if backend in {"auto", "cuda_cpp"}:
        try:
            from cuda_slice import rasterize_multi_slice_cuda_cpp

            return rasterize_multi_slice_cuda_cpp(
                x=x,
                y=y,
                z=z,
                sx=sx,
                sy=sy,
                sz=sz,
                opacity=opacity,
                z_min=z_min,
                z_max=z_max,
                num_slices=num_slices,
                pixel_size=pixel_size,
                cutoff_power_2=cutoff_power_2,
                opacity_threshold=opacity_threshold,
                bounds=bounds,
                max_gaussians=max_gaussians,
            )
        except Exception:
            if backend == "cuda_cpp":
                raise

    torch_cuda_available = torch is not None and torch.cuda.is_available()
    numba_cuda_available = False
    if backend in {"auto", "cuda_kernel"}:
        try:
            from numba import cuda as _numba_cuda

            numba_cuda_available = _numba_cuda.is_available()
        except Exception:
            numba_cuda_available = False

    use_cuda_kernel = backend == "cuda_kernel" or (backend == "auto" and numba_cuda_available)
    if use_cuda_kernel:
        if not numba_cuda_available:
            if backend == "cuda_kernel":
                raise RuntimeError("CUDA kernel backend requested but numba.cuda is not available.")
        else:
            from cuda_slice import rasterize_multi_slice_numba_cuda

            return rasterize_multi_slice_numba_cuda(
                x=x,
                y=y,
                z=z,
                sx=sx,
                sy=sy,
                sz=sz,
                opacity=opacity,
                z_min=z_min,
                z_max=z_max,
                num_slices=num_slices,
                pixel_size=pixel_size,
                cutoff_power_2=cutoff_power_2,
                opacity_threshold=opacity_threshold,
                bounds=bounds,
                max_gaussians=max_gaussians,
            )

    use_cuda_torch = backend in {"cuda", "cuda_torch"} or (backend == "auto" and torch_cuda_available)
    if use_cuda_torch:
        if not torch_cuda_available:
            if backend in {"cuda", "cuda_torch"}:
                raise RuntimeError("CUDA torch backend requested but torch.cuda.is_available() is False.")
        else:
            from cuda_slice import rasterize_multi_slice_torch

            return rasterize_multi_slice_torch(
                x=x,
                y=y,
                z=z,
                sx=sx,
                sy=sy,
                sz=sz,
                opacity=opacity,
                z_min=z_min,
                z_max=z_max,
                num_slices=num_slices,
                pixel_size=pixel_size,
                cutoff_power_2=cutoff_power_2,
                opacity_threshold=opacity_threshold,
                bounds=bounds,
                max_gaussians=max_gaussians,
                device="cuda",
                batch_size=cuda_batch_size,
            )

    return rasterize_multi_slice_cpu(
        x=x,
        y=y,
        z=z,
        sx=sx,
        sy=sy,
        sz=sz,
        opacity=opacity,
        z_min=z_min,
        z_max=z_max,
        num_slices=num_slices,
        pixel_size=pixel_size,
        cutoff_power_2=cutoff_power_2,
        opacity_threshold=opacity_threshold,
        bounds=bounds,
        max_gaussians=max_gaussians,
    )


def save_image(mask: np.ndarray, out_path: Path):
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - runtime dependency path
        raise RuntimeError(
            "Missing dependency: matplotlib. Install with `pip install matplotlib`."
        ) from exc

    img = (mask.astype(np.uint8) * 255)
    plt.imsave(str(out_path), img, cmap="gray", vmin=0, vmax=255)


def save_meta_json(meta: dict, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def parse_args():
    p = argparse.ArgumentParser(description="Extract and render 3DGS multi-plane slice occupancy map.")
    p.add_argument("--ply", required=True, help="Path to input PLY (3DGS / 4DGS / generic point cloud).")
    p.add_argument("--z-min", type=float, required=True, help="Slice lower height.")
    p.add_argument("--z-max", type=float, required=True, help="Slice upper height.")
    p.add_argument("--num-slices", type=int, default=16, help="Number of planes between z-min and z-max.")
    p.add_argument("--pixel-size", type=float, default=0.05, help="Map pixel size in world units.")
    p.add_argument("--cutoff-power2", type=float, default=9.0, help="From code: gaussian_cutoff_power_2.")
    p.add_argument("--opacity-threshold", type=float, default=0.05, help="From code: raw opacity filter threshold (activated domain).")
    p.add_argument("--min-x", type=float, default=None, help="Optional fixed map bound min_x.")
    p.add_argument("--max-x", type=float, default=None, help="Optional fixed map bound max_x.")
    p.add_argument("--min-y", type=float, default=None, help="Optional fixed map bound min_y.")
    p.add_argument("--max-y", type=float, default=None, help="Optional fixed map bound max_y.")
    p.add_argument("--max-gaussians", type=int, default=200000, help="Random cap for performance; <=0 means no cap.")
    p.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "cuda_torch", "cuda_kernel", "cuda_cpp"],
        help="Slicing backend.",
    )
    p.add_argument("--cuda-batch-size", type=int, default=32, help="Batch size for CUDA backend rasterization.")
    p.add_argument("--out", default="slice_occupancy.png", help="Output image path.")
    p.add_argument(
        "--meta-json",
        default=None,
        help="Output json path for pixel<->world conversion metadata. "
        "Default: <out_stem>_meta.json next to --out.",
    )
    return p.parse_args()


def main():
    args = parse_args()

    ply_path = Path(args.ply)
    if not ply_path.exists():
        raise FileNotFoundError(f"PLY not found: {ply_path}")

    if args.num_slices <= 0:
        raise ValueError("--num-slices must be > 0")
    if args.pixel_size <= 0:
        raise ValueError("--pixel-size must be > 0")

    bounds = None
    if None not in (args.min_x, args.max_x, args.min_y, args.max_y):
        bounds = (float(args.min_x), float(args.max_x), float(args.min_y), float(args.max_y))

    x, y, z, sx, sy, sz, opacity = load_gaussian_fields(ply_path)

    mask, meta = rasterize_multi_slice(
        x=x,
        y=y,
        z=z,
        sx=sx,
        sy=sy,
        sz=sz,
        opacity=opacity,
        z_min=min(args.z_min, args.z_max),
        z_max=max(args.z_min, args.z_max),
        num_slices=args.num_slices,
        pixel_size=args.pixel_size,
        cutoff_power_2=args.cutoff_power2,
        opacity_threshold=args.opacity_threshold,
        bounds=bounds,
        max_gaussians=args.max_gaussians,
        backend=args.backend,
        cuda_batch_size=args.cuda_batch_size,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(mask, out_path)
    meta_path = Path(args.meta_json) if args.meta_json else out_path.with_name(f"{out_path.stem}_meta.json")
    save_meta_json(meta, meta_path)

    coverage = float(mask.mean()) * 100.0
    print(f"Saved: {out_path}")
    print(f"Saved meta: {meta_path}")
    print(f"Map size: {mask.shape[1]} x {mask.shape[0]}")
    print(f"Occupied ratio: {coverage:.2f}%")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
