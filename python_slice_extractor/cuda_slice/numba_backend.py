from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from numba import cuda, float32, uint8

TILE = 256


@cuda.jit
def _rasterize_union_kernel(mask, cx, cy, a, b, n, min_x, min_y, pixel_size):
    row, col = cuda.grid(2)
    h, w = mask.shape
    in_bounds = row < h and col < w

    wx = float32(0.0)
    wy = float32(0.0)
    if in_bounds:
        wx = min_x + (col + 0.5) * pixel_size
        wy = min_y + (row + 0.5) * pixel_size

    sh_cx = cuda.shared.array(shape=TILE, dtype=float32)
    sh_cy = cuda.shared.array(shape=TILE, dtype=float32)
    sh_a = cuda.shared.array(shape=TILE, dtype=float32)
    sh_b = cuda.shared.array(shape=TILE, dtype=float32)

    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y
    tid = ty * cuda.blockDim.x + tx

    found = False
    if in_bounds and mask[row, col] != 0:
        found = True

    for base in range(0, n, TILE):
        idx = base + tid
        if tid < TILE and idx < n:
            sh_cx[tid] = cx[idx]
            sh_cy[tid] = cy[idx]
            sh_a[tid] = a[idx]
            sh_b[tid] = b[idx]
        cuda.syncthreads()

        end = n - base
        if end > TILE:
            end = TILE

        if in_bounds and (not found):
            for j in range(end):
                aj = sh_a[j]
                bj = sh_b[j]
                dx = wx - sh_cx[j]
                if dx > aj or dx < -aj:
                    continue
                dy = wy - sh_cy[j]
                if dy > bj or dy < -bj:
                    continue
                v = (dx * dx) / (aj * aj) + (dy * dy) / (bj * bj)
                if v <= 1.0:
                    found = True
                    break

        cuda.syncthreads()

    if in_bounds and found:
        mask[row, col] = uint8(1)


def rasterize_multi_slice_numba_cuda(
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

    mask_d = cuda.to_device(np.zeros((height, width), dtype=np.uint8))

    threads = (16, 16)
    blocks = ((height + threads[0] - 1) // threads[0], (width + threads[1] - 1) // threads[1])

    slices = np.linspace(z_min, z_max, num_slices, dtype=np.float32)

    sz2 = np.maximum(sz * sz, 1e-12)
    for z_plane in slices:
        dz = z_plane - z
        inside = cutoff_power_2 - (dz * dz) / sz2
        active = inside > 0
        if not np.any(active):
            continue

        gain = np.sqrt(inside[active]).astype(np.float32, copy=False)
        a = (sx[active] * gain).astype(np.float32, copy=False)
        b = (sy[active] * gain).astype(np.float32, copy=False)
        cx = x[active].astype(np.float32, copy=False)
        cy = y[active].astype(np.float32, copy=False)

        good = (a > 0) & (b > 0)
        if not np.any(good):
            continue
        a = np.ascontiguousarray(a[good])
        b = np.ascontiguousarray(b[good])
        cx = np.ascontiguousarray(cx[good])
        cy = np.ascontiguousarray(cy[good])

        n = int(cx.shape[0])
        if n == 0:
            continue

        cx_d = cuda.to_device(cx)
        cy_d = cuda.to_device(cy)
        a_d = cuda.to_device(a)
        b_d = cuda.to_device(b)

        _rasterize_union_kernel[blocks, threads](
            mask_d,
            cx_d,
            cy_d,
            a_d,
            b_d,
            n,
            np.float32(min_x),
            np.float32(min_y),
            np.float32(pixel_size),
        )

    cuda.synchronize()
    mask = mask_d.copy_to_host().astype(np.bool_)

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
