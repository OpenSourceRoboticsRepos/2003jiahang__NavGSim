from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch


def _to_torch(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(arr, dtype=torch.float32, device=device)


def rasterize_multi_slice_torch(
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
    device: str = "cuda",
    batch_size: int = 32,
):
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")

    d = torch.device(device)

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

    x_t = _to_torch(x, d)
    y_t = _to_torch(y, d)
    z_t = _to_torch(z, d)
    sx_t = _to_torch(sx, d)
    sy_t = _to_torch(sy, d)
    sz_t = _to_torch(sz, d)

    occ_union = torch.zeros((height, width), dtype=torch.bool, device=d)
    slices = torch.linspace(float(z_min), float(z_max), int(num_slices), device=d, dtype=torch.float32)

    cutoff_t = torch.tensor(float(cutoff_power_2), dtype=torch.float32, device=d)
    eps_t = torch.tensor(1e-12, dtype=torch.float32, device=d)
    min_x_t = torch.tensor(float(min_x), dtype=torch.float32, device=d)
    min_y_t = torch.tensor(float(min_y), dtype=torch.float32, device=d)
    pixel_t = torch.tensor(float(pixel_size), dtype=torch.float32, device=d)

    for z_plane in slices:
        dz = z_plane - z_t
        inside = cutoff_t - (dz * dz) / torch.clamp(sz_t * sz_t, min=eps_t)
        active = inside > 0
        if not torch.any(active):
            continue

        idx = torch.nonzero(active, as_tuple=False).squeeze(1)
        gain = torch.sqrt(inside[idx])
        a = sx_t[idx] * gain
        b = sy_t[idx] * gain
        cx = x_t[idx]
        cy = y_t[idx]

        x0 = torch.floor((cx - a - min_x_t) / pixel_t).to(torch.int64)
        x1 = torch.ceil((cx + a - min_x_t) / pixel_t).to(torch.int64)
        y0 = torch.floor((cy - b - min_y_t) / pixel_t).to(torch.int64)
        y1 = torch.ceil((cy + b - min_y_t) / pixel_t).to(torch.int64)

        x0 = torch.clamp(x0, 0, width - 1)
        x1 = torch.clamp(x1, 0, width - 1)
        y0 = torch.clamp(y0, 0, height - 1)
        y1 = torch.clamp(y1, 0, height - 1)

        valid_box = (x1 >= x0) & (y1 >= y0) & (a > 0) & (b > 0)
        if not torch.any(valid_box):
            continue

        a = a[valid_box]
        b = b[valid_box]
        cx = cx[valid_box]
        cy = cy[valid_box]
        x0 = x0[valid_box]
        x1 = x1[valid_box]
        y0 = y0[valid_box]
        y1 = y1[valid_box]

        order = torch.argsort(cx)
        a = a[order]
        b = b[order]
        cx = cx[order]
        cy = cy[order]
        x0 = x0[order]
        x1 = x1[order]
        y0 = y0[order]
        y1 = y1[order]

        n = a.shape[0]
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            bx0 = x0[s:e]
            bx1 = x1[s:e]
            by0 = y0[s:e]
            by1 = y1[s:e]

            tx0 = int(torch.min(bx0).item())
            tx1 = int(torch.max(bx1).item())
            ty0 = int(torch.min(by0).item())
            ty1 = int(torch.max(by1).item())

            xs = min_x_t + (torch.arange(tx0, tx1 + 1, device=d, dtype=torch.float32) + 0.5) * pixel_t
            ys = min_y_t + (torch.arange(ty0, ty1 + 1, device=d, dtype=torch.float32) + 0.5) * pixel_t
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")

            cxb = cx[s:e][:, None, None]
            cyb = cy[s:e][:, None, None]
            ab = a[s:e][:, None, None]
            bb = b[s:e][:, None, None]

            norm = ((xx[None, ...] - cxb) ** 2) / (ab * ab) + ((yy[None, ...] - cyb) ** 2) / (bb * bb)
            occ_tile = torch.any(norm <= 1.0, dim=0)
            occ_union[ty0 : ty1 + 1, tx0 : tx1 + 1] |= occ_tile

    mask = occ_union.detach().cpu().numpy()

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
            "z_values": [float(v) for v in slices.detach().cpu().numpy().tolist()],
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
