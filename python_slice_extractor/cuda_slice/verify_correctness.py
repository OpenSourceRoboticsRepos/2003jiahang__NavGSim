#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slice_volume import load_gaussian_fields, rasterize_multi_slice_cpu
from cuda_slice.numba_backend import rasterize_multi_slice_numba_cuda
from cuda_slice.torch_backend import rasterize_multi_slice_torch
from cuda_slice.cpp_backend import rasterize_multi_slice_cuda_cpp


def parse_args():
    p = argparse.ArgumentParser(description="Verify CPU and CUDA backends slicing consistency")
    p.add_argument("--ply", type=Path, required=True)
    p.add_argument("--z-min", type=float, required=True)
    p.add_argument("--z-max", type=float, required=True)
    p.add_argument("--num-slices", type=int, default=5)
    p.add_argument("--pixel-size", type=float, default=0.05)
    p.add_argument("--cutoff-power2", type=float, default=9.0)
    p.add_argument("--opacity-threshold", type=float, default=0.05)
    p.add_argument("--max-gaussians", type=int, default=20000)
    p.add_argument("--backend", choices=["torch", "numba", "cpp"], default="numba")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--batch-size", type=int, default=32)
    return p.parse_args()


def main():
    args = parse_args()
    x, y, z, sx, sy, sz, opacity = load_gaussian_fields(args.ply)

    common = dict(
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
        bounds=None,
        max_gaussians=args.max_gaussians,
    )

    t0 = time.perf_counter()
    cpu_mask, cpu_meta = rasterize_multi_slice_cpu(**common)
    t1 = time.perf_counter()

    if args.backend == "torch":
        t2 = time.perf_counter()
        test_mask, test_meta = rasterize_multi_slice_torch(
            **common,
            device=args.device,
            batch_size=args.batch_size,
        )
        t3 = time.perf_counter()
    elif args.backend == "numba":
        t2 = time.perf_counter()
        test_mask, test_meta = rasterize_multi_slice_numba_cuda(**common)
        t3 = time.perf_counter()
    else:
        t2 = time.perf_counter()
        test_mask, test_meta = rasterize_multi_slice_cuda_cpp(**common)
        t3 = time.perf_counter()

    if cpu_mask.shape != test_mask.shape:
        raise RuntimeError(f"shape mismatch: cpu={cpu_mask.shape}, test={test_mask.shape}")

    xor = np.logical_xor(cpu_mask, test_mask)
    mismatches = int(xor.sum())
    total = int(cpu_mask.size)

    inter = int(np.logical_and(cpu_mask, test_mask).sum())
    union = int(np.logical_or(cpu_mask, test_mask).sum())
    iou = 1.0 if union == 0 else inter / union

    print("Verification complete")
    print(f"backend={args.backend}")
    print(f"device={args.device}")
    print(f"shape={cpu_mask.shape}")
    print(f"pixel mismatch={mismatches}/{total} ({mismatches / max(total, 1):.8f})")
    print(f"IoU={iou:.8f}")
    print(f"cpu_time={t1 - t0:.4f}s")
    print(f"test_time={t3 - t2:.4f}s")
    if (t3 - t2) > 1e-12:
        print(f"speedup={((t1 - t0) / (t3 - t2)):.3f}x")

    keys = ["min_x", "max_x", "min_y", "max_y"]
    diffs = {
        k: abs(cpu_meta["bounds_world"][k] - test_meta["bounds_world"][k])
        for k in keys
    }
    print("bounds abs diff:", diffs)


if __name__ == "__main__":
    main()
