# Python Slice Extractor

A standalone slicing toolkit for generating 2D occupancy maps from Gaussian Splatting assets.

## Slice Figure

![Slice Visualization](../figure/slice.png)

## GS Data Sources

Before slicing, prepare a GS scene (PLY asset) using one of the following:

1. Build your own GS scene from captured data
- Follow the official hierarchical 3D Gaussians pipeline:
- https://github.com/graphdeco-inria/hierarchical-3d-gaussians

2. Use open-source GS assets
- Example dataset:
- https://huggingface.co/datasets/spatialverse/InteriorGS/tree/main

## What It Produces

Input:
- PLY file + slice parameters

Output:
- `slice_map.png` (occupancy map)
- `slice_map_meta.json` (world/pixel conversion metadata)

## Install

```bash
pip install numpy matplotlib plyfile torch numba pybind11
```

## Quick Start (CLI)

```bash
python slice_volume.py \
  --ply /path/to/point_cloud.ply \
  --z-min 0.5 \
  --z-max 1.5 \
  --num-slices 5 \
  --backend auto \
  --pixel-size 0.05 \
  --out output/slice_map.png \
  --meta-json output/slice_map_meta.json
```

If `--meta-json` is omitted, it is saved as `<out_stem>_meta.json`.

## Parameters

- `--pixel-size`: map resolution
- `--cutoff-power2`: default `9.0` (`gaussian_cutoff_power_2`)
- `--opacity-threshold`: default `0.05`

## UI Modes

Local desktop UI:

```bash
python python_slice_extractor/slice_ui.py
```

Web UI (headless/server):

```bash
python python_slice_extractor/slice_web_ui.py --host 0.0.0.0 --port 7860
```

Open:

```text
http://127.0.0.1:7860
```

## CUDA Backends

CUDA implementation is under `python_slice_extractor/cuda_slice/`.

Supported backends in `slice_volume.py`:
- `--backend auto` (default)
- `--backend cpu`
- `--backend cuda` / `--backend cuda_torch`
- `--backend cuda_kernel` (Numba)
- `--backend cuda_cpp` (PyBind11 C++ CUDA extension)

Build native C++ CUDA extension:

```bash
cd python_slice_extractor/cuda_cpp_ext
python setup.py build_ext --inplace
```

Build with the same Python environment used to run `slice_volume.py` / `slice_web_ui.py`.

## Verification / Benchmark

Correctness check:

```bash
python python_slice_extractor/cuda_slice/verify_correctness.py \
  --ply python_slice_extractor/3dgs_compressed_converted_point_cloud.ply \
  --z-min 0.2 \
  --z-max 1.6 \
  --num-slices 12 \
  --pixel-size 0.02 \
  --max-gaussians 50000 \
  --backend cpp \
  --device cuda
```

Larger workload benchmark:

```bash
python python_slice_extractor/cuda_slice/verify_correctness.py \
  --ply python_slice_extractor/3dgs_compressed_converted_point_cloud.ply \
  --z-min 0.2 \
  --z-max 1.6 \
  --num-slices 12 \
  --pixel-size 0.02 \
  --max-gaussians 50000 \
  --backend numba \
  --device cuda
```
