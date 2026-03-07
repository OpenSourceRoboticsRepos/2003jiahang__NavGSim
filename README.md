# NavGSim: High-Fidelity Gaussian Splatting Simulator for Large-Scale Navigation

**Accepted by ICRA 2026.**

NavGSim is a Gaussian Splatting-based simulator for large-scale robot navigation.

![NavGSim Overview](figure/navgsim.png)

## Introduction

Simulating realistic robot environments remains challenging, especially for high-quality rendering and physically meaningful interaction. The challenge is stronger in long-horizon navigation tasks that span multiple rooms or floors.

NavGSim is built on a hierarchical 3D Gaussian Splatting framework to support photorealistic rendering in large scenes (hundreds of square meters). For collision-aware navigation, NavGSim uses a Gaussian Splatting-based slicing method to extract navigable areas from reconstructed Gaussians. The system includes APIs/tooling for scene setup, robot setup, data collection, training integration, and evaluation.

To validate effectiveness, we collect trajectories in NavGSim, train a Vision-Language-Action (VLA) policy, and evaluate in both simulation and real-world environments.

## Workflow

1. Build slice map (`slice_map.png`, `slice_map_meta.json`) with `python_slice_extractor` (CLI or UI).
2. Manually annotate task goals in `location.json`.
3. Collect trajectories with `run.py --run-type collect_data` (random start + planner-guided path to selected goal, no model inference required).
4. Train policy/model using UniNaVid: https://github.com/jzhzhang/NaVid-VLN-CE
5. Evaluate with `run.py --run-type eval_smooth` or `run.py --run-type dagger`.

## Repository Layout

- `run.py`: unified entry point
- `eval/nonlearning_agents_smooth.py`: rollout/evaluation logic
- `python_slice_extractor/`: slicing tools and UI
- `config/`: default config files (`slice_map.png`, `slice_map_meta.json`, `location.json`), overridable via CLI

## Model Integration (User-Implemented)

In `eval/nonlearning_agents_smooth.py`, model loading/inference is intentionally left open:

- `load_model(self, model_path)`
- `predict_inference(self, prompt, rgb_list)`

Implement these interfaces for your own model when running model-driven rollout.

## Environment Setup

Use the hierarchical-3d-gaussians baseline setup, with conda env name `NavGSim`.

```bash
conda create -n NavGSim python=3.12 -y
conda activate NavGSim
# Replace cu121 with cu118 if using CUDA 11.x
pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e .
```

### Monocular Depth Weights (for h3dgs pipeline)

```bash
mkdir -p hierarchical_3d_gaussians/submodules/Depth-Anything-V2/checkpoints
wget -O hierarchical_3d_gaussians/submodules/Depth-Anything-V2/checkpoints/depth_anything_v2_vitl.pth \
  "https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth?download=true"
```

Alternative:
- Download `dpt_large-midas-2f21e586.pt` from https://github.com/intel-isl/DPT/releases/download/1_0/dpt_large-midas-2f21e586.pt
- Place it under `hierarchical_3d_gaussians/submodules/DPT/weights/`

### Compile Hierarchy Generator / Merger

```bash
cd hierarchical_3d_gaussians/submodules/gaussianhierarchy
cmake . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --config Release
cd ../../..
```

### Optional CUDA Extensions

If runtime reports missing extensions (`gaussian_hierarchy`, `simple_knn`, `diff_gaussian_rasterization`):

```bash
pip install -e hierarchical_3d_gaussians/submodules/simple-knn
pip install -e hierarchical_3d_gaussians/submodules/hierarchy-rasterizer
pip install -e hierarchical_3d_gaussians/submodules/gaussianhierarchy
```

## Step 1: Slice Map

First read: [python_slice_extractor/README.md](python_slice_extractor/README.md)

![Slice Map Overview](figure/slice_map.png)

Generate:
- `slice_map.png`: occupancy map
- `slice_map_meta.json`: world/pixel conversion metadata

CLI example:

```bash
python python_slice_extractor/slice_volume.py \
  --ply /path/to/point_cloud.ply \
  --z-min 0.5 \
  --z-max 1.5 \
  --num-slices 5 \
  --backend auto \
  --pixel-size 0.05 \
  --out config/slice_map.png \
  --meta-json config/slice_map_meta.json
```

Local UI:

```bash
python python_slice_extractor/slice_ui.py
```

Web UI:

```bash
python python_slice_extractor/slice_web_ui.py --host 0.0.0.0 --port 7860
```

Open: `http://127.0.0.1:7860` (or forwarded host).

## Step 2: Goal Annotation

Create and manually annotate `config/location.json`.

Example:

```json
[
  {
    "name": "toilet",
    "pos": [17.9607, -36.9790, -1.5708]
  }
]
```

## Step 3: Data Collection

Use the dedicated model-free collection branch:

```bash
CUDA_VISIBLE_DEVICES=0 python run.py \
  --run-type collect_data \
  --split-id 0 \
  --render-source-path /path/to/3dgs_scene \
  --map-path config/slice_map.png \
  --slice-path config/slice_map_meta.json \
  --location-path config/location.json \
  --num-episodes 300 \
  --output-dir outputs/data_origin
```

## Step 4: Model Training

Train your model with collected trajectories in UniNaVid:
- https://github.com/jzhzhang/NaVid-VLN-CE

## Step 5: Evaluation

`eval_smooth`:

```bash
CUDA_VISIBLE_DEVICES=0 python run.py \
  --run-type eval_smooth \
  --split-id 0 \
  --model-path /path/to/trained_model \
  --render-source-path /path/to/3dgs_scene \
  --map-path config/slice_map.png \
  --slice-path config/slice_map_meta.json \
  --location-path config/location.json \
  --num-episodes 18 \
  --output-dir outputs/eval_smooth
```

`dagger`:

```bash
CUDA_VISIBLE_DEVICES=0 python run.py \
  --run-type dagger \
  --split-id 0 \
  --model-path /path/to/trained_model \
  --render-source-path /path/to/3dgs_scene \
  --map-path config/slice_map.png \
  --slice-path config/slice_map_meta.json \
  --location-path config/location.json \
  --num-episodes 300 \
  --output-dir outputs/dagger
```

## Key Arguments

- `--run-type`: `collect_data`, `eval_smooth`, `dagger`
- `--split-id`: task split id
- `--model-path`: required for `eval_smooth` / `dagger`
- `--render-source-path`: required
- `--map-path`: path to `slice_map.png`
- `--slice-path`: path to `slice_map_meta.json`
- `--location-path`: path to `location.json`
- `--output-dir`: output directory
- `--num-episodes`: episode count for all run types

Full CLI:

```bash
python run.py -h
```

## Notes

- Coordinate conversion functions in `eval/nonlearning_agents_smooth.py` (`location_2_map`, `map_2_location`) are scene-dependent and should match your coordinate system.

## License

- Root project code: Apache-2.0 (`LICENSE`)
- `hierarchical_3d_gaussians/`: adapted upstream code with its own license (`hierarchical_3d_gaussians/LICENSE.md`)
