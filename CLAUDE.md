# CLAUDE.md

## What this is
NavGSim (ICRA 2026): a navigation simulator built on hierarchical 3D Gaussian Splatting (H3DGS).
A large indoor scene is reconstructed as a Gaussian hierarchy (`hierarchical_3d_gaussians/`, adapted
from Inria's code), a 2D occupancy "slice map" is extracted from the Gaussians
(`python_slice_extractor/`), goals are annotated in `config/location.json`, and `run.py` drives an
agent through the scene, rendering 224x224 egocentric views with `gaussians_render.Render`.
`collect_data` follows an A*/spline expert to produce trajectories (images + actions) for training a
VLA policy (UniNaVid, external); `eval_smooth`/`dagger` need that model, whose loader
(`load_model`, `predict_inference`) is left for the user to implement. No scenes, maps,
location files, trajectories or weights are released.

## Layout
- `run.py`: entry (`--run-type collect_data|eval_smooth|dagger`), dispatches to `eval/nonlearning_agents_smooth.py`
- `eval/nonlearning_agents_smooth.py`: map loading (`read_map`, `create_map`), agent, collection/eval loops.
  `location_2_map` / `map_2_location` are TODO stubs (scene-dependent); it imports `llava.mm_utils` (not in repo).
- `eval/trace_utils.py`: smooth A* planner
- `gaussians_render.py`: hierarchical renderer (camera at fixed height `location_z`, +z up, 90 deg FOV)
- `scene/`, `gaussian_renderer/`, `utils/`, `arguments/`: runtime copies of the H3DGS modules
- `python_slice_extractor/slice_volume.py`: multi-plane Gaussian slicing to `slice_map.png` + meta json
- `hierarchical_3d_gaussians/`: H3DGS training (`train_coarse.py`, `train_single.py`, `train_post.py`),
  `render_hierarchy.py` (PSNR/SSIM/LPIPS), CUDA submodules, C++ hierarchy creator/merger

## Conventions to know
- The renderer's camera (`OptimizedCamera.update_pose`) maps image-down to world +z: the world is
  z-down. The robot camera sits at z = 0.5; `docker/align_floor.py` puts the floor at z = 1.5
  (camera 1.0 m above it), units ~metres. The navigable area is the free component containing the
  world origin (`create_map`), so (0, 0) must lie in free space.
- The bundled `hierarchical_3d_gaussians/` is modified for rendering only (`scene/dataset_readers.py`
  reads `transforms_0.json`; `utils/camera_utils.py` loads a hard-coded `/raid/...` image for every
  camera), so it cannot train; the image uses upstream hierarchical-3d-gaussians (596dc70, identical
  CUDA submodules) in `/opt/h3dgs` for training and metrics. The runtime `Scene` also needs
  `<scene>/transforms_0.json` (written by `docker/colmap_to_transforms.py`).
- The simulator indexes the map with row 0 = max_y; the slicer's meta documents row 0 = min_y
  (flip the image before use).

## Docker (replication)
- `Dockerfile`: CUDA 12.1 devel, Python 3.10, torch 2.3.0+cu121, the three CUDA extensions and the
  hierarchy creator/merger. Only the simulator/collection dependencies of `requirements.txt`
  are installed (the LLaMA-VID stack is not needed for collection).
- `docker/reconstruct.sh <colmap_src> <scene>`: single-chunk H3DGS reconstruction without depth maps
  (coarse 30k, chunk 30k, hierarchy, post-opt 15k, merge) after `docker/align_floor.py` puts the
  COLMAP model in NavGSim's frame.
- `docker/run_demo.sh <scene> [episodes]`: test-view metrics at tau 0/3/6/15, slice map + automatic goal
  (`docker/prepare_config.py`), trajectory collection through `run.py` (`docker/collect_demo.py`;
  `docker/navgsim_compat.py` fills the two coordinate stubs and stubs `llava`; episode radii are
  scaled by `NAVGSIM_DIST_SCALE`, default 5). Prints `[demo] RESULT: PASS|FAIL`.
- GPU required (`--gpus all`); there is no CPU path for training or rendering.
