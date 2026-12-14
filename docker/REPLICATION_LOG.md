---
venue: ICRA
year: 2026
repo: 2003jiahang__NavGSim
url: https://github.com/2003jiahang/NavGSim
commit: d7b4607
paper: "NavGSim: High-Fidelity Gaussian Splatting Simulator for Large-Scale Navigation"
languages: Python (PyTorch), CUDA, C++
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/reconstruct.sh, docker/align_floor.py, docker/colmap_to_transforms.py, docker/prepare_config.py, docker/navgsim_compat.py, docker/collect_demo.py, docker/run_demo.sh
base_image: nvidia/cuda:12.1.1-devel-ubuntu22.04
gpu_required: "yes"
data: "downloaded: Deep Blending drjohnson (COLMAP + 263 images, from the 650 MB 3DGS tandt_db.zip) as a substitute scene; no NavGSim scene, slice map, location.json, trajectories or VLA weights are released"
demo: "self-reconstructed single-chunk hierarchical 3DGS of drjohnson (half resolution, 30k coarse + 30k chunk + 15k hierarchy post-opt) rendered on 33 held-out views at tau 0/3/6/15 (PSNR/SSIM/LPIPS), Gaussian slice map + automatic goal, 5 expert trajectories collected through run.py collect_data"
run_command: "docker build -t osrr/2003jiahang__navgsim:demo . && docker run --rm --gpus all -v <data>:/data osrr/2003jiahang__navgsim:demo bash docker/reconstruct.sh /data/db/drjohnson /data/scene 2 && docker run --rm --gpus all -e NAVGSIM_DEMO_OUT=/data/demo -v <data>:/data osrr/2003jiahang__navgsim:demo bash docker/run_demo.sh /data/scene 5"
result: partial
result_detail: "Simulator pipeline reproduced on a substitute scene (the paper's scene is unreleased). H3DGS test views at tau 0: PSNR 30.21, SSIM 0.909, LPIPS 0.153 (tau 15: 29.14/0.884/0.205). Paper Table II, on its own 700 m2 scene: 25.40/0.866/0.274. Slice map 314x193 px with 12.8 m2 of free start area. run.py collect_data: 5 episodes, 4 reached the goal, 1 ended after 9 collision steps. Rendering ~21 ms per 224x224 frame. [demo] RESULT: PASS. UniNaVid VLA training/eval (7B, 320 H800 GPU-h) not covered."
fixes: "bundled hierarchical_3d_gaussians cannot train (dataset_readers reads transforms_0.json, camera_utils opens a hard-coded /raid/... image for every camera), so upstream h3dgs 596dc70 is used for training and metrics (identical CUDA submodules); test.txt written for --eval; transforms_0.json generated for the runtime Scene; scene aligned to the renderer's z-down world (floor z=1.5, camera at z=0.5) with origin in free space; slice map flipped (slicer row 0 = min_y, simulator row 0 = max_y); slicer opacity 0.5 and cutoff 4 (defaults fill rooms); llava import stubbed and location_2_map/map_2_location filled with their docstring examples; episode radii (5/8 world units) scaled x5; mediapy added; requirements numpy==1.22.0 pin dropped (Python 3.10, numpy<2)"
image_size: 14 GB
build_minutes: 25
work_minutes: 200
date: "2026-12-14"
---

## Summary

Partial. This is a new log from the `nn_training` queue. NavGSim releases code only: no
reconstructed scene, slice map, `location.json`, collected trajectories or VLA weights. I
reproduced the simulator part on a public indoor scene, Deep Blending *drjohnson* (a multi-room
house). The steps were:

1. Reconstruct a hierarchical 3DGS (H3DGS) scene with the repository's pipeline: coarse
   scaffold, one chunk, hierarchy creation, post-optimisation and merge. This took about 1 GPU-hour
   on the RTX 3080 Laptop, at half resolution.
2. Evaluate rendering quality on held-out views.
3. Extract the Gaussian slice map.
4. Collect expert trajectories through `run.py --run-type collect_data` with NavGSim's own renderer.

On drjohnson, rendering reached PSNR 30.2, SSIM 0.909 and LPIPS 0.153 at tau 0. The paper's
Table II gives 25.4 / 0.866 / 0.274 for H3DGS on its own unreleased ~700 m² office scene. These
numbers are not comparable: the scene and resolution differ, and the paper's scene is much
larger. Rendering quality falls gently with coarser hierarchy cuts (tau 15: 29.1 / 0.884 / 0.205).

Collection produced 5 episodes with 36–55 egocentric 224x224 frames each, plus actions and poses.
4 of the 5 reached the goal; 1 ended after 9 consecutive collision steps. The navigation results
need the UniNaVid VLA policy (Vicuna-7B, trained for 320 H800 GPU-hours in the paper). Training it
is out of scope here, and the model loader is left unimplemented in the repository, so
`eval_smooth` and `dagger` were not run.

## Repository

- `run.py`: entry point with `--run-type collect_data|eval_smooth|dagger`; dispatches to
  `eval/nonlearning_agents_smooth.py`.
- `eval/nonlearning_agents_smooth.py` contains the map handling, agent and loops. Several pieces
  are left to the user:
  - `load_model` and `predict_inference` raise errors.
  - `location_2_map` and `map_2_location` are TODO stubs (they return None).
  - The module imports `llava.mm_utils`, which is not in the repository.
- `eval/trace_utils.py`: smooth A* expert.
- `gaussians_render.py`: hierarchical renderer, 224x224 at 90° FOV, tau 3, camera at world z 0.5.
- `python_slice_extractor/`: multi-plane Gaussian slicing (CPU, torch, numba and C++ CUDA
  backends) with CLI, Tk and web UIs.
- `hierarchical_3d_gaussians/`: a copy of Inria's H3DGS (training, rendering, CUDA submodules,
  C++ hierarchy creator and merger). It has been modified for NavGSim's rendering (see Steps).
- `requirements.txt` holds the LLaMA-VID/UniNaVid stack (transformers 4.31, peft, bitsandbytes) and
  pins `numpy==1.22.0`, while the README asks for Python 3.12.

## Steps

1. **Release check.** The README and the paper (arXiv 2603.15186) link only the code. There is no
   scene, map, goal file, trajectory set or model. The paper's Table II (H3DGS 25.396 / 0.866 /
   0.274 vs 3DGS 23.221 / 0.789 / 0.426) is on its own office scene, which is not released.
   The slicer README points to InteriorGS on Hugging Face, which is gated, so it was not used.
   Substitute scene: Deep Blending *drjohnson* from the 3DGS `tandt_db.zip` (650 MB; COLMAP
   PINHOLE model, 263 images at 1332x876).
2. **Image.** `nvidia/cuda:12.1.1-devel-ubuntu22.04`, Python 3.10, torch 2.3.0+cu121 (the README's
   torch). Only the dependencies of the simulator/collection path are installed, with `numpy<2`
   (1.22.0 has no wheel for current Pythons). Built inside the image: `simple-knn`,
   `hierarchy-rasterizer` (`diff_gaussian_rasterization`), `gaussianhierarchy` (pip), and
   `GaussianHierarchyCreator`/`Merger` (cmake). `mediapy` had to be added because
   `utils/render_utils.py` imports it at module level. The image runs as a non-root user.
3. **The bundled H3DGS cannot train.** The first coarse run failed with
   `FileNotFoundError: .../transforms_0.json`. The copy's `scene/dataset_readers.py` was changed
   to read cameras from a NeRF-style `transforms_0.json`, with the COLMAP reader commented out.
   Its `utils/camera_utils.py` also opens
   `Image.open("/raid/data/3dgs_data/galbot/1742480136345495000.png")` for every camera. So the
   copy is a render-only fork. Apart from these two files and `scripts/full_train.py`, it is
   identical to upstream graphdeco-inria/hierarchical-3d-gaussians 596dc70, and the three CUDA
   submodules are byte-identical to upstream. The image therefore clones upstream 596dc70 into
   `/opt/h3dgs` for training and metrics, and uses NavGSim's own code for runtime rendering.
   NavGSim's runtime `Scene` still needs `<scene>/transforms_0.json` (only for the scene extent);
   `docker/colmap_to_transforms.py` writes it.
4. **Reconstruction (`docker/reconstruct.sh`).** This follows `scripts/full_train.py` with one
   chunk and no monocular depth (depth weights would be a further 1.3 GB download and are
   optional in the code):
   - `auto_reorient.py`
   - `docker/align_floor.py` (below)
   - `test.txt` with every 8th image (33 test views); the loader requires it for `--eval`
   - `train_coarse.py` (30k, 10.5 min)
   - `train_single.py` (30k, 18.5 min, 1.9 M Gaussians)
   - `GaussianHierarchyCreator`
   - `train_post.py` (15k, 31 min, 2.9 M nodes, 5.3 GB peak VRAM)
   - `GaussianHierarchyMerger` (`merged.hier`, 470 MB)

   It runs at `-r 2` (666x438) with `--train_test_exp` (the H3DGS evaluation protocol). Total: about
   62 min wall time on the RTX 3080 Laptop (16 GB) and 2.1 GB on disk.
5. **Coordinate frame.** I first aligned the scene z-up, with the floor at 0 and the camera
   1.5 m above it (hand-held capture assumption, scale 0.81). The trajectories rendered
   **upside down**: the renderer's `update_pose` maps image-down to world +z, so NavGSim's world
   is z-down. `align_floor.py` now levels the model, puts the floor at z = 1.5 (robot camera at
   z = 0.5, 1 m above the floor) and moves a central camera position to x = y = 0. The origin
   matters because `create_map` keeps only the free component containing world (0, 0). Then I
   reran the whole reconstruction (a second ~62 min). The resulting floor is at z = 1.51 and
   the ceiling at -1.1, giving a 10.6 x 4.5 m footprint. Metrics barely changed between the two
   reconstructions (tau 0 PSNR 30.25 vs 30.21).
6. **Slice map (`docker/prepare_config.py`).** This runs `slice_volume.py` on the leaf Gaussians
   between 0.3 and 1.0 m above the floor (z 0.5–1.2, 8 planes, 5 cm pixels), with map bounds set
   to the camera extent ± 3 m.
   - With the slicer defaults (opacity > 0.05, 3-sigma cutoff), large translucent Gaussians
     filled the left room: no free cell near the origin. Opacity > 0.5 with cutoff 4 (2 sigma)
     gives a clean two-room floor plan (15.5 % occupied).
   - The slicer's meta says `row = floor((y - min_y)/pixel)`, but `read_map`, `set_transforms`
     and the docstring examples index row 0 at `max_y`. The image is flipped before use.
   - The goal is annotated automatically as the reachable free cell farthest from the origin.
     The paper annotates goals by hand.
7. **Collection (`docker/collect_demo.py`).** This calls `run.py`'s `run_exp("collect_data", ...)`.
   `docker/navgsim_compat.py` registers an empty `llava.mm_utils`. The collection branch never
   uses it, but the module imports it at load. It also fills `location_2_map` and
   `map_2_location` with the examples in their docstrings. The episode logic uses fixed radii in
   world units (near the goal at < 5 for 5 steps ends the episode; success at < 8), tuned to the
   authors' scene. In a 10 m house every episode ended at its start (first try: paths of 0.7 and
   1.8 m), so the driver multiplies the distance seen by the episode logic by 5 (`NAVGSIM_DIST_SCALE`).
   That gives near < 1.0 m and success < 1.6 m. The reported distances are unscaled.

## Result

```
[demo] 1/3 rendering metrics on held-out views (every 8th image)
33 test images
tau: 0.0, PSNR: 30.20866 SSIM: 0.90899 LPIPS: 0.15285
tau: 3.0, PSNR: 30.13744 SSIM: 0.90795 LPIPS: 0.15429
tau: 6.0, PSNR: 29.97031 SSIM: 0.90458 LPIPS: 0.16056
tau: 15.0, PSNR: 29.13590 SSIM: 0.88361 LPIPS: 0.20530
[demo] 2/3 slice map
Map size: 314 x 193
Occupied ratio: 15.54%
[prepare] map 314x193 px, occupied 15.5%, free start cells 5114 (12.8 m^2), goal [4.85 1.35]
[demo] 3/3 trajectory collection (5 episodes)
[demo] episode 0: images=48 start=(-2.75, 1.20) path=9.63 m final_dist_to_goal=0.88 m success=1 collision_steps=0 too_long=0
[demo] episode 1: images=40 start=(-0.95, 0.25) path=7.42 m final_dist_to_goal=0.92 m success=1 collision_steps=0 too_long=0
[demo] episode 2: images=48 start=(-3.35, 0.65) path=9.89 m final_dist_to_goal=0.86 m success=1 collision_steps=0 too_long=0
[demo] episode 3: images=55 start=(-1.40, 0.30) path=6.95 m final_dist_to_goal=2.75 m success=0 collision_steps=9 too_long=0
[demo] episode 4: images=36 start=(0.40, 0.20) path=6.39 m final_dist_to_goal=0.86 m success=1 collision_steps=0 too_long=0
[demo] collected 5 episodes, 4 reached the goal
[demo] RESULT: PASS
```

| metric (H3DGS) | this run (drjohnson, 666x438, tau 0) | paper Table II (own scene) |
|---|---|---|
| PSNR | 30.21 | 25.40 |
| SSIM | 0.909 | 0.866 |
| LPIPS (VGG) | 0.153 | 0.274 |

- Each episode folder has `image/*.png`, `gt_action.json`, `action.json`, `frames.json`,
  `location_info.json`, `angle_info.json` and `simutor_info.json`. Frames I checked show upright,
  photorealistic views from 1 m height that progress through the two rooms.
- Renderer timing (printed by `Render.render`): about 21 ms per 224x224 frame, including the
  hierarchy cut, over 69 frames.
- The demo run takes 4.5 min in total, mostly the 4 x 33 metric renders and LPIPS.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/2003jiahang__NavGSim.git
cd 2003jiahang__NavGSim
docker build -t osrr/2003jiahang__navgsim:demo .
mkdir -p <data> && cd <data>
wget https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip
unzip tandt_db.zip "db/drjohnson/*" && cd -
# ~1 h on an RTX 3080 Laptop, 5.3 GB VRAM peak, 2.1 GB output
docker run --rm --gpus all -v <data>:/data osrr/2003jiahang__navgsim:demo \
    bash docker/reconstruct.sh /data/db/drjohnson /data/scene 2
docker run --rm --gpus all -e NAVGSIM_DEMO_OUT=/data/demo -v <data>:/data \
    osrr/2003jiahang__navgsim:demo bash docker/run_demo.sh /data/scene 5
```

The container runs as uid 1000, so `<data>` must be writable by that uid. There is no CPU path:
training, rasterisation and the hierarchy cut are CUDA-only.

## Limitations / notes

- **Not the paper's scene.** The 700 m² office scene is not released, so Table II cannot be
  checked directly. Here: a ~50 m² two-room house, one chunk (the paper's divide-and-conquer
  chunking is not exercised), no depth regularisation, half resolution.
- **Vanilla 3DGS comparison not run.** Table II's 3DGS row would need a separate vanilla 3DGS
  training. The tau 0 leaf level is the closest in-pipeline proxy.
- **No VLA policy.** UniNaVid training (Vicuna-7B fully fine-tuned, 320 H800 GPU-hours) is a large
  job and was not attempted. `load_model` and `predict_inference` are unimplemented upstream, so
  `eval_smooth` and `dagger` (Table I success rates) are not covered.
- **Upstream code needing the user's hands.** Two coordinate functions are TODO stubs, `llava` is
  imported but missing, and the bundled H3DGS cannot train (hard-coded `/raid/...` image). The
  renderer assumes a z-down world, which the README does not say. Its `slice_map.png` row
  convention is opposite to the slicer's own meta. The episode success/stop radii (5 and 8 world
  units) are hard-coded for the authors' scene scale.
- **Assumptions in this replication.** The metric scale comes from a 1.5 m hand-held camera
  height. The slicer thresholds (opacity 0.5, cutoff 4) were chosen for this scene. The goal is
  picked automatically.
- **Episode 3 collision.** The expert terminated after 9 consecutive collision steps. The A*
  path runs on a 1 m-dilated map, but the smoothed spline actions can still clip obstacles.
- **Compute.** Two full reconstructions (the first, z-up one was discarded) used about 2.1
  GPU-hours; the image is 14 GB.
- The image was last rebuilt before the final Dockerfile header and CLAUDE.md wording edits. The
  scripts it contains are the ones used in the final run.
