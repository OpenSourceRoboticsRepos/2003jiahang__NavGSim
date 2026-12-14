"""Build NavGSim's config files (slice map, meta, location.json) for a reconstructed scene.

1. Runs python_slice_extractor/slice_volume.py on the trained Gaussians (leaf level) with map
   bounds taken from the camera positions plus a margin (floaters would otherwise blow up the map).
2. Writes the map in the row convention the simulator uses (row 0 = max_y, see read_map /
   set_transforms in eval/nonlearning_agents_smooth.py); the slicer's own meta documents
   row 0 = min_y, so the image is flipped vertically.
3. Annotates one goal automatically (the paper annotates goals by hand): the reachable free
   cell (start_map == 1) farthest from the world origin, saved as location.json.

Usage: python prepare_config.py <scene_dir> <config_out_dir> [--z-min 0.5 --z-max 1.2]
With docker/align_floor.py (z-down, floor at z = 1.5) the default band is 0.3-1.0 m above the floor.
Defaults (opacity > 0.5, 2-sigma footprint) keep the walls and drop the large translucent
Gaussians that the slicer defaults (opacity > 0.05, 3-sigma) turn into solid blobs on this scene.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def camera_xy(sparse_dir):
    sys.path.insert(0, os.path.join(ROOT, "hierarchical_3d_gaussians", "preprocess"))
    import read_write_model as rw  # pylint: disable=import-outside-toplevel
    _, images, _ = rw.read_model(sparse_dir, ext=".bin")
    return np.array([(-rw.qvec2rotmat(i.qvec).T @ i.tvec)[:2] for i in images.values()])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scene")
    parser.add_argument("out")
    parser.add_argument("--z-min", type=float, default=0.5)
    parser.add_argument("--z-max", type=float, default=1.2)
    parser.add_argument("--num-slices", type=int, default=8)
    parser.add_argument("--pixel-size", type=float, default=0.05)
    parser.add_argument("--margin", type=float, default=3.0)
    parser.add_argument("--opacity-threshold", type=float, default=0.5)
    parser.add_argument("--cutoff-power2", type=float, default=4.0)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ply = os.path.join(args.scene, "output", "trained_chunks", "0_0", "point_cloud",
                       "iteration_30000", "point_cloud.ply")
    xy = camera_xy(os.path.join(args.scene, "sparse", "0"))
    lo, hi = xy.min(0) - args.margin, xy.max(0) + args.margin
    raw_png = os.path.join(args.out, "slice_raw.png")
    meta = os.path.join(args.out, "slice_map_meta.json")
    subprocess.run([sys.executable, os.path.join(ROOT, "python_slice_extractor", "slice_volume.py"),
                    "--ply", ply, "--z-min", str(args.z_min), "--z-max", str(args.z_max),
                    "--num-slices", str(args.num_slices), "--pixel-size", str(args.pixel_size),
                    "--max-gaussians", "0", "--backend", "auto",
                    "--opacity-threshold", str(args.opacity_threshold),
                    "--cutoff-power2", str(args.cutoff_power2),
                    "--min-x", str(lo[0]), "--max-x", str(hi[0]),
                    "--min-y", str(lo[1]), "--max-y", str(hi[1]),
                    "--out", raw_png, "--meta-json", meta], check=True)
    occ = np.array(Image.open(raw_png).convert("L")) > 127
    occ = occ[::-1]  # slicer: row 0 = min_y; simulator: row 0 = max_y
    Image.fromarray((occ * 255).astype(np.uint8)).save(os.path.join(args.out, "slice_map.png"))

    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from navgsim_compat import load_navgsim_eval  # pylint: disable=import-outside-toplevel
    create_map = load_navgsim_eval().create_map
    with open(meta, encoding="utf-8") as f:
        m = json.load(f)
    px, min_x, max_y = m["image"]["pixel_size"], m["bounds_world"]["min_x"], m["bounds_world"]["max_y"]
    _, _, start_map = create_map(occ.astype(np.int32) * 255, min_x, max_y, px, px, dagger=True)
    free = np.argwhere(start_map == 1)
    if len(free) == 0:
        raise SystemExit("[prepare] no free start cell around the origin")
    world = np.stack([min_x + free[:, 1] * px, max_y - free[:, 0] * px], axis=1)
    goal = world[np.argmax(np.linalg.norm(world, axis=1))]
    with open(os.path.join(args.out, "location.json"), "w", encoding="utf-8") as f:
        json.dump([{"name": "far corner", "pos": [float(goal[0]), float(goal[1]), 0.0]}], f, indent=2)
    print(f"[prepare] map {occ.shape[1]}x{occ.shape[0]} px, occupied {100 * occ.mean():.1f}%, "
          f"free start cells {len(free)} ({len(free) * px * px:.1f} m^2), goal {np.round(goal, 2)}")


if __name__ == "__main__":
    main()
