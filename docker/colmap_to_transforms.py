"""Write the transforms_0.json that NavGSim's runtime Scene reads (scene/dataset_readers.py).

The runtime loader takes the cameras of a scene from a NeRF-style transforms file (OpenGL camera
axes, one shared FOV) and only uses them for the scene extent; this converts a COLMAP model.
Usage: python colmap_to_transforms.py <colmap_sparse_dir> <out_json>
"""
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "hierarchical_3d_gaussians", "preprocess"))
import read_write_model as rw  # noqa: E402  pylint: disable=wrong-import-position


def main():
    cameras, images, _ = rw.read_model(sys.argv[1], ext=".bin")
    cam = next(iter(cameras.values()))
    fx = cam.params[0]
    fy = cam.params[1] if cam.model == "PINHOLE" else fx
    frames = []
    for img in sorted(images.values(), key=lambda i: i.name):
        w2c = np.eye(4)
        w2c[:3, :3] = rw.qvec2rotmat(img.qvec)
        w2c[:3, 3] = img.tvec
        c2w = np.linalg.inv(w2c)
        c2w[:3, 1:3] *= -1  # COLMAP (y down, z forward) -> OpenGL (y up, z back)
        frames.append({"file_path": "./images/" + img.name, "transform_matrix": c2w.tolist()})
    out = {"camera_angle_x": 2 * math.atan(cam.width / (2 * fx)),
           "camera_angle_y": 2 * math.atan(cam.height / (2 * fy)),
           "w": cam.width, "h": cam.height, "split": "train", "frames": frames}
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"[transforms] {len(frames)} frames -> {sys.argv[2]}")


if __name__ == "__main__":
    main()
