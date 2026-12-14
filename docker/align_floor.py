"""Put a COLMAP model (output of h3dgs auto_reorient.py) into the frame NavGSim expects.

NavGSim renders from a camera at a fixed world z (location_z = 0.5) whose image-down axis is
world +z (a z-down world) and slices the Gaussians between --z-min/--z-max, so the scene needs:
vertical z axis pointing down, a known floor z, roughly metric units and the world origin in
free space. This script levels the model (cameras' image-down axis), finds the floor (a low
percentile of the SfM points), scales the model so that the median capture height equals
--camera-height metres (hand-held capture assumption), moves a central camera position to
x = y = 0 and finally turns it z-down with the floor at z = --floor-z.

Usage: python align_floor.py <colmap_in_dir> <colmap_out_dir> [--camera-height 1.5]
"""
import argparse
import os
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--camera-height", type=float, default=1.5)
    parser.add_argument("--floor-percentile", type=float, default=2.0)
    parser.add_argument("--floor-z", type=float, default=1.5,
                        help="world z of the floor in NavGSim's z-down frame (robot camera at z=0.5)")
    parser.add_argument("--rw-module-dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "hierarchical_3d_gaussians", "preprocess"))
    args = parser.parse_args()

    sys.path.insert(0, os.path.abspath(args.rw_module_dir))
    import read_write_model as rw  # pylint: disable=import-outside-toplevel

    cameras, images, points = rw.read_model(args.input, ext=".bin")

    centers, downs = [], []
    for img in images.values():
        rot = rw.qvec2rotmat(img.qvec)
        centers.append(-rot.T @ img.tvec)
        downs.append(rot.T @ np.array([0.0, 1.0, 0.0]))  # camera +y (image down) in world
    centers = np.array(centers)
    flip = np.mean(downs, axis=0)[2] > 0  # image-down should point to world -z
    rot_fix = np.diag([1.0, -1.0, -1.0]) if flip else np.eye(3)

    xyz = np.array([p.xyz for p in points.values()]) @ rot_fix.T
    centers = centers @ rot_fix.T
    floor = np.percentile(xyz[:, 2], args.floor_percentile)
    height = np.median(centers[:, 2]) - floor
    scale = args.camera_height / height
    # NavGSim's create_map() takes the free-space component that contains the world origin, so
    # move the capture position closest to the median camera position to (x, y) = (0, 0).
    anchor = centers[np.argmin(np.linalg.norm(centers - np.median(centers, axis=0), axis=1))]
    trans = np.array([-anchor[0] * scale, -anchor[1] * scale, -floor * scale])
    print(f"[align] flip={flip} floor_z={floor:.4f} median_cam_height={height:.4f} scale={scale:.4f}")
    # NavGSim's renderer (gaussians_render.OptimizedCamera) maps image-down to world +z, i.e. its
    # world is z-down: turn the z-up model upside down (rotation of pi about x) and put the floor
    # at z = --floor-z, so the robot camera at z = 0.5 sits floor_z - 0.5 m above the floor.
    to_down = np.diag([1.0, -1.0, -1.0])
    rot_fix = to_down @ rot_fix
    trans = to_down @ trans + np.array([0.0, 0.0, args.floor_z])

    new_points = {}
    for key, p in points.items():
        new_points[key] = p._replace(xyz=scale * (rot_fix @ p.xyz) + trans)
    new_images = {}
    for key, img in images.items():
        rot_new = rw.qvec2rotmat(img.qvec) @ rot_fix.T
        t_new = scale * img.tvec - rot_new @ trans
        new_images[key] = img._replace(qvec=rw.rotmat2qvec(rot_new), tvec=t_new)

    os.makedirs(args.output, exist_ok=True)
    rw.write_model(cameras, new_images, new_points, args.output, ext=".bin")
    xyz_new = np.array([p.xyz for p in new_points.values()])
    lo, hi = np.percentile(xyz_new, 1, axis=0), np.percentile(xyz_new, 99, axis=0)
    print(f"[align] points 1-99% bbox: min {np.round(lo, 2)} max {np.round(hi, 2)}")


if __name__ == "__main__":
    main()
