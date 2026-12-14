#!/usr/bin/env bash
# Reconstruct a single-chunk hierarchical 3DGS scene in the layout NavGSim's renderer loads.
#   bash docker/reconstruct.sh <colmap_src: images/ + sparse/0> <scene_out> [resolution_divisor]
# Steps (as hierarchical_3d_gaussians/scripts/full_train.py, without depth maps and with one chunk):
#   auto_reorient -> align_floor (floor z=0, ~metric) -> coarse scaffold (30k) -> chunk 3DGS (30k)
#   -> GaussianHierarchyCreator -> hierarchy post-optimisation (15k) -> GaussianHierarchyMerger
# Every 8th image is held out (--eval) so render_hierarchy.py can report test PSNR/SSIM/LPIPS.
set -euo pipefail
SRC=$(realpath "$1"); OUT=$(realpath -m "$2"); RES=${3:-2}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
H3=$ROOT/hierarchical_3d_gaussians
# NavGSim's bundled copy of hierarchical_3d_gaussians is modified for rendering only (cameras from
# transforms_0.json, every training image replaced by a hard-coded /raid/... file), so the training
# scripts come from upstream (same commit family, identical CUDA submodules): $H3DGS_TRAIN_DIR.
H3T=${H3DGS_TRAIN_DIR:-/opt/h3dgs}
mkdir -p "$OUT/sparse" "$OUT/chunks/0_0/sparse" "$OUT/output/scaffold" "$OUT/output/trained_chunks"
[ -e "$OUT/images" ] || cp -r "$SRC/images" "$OUT/images"

echo "[reconstruct] align"
python "$H3/preprocess/auto_reorient.py" --input_path "$SRC/sparse/0" --output_path "$OUT/reoriented" --upscale 1
python "$ROOT/docker/align_floor.py" "$OUT/reoriented" "$OUT/sparse/0"
# held-out views for --eval (the loader reads sparse/0/test.txt): every 8th image, as in 3DGS
(cd "$OUT/images" && ls | sort | awk 'NR % 8 == 1') > "$OUT/sparse/0/test.txt"
rm -rf "$OUT/reoriented" "$OUT/chunks/0_0/sparse/0"
cp -r "$OUT/sparse/0" "$OUT/chunks/0_0/sparse/0"
# one chunk covering the whole scene
python -c "
import sys, numpy as np
sys.path.insert(0, '$H3/preprocess')
import read_write_model as rw
_, imgs, _ = rw.read_model('$OUT/sparse/0', ext='.bin')
c = np.array([-rw.qvec2rotmat(i.qvec).T @ i.tvec for i in imgs.values()])
ctr = 0.5 * (c.min(0) + c.max(0)); ext = 4.0 * (c.max(0) - c.min(0)).max() + 10.0
open('$OUT/chunks/0_0/center.txt', 'w').write(' '.join(str(v) for v in ctr))
open('$OUT/chunks/0_0/extent.txt', 'w').write(' '.join(str(ext) for _ in range(3)))
print('[reconstruct] chunk center', ctr, 'extent', ext)
"

cd "$H3T"
COMMON=(-i "$OUT/images" -r "$RES" --eval)
echo "[reconstruct] coarse scaffold"
[ -f "$OUT/output/scaffold/point_cloud/iteration_30000/point_cloud.ply" ] || python -u train_coarse.py -s "$OUT/sparse/.." --model_path "$OUT/output/scaffold" --save_iterations -1 "${COMMON[@]}"
echo "[reconstruct] chunk training"
[ -f "$OUT/output/trained_chunks/0_0/point_cloud/iteration_30000/point_cloud.ply" ] || python -u train_single.py -s "$OUT/chunks/0_0" --model_path "$OUT/output/trained_chunks/0_0" \
    --bounds_file "$OUT/chunks/0_0" --scaffold_file "$OUT/output/scaffold/point_cloud/iteration_30000" \
    --skybox_locked --save_iterations -1 --train_test_exp "${COMMON[@]}"
echo "[reconstruct] hierarchy creation"
"$H3"/submodules/gaussianhierarchy/build/GaussianHierarchyCreator \
    "$OUT/output/trained_chunks/0_0/point_cloud/iteration_30000/point_cloud.ply" \
    "$OUT/chunks/0_0" "$OUT/output/trained_chunks/0_0" "$OUT/output/scaffold/point_cloud/iteration_30000"
echo "[reconstruct] hierarchy post-optimisation"
python -u train_post.py -s "$OUT/chunks/0_0" --model_path "$OUT/output/trained_chunks/0_0" \
    --hierarchy "$OUT/output/trained_chunks/0_0/hierarchy.hier" \
    --scaffold_file "$OUT/output/scaffold/point_cloud/iteration_30000" \
    --iterations 15000 --feature_lr 0.0005 --opacity_lr 0.01 --scaling_lr 0.001 --save_iterations -1 \
    --train_test_exp "${COMMON[@]}"
echo "[reconstruct] consolidation"
"$H3"/submodules/gaussianhierarchy/build/GaussianHierarchyMerger "$OUT/output/trained_chunks" 0 \
    "$OUT/chunks" "$OUT/output/merged.hier" 0_0
# NavGSim's runtime Scene reads the cameras of the scene from transforms_0.json (NeRF convention)
python "$ROOT/docker/colmap_to_transforms.py" "$OUT/sparse/0" "$OUT/transforms_0.json"
ls -la "$OUT/output"
echo "[reconstruct] DONE"
