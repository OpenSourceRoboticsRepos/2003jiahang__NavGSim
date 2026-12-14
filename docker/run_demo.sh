#!/usr/bin/env bash
# NavGSim simulator demo on a scene built by docker/reconstruct.sh:
#   1. test-view PSNR/SSIM/LPIPS of the hierarchical 3DGS at several granularities (tau)
#   2. Gaussian slice map + automatic goal (docker/prepare_config.py)
#   3. planner-driven trajectory collection through run.py (docker/collect_demo.py)
# Usage: bash docker/run_demo.sh <scene_dir> [episodes]   (outputs in $NAVGSIM_DEMO_OUT or a temp dir)
set -euo pipefail
SCENE=$(realpath "${1:?scene dir}"); EPISODES=${2:-3}; RES=${NAVGSIM_RES:-2}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${NAVGSIM_DEMO_OUT:-$(mktemp -d)}
mkdir -p "$OUT"
CHUNK=$SCENE/output/trained_chunks/0_0
echo "[demo] 1/3 rendering metrics on held-out views (every 8th image)"
(cd "${H3DGS_TRAIN_DIR:-/opt/h3dgs}" && python render_hierarchy.py -s "$SCENE/chunks/0_0" \
    --model_path "$CHUNK" --hierarchy "$CHUNK/hierarchy.hier_opt" \
    --scaffold_file "$SCENE/output/scaffold/point_cloud/iteration_30000" \
    -i "$SCENE/images" -r "$RES" --eval --train_test_exp --out_dir "$OUT/renders" --taus 0 3 6 15) \
    2>&1 | grep -E "test images|tau:|Error|error" || true
echo "[demo] 2/3 slice map"
python "$ROOT/docker/prepare_config.py" "$SCENE" "$OUT/config"
echo "[demo] 3/3 trajectory collection ($EPISODES episodes)"
python "$ROOT/docker/collect_demo.py" "$SCENE" "$OUT/config" "$OUT/collect" "$EPISODES" 2>&1 \
    | grep -E "^\[demo\]|Error|Traceback|rror:" 
echo "[demo] outputs in $OUT"
