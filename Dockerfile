# NavGSim (ICRA 2026) replication image: hierarchical 3DGS (training + rendering),
# Gaussian slice-map extractor and the planner-driven data collection of run.py.
#
# Build:
#   docker build -t osrr/2003jiahang__navgsim:demo .
# No NavGSim scene is released. Reconstruct a small one, e.g. Deep Blending "drjohnson" (COLMAP +
# 263 images) from https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip
# (650 MB; unzip into <data>); ~1 h on an RTX 3080 Laptop at half resolution, ~5 GB VRAM peak:
#   docker run --rm --gpus all -v <data>:/data osrr/2003jiahang__navgsim:demo \
#       bash docker/reconstruct.sh /data/db/drjohnson /data/scene 2
# Simulator demo (render test views, slice map, collect trajectories with run.py):
#   docker run --rm --gpus all -e NAVGSIM_DEMO_OUT=/data/demo -v <data>:/data \
#       osrr/2003jiahang__navgsim:demo bash docker/run_demo.sh /data/scene 5
FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6" \
    PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev git cmake build-essential \
        libgl1 libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/bin/python

RUN pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121
# NavGSim requirements.txt pins numpy==1.22.0 (no wheel for recent Pythons) and the LLaMA-VID
# stack; only what the simulator / collection path imports is installed here.
RUN pip install "numpy<2" scipy==1.10.1 opencv-python-headless==4.9.0.80 Pillow==10.0.1 \
        imageio==2.31.5 imageio-ffmpeg==0.4.9 matplotlib==3.7.5 mediapy==1.2.2 tqdm plyfile==1.0.3 \
        transformers==4.31.0 joblib scikit-learn exif numba pybind11

WORKDIR /workspace/NavGSim
COPY . /workspace/NavGSim
RUN cd hierarchical_3d_gaussians/submodules \
    && pip install --no-build-isolation ./simple-knn ./hierarchy-rasterizer ./gaussianhierarchy \
    && cd gaussianhierarchy && cmake . -B build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build -j8 --config Release \
    && rm -rf /workspace/NavGSim/hierarchical_3d_gaussians/submodules/*/build/temp* \
    && useradd -m -u 1000 navgsim && chown -R navgsim /workspace/NavGSim

# Training/evaluation scripts from upstream hierarchical-3d-gaussians: NavGSim's bundled copy is
# modified for rendering only (cameras from transforms_0.json, training images replaced by a
# hard-coded /raid/... path). Its CUDA submodules are identical to the ones compiled above.
RUN git clone https://github.com/graphdeco-inria/hierarchical-3d-gaussians.git /opt/h3dgs \
    && git -C /opt/h3dgs checkout 596dc70 && rm -rf /opt/h3dgs/.git
ENV H3DGS_TRAIN_DIR=/opt/h3dgs

USER navgsim
CMD ["bash", "docker/run_demo.sh"]
