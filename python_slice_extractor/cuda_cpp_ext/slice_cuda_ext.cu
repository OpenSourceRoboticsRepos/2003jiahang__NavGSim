#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace {

constexpr int TILE = 256;

inline void check_cuda(cudaError_t err, const char* where) {
    if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << where << " failed: " << cudaGetErrorString(err);
        throw std::runtime_error(oss.str());
    }
}

__global__ void rasterize_union_kernel_active(
    const float* cx,
    const float* cy,
    const float* a,
    const float* b,
    int n,
    float min_x,
    float min_y,
    float pixel_size,
    int width,
    int height,
    uint8_t* mask) {

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    bool in_bounds = (row < height && col < width);

    float wx = 0.0f;
    float wy = 0.0f;
    bool found = false;

    if (in_bounds) {
        int idx = row * width + col;
        found = mask[idx] != 0;
        wx = min_x + (static_cast<float>(col) + 0.5f) * pixel_size;
        wy = min_y + (static_cast<float>(row) + 0.5f) * pixel_size;
    }

    __shared__ float sh_cx[TILE];
    __shared__ float sh_cy[TILE];
    __shared__ float sh_a[TILE];
    __shared__ float sh_b[TILE];

    int tid = threadIdx.y * blockDim.x + threadIdx.x;

    for (int base = 0; base < n; base += TILE) {
        int gi = base + tid;
        if (tid < TILE && gi < n) {
            sh_cx[tid] = cx[gi];
            sh_cy[tid] = cy[gi];
            sh_a[tid] = a[gi];
            sh_b[tid] = b[gi];
        }
        __syncthreads();

        int end = n - base;
        if (end > TILE) {
            end = TILE;
        }

        if (in_bounds && !found) {
            for (int j = 0; j < end; ++j) {
                float aj = sh_a[j];
                float bj = sh_b[j];
                float dx = wx - sh_cx[j];
                if (dx > aj || dx < -aj) {
                    continue;
                }
                float dy = wy - sh_cy[j];
                if (dy > bj || dy < -bj) {
                    continue;
                }
                float v = (dx * dx) / (aj * aj) + (dy * dy) / (bj * bj);
                if (v <= 1.0f) {
                    found = true;
                    break;
                }
            }
        }

        __syncthreads();
    }

    if (in_bounds && found) {
        mask[row * width + col] = static_cast<uint8_t>(1);
    }
}

py::array_t<uint8_t> rasterize_union_cuda(
    py::array_t<float, py::array::c_style | py::array::forcecast> x,
    py::array_t<float, py::array::c_style | py::array::forcecast> y,
    py::array_t<float, py::array::c_style | py::array::forcecast> z,
    py::array_t<float, py::array::c_style | py::array::forcecast> sx,
    py::array_t<float, py::array::c_style | py::array::forcecast> sy,
    py::array_t<float, py::array::c_style | py::array::forcecast> sz,
    float z_min,
    float z_max,
    int num_slices,
    float min_x,
    float min_y,
    float pixel_size,
    int width,
    int height,
    float cutoff_power2) {

    if (num_slices <= 0) {
        throw std::invalid_argument("num_slices must be > 0");
    }
    if (pixel_size <= 0.0f) {
        throw std::invalid_argument("pixel_size must be > 0");
    }
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("width/height must be > 0");
    }

    const auto bx = x.request();
    const auto by = y.request();
    const auto bz = z.request();
    const auto bsx = sx.request();
    const auto bsy = sy.request();
    const auto bsz = sz.request();

    if (bx.ndim != 1 || by.ndim != 1 || bz.ndim != 1 || bsx.ndim != 1 || bsy.ndim != 1 || bsz.ndim != 1) {
        throw std::invalid_argument("all input arrays must be 1D float32");
    }

    const int64_t n64 = bx.shape[0];
    if (n64 != by.shape[0] || n64 != bz.shape[0] || n64 != bsx.shape[0] || n64 != bsy.shape[0] || n64 != bsz.shape[0]) {
        throw std::invalid_argument("array lengths mismatch");
    }
    if (n64 <= 0) {
        throw std::invalid_argument("empty gaussian arrays");
    }
    if (n64 > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("too many gaussians");
    }

    const int n = static_cast<int>(n64);

    const float* hx = static_cast<const float*>(bx.ptr);
    const float* hy = static_cast<const float*>(by.ptr);
    const float* hz = static_cast<const float*>(bz.ptr);
    const float* hsx = static_cast<const float*>(bsx.ptr);
    const float* hsy = static_cast<const float*>(bsy.ptr);
    const float* hsz = static_cast<const float*>(bsz.ptr);

    // Max possible active set size = n.
    float *dcx = nullptr, *dcy = nullptr, *da = nullptr, *db = nullptr;
    uint8_t* dmask = nullptr;

    const size_t nbytes = static_cast<size_t>(n) * sizeof(float);
    const size_t mask_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * sizeof(uint8_t);

    check_cuda(cudaMalloc(&dcx, nbytes), "cudaMalloc dcx");
    check_cuda(cudaMalloc(&dcy, nbytes), "cudaMalloc dcy");
    check_cuda(cudaMalloc(&da, nbytes), "cudaMalloc da");
    check_cuda(cudaMalloc(&db, nbytes), "cudaMalloc db");
    check_cuda(cudaMalloc(&dmask, mask_bytes), "cudaMalloc dmask");
    check_cuda(cudaMemset(dmask, 0, mask_bytes), "cudaMemset mask");

    std::vector<float> hcx;
    std::vector<float> hcy;
    std::vector<float> ha;
    std::vector<float> hb;
    hcx.reserve(n);
    hcy.reserve(n);
    ha.reserve(n);
    hb.reserve(n);

    const dim3 threads(16, 16);
    const dim3 blocks((static_cast<unsigned>(width) + threads.x - 1U) / threads.x,
                      (static_cast<unsigned>(height) + threads.y - 1U) / threads.y);

    for (int i = 0; i < num_slices; ++i) {
        float t = (num_slices == 1) ? 0.0f : static_cast<float>(i) / static_cast<float>(num_slices - 1);
        float z_plane = z_min + (z_max - z_min) * t;

        hcx.clear();
        hcy.clear();
        ha.clear();
        hb.clear();

        for (int j = 0; j < n; ++j) {
            float dz = z_plane - hz[j];
            float szz = hsz[j] * hsz[j];
            if (szz < 1e-12f) szz = 1e-12f;
            float inside = cutoff_power2 - (dz * dz) / szz;
            if (inside <= 0.0f) continue;

            float gain = std::sqrt(inside);
            float aj = hsx[j] * gain;
            float bj = hsy[j] * gain;
            if (aj <= 0.0f || bj <= 0.0f) continue;

            hcx.push_back(hx[j]);
            hcy.push_back(hy[j]);
            ha.push_back(aj);
            hb.push_back(bj);
        }

        const int n_active = static_cast<int>(hcx.size());
        if (n_active == 0) continue;

        const size_t active_bytes = static_cast<size_t>(n_active) * sizeof(float);
        check_cuda(cudaMemcpy(dcx, hcx.data(), active_bytes, cudaMemcpyHostToDevice), "cudaMemcpy cx");
        check_cuda(cudaMemcpy(dcy, hcy.data(), active_bytes, cudaMemcpyHostToDevice), "cudaMemcpy cy");
        check_cuda(cudaMemcpy(da, ha.data(), active_bytes, cudaMemcpyHostToDevice), "cudaMemcpy a");
        check_cuda(cudaMemcpy(db, hb.data(), active_bytes, cudaMemcpyHostToDevice), "cudaMemcpy b");

        rasterize_union_kernel_active<<<blocks, threads>>>(
            dcx, dcy, da, db,
            n_active,
            min_x,
            min_y,
            pixel_size,
            width,
            height,
            dmask);

        check_cuda(cudaGetLastError(), "kernel launch");
    }

    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    py::array_t<uint8_t> out({height, width});
    auto bo = out.request();
    check_cuda(cudaMemcpy(bo.ptr, dmask, mask_bytes, cudaMemcpyDeviceToHost), "cudaMemcpy mask back");

    cudaFree(dcx);
    cudaFree(dcy);
    cudaFree(da);
    cudaFree(db);
    cudaFree(dmask);

    return out;
}

}  // namespace

PYBIND11_MODULE(slice_cuda_ext, m) {
    m.doc() = "Native CUDA C++ rasterizer for 3DGS slicing";
    m.def("rasterize_union_cuda", &rasterize_union_cuda,
          py::arg("x"), py::arg("y"), py::arg("z"), py::arg("sx"), py::arg("sy"), py::arg("sz"),
          py::arg("z_min"), py::arg("z_max"), py::arg("num_slices"),
          py::arg("min_x"), py::arg("min_y"), py::arg("pixel_size"),
          py::arg("width"), py::arg("height"), py::arg("cutoff_power2"));
}
