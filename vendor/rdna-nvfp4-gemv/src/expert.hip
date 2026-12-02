#include "fp16_dot.cuh"
#include "nvfp4_hip.h"
#include <cmath>
#include <hip/hip_fp16.h>

namespace {
constexpr int lanes = 16;
using namespace rdna_nvfp4;

// Each half-wave projects one row. Keep each sub-block's scale outside the dot.
template <bool sf4, int fixed_cols>
__device__ __forceinline__ float project_layout(nvfp4_matrix w, int row, int cols, const uint16_t *x) {
    const int lane = threadIdx.x % lanes;
    const int groups = (fixed_cols ? fixed_cols : cols) / 16;
    const size_t first = size_t(row) * w.row_step * groups;
    float acc = 0;
#pragma unroll(fixed_cols ? (fixed_cols / 16 + lanes - 1) / lanes : 1)
    for (int g = lane; g < groups; g += lanes) {
        const size_t index = first + g;
        Word lo, hi, lo2, hi2;
        unsigned scale;
        if constexpr (sf4) {
            const auto *p = w.data + index * 8;
            lo = adjacent_nibbles(p);
            hi = adjacent_nibbles(p + 4);
            lo2 = adjacent_nibbles(p + 2);
            hi2 = adjacent_nibbles(p + 6);
            scale = w.scales[index];
        } else {
            const uint8_t *block = w.data + index / 4 * 36;
            const uint8_t *p = block + 4 + (index % 4) * 8;
            lo = load_word(p);
            lo2 = load_word(p + 4);
            hi = lo >> 4;
            hi2 = lo2 >> 4;
            scale = block[index % 4];
        }
        const auto *v = x + g * 16;
        float dot = dot_four(lo, load_word(v), load_word(v + 2), 0.f);
        dot = dot_four(lo2, load_word(v + 4), load_word(v + 6), dot);
        dot = dot_four(hi, load_word(v + 8), load_word(v + 10), dot);
        dot = dot_four(hi2, load_word(v + 12), load_word(v + 14), dot);
        const float multiplier =
            scale == 127 ? 0.f : __half2float(__ushort_as_half(uint16_t(scale << 7))) * 256.f;
        acc = fmaf(dot, multiplier, acc);
    }
#pragma unroll
    for (int d = 1; d < lanes; d *= 2)
        acc += __shfl_xor(acc, d, lanes);
    return acc * w.scale;
}

template <int fixed_cols = 0>
__device__ __forceinline__ float project(nvfp4_matrix w, int row, int cols, const uint16_t *x) {
    return w.scales ? project_layout<true, fixed_cols>(w, row, cols, x)
                    : project_layout<false, fixed_cols>(w, row, cols, x);
}

__global__ void projection(const nvfp4_matrix *bank, const int *ids, int rows, int cols, const uint16_t *x,
                           int stride, float *out) {
    const int row = blockIdx.x * 8 + threadIdx.x / lanes;
    if (row >= rows)
        return;
    const int slot = blockIdx.y;
    const float v = project(bank[ids[slot]], row, cols, x + size_t(slot) * stride);
    if (threadIdx.x % lanes == 0)
        out[size_t(slot) * rows + row] = v;
}

template <bool situ, int fixed_cols = 0>
__global__ void fused_gate(const nvfp4_matrix *gate, const nvfp4_matrix *up, const int *ids, int rows,
                           int cols, const uint16_t *x, float beta, float limit, float *out) {
    __shared__ uint32_t cache[fixed_cols ? fixed_cols / 2 : 1];
    if constexpr (fixed_cols) {
        for (int i = threadIdx.x; i < fixed_cols / 2; i += blockDim.x)
            cache[i] = load_word(x + 2 * i);
        __syncthreads();
        x = reinterpret_cast<const uint16_t *>(cache);
    }
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows)
        return;
    const bool gate_half = threadIdx.x % 32 < lanes;
    const int slot = blockIdx.y;
    const float v = project<fixed_cols>((gate_half ? gate : up)[ids[slot]], row, cols, x);
    const float u = __shfl_xor(v, lanes, 32);
    if (threadIdx.x % 32 == 0) {
        const float sigmoid = 1.f / (1.f + expf(-v));
        const float activated =
            situ ? (beta * tanhf(v / beta) * sigmoid) * (limit * tanhf(u / limit)) : (v * sigmoid) * u;
        out[size_t(slot) * rows + row] = activated;
    }
}

__global__ void weighted(const nvfp4_matrix *bank, const int *ids, int rows, int cols, int slots,
                         const uint16_t *x, int stride, const float *router, float *out) {
    constexpr int parallel_slots = 8;
    const int row = blockIdx.x;
    const int part = threadIdx.x / lanes;
    float sum = 0;
    for (int s = part; s < slots; s += parallel_slots)
        sum = fmaf(router[s], project(bank[ids[s]], row, cols, x + size_t(s) * stride), sum);
    __shared__ float partial[parallel_slots];
    if (threadIdx.x % lanes == 0)
        partial[part] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0;
        for (int i = 0; i < parallel_slots; ++i)
            total += partial[i];
        out[row] = total;
    }
}

bool shape(int rows, int cols, int slots, int stride) {
    return rows > 0 && cols > 0 && cols % 16 == 0 && slots > 0 && slots <= 65535 &&
           (stride == 0 || stride >= cols);
}
} // namespace

extern "C" int nvfp4_expert_gemv(const nvfp4_matrix *bank, const int32_t *ids, int rows, int cols,
                                 int slots, const uint16_t *x, int stride, float *out, void *stream) {
    if (!bank || !ids || !x || !out || !shape(rows, cols, slots, stride))
        return hipErrorInvalidValue;
    projection<<<dim3((unsigned(rows) + 7) / 8, slots), 128, 0, static_cast<hipStream_t>(stream)>>>(
        bank, ids, rows, cols, x, stride, out);
    return hipGetLastError();
}

extern "C" int nvfp4_gate_up(const nvfp4_matrix *gate, const nvfp4_matrix *up, const int32_t *ids, int rows,
                             int cols, int slots, const uint16_t *x, nvfp4_activation activation,
                             float beta, float limit, float *out, void *stream) {
    if (!gate || !up || !ids || !x || !out || !shape(rows, cols, slots, 0))
        return hipErrorInvalidValue;
    const dim3 grid((unsigned(rows) + 3) / 4, slots);
    if (activation == NVFP4_SITU && beta > 0 && limit > 0 && std::isfinite(beta) && std::isfinite(limit)) {
        if (cols == 2304)
            fused_gate<true, 2304><<<grid, 128, 0, static_cast<hipStream_t>(stream)>>>(
                gate, up, ids, rows, cols, x, beta, limit, out);
        else
            fused_gate<true><<<grid, 128, 0, static_cast<hipStream_t>(stream)>>>(gate, up, ids, rows, cols,
                                                                                 x, beta, limit, out);
    } else if (activation == NVFP4_SWIGLU)
        fused_gate<false><<<grid, 128, 0, static_cast<hipStream_t>(stream)>>>(gate, up, ids, rows, cols, x,
                                                                              beta, limit, out);
    else
        return hipErrorInvalidValue;
    return hipGetLastError();
}

extern "C" int nvfp4_weighted_down(const nvfp4_matrix *bank, const int32_t *ids, int rows, int cols,
                                   int slots, const uint16_t *x, int stride, const float *router,
                                   float *out, void *stream) {
    if (!bank || !ids || !x || !router || !out || !shape(rows, cols, slots, stride))
        return hipErrorInvalidValue;
    weighted<<<rows, 128, 0, static_cast<hipStream_t>(stream)>>>(bank, ids, rows, cols, slots, x, stride,
                                                                 router, out);
    return hipGetLastError();
}
