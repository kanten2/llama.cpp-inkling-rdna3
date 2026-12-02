#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

namespace rdna_nvfp4 {

enum class GateOutput { situ, sum_for_timing };

// The magnitude of each E2M1 value fits in the high byte of its FP16 encoding.
// Byte selector zero also supplies the zero low byte of each FP16 result.
__device__ __forceinline__ std::uint32_t register_fp4_pair(unsigned byte) {
    const unsigned selectors = ((byte & 7u) << 8) | ((byte & 0x70u) << 20);
    const unsigned magnitudes = __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u, selectors);
    const unsigned signs = ((byte & 8u) << 12) | ((byte & 0x80u) << 24);
    return magnitudes | signs;
}

// Batch 1, eight routed experts, 2304 input features, 1152 FP16 SITU outputs.
// Descriptor::body points to a 16-byte SF4 header (gate/up scale = f32[0]/f32[1]),
// interleaved gate/up rows of adjacent FP4 pairs, then one E4M3 scale per 16 values.
// The caller selects layers with resident SF4 gate/up AND down and no post-SITU rescaling.
template<int Lanes, bool RegisterDecode = (Lanes == 16), GateOutput Output = GateOutput::situ,
         bool Prefetch = (Lanes == 16 && RegisterDecode && Output == GateOutput::situ), class Descriptor>
__global__ __launch_bounds__(256) void gate_up_sf4_situ(
        const Descriptor* experts, const int* selected, const _Float16* input,
        _Float16* output, float beta, float limit) {
    static_assert(Lanes == 8 || Lanes == 16 || Lanes == 32);
    constexpr int width = 2304, hidden = 1152, groups = width / 16, threads = 256;
    using Pair = _Float16 __attribute__((ext_vector_type(2)));
    const int tid = threadIdx.x, lane = tid % Lanes, slot = blockIdx.y;
    const int row = blockIdx.x * (threads / Lanes) + tid / Lanes;
    const auto* body = experts[selected[slot]].body;
    const auto* header = reinterpret_cast<const float*>(body);
    const float outer = header[0] / header[1];
    const auto* codes = reinterpret_cast<const uint2*>(body + 16) + row * groups;
    const auto* scales = body + 16 + 2 * hidden * (width / 2) + row * groups;

    __shared__ uint4 x[width / 8];
    __shared__ Pair pairs[256];
    __shared__ float block_scales[256];
    for (int j = tid; j < width / 8; j += threads)
        x[j] = reinterpret_cast<const uint4*>(input)[j];
    if constexpr (!RegisterDecode) {
        constexpr std::uint16_t magnitude[] = {0, 0x3800, 0x3c00, 0x3e00, 0x4000, 0x4200, 0x4400, 0x4600};
        const std::uint16_t lo = magnitude[tid & 7] | ((tid & 8) << 12);
        const std::uint16_t hi = magnitude[(tid >> 4) & 7] | ((tid & 128) << 8);
        pairs[tid] = __builtin_bit_cast(Pair, std::uint32_t(lo) | (std::uint32_t(hi) << 16));
    }
    const unsigned mag = tid & 127u;
    const auto bits = static_cast<std::uint16_t>((mag << 7) | ((tid & 128) << 8));
    block_scales[tid] = mag == 127 ? 0.0f : float(__builtin_bit_cast(_Float16, bits)) * 256.0f;
    __syncthreads();

    float acc = 0;
    // The 8-lane case fetches two adjacent 16-value scale groups per lane.
    constexpr int batch = Lanes == 8 ? 2 : 1;
    static_assert(!Prefetch || (Lanes == 16 && RegisterDecode));
    uint2 ahead;
    unsigned ahead_scale;
    if constexpr (Prefetch) {
        ahead = codes[lane];
        ahead_scale = scales[lane];
    }
    for (int first = lane * batch; first < groups; first += Lanes * batch) {
        uint4 wide;
        if constexpr (batch == 2) wide = reinterpret_cast<const uint4*>(codes)[first / 2];
        #pragma unroll
        for (int part = 0; part < batch; ++part) {
            const int g = first + part;
            uint2 packed;
            unsigned scale;
            if constexpr (Prefetch) {
                packed = ahead;
                scale = ahead_scale;
                if (g + Lanes < groups) {
                    ahead = codes[g + Lanes];
                    ahead_scale = scales[g + Lanes];
                }
            } else if constexpr (batch == 2)
                packed = part == 0 ? make_uint2(wide.x, wide.y) : make_uint2(wide.z, wide.w);
            else
                packed = codes[g];
            if constexpr (!Prefetch) scale = scales[g];
            const uint4 a = x[2 * g], b = x[2 * g + 1];
            const std::uint32_t values[] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            float dot = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const unsigned byte = ((i < 4 ? packed.x : packed.y) >> (8 * (i % 4))) & 255;
                Pair weight;
                if constexpr (RegisterDecode)
                    weight = __builtin_bit_cast(Pair, register_fp4_pair(byte));
                else
                    weight = pairs[byte];
                dot = __builtin_amdgcn_fdot2(weight, __builtin_bit_cast(Pair, values[i]), dot, false);
            }
            acc = fmaf(dot, block_scales[scale] * outer, acc);
        }
    }
    #pragma unroll
    for (int d = 1; d < Lanes; d *= 2) acc += __shfl_xor(acc, d, Lanes);

    float up;
    if constexpr (Lanes <= 16) {
        // One wave owns both halves of the same output.
        up = __shfl_xor(acc, Lanes, 32);
    } else {
        __shared__ float up_by_pair[threads / 64];
        if ((row & 1) && lane == 0) up_by_pair[tid / 64] = acc;
        __syncthreads();
        up = up_by_pair[tid / 64];
    }
    if ((row & 1) == 0 && lane == 0) {
        if constexpr (Output == GateOutput::sum_for_timing) {
            output[slot * hidden + row / 2] = _Float16(acc + up);
        } else {
            const float sigmoid = 1.0f / (1.0f + __expf(-acc));
            const float gate = beta * tanhf(acc / beta) * sigmoid;
            output[slot * hidden + row / 2] = _Float16(gate * (limit * tanhf(up / limit)));
        }
    }
}

} // namespace rdna_nvfp4
