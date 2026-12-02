#include "nvfp4_gemv.hpp"
#include "fp16_dot.cuh"
#ifdef NVFP4_BUILD_SHARED
#include "nvfp4_hip.h"
#include "gate_up_sf4.cuh"
#include <cmath>
#endif
#include <hip/hip_fp16.h>
#include <type_traits>

namespace rdna_nvfp4 {
namespace {
// Convert four E2M1 nibbles in separate bytes to signed, doubled integer values.
__device__ inline Word unpack(Word nibbles) {
    const Word code = nibbles & 0x0f0f0f0fu;
    // One permute selects table bytes 0..7, the other returns 00/ff padding.
    // Each table byte is the desired signed value XOR the opposite table's
    // padding for that selector (8..11 sign-extend, 12 is zero, 13..15 are ff).
    const Word low = __builtin_amdgcn_perm(0xf3f7f904u, 0x030201ffu, code);
    const Word high = __builtin_amdgcn_perm(0x0b0705fcu, 0x0201ff00u, code ^ 0x08080808u);
    return low ^ high;
}

template<int Control>
__device__ inline float permute_lane(float x) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), Control, 15, 15, false));
}

template<int Lanes>
__device__ inline float reduce_row(float x) {
    // DPP quad swaps and row mirrors combine disjoint groups of 2, 4, 8 and 16.
    x += permute_lane<0xb1>(x);
    x += permute_lane<0x4e>(x);
    if constexpr (Lanes >= 8) x += permute_lane<0x141>(x);
    if constexpr (Lanes >= 16) x += permute_lane<0x140>(x);
    if constexpr (Lanes == 32) x += __shfl_xor(x, 16, 32);
    return x;
}

template<int Batch, int Groups, int Lanes, int Threads, bool Grouped = false>
__global__ __launch_bounds__(Threads) void fused_gemv(
    const Nvfp4Block* __restrict__ weights, const Q8Block* __restrict__ inputs,
    float* __restrict__ output, int rows, int cols, float expert_scale,
    const ExpertWeights* bank = nullptr, const int* ids = nullptr) {
    if constexpr (Grouped) {
        const unsigned slot = blockIdx.y;
        const ExpertWeights expert = bank[ids[slot]];
        weights = expert.blocks;
        expert_scale = expert.scale;
        inputs += slot * (cols / 32);
        output += slot * rows;
    }
    const int lane = threadIdx.x % Lanes;
    const unsigned row = blockIdx.x * (Threads / Lanes) + threadIdx.x / Lanes;
    if (row >= unsigned(rows)) return;
    const int groups = Groups ? Groups : cols / 16;
    const auto* w = weights + size_t(row) * (groups / 4);
    float acc[Batch]{};
    #pragma unroll (Groups ? (Groups + Lanes - 1) / Lanes : 1)
    for (int tile = 0; tile < (groups + Lanes - 1) / Lanes; ++tile) {
        const int g = tile * Lanes + lane;
        if constexpr (Groups == 0 || Groups % Lanes != 0) {
            if (g >= groups) break;
        }
        const Nvfp4Block& block = w[g / 4];
        const auto* codes = block.codes + 8 * (g % 4);
        const Word a = load_word(codes), b = load_word(codes + 4);
        const Word w0 = unpack(a), w1 = unpack(b), w2 = unpack(a >> 4), w3 = unpack(b >> 4);
        // The binary16 exponent bias scales all finite UE4M3 values by 1/256.
        const float scale = __half2float(__ushort_as_half(unsigned(block.scales[g % 4]) << 7));
        #pragma unroll
        for (int col = 0; col < Batch; ++col) {
            const auto& x = inputs[size_t(col) * (groups / 2) + g / 2];
            const auto* v = x.codes + 16 * (g % 2);
            int dot = __builtin_amdgcn_sudot4(true, w0, true, load_word(v), 0, false);
            dot = __builtin_amdgcn_sudot4(true, w1, true, load_word(v + 4), dot, false);
            dot = __builtin_amdgcn_sudot4(true, w2, true, load_word(v + 8), dot, false);
            dot = __builtin_amdgcn_sudot4(true, w3, true, load_word(v + 12), dot, false);
            acc[col] += float(dot) * (scale * __half2float(__ushort_as_half(x.scale_bits)));
        }
    }
    #pragma unroll
    for (int col = 0; col < Batch; ++col) {
        const float sum = reduce_row<Lanes>(acc[col]);
        // Combined correction for the scale bias and the doubled E2M1 table.
        if (lane == 0) output[size_t(col) * rows + row] = (sum * 128.0f) * expert_scale;
    }
}

constexpr int down_rows = 2304, down_cols = 1152, down_slots = 8;
template<int Lanes, int Threads, class Expert>
__global__ __launch_bounds__(Threads) void grouped_fp16_kernel(
    const Expert* bank, const int* ids, const std::uint16_t* __restrict__ inputs,
    float* __restrict__ output) {
    constexpr int rows_per_block = Threads / Lanes;
    constexpr int chunks = down_cols / 8;
    static_assert(down_rows % rows_per_block == 0);
    const int slot = blockIdx.y, lane = threadIdx.x % Lanes;
    const int row = blockIdx.x * rows_per_block + threadIdx.x / Lanes;
    const Expert expert = bank[ids[slot]];
    const auto* x = inputs + slot * down_cols;
    float acc = 0;
    #pragma unroll
    for (int chunk = lane; chunk < chunks; chunk += Lanes) {
        Word low, high;
        unsigned scale_code;
        if constexpr (!std::is_same_v<Expert, ExpertWeights>) {
            const int group = row * (down_cols / 16) + chunk / 2;
            const auto* codes = expert.codes + group * 8 + (chunk % 2) * 2;
            low = adjacent_nibbles(codes);
            high = adjacent_nibbles(codes + 4);
            scale_code = expert.codes[down_rows * (down_cols / 2) + group];
        } else {
            const auto& block = expert.blocks[row * (down_cols / 64) + chunk / 8];
            const Word codes = load_word(block.codes + (chunk % 8) * 4);
            low = codes;
            high = codes >> 4;
            scale_code = block.scales[(chunk / 2) % 4];
        }
        const auto* values = x + (chunk / 2) * 16 + (chunk % 2) * 4;
        float dot = dot_four(low, load_word(values), load_word(values + 2), 0);
        dot = dot_four(high, load_word(values + 8), load_word(values + 10), dot);
        const unsigned bits = scale_code << 7;
        const float scale = __half2float(__ushort_as_half(bits)) * 256.0f;
        acc = fmaf(dot, scale, acc);
    }
    const float sum = reduce_row<Lanes>(acc);
    if (lane == 0) output[slot * down_rows + row] = sum * expert.scale;
}

template<int Batch, int Groups, int Lanes, int Threads = 64>
void dispatch(const Nvfp4Block* w, const Q8Block* x, float* y, int rows, int cols, float scale,
              hipStream_t stream) {
    constexpr unsigned rows_per_block = Threads / Lanes;
    const unsigned blocks = (unsigned(rows) + rows_per_block - 1) / rows_per_block;
    fused_gemv<Batch, Groups, Lanes, Threads><<<blocks, Threads, 0, stream>>>(w, x, y, rows, cols, scale);
}

template<int Batch>
void select_shape(const Nvfp4Block* w, const Q8Block* x, float* y, int rows, int cols, float scale,
                  hipStream_t stream) {
    if (cols == 2560) dispatch<Batch, 160, 32>(w, x, y, rows, cols, scale, stream);
    else if (cols == 640) dispatch<Batch, 40, 8, 256>(w, x, y, rows, cols, scale, stream);
    else dispatch<Batch, 0, 32>(w, x, y, rows, cols, scale, stream);
}
} // namespace

template<class Expert>
static hipError_t launch_down8_fp16(const Expert* bank, const int* ids, const std::uint16_t* inputs,
                                    float* output, hipStream_t stream) {
    if (!bank || !ids || !inputs || !output) return hipErrorInvalidValue;
    constexpr int lanes = 16, threads = 128;
    grouped_fp16_kernel<lanes, threads><<<dim3(down_rows / (threads / lanes), down_slots), threads, 0, stream>>>(
        bank, ids, inputs, output);
    return hipGetLastError();
}

hipError_t down8_fp16(const ExpertWeights* bank, const int* ids, const std::uint16_t* inputs,
                      float* output, hipStream_t stream) {
    return launch_down8_fp16(bank, ids, inputs, output, stream);
}

hipError_t down8_sf4_fp16(const Sf4ExpertWeights* bank, const int* ids, const std::uint16_t* inputs,
                          float* output, hipStream_t stream) {
    return launch_down8_fp16(bank, ids, inputs, output, stream);
}

hipError_t down8_q8(const ExpertWeights* bank, const int* ids, const Q8Block* inputs,
                    float* output, hipStream_t stream) {
    if (!bank || !ids || !inputs || !output) return hipErrorInvalidValue;
    fused_gemv<1, 0, 32, 64, true><<<dim3(down_rows / 2, down_slots), 64, 0, stream>>>(
        nullptr, inputs, output, down_rows, down_cols, 0, bank, ids);
    return hipGetLastError();
}

hipError_t gemv(const Nvfp4Block* weights, const Q8Block* inputs, float* output,
                int rows, int cols, int batch, float scale, hipStream_t stream) {
    if (!weights || !inputs || !output || rows <= 0 || cols <= 0 || cols % 64 != 0)
        return hipErrorInvalidValue;
    switch (batch) {
        case 1: select_shape<1>(weights, inputs, output, rows, cols, scale, stream); break;
        case 2: select_shape<2>(weights, inputs, output, rows, cols, scale, stream); break;
        case 4: select_shape<4>(weights, inputs, output, rows, cols, scale, stream); break;
        case 8: select_shape<8>(weights, inputs, output, rows, cols, scale, stream); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
} // namespace rdna_nvfp4

#ifdef NVFP4_BUILD_SHARED
extern "C" uint32_t nvfp4_abi_version(void) { return 1; }

extern "C" int nvfp4_gate_up8_sf4_fp16(const nvfp4_gate_expert* bank, const int32_t* ids,
        const uint16_t* input, uint16_t* output, float beta, float limit, void* stream) {
    if (!bank || !ids || !input || !output || !(beta > 0) || !(limit > 0) ||
        !std::isfinite(beta) || !std::isfinite(limit)) return hipErrorInvalidValue;
    rdna_nvfp4::gate_up_sf4_situ<16><<<dim3(144,8),256,0,static_cast<hipStream_t>(stream)>>>(
        bank, ids, reinterpret_cast<const _Float16*>(input), reinterpret_cast<_Float16*>(output), beta, limit);
    return hipGetLastError();
}

extern "C" int nvfp4_down8_sf4_fp16(const nvfp4_down_expert* bank, const int32_t* ids,
        const uint16_t* input, float* output, void* stream) {
    return rdna_nvfp4::launch_down8_fp16(bank, ids, input, output, static_cast<hipStream_t>(stream));
}
#endif
