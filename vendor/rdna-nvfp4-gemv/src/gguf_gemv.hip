#include "fp16_dot.cuh"
#include "nvfp4_hip.h"

#include <cmath>
#include <cstddef>
#include <limits>

namespace {
using namespace rdna_nvfp4;
constexpr unsigned wave = 32;
constexpr unsigned rows_per_block = 4;

__device__ float half_bits(uint16_t bits) {
    return static_cast<float>(__builtin_bit_cast(_Float16, bits));
}

__device__ float fp16_scale(const uint8_t* bytes) {
    uint16_t bits;
    __builtin_memcpy(&bits, bytes, sizeof(bits));
    return half_bits(bits);
}

__device__ float dot_integers(const uint16_t* x, Word codes, int bias, float sum) {
    const HalfPair lo = {_Float16(int(codes & 255) - bias), _Float16(int((codes >> 8) & 255) - bias)};
    const HalfPair hi = {_Float16(int((codes >> 16) & 255) - bias), _Float16(int(codes >> 24) - bias)};
    sum = __builtin_amdgcn_fdot2(lo, __builtin_bit_cast(HalfPair, load_word(x)), sum, false);
    return __builtin_amdgcn_fdot2(hi, __builtin_bit_cast(HalfPair, load_word(x + 2)), sum, false);
}

struct MXFP4 {
    static constexpr int elements = 32, bytes = 17;

    __device__ static float e2m1(unsigned code) {
        constexpr Word low = 0x03020100, high = 0x0c080604;
        const unsigned magnitude = code & 7;
        const float value = ((magnitude < 4 ? low : high) >> (8 * (magnitude % 4)) & 255) * 0.5f;
        return code & 8 ? -value : value;
    }

    __device__ static float block_dot(const uint8_t* q, const uint16_t* x, uint8_t exponent) {
        float dot = 0;
        // Near the FP32 exponent limit, scaling can magnify the RDNA3 packed
        // dot's cancellation error. Use scalar FP32 FMA for those blocks.
        if (exponent >= 230) {
            for (int j = 0; j < 16; ++j) {
                dot = fmaf(e2m1(q[j] & 15), static_cast<float>(__builtin_bit_cast(_Float16, x[j])), dot);
                dot = fmaf(e2m1(q[j] >> 4), static_cast<float>(__builtin_bit_cast(_Float16, x[j + 16])), dot);
            }
            return dot;
        }
        #pragma unroll
        for (int j = 0; j < 16; j += 4) {
            const Word codes = load_word(q + j);
            dot = dot_four(codes, load_word(x + j), load_word(x + j + 2), dot);
            dot = dot_four(codes >> 4, load_word(x + 16 + j), load_word(x + 18 + j), dot);
        }
        return dot;
    }

    __device__ static float project(const uint8_t* row, const uint16_t* x, int blocks, unsigned lane) {
        float total = 0;
        for (int i = lane; i < blocks; i += wave) {
            const auto* b = row + size_t(i) * bytes;
            const auto* v = x + size_t(i) * elements;
            // GGUF uses E2M1 values and an E8M0 power-of-two scale per block.
            const uint8_t exponent = b[0];
            total += exponent == 255 ? __builtin_nanf("") :
                ldexpf(block_dot(b + 1, v, exponent), int(exponent) - 127);
        }
        return total;
    }
};

__device__ unsigned q4_scale(const uint8_t* header, unsigned group, bool minimum) {
    const unsigned base = minimum ? 4 : 0;
    if (group < 4) return header[group + base] & 63;
    return ((header[group + 4] >> (minimum ? 4 : 0)) & 15) |
           ((header[group - 4 + base] >> 6) << 4);
}

struct Q4K {
    static constexpr int elements = 256, bytes = 144;

    __device__ static float project(const uint8_t* row, const uint16_t* x, int blocks, unsigned lane) {
        const unsigned group = lane / 4;
        const unsigned index = (lane % 4) * 8;
        float total = 0;
        for (int i = 0; i < blocks; ++i) {
            const auto* b = row + size_t(i) * bytes;
            const auto* scales = b + 4;
            const unsigned scale = q4_scale(scales, group, false);
            const unsigned minimum = q4_scale(scales, group, true);
            const auto* q = b + 16 + (group / 2) * 32 + index;
            const auto* v = x + size_t(i) * elements + lane * 8;
            const unsigned shift = (group % 2) * 4;
            float dot = dot_integers(v, (load_word(q) >> shift) & 0x0f0f0f0fu, 0, 0);
            dot = dot_integers(v + 4, (load_word(q + 4) >> shift) & 0x0f0f0f0fu, 0, dot);
            float sum = dot_integers(v, 0x01010101u, 0, 0);
            sum = dot_integers(v + 4, 0x01010101u, 0, sum);
            total += (fp16_scale(b) * scale) * dot - (fp16_scale(b + 2) * minimum) * sum;
        }
        return total;
    }
};

// Q8_1 supplies 32 signed codes and two binary16 values per block.
constexpr unsigned int8_lanes = 16;
constexpr size_t q8_bytes = 36;

__device__ int dot_i8(Word w, Word x, int acc) {
    return __builtin_amdgcn_sudot4(true, __builtin_bit_cast(int, w), true, __builtin_bit_cast(int, x), acc, false);
}

template <typename Format>
__device__ float project_q8(const uint8_t* row, const uint8_t* x, int blocks, unsigned lane) {
    const unsigned group = lane / 2;
    const unsigned index = lane % 2 * 16;
    float total = 0;
    for (int i = 0; i < blocks; ++i) {
        const auto* b = row + size_t(i) * Format::bytes;
        const auto* q8 = x + (size_t(i) * 8 + group) * q8_bytes;
        const auto* v = q8 + 4 + index;
        int dot = 0;
        if constexpr (Format::bytes == Q4K::bytes) {
            const auto* q = b + 16 + group / 2 * 32 + index;
            const unsigned shift = group % 2 * 4;
            #pragma unroll
            for (int j = 0; j < 16; j += 4)
                dot = dot_i8((load_word(q + j) >> shift) & 0x0f0f0f0fu, load_word(v + j), dot);
            const int scaled = dot * int(q4_scale(b + 4, group, false));
            const float min_term = index == 0 ? fp16_scale(b + 2) * q4_scale(b + 4, group, true) * fp16_scale(q8 + 2) : 0;
            total += (fp16_scale(b) * fp16_scale(q8)) * scaled - min_term;
        } else {
            const unsigned quadrant = group % 4;
            const auto* low = b + group / 4 * 64 + quadrant % 2 * 32 + index;
            const auto* high = b + 128 + group / 4 * 32 + index;
            #pragma unroll
            for (int j = 0; j < 16; j += 4) {
                const Word lo = (load_word(low + j) >> (quadrant / 2 * 4)) & 0x0f0f0f0fu;
                const Word hi = (load_word(high + j) >> (quadrant * 2)) & 0x03030303u;
                // Subtract 32 in each byte independently before the signed dot.
                const Word codes = ((lo | (hi << 4) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                dot = dot_i8(codes, load_word(v + j), dot);
            }
            dot *= __builtin_bit_cast(int8_t, b[192 + lane]);
            total = fmaf(fp16_scale(b + 208) * fp16_scale(q8), dot, total);
        }
    }
    return total;
}

struct Q6K {
    static constexpr int elements = 256, bytes = 210;

    __device__ static float project(const uint8_t* row, const uint16_t* x, int blocks, unsigned lane) {
        const unsigned half = lane / 16;
        const unsigned quadrant = (lane / 4) % 4;
        const unsigned index = (lane % 4) * 8;
        float total = 0;
        for (int i = 0; i < blocks; ++i) {
            const auto* b = row + size_t(i) * bytes;
            const auto* low = b + half * 64 + (quadrant % 2) * 32 + index;
            const auto* high = b + 128 + half * 32 + index;
            const auto* v = x + size_t(i) * elements + lane * 8;
            float dot = 0;
            #pragma unroll
            for (int j = 0; j < 8; j += 4) {
                const Word lo = (load_word(low + j) >> (quadrant / 2 * 4)) & 0x0f0f0f0fu;
                const Word hi = (load_word(high + j) >> (quadrant * 2)) & 0x03030303u;
                dot = dot_integers(v + j, lo | (hi << 4), 32, dot);
            }
            const int scale = __builtin_bit_cast(int8_t, b[192 + lane / 2]);
            total = fmaf(fp16_scale(b + 208) * scale, dot, total);
        }
        return total;
    }
};

template<int alignment>
__device__ __forceinline__ Word q8_word(const uint8_t* bytes) {
    return load_word(__builtin_assume_aligned(bytes, alignment));
}

__device__ __forceinline__ float q4_q8_chunk(const uint8_t* b, const uint8_t* x, unsigned lane) {
    const unsigned pair = lane / 4;
    const unsigned offset = (lane % 4) * 4;
    const auto* codes = b + 16 + pair * 32 + offset;
    const Word lo = q8_word<4>(codes);
    const Word hi = q8_word<4>(codes + 16);
    // The scale and minimum for adjacent 32-element groups share header words.
    const unsigned shift = 16 * (pair % 2);
    const Word coarse_scales = q8_word<4>(b + 4) >> shift;
    const Word coarse_minima = q8_word<4>(b + 8) >> shift;
    const Word packed_fine = q8_word<4>(b + 12) >> shift;
    const Word scales = pair < 2 ? coarse_scales & 0x3f3fu
                                : ((coarse_scales >> 2) & 0x3030u) | (packed_fine & 0x0f0fu);
    const Word minima = pair < 2 ? coarse_minima & 0x3f3fu
                                : ((coarse_minima >> 2) & 0x3030u) | ((packed_fine >> 4) & 0x0f0fu);
    const Word dm = q8_word<4>(b);
    float weighted = 0.f;
    float minimum = 0.f;
#pragma unroll
    for (unsigned nibble = 0; nibble < 2; ++nibble) {
        const unsigned group = 2 * pair + nibble;
        const auto* block = x + group * q8_bytes;
        const Word x0 = q8_word<4>(block + 4 + offset);
        const Word x1 = q8_word<4>(block + 20 + offset);
        const int dot = dot_i8((hi >> (4 * nibble)) & 0x0f0f0f0fu, x1,
                              dot_i8((lo >> (4 * nibble)) & 0x0f0f0f0fu, x0, 0));
        const int sum = dot_i8(0x01010101u, x1, dot_i8(0x01010101u, x0, 0));
        const float scale = half_bits(uint16_t(q8_word<4>(block)));
        weighted = fmaf(scale, float(dot * int((scales >> (8 * nibble)) & 63)), weighted);
        minimum = fmaf(scale, float(sum * int((minima >> (8 * nibble)) & 63)), minimum);
    }
    return half_bits(uint16_t(dm)) * weighted - half_bits(uint16_t(dm >> 16)) * minimum;
}

__device__ __forceinline__ float q6_q8_chunk(const uint8_t* b, const uint8_t* x, unsigned lane) {
    const unsigned half = lane / 8;
    const unsigned quadrant = lane / 4 % 2;
    const unsigned offset = (lane % 4) * 8;
    const uint8_t* ql = b + lane * 8;
    const uint8_t* qh = b + 128 + half * 32 + offset;
    const Word lo0 = q8_word<2>(ql), lo1 = q8_word<2>(ql + 4);
    const Word hi0 = q8_word<2>(qh) >> (2 * quadrant), hi1 = q8_word<2>(qh + 4) >> (2 * quadrant);
    constexpr Word nibble_mask = 0x0f0f0f0fu, high_mask = 0x03030303u;
    float weighted = 0.f;
#pragma unroll
    for (unsigned nibble = 0; nibble < 2; ++nibble) {
        const unsigned group = 4 * half + quadrant + nibble * 2;
        const auto* block = x + group * q8_bytes;
        const Word x0 = q8_word<4>(block + 4 + offset), x1 = q8_word<4>(block + 8 + offset);
        const Word q0 = ((lo0 >> (4 * nibble)) & nibble_mask) | (((hi0 >> (4 * nibble)) & high_mask) << 4);
        const Word q1 = ((lo1 >> (4 * nibble)) & nibble_mask) | (((hi1 >> (4 * nibble)) & high_mask) << 4);
        const Word v0 = ((q0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        const Word v1 = ((q1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        const int dot = dot_i8(v1, x1, dot_i8(v0, x0, 0));
        const int scale = __builtin_bit_cast(int8_t, b[192 + group * 2 + (lane % 4) / 2]);
        weighted = fmaf(fp16_scale(block), float(dot * scale), weighted);
    }
    return fp16_scale(b + 208) * weighted;
}

template<typename Format>
__global__ void gemv_q8_packed(const uint8_t* __restrict__ weights, size_t stride, unsigned rows, int blocks,
                              const uint8_t* __restrict__ x, float* __restrict__ out) {
    const unsigned row = blockIdx.x * rows_per_block + threadIdx.x / wave;
    if (row >= rows) return;
    const unsigned lane = threadIdx.x % wave;
    const unsigned group = lane / 16;
    const unsigned k_lane = lane % 16;
    const auto* w = weights + size_t(row) * stride;
    float first = 0.f;
    if constexpr (Format::bytes == Q4K::bytes) {
        // Each lane loads one pair of packed weight nibbles for two Q8 blocks.
        for (int k = group; k < blocks; k += 2)
            first += q4_q8_chunk(w + size_t(k) * Format::bytes, x + size_t(k) * 8 * q8_bytes, k_lane);
    } else {
        // Keep both K partials in registers and combine them before the wave reduction.
        float second = 0.f;
        for (int k = group; k < blocks; k += 4) {
            first += q6_q8_chunk(w + size_t(k) * Format::bytes, x + size_t(k) * 8 * q8_bytes, k_lane);
            if (k + 2 < blocks)
                second += q6_q8_chunk(w + size_t(k + 2) * Format::bytes, x + size_t(k + 2) * 8 * q8_bytes, k_lane);
        }
        first += second;
    }
#pragma unroll
    for (unsigned d = wave / 2; d; d /= 2)
        first += __shfl_xor(first, d, wave);
    if (lane == 0)
        out[row] = first;
}

__global__ void gemv_q6_q8_two_waves(const uint8_t* __restrict__ weights, size_t stride, unsigned rows,
    int blocks, const uint8_t* __restrict__ x, float* __restrict__ out) {
    constexpr unsigned row_tile = rows_per_block / 2;
    __shared__ float high[row_tile][wave];
    const unsigned wave_id = threadIdx.x / wave;
    const unsigned row_in_tile = wave_id / 2;
    const unsigned row = blockIdx.x * row_tile + row_in_tile;
    const unsigned lane = threadIdx.x % wave;
    const bool second = wave_id % 2;
    float sum = 0.f;
    if (row < rows) {
        const auto* w = weights + size_t(row) * stride;
        for (int k = 2 * unsigned(second) + lane / 16; k < blocks; k += 4)
            sum += q6_q8_chunk(w + size_t(k) * Q6K::bytes, x + size_t(k) * 8 * q8_bytes, lane % 16);
    }
    if (second) high[row_in_tile][lane] = sum;
    __syncthreads();
    if (second || row >= rows) return;
    sum += high[row_in_tile][lane];
#pragma unroll
    for (unsigned d = wave / 2; d; d /= 2)
        sum += __shfl_xor(sum, d, wave);
    if (lane == 0)
        out[row] = sum;
}

template <typename Format, bool int8 = false>
__global__ void gemv(const uint8_t* weights, size_t row_stride, unsigned rows, int blocks,
                     const void* x, float* out) {
    constexpr unsigned lanes = int8 ? int8_lanes : wave;
    constexpr unsigned tile = rows_per_block * wave / lanes;
    const unsigned row = blockIdx.x * tile + threadIdx.x / lanes;
    const unsigned lane = threadIdx.x % lanes;
    if (row >= rows) return;
    const auto* ptr = weights + size_t(row) * row_stride;
    float sum;
    if constexpr (int8) sum = project_q8<Format>(ptr, static_cast<const uint8_t*>(x), blocks, lane);
    else sum = Format::project(ptr, static_cast<const uint16_t*>(x), blocks, lane);
    #pragma unroll
    for (unsigned d = lanes / 2; d; d /= 2) sum += __shfl_xor(sum, d, lanes);
    if (lane == 0) out[row] = sum;
}

template <typename Format, bool int8 = false>
int launch(const uint8_t* weights, size_t row_stride, int rows, int cols,
           const void* x, float* out, hipStream_t stream) {
    if (cols % Format::elements != 0) return hipErrorInvalidValue;
    const int blocks = cols / Format::elements;
    const size_t row_bytes = size_t(blocks) * Format::bytes;
    if (row_stride == 0) row_stride = row_bytes;
    if (row_stride < row_bytes ||
        size_t(rows - 1) > (std::numeric_limits<size_t>::max() - row_bytes) / row_stride)
        return hipErrorInvalidValue;
    if constexpr (int8) {
        constexpr size_t alignment = Format::bytes == Q4K::bytes ? 4 : 2;
        if ((reinterpret_cast<uintptr_t>(weights) | row_stride) % alignment == 0 &&
            reinterpret_cast<uintptr_t>(x) % 4 == 0) {
            if constexpr (Format::bytes == Q6K::bytes) {
                if (rows >= 4096) {
                    constexpr unsigned tile = rows_per_block / 2;
                    gemv_q6_q8_two_waves<<<(unsigned(rows) + tile - 1) / tile,
                        wave * rows_per_block, 0, stream>>>(weights, row_stride, rows, blocks,
                        static_cast<const uint8_t*>(x), out);
                    return hipGetLastError();
                }
            }
            gemv_q8_packed<Format><<<(unsigned(rows) + rows_per_block - 1) / rows_per_block,
                wave * rows_per_block, 0, stream>>>(weights, row_stride, rows, blocks,
                static_cast<const uint8_t*>(x), out);
            return hipGetLastError();
        }
    }
    constexpr unsigned tile = int8 ? rows_per_block * 2 : rows_per_block;
    gemv<Format, int8><<<(unsigned(rows) + tile - 1) / tile, wave * rows_per_block, 0, stream>>>(
        weights, row_stride, rows, blocks, x, out);
    return hipGetLastError();
}

__global__ void mxfp4_experts(const uint8_t* weights, const int32_t* ids, int experts, int rows, int blocks,
                              const uint16_t* x, int input_stride, float* out) {
    const unsigned row = blockIdx.x * rows_per_block + threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    if (row >= unsigned(rows)) return;
    const unsigned slot = blockIdx.y;
    const int expert = ids[slot];
    float sum = 0;
    if (expert >= 0 && expert < experts) {
        const size_t index = size_t(expert) * rows + row;
        sum = MXFP4::project(weights + index * blocks * MXFP4::bytes, x + size_t(slot) * input_stride, blocks, lane);
        #pragma unroll
        for (unsigned d = wave / 2; d; d /= 2) sum += __shfl_xor(sum, d, wave);
    }
    if (lane == 0) out[size_t(slot) * rows + row] = sum;
}
} // namespace

extern "C" int rdna_gguf_gemv(rdna_gguf_quant format, const uint8_t* weights, size_t row_stride,
                              int rows, int cols, const uint16_t* x, float* out, void* stream) {
    if (!weights || !x || !out || rows <= 0 || cols <= 0 ||
        reinterpret_cast<uintptr_t>(x) % alignof(uint16_t) || reinterpret_cast<uintptr_t>(out) % alignof(float))
        return hipErrorInvalidValue;
    const auto st = static_cast<hipStream_t>(stream);
    switch (format) {
        case RDNA_GGUF_MXFP4: return launch<MXFP4>(weights, row_stride, rows, cols, x, out, st);
        case RDNA_GGUF_Q4_K: return launch<Q4K>(weights, row_stride, rows, cols, x, out, st);
        case RDNA_GGUF_Q6_K: return launch<Q6K>(weights, row_stride, rows, cols, x, out, st);
        default: return hipErrorInvalidValue;
    }
}

extern "C" int rdna_gguf_gemv_q8_1(rdna_gguf_quant format, const uint8_t* weights, size_t row_stride,
                                    int rows, int cols, const void* x, float* out, void* stream) {
    if (!weights || !x || !out || rows <= 0 || cols <= 0 || reinterpret_cast<uintptr_t>(out) % alignof(float))
        return hipErrorInvalidValue;
    const auto st = static_cast<hipStream_t>(stream);
    switch (format) {
        case RDNA_GGUF_Q4_K: return launch<Q4K, true>(weights, row_stride, rows, cols, x, out, st);
        case RDNA_GGUF_Q6_K: return launch<Q6K, true>(weights, row_stride, rows, cols, x, out, st);
        default: return hipErrorInvalidValue;
    }
}

extern "C" int rdna_mxfp4_expert_gemv(const uint8_t* weights, const int32_t* ids, int experts, int rows, int cols,
                                       int slots, const uint16_t* x, int input_stride, float* out, void* stream) {
    if (!weights || !ids || !x || !out || rows <= 0 || cols <= 0 || cols % MXFP4::elements || experts <= 0 ||
        slots <= 0 || slots > 65535 || (input_stride != 0 && input_stride < cols) ||
        reinterpret_cast<uintptr_t>(x) % alignof(uint16_t) || reinterpret_cast<uintptr_t>(out) % alignof(float) ||
        reinterpret_cast<uintptr_t>(ids) % alignof(int32_t))
        return hipErrorInvalidValue;
    const int blocks = cols / MXFP4::elements;
    if (size_t(experts) > std::numeric_limits<size_t>::max() / rows / blocks / MXFP4::bytes)
        return hipErrorInvalidValue;
    const dim3 grid((unsigned(rows) + rows_per_block - 1) / rows_per_block, slots);
    mxfp4_experts<<<grid, wave * rows_per_block, 0, static_cast<hipStream_t>(stream)>>>(
        weights, ids, experts, rows, blocks, x, input_stride, out);
    return hipGetLastError();
}
