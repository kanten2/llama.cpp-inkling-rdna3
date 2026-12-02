#pragma once

#include "nvfp4_grouped_down.cuh"
#include "nvfp4_int8_dot.cuh"

namespace rdna_grouped_down_q8 {
using namespace rdna_grouped_down;
inline constexpr int wide_tokens = NVFP4_GROUPED_DOWN_Q8_1_MAX_TOKENS;
using WideRoutes = RouteTable<wide_tokens>;

template<int size>
static __device__ __forceinline__ void accumulate_pair(const Nvfp4Block *weights, const Q8Block *const (&input)[size],
                                                       int first_sub, float (&partials)[size]) {
    using namespace rdna_nvfp4;
    const Nvfp4Block &block = weights[first_sub / 4];
    float pair[size]{};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int sub = first_sub + half;
        const auto *codes = block.codes + (sub % 4) * 8;
        const Word lo0 = load_word(codes);
        const Word lo1 = load_word(codes + 4);
        const Word w[] = {expand_int8(lo0), expand_int8(lo1), expand_int8(lo0 >> 4), expand_int8(lo1 >> 4)};
        const unsigned scale = block.scales[sub % 4];
        const float d = scale == 127 ? 0.f : __half2float(__ushort_as_half(uint16_t((scale & 127) << 7))) * 128.f;
#pragma unroll
        for (int i = 0; i < size; ++i) {
            const Q8Block &q = input[i][first_sub / 2];
            const auto *x = q.codes + half * 16;
            int sum = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sum = dot4(w[j], load_word(x + j * 4), sum);
            }
            const float dx = __half2float(__ushort_as_half(q.scale_bits));
            pair[i] += (d * dx) * float(sum);
        }
    }
#pragma unroll
    for (int i = 0; i < size; ++i) {
        partials[i] += pair[i];
    }
}

template<int size, int capacity>
static __device__ __forceinline__ void project(const RouteGroup<capacity> &group, const Nvfp4Block *packed, float gain,
    const Q8Block *input, int q8_stride, float *out, int row) {
    const int lane = threadIdx.x % lanes;
    const auto *weights = packed + (size_t(group.expert) * rows + row) * (columns / 64);
    const Q8Block *vectors[size];
#pragma unroll
    for (int i = 0; i < size; ++i) {
        vectors[i] = input + size_t(group.slots[i]) * q8_stride;
    }

    // Preserve the stock wave32 partial sums, with two virtual lanes per
    // physical lane and the same descending reduction order.
    float low[size]{};
    float high[size]{};
    accumulate_pair(weights, vectors, 2 * lane, low);
    accumulate_pair(weights, vectors, 2 * (lane + 16), high);
    if (2 * (lane + 32) < columns / 16) {
        accumulate_pair(weights, vectors, 2 * (lane + 32), low);
    }
#pragma unroll
    for (int i = 0; i < size; ++i) {
        float value = low[i] + high[i];
#pragma unroll
        for (int delta = lanes / 2; delta > 0; delta >>= 1) {
            value += __shfl_xor(value, delta, lanes);
        }
        if (lane == 0) {
            out[size_t(group.slots[i]) * rows + row] = value * gain;
        }
    }
}

template<int capacity>
static __global__ void multiply(const Nvfp4Block *packed, const float *scales, const Q8Block *input,
                                int q8_stride, const RouteTable<capacity> *routes, float *out) {
    const int index = blockIdx.x;
    if (index >= routes->group_count) {
        return;
    }
    const auto &group = routes->groups[index];
    const int row = blockIdx.y * (threads / lanes) + threadIdx.x / lanes;
    if (group.expert < 0) {
        if (threadIdx.x % lanes == 0) {
            out[size_t(group.slots[0]) * rows + row] = 0.f;
        }
        return;
    }
    const float gain = scales ? scales[group.expert] : 1.f;
    switch (group.count) {
        case 1: project<1>(group, packed, gain, input, q8_stride, out, row); return;
        case 2: project<2>(group, packed, gain, input, q8_stride, out, row); return;
        case 3: project<3>(group, packed, gain, input, q8_stride, out, row); return;
        case 4: project<4>(group, packed, gain, input, q8_stride, out, row); return;
    }
    if constexpr (capacity == wide_tokens) {
        switch (group.count) {
            case 5: project<5>(group, packed, gain, input, q8_stride, out, row); break;
            case 6: project<6>(group, packed, gain, input, q8_stride, out, row); break;
            case 7: project<7>(group, packed, gain, input, q8_stride, out, row); break;
            case 8: project<8>(group, packed, gain, input, q8_stride, out, row); break;
        }
    }
}

template<int capacity>
static inline hipError_t launch(const Nvfp4Block *packed, const float *scales, const int32_t *ids,
    int id_stride, const Q8Block *input, int q8_stride, float *out, int tokens, RouteTable<capacity> *routes, hipStream_t stream,
    int expert_count = experts) {
    if (!packed || !ids || id_stride < top_k || !input || q8_stride < columns / 32 ||
        !out || !routes || tokens < NVFP4_GROUPED_DOWN_MIN_TOKENS || tokens > capacity) {
        return hipErrorInvalidValue;
    }
    if constexpr (capacity == wide_tokens) {
        prepare<0, false, true, true, true, capacity><<<1, top_k * capacity, 0, stream>>>(
            ids, id_stride, nullptr, tokens, nullptr, routes, expert_count, top_k);
    } else {
        prepare<0, false, true, true><<<1, threads, 0, stream>>>(
            ids, id_stride, nullptr, tokens, nullptr, routes, expert_count);
    }
    const auto status = hipGetLastError();
    if (status != hipSuccess) {
        return status;
    }
    multiply<capacity><<<dim3(tokens * top_k, rows / (threads / lanes)), threads, 0, stream>>>(
        packed, scales, input, q8_stride, routes, out);
    return hipGetLastError();
}
} // namespace rdna_grouped_down_q8
