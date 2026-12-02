#pragma once

#include "fp16_dot.cuh"
#include "nvfp4_hip.h"
#include "quant_blocks.hpp"
#include <hip/hip_fp16.h>

namespace rdna_grouped_down {
inline constexpr int columns = NVFP4_GROUPED_DOWN_COLUMNS;
inline constexpr int rows = NVFP4_GROUPED_DOWN_ROWS;
inline constexpr int experts = 128;
inline constexpr int top_k = NVFP4_GROUPED_DOWN_TOP_K;
inline constexpr int max_tokens = NVFP4_GROUPED_DOWN_MAX_TOKENS;
inline constexpr int max_slots = top_k * max_tokens;
inline constexpr int lanes = 16;
inline constexpr int threads = 128;

template<int capacity>
struct RouteGroup {
    int expert;
    int count;
    int slots[capacity];
};

template<int capacity>
struct RouteTable {
    int group_count;
    RouteGroup<capacity> groups[top_k * capacity];
};

using Group = RouteGroup<max_tokens>;
using Routes = RouteTable<max_tokens>;

struct Workspace {
    uint16_t activations[max_slots][columns];
    Routes routes;
};

// Compact the router's token-major assignments on the GPU. Each leader stores
// the original output slots so projection needs no scatter launch.
template<int width, bool broadcast, bool make_routes, bool check_ids = false, bool variable_top_k = false,
         int capacity = max_tokens>
static __global__ void prepare(const int32_t *ids, int id_stride, const float *input, int tokens,
                               uint16_t *activations, RouteTable<capacity> *routes, int expert_count = 0,
                               int selected = top_k) {
    static_assert(capacity == max_tokens || (width == 0 && check_ids && variable_top_k && capacity == 8));
    constexpr int routing_slots = top_k * capacity;
    const int slots = variable_top_k ? selected : top_k;
    const int size = tokens * slots;
    __shared__ int32_t assignments[routing_slots];
    __shared__ int first_wave_count;
    if constexpr (make_routes) {
        if (blockIdx.x == 0) {
            const int slot = threadIdx.x;
            if (slot < routing_slots) {
                int id = slot < size ? ids[size_t(slot / slots) * id_stride + slot % slots] : -1;
                if constexpr (check_ids)
                    id = id >= 0 && id < expert_count ? id : -1;
                assignments[slot] = id;
            }
            __syncthreads();
        }
        if (blockIdx.x == 0 && threadIdx.x < routing_slots) {
            const int slot = threadIdx.x;
            const bool active = slot < size;
            RouteGroup<capacity> group{assignments[slot], 0, {}};
            bool leader = active;
            if constexpr (check_ids) {
                // Split repeated selections into groups that fit the projection.
                // Each invalid slot owns a separate zero-output group.
                if (active && group.expert >= 0) {
                    int earlier_matches = 0;
                    for (int i = 0; i < slot; ++i)
                        earlier_matches += assignments[i] == group.expert;
                    leader = earlier_matches % capacity == 0;
                }
            } else if (active) {
                for (int i = 0; i < slot; ++i)
                    leader &= assignments[i] != group.expert;
            }
            const auto leaders = __ballot(leader);
            int offset = 0;
            if constexpr (routing_slots > max_slots) {
                // Launch exactly routing_slots threads so the two wave32
                // ballots can compact in slot order across the whole block.
                if (slot == 0)
                    first_wave_count = __popcll(leaders);
                __syncthreads();
                if (slot >= max_slots) {
                    offset = first_wave_count;
                    if (slot == max_slots)
                        routes->group_count = offset + __popcll(leaders);
                }
            } else if (slot == 0) {
                routes->group_count = __popcll(leaders);
            }
            if (leader) {
                group.slots[group.count++] = slot;
                if (!check_ids || group.expert >= 0) {
                    for (int i = slot + 1; i < size && group.count < capacity; ++i) {
                        if (assignments[i] == group.expert)
                            group.slots[group.count++] = i;
                    }
                }
                const auto earlier = (1ull << (slot % max_slots)) - 1;
                routes->groups[offset + __popcll(leaders & earlier)] = group;
            }
        }
    }
    if constexpr (width > 0) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < (broadcast ? tokens : size) * width)
            activations[i] = __half_as_ushort(__float2half(input[i]));
    }
}

template<int size, int width, bool broadcast>
static __device__ __forceinline__ void dot_group(const Group &group, const uint8_t *packed,
                                                 const uint16_t *activations, int row, float (&sums)[size]) {
    using namespace rdna_nvfp4;
    const int lane = threadIdx.x % lanes;
    const size_t first = (size_t(group.expert) * rows + row) * (width / 64) * sizeof(Nvfp4Block);
    for (int sub = lane; sub < width / 16; sub += lanes) {
        const uint8_t *block = packed + first + sub / 4 * sizeof(Nvfp4Block);
        const auto *codes = block + 4 + (sub % 4) * 8;
        const auto low0 = load_word(codes);
        const auto low1 = load_word(codes + 4);
        const DecodedFour weights[] = {decode_four(low0), decode_four(low1),
                                       decode_four(low0 >> 4), decode_four(low1 >> 4)};
        const unsigned scale = block[sub % 4];
        const float multiplier = scale == 127 ? 0.f : __half2float(__ushort_as_half(uint16_t(scale << 7))) * 256.f;
#pragma unroll
        for (int token = 0; token < size; ++token) {
            const auto *values = activations + (broadcast ? group.slots[token] / top_k : group.slots[token]) * width + sub * 16;
            float dot = 0.f;
#pragma unroll
            for (int part = 0; part < 4; ++part) {
                dot = dot_four(weights[part], load_word(values + 4 * part),
                               load_word(values + 4 * part + 2), dot);
            }
            sums[token] = fmaf(dot, multiplier, sums[token]);
        }
    }
#pragma unroll
    for (int token = 0; token < size; ++token) {
#pragma unroll
        for (int delta = 1; delta < lanes; delta *= 2)
            sums[token] += __shfl_xor(sums[token], delta, lanes);
    }
}

template<int size>
static __device__ __forceinline__ void project(const Group &group, const uint8_t *packed, float gain,
                                                const uint16_t *activations, float *out, int row) {
    float sums[size]{};
    dot_group<size, columns, false>(group, packed, activations, row, sums);
#pragma unroll
    for (int token = 0; token < size; ++token) {
        if (threadIdx.x % lanes == 0)
            out[size_t(group.slots[token]) * rows + row] = sums[token] * gain;
    }
}

template<bool check_ids>
static __global__ void multiply(const uint8_t *packed, const float *scales, const uint16_t *activations,
                                const Routes *routes, float *out) {
    const int index = blockIdx.x;
    if (index >= routes->group_count)
        return;
    const Group group = routes->groups[index];
    const int row = blockIdx.y * (threads / lanes) + threadIdx.x / lanes;
    if constexpr (check_ids) {
        if (group.expert < 0) {
            if (threadIdx.x % lanes == 0)
                out[size_t(group.slots[0]) * rows + row] = 0.f;
            return;
        }
    }
    const float gain = scales ? scales[group.expert] : 1.f;
    switch (group.count) {
        case 1: project<1>(group, packed, gain, activations, out, row); break;
        case 2: project<2>(group, packed, gain, activations, out, row); break;
        case 3: project<3>(group, packed, gain, activations, out, row); break;
        case 4: project<4>(group, packed, gain, activations, out, row); break;
    }
}

// The validation-free path is for engines that already provide distinct in-range IDs.
template<bool check_ids = false>
static inline hipError_t launch(const uint8_t *packed, const float *scales, const int32_t *ids, int id_stride, const float *input,
                         float *out, int tokens, Workspace *work, hipStream_t stream, const Routes *prepared = nullptr,
                         int expert_count = 0) {
    if (!packed || (!prepared && (!ids || id_stride < top_k)) || !input || !out || !work ||
        tokens < NVFP4_GROUPED_DOWN_MIN_TOKENS || tokens > max_tokens)
        return hipErrorInvalidValue;
    const int slots = tokens * top_k;
    const int grid = (slots * columns + threads - 1) / threads;
    auto *activations = &work->activations[0][0];
    if (prepared) {
        prepare<columns, false, false><<<grid, threads, 0, stream>>>(
            nullptr, 0, input, tokens, activations, static_cast<Routes *>(nullptr));
    } else {
        prepare<columns, false, true, check_ids><<<grid, threads, 0, stream>>>(
            ids, id_stride, input, tokens, activations, &work->routes, expert_count);
        prepared = &work->routes;
    }
    const auto status = hipGetLastError();
    if (status != hipSuccess)
        return status;
    multiply<check_ids><<<dim3(slots, rows / (threads / lanes)), threads, 0, stream>>>(
        packed, scales, activations, prepared, out);
    return hipGetLastError();
}
} // namespace rdna_grouped_down
