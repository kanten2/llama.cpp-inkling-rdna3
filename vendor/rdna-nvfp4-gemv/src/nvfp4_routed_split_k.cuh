#pragma once

#include "nvfp4_wmma.cuh"

namespace rdna_nvfp4_routed {
using namespace rdna_nvfp4;
constexpr int route_threads = 256;

struct Tile {
    int expert;
    int count;
    int start;
};

struct Routes {
    int *tile_count;
    Tile *tiles;
    uint16_t *slots;
};

inline bool bounded(int tokens, int top_k, int experts) {
    return tokens >= 1 && tokens <= 512 && top_k >= 1 && top_k <= 8 && experts >= 1 && experts <= 256;
}

inline size_t tile_capacity(int assignments, int experts) {
    // Each of the experts and the invalid-ID bucket can have one partial tile.
    return assignments / 16 + experts + 1;
}

template<int width>
static __global__ void prepare_routes(const int32_t *ids, size_t stride, int top_k, int assignments, int experts,
                               Routes routes) {
    __shared__ int count, first_tile;
    const int expert = blockIdx.x;
    const int lane = threadIdx.x % 32;
    if (threadIdx.x == 0)
        count = 0;
    __syncthreads();
    const int first_slot = expert * assignments;
    for (int base = 0; base < assignments; base += route_threads) {
        const int slot = base + threadIdx.x;
        bool match = false;
        if (slot < assignments) {
            const int id = ids[size_t(slot / top_k) * stride + slot % top_k];
            match = expert < experts ? id == expert : id < 0 || id >= experts;
        }
        const uint32_t mask = static_cast<uint32_t>(__ballot(match));
        if (mask) {
            const int start = __shfl(lane == 0 ? atomicAdd(&count, __popc(mask)) : 0, 0, 32);
            if (match) {
                const unsigned earlier = mask & ((1u << lane) - 1);
                routes.slots[first_slot + start + __popc(earlier)] = static_cast<uint16_t>(slot);
            }
        }
    }
    __syncthreads();
    const int tiles = (count + width - 1) / width;
    if (threadIdx.x == 0 && tiles > 0)
        first_tile = atomicAdd(routes.tile_count, tiles);
    __syncthreads();
    for (int tile = threadIdx.x; tile < tiles; tile += route_threads) {
        const int offset = tile * width;
        routes.tiles[first_tile + tile] = {expert < experts ? expert : -1, min(width, count - offset), first_slot + offset};
    }
}

inline Routes workspace_routes(void *scratch, int assignments, int experts) {
    auto *count = static_cast<int *>(scratch);
    auto *tiles = reinterpret_cast<Tile *>(count + 1);
    return {count, tiles, reinterpret_cast<uint16_t *>(tiles + tile_capacity(assignments, experts))};
}

inline size_t workspace_size(int tokens, int top_k, int experts) {
    if (!bounded(tokens, top_k, experts))
        return 0;
    const int assignments = tokens * top_k;
    return sizeof(int) + tile_capacity(assignments, experts) * sizeof(Tile) +
           size_t(experts + 1) * assignments * sizeof(uint16_t);
}

template<int waves, int fragments, bool q8>
static __device__ void project_split_tile(const Nvfp4Block *weights, const float *gains, const uint16_t *input,
                                   const float *input_scales,
                                   float *output, int rows, int cols, int inputs_per_token,
                                   Tile tile, const uint16_t *slots, float *partial) {
    const int lane = threadIdx.x % 32;
    const int wave = threadIdx.x / 32;
    const int row = int(blockIdx.x) * 16 + lane % 16;
    const int blocks = cols / 64;
    const auto *bank_row = row < rows && tile.expert >= 0 ?
        weights + (size_t(tile.expert) * rows + row) * blocks : nullptr;
    AccTile sums[fragments]{};
    if (tile.expert >= 0) {
        const uint16_t *xs[fragments];
        const float *ds[fragments]{};
#pragma unroll
        for (int f = 0; f < fragments; ++f) {
            const int index = f * 16 + lane % 16;
            const int vector = index < tile.count ? slots[index] / inputs_per_token : -1;
            xs[f] = vector >= 0 ? input + size_t(vector) * cols : nullptr;
            if constexpr (q8)
                ds[f] = vector >= 0 ? input_scales + size_t(vector) * (cols / 32) : nullptr;
        }
        for (int b = wave; b < blocks; b += waves) {
            if constexpr (q8) {
                // Q8 integers are exact in FP16. Keep their FP32 scale out
                // of the WMMA inputs, and apply it once per 32 values.
#pragma unroll
                for (int group = 0; group < 2; ++group) {
                    AccTile dots[fragments]{};
#pragma unroll
                    for (int step = 0; step < 2; ++step) {
                        const int sub = group * 2 + step;
                        const HalfTile w = bank_row ? expand16(bank_row[b], sub) : HalfTile{};
#pragma unroll
                        for (int f = 0; f < fragments; ++f) {
                            HalfTile a{};
                            if (xs[f])
                                __builtin_memcpy(&a, xs[f] + b * 64 + sub * 16, sizeof(a));
                            dots[f] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, w, dots[f]);
                        }
                    }
#pragma unroll
                    for (int f = 0; f < fragments; ++f) {
                        const float own_scale = ds[f] ? ds[f][2 * b + group] : 0.f;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float scale = __shfl(own_scale, 2 * i + lane / 16, 32);
                            sums[f][i] = fmaf(dots[f][i], scale, sums[f][i]);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const HalfTile w = bank_row ? expand16(bank_row[b], sub) : HalfTile{};
#pragma unroll
                    for (int f = 0; f < fragments; ++f) {
                        HalfTile a{};
                        if (xs[f])
                            __builtin_memcpy(&a, xs[f] + b * 64 + sub * 16, sizeof(a));
                        sums[f] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, w, sums[f]);
                    }
                }
            }
        }
    }
    if (wave != 0) {
#pragma unroll
        for (int f = 0; f < fragments; ++f) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
                partial[((f * (waves - 1) + wave - 1) * 8 + i) * 32 + lane] = sums[f][i];
        }
    }
    __syncthreads();
    if (wave != 0 || row >= rows)
        return;
    const float gain = gains && tile.expert >= 0 ? gains[tile.expert] : 1.f;
#pragma unroll
    for (int f = 0; f < fragments; ++f) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int part = 0; part < waves - 1; ++part)
                sums[f][i] += partial[((f * (waves - 1) + part) * 8 + i) * 32 + lane];
            const int index = f * 16 + 2 * i + lane / 16;
            if (index < tile.count)
                output[size_t(slots[index]) * rows + row] = gain * sums[f][i];
        }
    }
}

template<int waves, bool q8>
static __global__ void project_split(const Nvfp4Block *__restrict__ weights, const float *__restrict__ gains,
                              const uint16_t *__restrict__ input, const float *__restrict__ input_scales,
                              float *__restrict__ output,
                              int rows, int cols, int inputs_per_token, Routes routes) {
    const int tile_index = blockIdx.y;
    if (tile_index >= *routes.tile_count)
        return;
    const Tile tile = routes.tiles[tile_index];
    const uint16_t *slots = routes.slots + tile.start;
    __shared__ float partial[2 * (waves - 1) * 8 * 32];
    // A single fragment covers width 8, 16, and a masked short tail.
    if (tile.count > 16) {
        project_split_tile<waves, 2, q8>(weights, gains, input, input_scales, output,
            rows, cols, inputs_per_token, tile, slots, partial);
    } else {
        project_split_tile<waves, 1, q8>(weights, gains, input, input_scales, output,
            rows, cols, inputs_per_token, tile, slots, partial);
    }
}

template<bool q8>
void launch_split_project(const Nvfp4Block *weights, const float *gains, const uint16_t *input,
                          const float *input_scales, float *output, int rows, int cols,
                          int inputs_per_token, int waves, dim3 grid, Routes routes, hipStream_t stream) {
    if (waves == 4)
        project_split<4, q8><<<grid, 128, 0, stream>>>(
            weights, gains, input, input_scales, output, rows, cols, inputs_per_token, routes);
    else
        project_split<2, q8><<<grid, 64, 0, stream>>>(
            weights, gains, input, input_scales, output, rows, cols, inputs_per_token, routes);
}
} // namespace rdna_nvfp4_routed
