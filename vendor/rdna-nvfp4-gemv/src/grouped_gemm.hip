#include "nvfp4_hip.h"
#include "nvfp4_wmma_split.cuh"

#include <cmath>
#include <limits>

namespace {
using namespace rdna_nvfp4;

constexpr int max_tokens = 32;
constexpr int max_top_k = 8;
constexpr int max_slots = max_tokens * max_top_k;
constexpr int tile_slots = 16;
constexpr int moe_tile_rows = 32;
constexpr int moe_threads = 64;
constexpr int dot_lanes = 16;
constexpr int min_adaptive_grouped_tokens = 8;
constexpr int mx_block_values = 32;
constexpr int mx_block_bytes = 17;
static_assert(max_slots == (1 << 8));

struct Tile {
    int expert;
    int count;
    uint8_t slots[tile_slots];
};

struct Routing {
    int count;
    Tile tiles[max_slots];
};

struct Projection {
    const uint8_t *weights;
    const float *scales;
    const uint16_t *input;
    float *output;
    size_t row_bytes;
    size_t expert_stride;
    size_t input_stride;
    int rows;
    int cols;
    int slots_per_input;
    float dense_scale;
};

// Each expert with more than 16 assignments gets multiple independent tiles.
// Store the original slot IDs so every output is written in place.
template<bool adaptive>
__global__ void prepare_routes(const int32_t *ids, size_t id_stride, int selections,
                               int slots, int experts, Routing *routes) {
    __shared__ int assignments[max_slots];
    __shared__ int tile_count;
    const int slot = threadIdx.x;
    if (slot == 0)
        tile_count = 0;
    if (slot < slots) {
        const int id = ids[size_t(slot / selections) * id_stride + slot % selections];
        assignments[slot] = id >= 0 && id < experts ? id : -1;
    }
    __syncthreads();

    if (slot < slots) {
        const int expert = assignments[slot];
        int rank = 0;
        if (expert >= 0) {
            for (int i = 0; i < slot; ++i)
                rank += assignments[i] == expert;
        }
        if (rank % tile_slots == 0) {
            Tile tile{expert, 1, {static_cast<uint8_t>(slot)}};
            if (expert >= 0) {
                for (int i = slot + 1; i < slots && tile.count < tile_slots; ++i) {
                    if (assignments[i] == expert)
                        tile.slots[tile.count++] = static_cast<uint8_t>(i);
                }
            }
            routes->tiles[atomicAdd(&tile_count, 1)] = tile;
        }
    }
    __syncthreads();
    if constexpr (adaptive) {
        // Keep the projection kernel identical in both modes. A singleton
        // tile runs its independent FP16 dot path and keeps its output slot.
        // Use tile counts to account for experts split at 16 assignments.
        if (4 * tile_count > 3 * slots) {
            if (slot < slots)
                routes->tiles[slot] = Tile{assignments[slot], 1, {static_cast<uint8_t>(slot)}};
            if (slot == 0)
                routes->count = slots;
            return;
        }
    }
    if (slot == 0)
        routes->count = tile_count;
}

template<bool routed>
__device__ __forceinline__ int output_slot(const Tile *tile, int first_slot, int index) {
    if constexpr (routed)
        return tile->slots[index];
    return first_slot + index;
}

__device__ __forceinline__ float mx_dot_scalar(const uint8_t *block, const uint16_t *input) {
    // Match the scale-after-dot semantics of the existing MXFP4 GEMV.
    // Scalar FMA avoids a packed-dot cancellation error at extreme scales.
    constexpr float magnitudes[]{0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    float dot = 0.f;
    for (int i = 0; i < mx_block_values; ++i) {
        const unsigned code = (block[1 + i % 16] >> (i < 16 ? 0 : 4)) & 15;
        const float value = code & 8 ? -magnitudes[code & 7] : magnitudes[code & 7];
        dot = fmaf(value, static_cast<float>(__builtin_bit_cast(_Float16, input[i])), dot);
    }
    return dot;
}

__device__ __forceinline__ float mx_scaled(float dot, int exponent) {
    return exponent == 255 ? __builtin_nanf("") : ldexpf(dot, exponent - 127);
}

__device__ float mx_fp32_row(const uint8_t *weights, const uint16_t *input, int cols) {
    float sum = 0.f;
    for (int k = 0; k < cols / mx_block_values; ++k) {
        const auto *block = weights + size_t(k) * mx_block_bytes;
        sum += mx_scaled(mx_dot_scalar(block, input + k * mx_block_values), block[0]);
    }
    return sum;
}

__device__ __forceinline__ HalfTile mx_expand(const uint8_t *codes, int shift, _Float16 scale) {
    const DecodedFour a = decode_four(load_word(codes) >> shift);
    const DecodedFour b = decode_four(load_word(codes + 4) >> shift);
    const DecodedFour c = decode_four(load_word(codes + 8) >> shift);
    const DecodedFour d = decode_four(load_word(codes + 12) >> shift);
    const HalfTile values{a.first[0], a.first[1], a.second[0], a.second[1],
                          b.first[0], b.first[1], b.second[0], b.second[1],
                          c.first[0], c.first[1], c.second[0], c.second[1],
                          d.first[0], d.first[1], d.second[0], d.second[1]};
    return values * scale;
}

template<bool routed, int width, int rows_per_tile, int block_threads, bool mx = false>
__device__ __forceinline__ void project_dot(const Projection &p, const uint8_t *weights, float gain,
                                            const Tile *tile, int first_slot, int first_row) {
    const int lane = threadIdx.x % dot_lanes;
    const uint16_t *input[width];
    int slots[width];
#pragma unroll
    for (int t = 0; t < width; ++t) {
        slots[t] = output_slot<routed>(tile, first_slot, t);
        input[t] = p.input + size_t(slots[t] / p.slots_per_input) * p.input_stride;
    }
    for (int i = threadIdx.x / dot_lanes; i < rows_per_tile; i += block_threads / dot_lanes) {
        const int row = first_row + i;
        if (row >= p.rows)
            break;
        const auto *row_weights = weights + size_t(row) * p.row_bytes;
        float sums[width]{};
        if constexpr (mx) {
            for (int k = lane; k < p.cols / mx_block_values; k += dot_lanes) {
                const auto *block = row_weights + size_t(k) * mx_block_bytes;
                const int exponent = block[0];
                DecodedFour parts[8];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const Word codes = load_word(block + 1 + 4 * j);
                    parts[j] = decode_four(codes);
                    parts[j + 4] = decode_four(codes >> 4);
                }
#pragma unroll
                for (int t = 0; t < width; ++t) {
                    const auto *x = input[t] + k * mx_block_values;
                    float dot = 0.f;
                    if (exponent >= 230) {
                        dot = mx_dot_scalar(block, x);
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            dot = dot_four(parts[j], load_word(x + 4 * j), load_word(x + 4 * j + 2), dot);
                    }
                    sums[t] += mx_scaled(dot, exponent);
                }
            }
        } else {
            const auto *blocks = reinterpret_cast<const Nvfp4Block *>(row_weights);
            for (int col = lane; col < p.cols / 16; col += dot_lanes) {
                const auto &block = blocks[col / 4];
                const int sub = col % 4;
                const Word lo = load_word(block.codes + sub * 8);
                const Word hi = load_word(block.codes + sub * 8 + 4);
                const DecodedFour parts[] = {decode_four(lo), decode_four(hi),
                                             decode_four(lo >> 4), decode_four(hi >> 4)};
                const float scale = scale16(block, sub);
#pragma unroll
                for (int t = 0; t < width; ++t) {
                    const uint16_t *x = input[t] + col * 16;
                    float dot = 0.f;
#pragma unroll
                    for (int part = 0; part < 4; ++part)
                        dot = dot_four(parts[part], load_word(x + part * 4), load_word(x + part * 4 + 2), dot);
                    sums[t] = fmaf(dot, scale, sums[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < width; ++t) {
#pragma unroll
            for (int delta = 1; delta < dot_lanes; delta *= 2)
                sums[t] += __shfl_xor(sums[t], delta, dot_lanes);
            if (lane == 0)
                p.output[size_t(slots[t]) * p.rows + row] = gain * sums[t];
        }
    }
}

template<bool routed, bool mx>
__device__ __forceinline__ void project_wmma(const Projection &p, const uint8_t *weights, float gain,
                                             const Tile *tile, int first_slot, int count, int first_row) {
    const int lane = threadIdx.x % 32;
    const int token = lane % 16;
    const int row = first_row + (threadIdx.x / 32) * 16 + token;
    const auto *row_weights = row < p.rows ? weights + size_t(row) * p.row_bytes : nullptr;
    const uint16_t *x = token < count ?
        p.input + size_t(output_slot<routed>(tile, first_slot, token) / p.slots_per_input) * p.input_stride : nullptr;
    AccTile sum{};
    bool mx_fallback = false;
    if constexpr (mx) {
        for (int k = 0; k < p.cols / mx_block_values; ++k) {
            const auto *block = row_weights ? row_weights + size_t(k) * mx_block_bytes : nullptr;
            const unsigned exponent = block ? block[0] : 127;
            // This range guarantees that every nonzero scaled FP4 value is
            // exactly representable as a normal half, including 0.5 and 6.
            const bool safe_half = exponent >= 114 && exponent <= 140;
            mx_fallback |= !safe_half;
            const auto scale = __builtin_bit_cast(_Float16, uint16_t(safe_half ? (exponent - 112) << 10 : 0));
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                HalfTile a{}, w{};
                if (x)
                    __builtin_memcpy(&a, x + k * mx_block_values + sub * 16, sizeof(a));
                if (block)
                    w = mx_expand(block + 1, 4 * sub, scale);
                sum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, w, sum);
            }
        }
    } else {
        const auto *blocks = reinterpret_cast<const Nvfp4Block *>(row_weights);
        for (int b = 0; b < p.cols / 64; ++b) {
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                HalfTile a{}, w{};
                if (x)
                    __builtin_memcpy(&a, x + 64 * b + 16 * sub, sizeof(a));
                if (blocks)
                    w = expand16(blocks[b], sub);
                sum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, w, sum);
            }
        }
    }
    if (row < p.rows) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = 2 * i + lane / 16;
            if (t < count) {
                const int slot = output_slot<routed>(tile, first_slot, t);
                float value = sum[i];
                if constexpr (mx) {
                    if (mx_fallback)
                        value = mx_fp32_row(row_weights, p.input + size_t(slot / p.slots_per_input) * p.input_stride, p.cols);
                }
                p.output[size_t(slot) * p.rows + row] = gain * value;
            }
        }
    }
}

template<int rows_per_tile, int block_threads, bool mx>
__global__ void project_independent(Projection p, const int32_t *ids, size_t id_stride,
                                     int top_k, int expert_count) {
    const int slot = blockIdx.y;
    const int first_row = blockIdx.x * rows_per_tile;
    const int expert = ids[size_t(slot / top_k) * id_stride + slot % top_k];
    if (expert < 0 || expert >= expert_count) {
        if (threadIdx.x < rows_per_tile && first_row + threadIdx.x < p.rows)
            p.output[size_t(slot) * p.rows + first_row + threadIdx.x] = 0.f;
        return;
    }
    const auto *weights = p.weights + size_t(expert) * p.expert_stride;
    const float gain = p.scales ? p.scales[expert] : 1.f;
    project_dot<false, 1, rows_per_tile, block_threads, mx>(p, weights, gain, nullptr, slot, first_row);
}

template<bool routed, int rows_per_tile, int block_threads, bool mx = false>
__global__ void project_tiles(Projection p, int tokens, const Routing *routes) {
    const int first_row = blockIdx.x * rows_per_tile;
    const int tiles = routed ? routes->count : (tokens + tile_slots - 1) / tile_slots;
    for (int t = blockIdx.y; t < tiles; t += gridDim.y) {
        const int first_slot = t * tile_slots;
        const Tile *tile = routed ? routes->tiles + t : nullptr;
        const int count = routed ? tile->count : min(tile_slots, tokens - first_slot);
        const int expert = routed ? tile->expert : 0;
        if (expert < 0) {
            if (threadIdx.x < rows_per_tile) {
                const int row = first_row + threadIdx.x;
                if (row < p.rows)
                    p.output[size_t(tile->slots[0]) * p.rows + row] = 0.f;
            }
            continue;
        }
        const auto *weights = p.weights + size_t(expert) * p.expert_stride;
        const float gain = routed ? (p.scales ? p.scales[expert] : 1.f) : p.dense_scale;
        switch (count) {
            case 1: project_dot<routed, 1, rows_per_tile, block_threads, mx>(p, weights, gain, tile, first_slot, first_row); break;
            case 2: project_dot<routed, 2, rows_per_tile, block_threads, mx>(p, weights, gain, tile, first_slot, first_row); break;
            case 3: project_dot<routed, 3, rows_per_tile, block_threads, mx>(p, weights, gain, tile, first_slot, first_row); break;
            case 4: project_dot<routed, 4, rows_per_tile, block_threads, mx>(p, weights, gain, tile, first_slot, first_row); break;
            default:
                if constexpr (rows_per_tile == block_threads / 32 * 16)
                    project_wmma<routed, mx>(p, weights, gain, tile, first_slot, count, first_row);
                break;
        }
    }
}

template<class T>
bool aligned(const T *ptr) {
    return ptr && reinterpret_cast<uintptr_t>(ptr) % alignof(T) == 0;
}

bool fits(int count, size_t stride, size_t last, size_t element_bytes) {
    const size_t limit = size_t(std::numeric_limits<ptrdiff_t>::max()) / element_bytes;
    return last <= limit && (count == 1 || stride <= (limit - last) / size_t(count - 1));
}

bool valid(const uint8_t *weights, const uint16_t *x, const float *out, int rows, int cols,
           int tokens, size_t stride) {
    return aligned(reinterpret_cast<const Nvfp4Block *>(weights)) && aligned(x) && aligned(out) &&
           rows > 0 && cols > 0 && cols % 64 == 0 && tokens >= 1 && tokens <= max_tokens && stride >= size_t(cols);
}
} // namespace

extern "C" int rdna_nvfp4_small_gemm_fp16(const uint8_t *weights, float scale,
    int rows, int cols, int tokens, const uint16_t *input, size_t input_stride, float *output, void *stream) {
    if (!valid(weights, input, output, rows, cols, tokens, input_stride) || !std::isfinite(scale) ||
        !fits(tokens, input_stride, cols, sizeof(uint16_t)) || !fits(tokens, rows, rows, sizeof(float)))
        return hipErrorInvalidValue;
    const size_t row_bytes = size_t(cols / 64) * sizeof(Nvfp4Block);
    if (!fits(rows, row_bytes, row_bytes, 1))
        return hipErrorInvalidValue;
    const auto hip_stream = static_cast<hipStream_t>(stream);
    // The split-K launch is tuned for the measured Inkling projection shapes.
    if (rows == 2304 && (cols == 1152 || cols == 2304) && (tokens == 8 || tokens == 16 || tokens == 32)) {
        launch_dense_wmma_split<4>(reinterpret_cast<const Nvfp4Block *>(weights), input, input_stride,
            output, scale, rows, cols / 64, tokens, hip_stream);
        return hipGetLastError();
    }
    const Projection p{weights, nullptr, input, output, row_bytes, 0, input_stride, rows, cols, 1, scale};
    if (tokens <= 4) {
        constexpr int rows_per_block = 8, block_threads = 128;
        project_tiles<false, rows_per_block, block_threads>
            <<<1 + (rows - 1) / rows_per_block, block_threads, 0, hip_stream>>>(p, tokens, nullptr);
    } else {
        constexpr int rows_per_block = 16, block_threads = 32;
        const dim3 grid(1 + (rows - 1) / rows_per_block, 1 + (tokens - 1) / tile_slots);
        project_tiles<false, rows_per_block, block_threads><<<grid, block_threads, 0, hip_stream>>>(p, tokens, nullptr);
    }
    return hipGetLastError();
}

extern "C" size_t rdna_nvfp4_grouped_gemm_workspace_size(void) {
    return sizeof(Routing);
}

template<bool mx = false>
static int launch_grouped_gemm(const uint8_t *weights, size_t expert_stride,
    const float *expert_scales, int expert_count, int rows, int cols, int tokens, int top_k,
    const int32_t *ids, size_t id_stride, const uint16_t *input, size_t input_stride, int per_slot,
    float *output, void *workspace, size_t workspace_bytes, void *stream, bool adaptive) {
    const auto routes = static_cast<Routing *>(workspace);
    const bool valid_matrix = mx ?
        weights && aligned(input) && aligned(output) && rows > 0 && cols > 0 &&
        cols % mx_block_values == 0 && tokens >= 1 && tokens <= max_tokens && input_stride >= size_t(cols) :
        valid(weights, input, output, rows, cols, tokens, input_stride);
    if (!valid_matrix || expert_count <= 0 ||
        top_k < 1 || top_k > max_top_k || !aligned(ids) || id_stride < size_t(top_k) ||
        (expert_scales && !aligned(expert_scales)) || (per_slot != 0 && per_slot != 1) ||
        !aligned(routes) || workspace_bytes < sizeof(Routing) ||
        !fits(tokens, id_stride, top_k, sizeof(int32_t)))
        return hipErrorInvalidValue;
    const int slots = tokens * top_k;
    const size_t row_bytes = mx ? size_t(cols / mx_block_values) * mx_block_bytes :
                                 size_t(cols / 64) * sizeof(Nvfp4Block);
    if (!fits(per_slot ? slots : tokens, input_stride, cols, sizeof(uint16_t)) ||
        !fits(slots, rows, rows, sizeof(float)) || !fits(rows, row_bytes, row_bytes, 1))
        return hipErrorInvalidValue;
    const size_t expert_bytes = row_bytes * size_t(rows);
    if (expert_stride == 0)
        expert_stride = expert_bytes;
    if (expert_stride < expert_bytes || (!mx && expert_stride % alignof(Nvfp4Block)) ||
        !fits(expert_count, expert_stride, expert_bytes, 1))
        return hipErrorInvalidValue;

    const auto hip_stream = static_cast<hipStream_t>(stream);
    const Projection p{weights, expert_scales, input, output, row_bytes, expert_stride, input_stride,
                       rows, cols, per_slot ? 1 : top_k, 1.f};
    if ((mx && tokens == 1) || (adaptive && tokens < min_adaptive_grouped_tokens)) {
        constexpr int rows_per_block = 8, block_threads = 128;
        const dim3 grid(1 + (rows - 1) / rows_per_block, slots);
        project_independent<rows_per_block, block_threads, mx>
            <<<grid, block_threads, 0, hip_stream>>>(p, ids, id_stride, top_k, expert_count);
        return hipGetLastError();
    }

    if (adaptive) {
        prepare_routes<true><<<1, max_slots, 0, hip_stream>>>(ids, id_stride, top_k, slots, expert_count, routes);
    } else {
        prepare_routes<false><<<1, max_slots, 0, hip_stream>>>(ids, id_stride, top_k, slots, expert_count, routes);
    }
    const auto status = hipGetLastError();
    if (status != hipSuccess)
        return status;
    const dim3 grid(1 + (rows - 1) / moe_tile_rows, slots < 16 ? slots : 16);
    project_tiles<true, moe_tile_rows, moe_threads, mx><<<grid, moe_threads, 0, hip_stream>>>(p, tokens, routes);
    return hipGetLastError();
}

extern "C" int rdna_nvfp4_grouped_gemm_fp16(const uint8_t *weights, size_t expert_stride,
    const float *expert_scales, int expert_count, int rows, int cols, int tokens, int top_k,
    const int32_t *ids, size_t id_stride, const uint16_t *input, size_t input_stride, int per_slot,
    float *output, void *workspace, size_t workspace_bytes, void *stream) {
    return launch_grouped_gemm(weights, expert_stride, expert_scales, expert_count, rows, cols, tokens, top_k,
        ids, id_stride, input, input_stride, per_slot, output, workspace, workspace_bytes, stream, false);
}

extern "C" int rdna_nvfp4_grouped_gemm_auto_fp16(const uint8_t *weights, size_t expert_stride,
    const float *expert_scales, int expert_count, int rows, int cols, int tokens, int top_k,
    const int32_t *ids, size_t id_stride, const uint16_t *input, size_t input_stride, int per_slot,
    float *output, void *workspace, size_t workspace_bytes, void *stream) {
    return launch_grouped_gemm(weights, expert_stride, expert_scales, expert_count, rows, cols, tokens, top_k,
        ids, id_stride, input, input_stride, per_slot, output, workspace, workspace_bytes, stream, true);
}

extern "C" size_t rdna_mxfp4_grouped_gemm_workspace_size(void) {
    return sizeof(Routing);
}

extern "C" int rdna_mxfp4_grouped_gemm_fp16(const uint8_t *weights, size_t expert_stride,
    int expert_count, int rows, int cols, int tokens, int top_k,
    const int32_t *ids, size_t id_stride, const uint16_t *input, size_t input_stride, int per_slot,
    float *output, void *workspace, size_t workspace_bytes, void *stream) {
    return launch_grouped_gemm<true>(weights, expert_stride, nullptr, expert_count, rows, cols, tokens, top_k,
        ids, id_stride, input, input_stride, per_slot, output, workspace, workspace_bytes, stream, false);
}
