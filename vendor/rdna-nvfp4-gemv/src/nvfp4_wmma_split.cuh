#pragma once

#include "nvfp4_wmma.cuh"

namespace rdna_nvfp4 {
constexpr int wmma_wave_size = 32;
constexpr int wmma_rows_per_tile = 16;

template<int waves, int token_tiles>
__global__ void dense_wmma_split(const Nvfp4Block *weights, const uint16_t *input, size_t stride,
                                 float *output, float scale, int rows, int blocks, int tokens) {
    const int lane = threadIdx.x % wmma_wave_size;
    const int wave = threadIdx.x / wmma_wave_size;
    const int row = int(blockIdx.x) * wmma_rows_per_tile + lane % wmma_rows_per_tile;
    const int first_token = int(blockIdx.y) * wmma_rows_per_tile;
    const auto *w = row < rows ? weights + size_t(row) * blocks : nullptr;
    const uint16_t *x[token_tiles];
    AccTile acc[token_tiles]{};
#pragma unroll
    for (int t = 0; t < token_tiles; ++t) {
        const int token = first_token + t * wmma_rows_per_tile + lane % wmma_rows_per_tile;
        x[t] = token < tokens ? input + size_t(token) * stride : nullptr;
    }
    // The same packed block serves both token tiles when the width is 32.
    for (int k = wave; k < blocks; k += waves) {
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const HalfTile b = w ? expand16(w[k], sub) : HalfTile{};
#pragma unroll
            for (int t = 0; t < token_tiles; ++t) {
                HalfTile a{};
                if (x[t])
                    __builtin_memcpy(&a, x[t] + k * 64 + sub * 16, sizeof(a));
                acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[t]);
            }
        }
    }
    if constexpr (waves > 1) {
        // Store each accumulator component across adjacent LDS banks.
        __shared__ float partial[token_tiles][waves - 1][8][wmma_wave_size];
        if (wave != 0) {
#pragma unroll
            for (int t = 0; t < token_tiles; ++t) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    partial[t][wave - 1][i][lane] = acc[t][i];
            }
        }
        __syncthreads();
        if (wave != 0)
            return;
#pragma unroll
        for (int t = 0; t < token_tiles; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int j = 0; j < waves - 1; ++j)
                    acc[t][i] += partial[t][j][i][lane];
            }
        }
    }
    if (row < rows) {
#pragma unroll
        for (int t = 0; t < token_tiles; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int token = first_token + t * wmma_rows_per_tile + 2 * i + lane / 16;
                if (token < tokens)
                    output[size_t(token) * rows + row] = scale * acc[t][i];
            }
        }
    }
}

template<int waves>
void launch_dense_wmma_split(const Nvfp4Block *weights, const uint16_t *input, size_t stride,
                            float *output, float scale, int rows, int blocks, int tokens, hipStream_t stream) {
    const int x = 1 + (rows - 1) / wmma_rows_per_tile;
    if (tokens == 32) {
        dense_wmma_split<waves, 2><<<x, waves * wmma_wave_size, 0, stream>>>(
            weights, input, stride, output, scale, rows, blocks, tokens);
    } else {
        const dim3 grid(x, 1 + (tokens - 1) / wmma_rows_per_tile);
        dense_wmma_split<waves, 1><<<grid, waves * wmma_wave_size, 0, stream>>>(
            weights, input, stride, output, scale, rows, blocks, tokens);
    }
}
} // namespace rdna_nvfp4
