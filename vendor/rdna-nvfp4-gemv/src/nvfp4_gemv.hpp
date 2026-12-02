#pragma once

#include "quant_blocks.hpp"
#include <hip/hip_runtime.h>

namespace rdna_nvfp4 {
// Device buffers: weights[rows][cols/64], inputs[batch][cols/32], output[batch][rows].
// Finite UE4M3 scale codes (0x00..0x7e), finite Q8_1 scales, batch 1/2/4/8.
// The projection is enqueued on stream. cols must be a positive multiple of 64.
hipError_t gemv(const Nvfp4Block* weights, const Q8Block* inputs, float* output,
                int rows, int cols, int batch, float expert_scale, hipStream_t stream);

struct ExpertWeights {
    const Nvfp4Block* blocks;
    float scale;
};

// Experimental down projection, Batch 1, 8 experts, 2304 rows by 1152 columns.
// All pointers are device pointers. ids[slot] indexes the layer's expert bank.
// Inputs and FP32 outputs are contiguous in selected-slot order; FP16 inputs
// use IEEE binary16 storage. No router weighting or reduction across slots.
hipError_t down8_fp16(const ExpertWeights* bank, const int* ids, const std::uint16_t* inputs,
                      float* output, hipStream_t stream);
// Same projection for resident SF4 weights. Each expert stores row-major
// adjacent E2M1 nibble pairs, followed by one UE4M3 scale per 16 values.
struct Sf4ExpertWeights {
    const std::uint8_t* codes;
    float scale;
};
hipError_t down8_sf4_fp16(const Sf4ExpertWeights* bank, const int* ids, const std::uint16_t* inputs,
                          float* output, hipStream_t stream);
hipError_t down8_q8(const ExpertWeights* bank, const int* ids, const Q8Block* inputs,
                    float* output, hipStream_t stream);
}
