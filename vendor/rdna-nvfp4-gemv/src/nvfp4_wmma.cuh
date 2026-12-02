#pragma once

#include "fp16_dot.cuh"
#include "quant_blocks.hpp"

namespace rdna_nvfp4 {
using HalfTile = _Float16 __attribute__((ext_vector_type(16)));
using AccTile = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float scale16(const Nvfp4Block &block, int sub) {
    const unsigned code = block.scales[sub];
    // Move UE4M3 to binary16 and correct the exponent bias.
    return code == 127 ? 0.f : static_cast<float>(__builtin_bit_cast(_Float16, uint16_t(code << 7))) * 256.f;
}

__device__ __forceinline__ HalfTile expand16(const Nvfp4Block &block, int sub) {
    const Word lo = load_word(block.codes + sub * 8);
    const Word hi = load_word(block.codes + sub * 8 + 4);
    const DecodedFour a = decode_four(lo), b = decode_four(hi);
    const DecodedFour c = decode_four(lo >> 4), d = decode_four(hi >> 4);
    const HalfTile values{a.first[0], a.first[1], a.second[0], a.second[1],
                          b.first[0], b.first[1], b.second[0], b.second[1],
                          c.first[0], c.first[1], c.second[0], c.second[1],
                          d.first[0], d.first[1], d.second[0], d.second[1]};
    // The product of finite E2M1 and UE4M3 values is exact in binary16.
    return values * static_cast<_Float16>(scale16(block, sub));
}
} // namespace rdna_nvfp4
