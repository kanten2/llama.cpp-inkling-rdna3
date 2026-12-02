#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

namespace rdna_nvfp4 {
using Word = std::uint32_t;

__device__ inline Word load_word(const void* p) {
    Word v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

using HalfPair = _Float16 __attribute__((ext_vector_type(2)));

struct DecodedFour {
    HalfPair first;
    HalfPair second;
};

// All sixteen E2M1 values have a zero low byte in binary16. Form four high
// bytes in parallel, then interleave zeros to feed each pair to the FP32 dot.
__device__ inline DecodedFour decode_four(Word nibbles) {
    const Word magnitude = __builtin_amdgcn_perm(0x46444240, 0x3e3c3800, nibbles & 0x07070707u);
    const Word high = magnitude | ((nibbles & 0x08080808u) << 4);
    const Word w01 = __builtin_amdgcn_perm(high, 0, 0x05000400);
    const Word w23 = __builtin_amdgcn_perm(high, 0, 0x07000600);
    return {__builtin_bit_cast(HalfPair, w01), __builtin_bit_cast(HalfPair, w23)};
}

__device__ inline float dot_four(DecodedFour weights, Word x01, Word x23, float sum) {
    sum = __builtin_amdgcn_fdot2(weights.first, __builtin_bit_cast(HalfPair, x01), sum, false);
    return __builtin_amdgcn_fdot2(weights.second, __builtin_bit_cast(HalfPair, x23), sum, false);
}

__device__ inline float dot_four(Word nibbles, Word x01, Word x23, float sum) {
    return dot_four(decode_four(nibbles), x01, x23, sum);
}

// Expand two adjacent-nibble bytes into four low-nibble selectors for dot_four.
__device__ inline Word adjacent_nibbles(const std::uint8_t* ptr) {
    std::uint16_t pair;
    __builtin_memcpy(&pair, ptr, sizeof(pair));
    return __builtin_amdgcn_perm(Word(pair) >> 4, Word(pair), 0x05010400);
}

} // namespace rdna_nvfp4
