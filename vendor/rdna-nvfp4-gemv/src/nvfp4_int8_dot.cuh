#pragma once

#include "fp16_dot.cuh"

namespace rdna_nvfp4 {
// Double E2M1 values to make signed bytes. Both zero encodings map to zero.
static __device__ __forceinline__ Word expand_int8(Word codes) {
    const auto indices = codes & 0x07070707u;
    const auto pos = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, indices);
    const auto neg = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, indices);
    const auto sign = ((codes & 0x08080808u) >> 3) * 255u;
    return pos ^ ((pos ^ neg) & sign);
}

static __device__ __forceinline__ int dot4(Word a, Word b, int sum) {
    return __builtin_amdgcn_sudot4(true, __builtin_bit_cast(int, a), true, __builtin_bit_cast(int, b), sum, false);
}
} // namespace rdna_nvfp4
