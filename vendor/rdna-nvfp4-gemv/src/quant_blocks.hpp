#pragma once

#include <cstdint>

struct alignas(4) Nvfp4Block {
    std::uint8_t scales[4];
    std::uint8_t codes[32];
};

struct alignas(4) Q8Block {
    std::uint16_t scale_bits;
    std::uint16_t scaled_sum_bits;
    std::int8_t codes[32];
};

static_assert(sizeof(Nvfp4Block) == 36 && sizeof(Q8Block) == 36);
