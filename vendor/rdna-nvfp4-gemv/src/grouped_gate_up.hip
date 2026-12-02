#include "nvfp4_grouped_down_q8.cuh"

#include <cmath>

namespace {
using namespace rdna_grouped_down;
using namespace rdna_nvfp4;
constexpr int wave = 32;
constexpr int rows_per_block = threads / wave;
constexpr int mxfp4_block_bytes = 17;
constexpr int wide_tokens = RDNA_GROUPED_GATE_MAX_TOKENS;

struct Projection {
    rdna_grouped_gate_bank gate;
    rdna_grouped_gate_bank up;
    size_t row_bytes;
    int rows;
    int columns;
    int top_k;
    int q8_stride;
    rdna_grouped_gate_activation activation;
    float alpha_or_beta;
    float limit;
};

template<int size>
__device__ void accumulate_mx(const uint8_t *weight, const Q8Block *const (&vectors)[size],
    int block, float (&sums)[size]) {
    const auto *packed = weight + size_t(block) * mxfp4_block_bytes;
    const unsigned scale = packed[0];
    const float d = __uint_as_float(scale == 0 ? 0x00400000u : scale << 23) * 0.5f;
    Word low[4], high[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const Word w = load_word(packed + 1 + 4 * i);
        low[i] = expand_int8(w);
        high[i] = expand_int8(w >> 4);
    }
#pragma unroll
    for (int i = 0; i < size; ++i) {
        const auto &q = vectors[i][block];
        int dot = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            dot = dot4(low[j], load_word(q.codes + 4 * j), dot);
            dot = dot4(high[j], load_word(q.codes + 16 + 4 * j), dot);
        }
        const float dx = __half2float(__ushort_as_half(q.scale_bits));
        sums[i] += (d * dx) * float(dot);
    }
}

__device__ float activate(float gate, float up, const Projection &p) {
    if (p.activation == RDNA_GROUPED_GATE_SITU) {
        const float beta = p.alpha_or_beta;
        const float limit = p.limit;
        const float activated = beta * tanhf(gate / beta) / (1.f + expf(-gate));
        return activated * (limit * tanhf(up / limit));
    }
    if (p.activation == RDNA_GROUPED_GATE_SWIGLU_OAI) {
        gate = fminf(gate, p.limit);
        up = fmaxf(fminf(up, p.limit), -p.limit);
        return (gate / (1.f + expf(-gate * p.alpha_or_beta))) * (1.f + up);
    }
    return (gate / (1.f + expf(-gate))) * up;
}

template<bool mx, int size, int capacity>
__device__ void project(const Projection &p, const RouteGroup<capacity> &group, const Q8Block *input, float *out, int row) {
    const int tid = threadIdx.x % wave;
    const int lane = tid % lanes;
    const auto &bank = tid < lanes ? p.gate : p.up;
    const auto *weight = bank.weights + size_t(group.expert) * bank.expert_stride + size_t(row) * p.row_bytes;
    const Q8Block *vectors[size];
#pragma unroll
    for (int i = 0; i < size; ++i) {
        vectors[i] = input + size_t(group.slots[i] / p.top_k) * p.q8_stride;
    }

    // Gate and Up occupy separate half-waves. Each physical lane keeps the
    // two partial sums needed to reproduce the stock wave32 reduction order.
    float low[size]{}, high[size]{};
    if constexpr (mx) {
        const int blocks = p.columns / 32;
        for (int block = lane; block < blocks; block += wave) {
            accumulate_mx(weight, vectors, block, low);
            if (block + lanes < blocks) {
                accumulate_mx(weight, vectors, block + lanes, high);
            }
        }
    } else {
        const auto *packed = reinterpret_cast<const Nvfp4Block *>(weight);
        const int subblocks = p.columns / 16;
        for (int sub = lane * 2; sub < subblocks; sub += wave * 2) {
            rdna_grouped_down_q8::accumulate_pair(packed, vectors, sub, low);
            if (sub + lanes * 2 < subblocks) {
                rdna_grouped_down_q8::accumulate_pair(packed, vectors, sub + lanes * 2, high);
            }
        }
    }
    const float scale = bank.expert_scales ? bank.expert_scales[group.expert] : 1.f;
    const float bias = bank.bias ? bank.bias[size_t(group.expert) * p.rows + row] : 0.f;
#pragma unroll
    for (int i = 0; i < size; ++i) {
        float value = low[i] + high[i];
#pragma unroll
        for (int delta = lanes / 2; delta > 0; delta >>= 1) {
            value += __shfl_xor(value, delta, lanes);
        }
        value *= scale;
        if (bank.bias) {
            value += bias;
        }
        const float up = __shfl_xor(value, lanes, wave);
        if (tid == 0) {
            out[size_t(group.slots[i]) * p.rows + row] = activate(value, up, p);
        }
    }
}

template<bool mx, int capacity>
__global__ void fused_gate_up(Projection p, const RouteTable<capacity> *routes, const Q8Block *input, float *out) {
    const int row = blockIdx.y * rows_per_block + threadIdx.x / wave;
    if (blockIdx.x >= routes->group_count || row >= p.rows) {
        return;
    }
    const auto group = routes->groups[blockIdx.x];
    if (group.expert < 0) {
        if (threadIdx.x % wave == 0) {
            out[size_t(group.slots[0]) * p.rows + row] = 0.f;
        }
        return;
    }
    switch (group.count) {
        case 1: project<mx, 1>(p, group, input, out, row); return;
        case 2: project<mx, 2>(p, group, input, out, row); return;
        case 3: project<mx, 3>(p, group, input, out, row); return;
        case 4: project<mx, 4>(p, group, input, out, row); return;
    }
    if constexpr (capacity == wide_tokens) {
        switch (group.count) {
            case 5: project<mx, 5>(p, group, input, out, row); break;
            case 6: project<mx, 6>(p, group, input, out, row); break;
            case 7: project<mx, 7>(p, group, input, out, row); break;
            case 8: project<mx, 8>(p, group, input, out, row); break;
        }
    }
}

template<int capacity>
hipError_t launch(bool mx, const Projection &p, const int32_t *ids, int id_stride, int expert_count,
                  int tokens, const Q8Block *input, float *output, void *workspace, hipStream_t stream) {
    constexpr int route_threads = capacity > max_tokens ? capacity * top_k : threads;
    auto *routes = static_cast<RouteTable<capacity> *>(workspace);
    prepare<0, false, true, true, true, capacity><<<1, route_threads, 0, stream>>>(
        ids, id_stride, nullptr, tokens, nullptr, routes, expert_count, p.top_k);
    const auto status = hipGetLastError();
    if (status != hipSuccess) {
        return status;
    }
    const dim3 grid(tokens * p.top_k, (p.rows + rows_per_block - 1) / rows_per_block);
    if (mx) {
        fused_gate_up<true, capacity><<<grid, threads, 0, stream>>>(p, routes, input, output);
    } else {
        fused_gate_up<false, capacity><<<grid, threads, 0, stream>>>(p, routes, input, output);
    }
    return hipGetLastError();
}

bool aligned(const void *p) {
    return reinterpret_cast<uintptr_t>(p) % alignof(uint32_t) == 0;
}

bool set_stride(rdna_grouped_gate_bank &bank, size_t bytes, int experts, bool mx) {
    if (!bank.weights || (!mx && !aligned(bank.weights)) || !aligned(bank.expert_scales) || !aligned(bank.bias)) {
        return false;
    }
    if (!bank.expert_stride) {
        bank.expert_stride = bytes;
    }
    return bank.expert_stride >= bytes && bank.expert_stride <= SIZE_MAX / size_t(experts) &&
           (mx || bank.expert_stride % alignof(Nvfp4Block) == 0);
}
} // namespace

extern "C" size_t rdna_grouped_gate_up_workspace_size(void) {
    return sizeof(rdna_grouped_down::Routes);
}

extern "C" size_t rdna_grouped_gate_up_workspace_size_for_tokens(int tokens) {
    if (tokens < 2 || tokens > wide_tokens) {
        return 0;
    }
    return tokens <= max_tokens ? sizeof(Routes) : sizeof(RouteTable<wide_tokens>);
}

extern "C" int rdna_grouped_gate_up_q8_1(rdna_grouped_gate_format format,
    const rdna_grouped_gate_bank *gate, const rdna_grouped_gate_bank *up,
    int expert_count, int rows, int cols, int top_k, int tokens, const int32_t *ids, int id_stride,
    const void *input_q8_1, int q8_stride, rdna_grouped_gate_activation activation, float alpha_or_beta,
    float limit, float *output, void *workspace, size_t workspace_bytes, void *stream) {
    const bool mx = format == RDNA_GROUPED_GATE_MXFP4;
    const int block_columns = mx ? 32 : 64;
    const size_t required = rdna_grouped_gate_up_workspace_size_for_tokens(tokens);
    if ((!mx && format != RDNA_GROUPED_GATE_NVFP4) || !gate || !up || expert_count <= 0 ||
        rows <= 0 || rows > rows_per_block * 65535 || cols <= 0 || cols % block_columns ||
        top_k < 1 || top_k > NVFP4_GROUPED_DOWN_TOP_K || !required ||
        !ids || !aligned(ids) || id_stride < top_k || !input_q8_1 || !aligned(input_q8_1) || q8_stride < cols / 32 ||
        !output || !aligned(output) || !workspace || !aligned(workspace) || workspace_bytes < required) {
        return hipErrorInvalidValue;
    }
    if (activation != RDNA_GROUPED_GATE_SWIGLU &&
        ((activation != RDNA_GROUPED_GATE_SITU && activation != RDNA_GROUPED_GATE_SWIGLU_OAI) ||
         !(alpha_or_beta > 0) || !std::isfinite(alpha_or_beta) || !(limit > 0) || !std::isfinite(limit))) {
        return hipErrorInvalidValue;
    }
    const size_t row_bytes = size_t(cols / block_columns) * (mx ? mxfp4_block_bytes : sizeof(Nvfp4Block));
    Projection p{*gate, *up, row_bytes, rows, cols, top_k, q8_stride, activation, alpha_or_beta, limit};
    const size_t bytes = row_bytes * rows;
    if (!set_stride(p.gate, bytes, expert_count, mx) || !set_stride(p.up, bytes, expert_count, mx)) {
        return hipErrorInvalidValue;
    }
    const auto *input = static_cast<const Q8Block *>(input_q8_1);
    const auto hip_stream = static_cast<hipStream_t>(stream);
    if (tokens <= max_tokens) {
        return launch<max_tokens>(mx, p, ids, id_stride, expert_count, tokens, input, output, workspace, hip_stream);
    }
    return launch<wide_tokens>(mx, p, ids, id_stride, expert_count, tokens, input, output, workspace, hip_stream);
}
