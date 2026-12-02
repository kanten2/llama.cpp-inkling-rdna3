#include "nvfp4_grouped_down_q8.cuh"

namespace {
bool aligned(const void *p) {
    return reinterpret_cast<uintptr_t>(p) % alignof(uint32_t) == 0;
}

bool valid_buffers(const uint8_t *weights, const float *scales, const int32_t *ids, const void *input,
    float *output, void *workspace) {
    return aligned(weights) && aligned(scales) && aligned(ids) && aligned(input) &&
           aligned(output) && aligned(workspace);
}
} // namespace

extern "C" size_t nvfp4_grouped_down_workspace_size(void) {
    return sizeof(rdna_grouped_down::Workspace);
}

extern "C" int nvfp4_grouped_down_gguf_fp32(const uint8_t *weights, const float *expert_scales,
    int expert_count, const int32_t *ids, int id_stride, const float *input, float *output, int tokens,
    void *workspace, size_t workspace_bytes, void *stream) {
    using rdna_grouped_down::Workspace;
    static_assert(alignof(Workspace) == alignof(uint32_t));
    if (expert_count <= 0 || workspace_bytes < sizeof(Workspace) ||
        !valid_buffers(weights, expert_scales, ids, input, output, workspace))
        return hipErrorInvalidValue;

    return rdna_grouped_down::launch<true>(weights, expert_scales, ids, id_stride, input, output, tokens,
        static_cast<Workspace *>(workspace), static_cast<hipStream_t>(stream), nullptr, expert_count);
}

extern "C" size_t nvfp4_grouped_down_q8_1_workspace_size(void) {
    return sizeof(rdna_grouped_down::Routes);
}

extern "C" size_t nvfp4_grouped_down_q8_1_workspace_size_for_tokens(int tokens) {
    using namespace rdna_grouped_down_q8;
    if (tokens < NVFP4_GROUPED_DOWN_MIN_TOKENS || tokens > wide_tokens)
        return 0;
    return tokens <= max_tokens ? sizeof(Routes) : sizeof(WideRoutes);
}

extern "C" int nvfp4_grouped_down_gguf_q8_1(const uint8_t *weights, const float *expert_scales,
    int expert_count, const int32_t *ids, int id_stride, const void *input_q8_1, int q8_stride, float *output,
    int tokens, void *workspace, size_t workspace_bytes, void *stream) {
    using namespace rdna_grouped_down_q8;
    static_assert(alignof(Routes) == alignof(uint32_t) && alignof(WideRoutes) == alignof(uint32_t));
    const size_t required = nvfp4_grouped_down_q8_1_workspace_size_for_tokens(tokens);
    if (expert_count <= 0 || !required || workspace_bytes < required ||
        !valid_buffers(weights, expert_scales, ids, input_q8_1, output, workspace))
        return hipErrorInvalidValue;

    const auto *packed = reinterpret_cast<const Nvfp4Block *>(weights);
    const auto *input = static_cast<const Q8Block *>(input_q8_1);
    const auto hip_stream = static_cast<hipStream_t>(stream);
    if (tokens <= max_tokens)
        return launch(packed, expert_scales, ids, id_stride, input, q8_stride, output, tokens,
                      static_cast<Routes *>(workspace), hip_stream, expert_count);
    return launch(packed, expert_scales, ids, id_stride, input, q8_stride, output, tokens,
                  static_cast<WideRoutes *>(workspace), hip_stream, expert_count);
}
