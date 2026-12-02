// Local Windows gfx1100 candidate for the pinned v0.2.2 fork.
#pragma once
#include "nvfp4_hip.h"
#include <atomic>

namespace rdna_v023 {
static bool enabled(const char *name) {
    const char *value = std::getenv(name);
    return !value || std::strcmp(value, "0") != 0;
}

static bool down_enabled() {
    static const bool enable = enabled("INKLING_GROUPED_DOWN");
    return enable;
}

static bool gate_enabled() {
    // Graph evaluation asks for every node; the server sets the DFlash 2 flag before backend init.
    static const bool enable = enabled("INKLING_GROUPED_GATE_UP") && std::getenv("INKLING_V023_DFLASH2_ACTIVE");
    return enable;
}

static bool prefill_enabled() {
    static const bool enable = enabled("INKLING_PREFILL_SPLIT_K");
    return enable;
}

static bool supported(const ggml_backend_cuda_context &ctx) {
    return ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_RDNA3;
}

static bool projection(const ggml_tensor *w, int cols, const char *suffix) {
    return w && w->type == GGML_TYPE_NVFP4 && w->ne[0] == cols && w->ne[1] == 2304 &&
        w->ne[2] == 128 && w->ne[3] == 1 && ggml_is_contiguous(w) && std::strstr(w->name, suffix);
}

static bool routes(const ggml_tensor *ids, int width) {
    return ids && ids->type == GGML_TYPE_I32 && ids->ne[0] == 8 && ids->ne[1] == width &&
        ids->ne[2] == 1 && ids->ne[3] == 1 && ids->nb[0] == sizeof(int32_t) && ids->nb[1] % sizeof(int32_t) == 0;
}

static bool scale_ok(const ggml_tensor *scale) {
    return !scale || (scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) && ggml_nelements(scale) == 128);
}

static bool fusion_ok(const ggml_cuda_mm_fusion_args_host *fusion) {
    return !fusion || (!fusion->gate && !fusion->x_bias && !fusion->gate_bias && !fusion->gate_scale &&
        !fusion->shared_up && scale_ok(fusion->x_scale));
}

static bool layout(const ggml_tensor *x, const ggml_tensor *out, int width, int slots, int rows, int cols) {
    return x && x->type == GGML_TYPE_F32 && x->ne[0] == cols && x->ne[1] == slots && x->ne[2] == width &&
        x->ne[3] == 1 && x->nb[0] == sizeof(float) && x->nb[1] % sizeof(float) == 0 &&
        x->nb[2] % sizeof(float) == 0 && x->nb[3] % sizeof(float) == 0 && out->type == GGML_TYPE_F32 &&
        out->ne[0] == rows && out->ne[1] == 8 && out->ne[2] == width && out->ne[3] == 1 && ggml_is_contiguous(out);
}

static void announce(const char *path, int width) {
    std::fprintf(stderr, "INKLING_V023 active %s width=%d\n", path, width);
}

static bool down(ggml_backend_cuda_context &ctx, const ggml_tensor *w, const ggml_tensor *x,
                 const ggml_tensor *ids, ggml_tensor *out, const ggml_cuda_mm_fusion_args_host *fusion,
                 const void *q8, int stride) {
    const int width = out->ne[2];
    if (!down_enabled() || width < 2 || width > 8 || !supported(ctx) || !routes(ids, width) ||
        !projection(w, 1152, ".ffn_down_exps.weight") || !layout(x, out, width, 8, 2304, 1152) ||
        !fusion_ok(fusion))
        return false;
    const size_t bytes = nvfp4_grouped_down_q8_1_workspace_size_for_tokens(width);
    ggml_cuda_pool_alloc<char> scratch(ctx.pool(), bytes);
    const auto *gains = fusion && fusion->x_scale ? static_cast<const float *>(fusion->x_scale->data) : nullptr;
    CUDA_CHECK(static_cast<hipError_t>(nvfp4_grouped_down_gguf_q8_1(static_cast<const uint8_t *>(w->data),
        gains, 128, static_cast<const int32_t *>(ids->data), ids->nb[1] / sizeof(int32_t), q8, stride,
        static_cast<float *>(out->data), width, scratch.get(), bytes, ctx.stream())));
    static std::atomic<unsigned> seen{0};
    if (!(seen.fetch_or(1u << width, std::memory_order_relaxed) & (1u << width))) announce("down", width);
    return true;
}

#ifdef INKLING_V023_MMQ
static bool prefill(ggml_backend_cuda_context &ctx, const ggml_tensor *w, const ggml_tensor *x,
                    const ggml_tensor *ids, ggml_tensor *out, const ggml_cuda_mm_fusion_args_host *fusion) {
    constexpr int width = 512;
    if (!prefill_enabled() || !supported(ctx) || !routes(ids, width) || !fusion_ok(fusion)) return false;
    const bool is_down = projection(w, 1152, ".ffn_down_exps.weight");
    if (!is_down && !projection(w, 2304, ".ffn_gate_up_exps.weight")) return false;
    if (!layout(x, out, width, is_down ? 8 : 1, 2304, w->ne[0])) return false;
    auto stream = ctx.stream();
    ggml_cuda_pool_alloc<half> input(ctx.pool(), ggml_nelements(x));
    if (ggml_is_contiguous(x)) {
        ggml_get_to_fp16_cuda(GGML_TYPE_F32)(x->data, input.get(), ggml_nelements(x), stream);
    } else {
        ggml_get_to_fp16_nc_cuda(GGML_TYPE_F32)(x->data, input.get(), x->ne[0], x->ne[1], x->ne[2], x->ne[3],
            x->nb[1] / sizeof(float), x->nb[2] / sizeof(float), x->nb[3] / sizeof(float), stream);
    }
    const size_t bytes = rdna_nvfp4_routed_split_k_workspace_size(width, 8, 128);
    ggml_cuda_pool_alloc<char> scratch(ctx.pool(), bytes);
    const auto *gains = fusion && fusion->x_scale ? static_cast<const float *>(fusion->x_scale->data) : nullptr;
    CUDA_CHECK(static_cast<hipError_t>(rdna_nvfp4_routed_split_k_fp16(static_cast<const uint8_t *>(w->data),
        gains, 128, 2304, w->ne[0], width, 8, static_cast<const int32_t *>(ids->data), ids->nb[1] / sizeof(int32_t),
        reinterpret_cast<const uint16_t *>(input.get()), static_cast<float *>(out->data),
        scratch.get(), bytes, is_down, stream)));
    static std::atomic<unsigned> seen{0};
    const unsigned bit = is_down ? 1u : 2u;
    if (!(seen.fetch_or(bit, std::memory_order_relaxed) & bit)) announce(is_down ? "prefill-down" : "prefill-gate-up", width);
    return true;
}
#endif

#ifdef INKLING_V023_GRAPH
static bool gate(ggml_backend_cuda_context &ctx, ggml_cgraph *graph, int &first) {
    constexpr int width = 8;
    constexpr ggml_op ops[] = {
        GGML_OP_MUL_MAT_ID, GGML_OP_RESHAPE, GGML_OP_REPEAT, GGML_OP_GET_ROWS, GGML_OP_MUL, GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };
    constexpr int count = sizeof(ops) / sizeof(ops[0]);
    const int last = first + count - 1;
    const auto *mm = graph->nodes[first];
    if (!gate_enabled() || mm->op != GGML_OP_MUL_MAT_ID || mm->ne[2] != width || last >= graph->n_nodes ||
        !supported(ctx) || !projection(mm->src[0], 2304, ".ffn_gate_up_exps.weight")) return false;
    const auto * const *n = graph->nodes + first;
    auto *out = graph->nodes[last];
    if (std::strncmp(out->name, "ffn_moe_situ-", 13) != 0) return false;
    const auto *w = mm->src[0];
    const auto *x = mm->src[1];
    const auto *ids = mm->src[2];
    const auto *scale = n[1]->src[0];
    if (!routes(ids, width) || !layout(x, out, width, 1, 1152, 2304) || !scale || !scale_ok(scale) ||
        !std::strstr(scale->name, ".ffn_gate_up_exps.scale") ||
        !ggml_can_fuse_subgraph(graph, first, count, ops, &last, 1) ||
        !ggml_cuda_check_fusion_memory_ranges(graph, first, count, &last, 1)) return false;

    constexpr int padded = GGML_PAD(2304, MATRIX_ROW_PADDING);
    constexpr int stride = padded / QK8_1;
    ggml_cuda_pool_alloc<char> input(ctx.pool(), width * stride * sizeof(block_q8_1));
    quantize_row_q8_1_cuda(static_cast<const float *>(x->data), input.get(), 2304,
        x->nb[1] / sizeof(float), x->nb[2] / sizeof(float), x->nb[3] / sizeof(float),
        padded, 1, width, 1, ctx.stream());
    const size_t bytes = rdna_grouped_gate_up_workspace_size_for_tokens(width);
    ggml_cuda_pool_alloc<char> scratch(ctx.pool(), bytes);
    const auto *packed = static_cast<const uint8_t *>(w->data);
    const auto *gains = static_cast<const float *>(scale->data);
    const rdna_grouped_gate_bank gate_bank{packed, w->nb[2], gains, nullptr};
    const rdna_grouped_gate_bank up_bank{packed + 1152 * w->nb[1], w->nb[2], gains, nullptr};
    CUDA_CHECK(static_cast<hipError_t>(rdna_grouped_gate_up_q8_1(RDNA_GROUPED_GATE_NVFP4, &gate_bank,
        &up_bank, 128, 1152, 2304, width, 8, static_cast<const int32_t *>(ids->data),
        ids->nb[1] / sizeof(int32_t), input.get(), stride, RDNA_GROUPED_GATE_SITU, 4.f, 25.f,
        static_cast<float *>(out->data), scratch.get(), bytes, ctx.stream())));
    first = last;
    static std::atomic<bool> seen{false};
    if (!seen.exchange(true, std::memory_order_relaxed)) announce("gate-up", width);
    return true;
}
#endif
} // namespace rdna_v023
