#ifndef RDNA_NVFP4_HIP_H
#define RDNA_NVFP4_HIP_H
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
# if defined(NVFP4_BUILD_SHARED)
#  define NVFP4_API __declspec(dllexport)
# else
#  define NVFP4_API __declspec(dllimport)
# endif
#else
# define NVFP4_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif

/* ABI major 1, gfx1100. The original Batch 1 calls use eight selected experts. All data pointers,
   including the descriptor bank and IDs, point to memory on the current GPU.
   ids[slot] must index its bank. Kernels enqueue on the caller's hipStream_t
   (NULL selects the default stream). Return values are HIP error codes, zero
   for success. Keep buffers live until the enqueued work completes.
   uint16_t inputs/outputs hold IEEE binary16 bit patterns. */
NVFP4_API uint32_t nvfp4_abi_version(void);

typedef struct nvfp4_gate_expert {
    /* 16-byte aligned SF4 gate/up body: 16-byte header, interleaved gate/up
       rows (1152 pairs x 2304 columns), then one E4M3 scale per 16 weights.
       The first two little-endian float32s in the header give the multiplier
       header[0]/header[1] (finite, with nonzero denominator). Each byte holds
       adjacent E2M1 codes, low nibble first. */
    const uint8_t *body;
} nvfp4_gate_expert;

typedef struct nvfp4_down_expert {
    /* Row-major 2304 x 1152 adjacent E2M1 codes followed by one finite UE4M3
       scale per 16 weights; no header. 'scale' is the expert multiplier. */
    const uint8_t *codes;
    float scale;
} nvfp4_down_expert;

/* input[2304] (16-byte aligned), output[8][1152]. beta and limit are positive,
   finite SITU parameters. Slot order follows ids. */
NVFP4_API int nvfp4_gate_up8_sf4_fp16(const nvfp4_gate_expert *bank, const int32_t *ids,
    const uint16_t *input, uint16_t *output, float beta, float limit, void *stream);

/* input[8][1152], output[8][2304]. No router weighting or slot reduction. */
NVFP4_API int nvfp4_down8_sf4_fp16(const nvfp4_down_expert *bank, const int32_t *ids,
    const uint16_t *input, float *output, void *stream);

/* Batch 1 expert projections. One descriptor per expert, in device memory.
   For GGUF NVFP4, data points at a row of 36-byte blocks (4 UE4M3 scale
   bytes then 32 E2M1 bytes per 64 columns); scales is NULL, cols % 64 == 0.
   For SF4, data points at adjacent E2M1 nibble pairs, scales at the first
   row's UE4M3 bytes; cols % 16 == 0. row_step is the distance between
   consecutive logical rows in units of packed rows (usually 1; use 2 for
   interleaved gate/up). Both pointers start at the first logical row.
   row_step must be positive. Block scales use finite UE4M3 codes 0..126.
   scale is the finite per-expert multiplier. Data must be 4-byte aligned.
   Callers own and validate descriptor contents, selected IDs and buffer sizes. */
typedef struct nvfp4_matrix {
    const uint8_t *data;
    const uint8_t *scales;
    int32_t row_step;
    float scale;
} nvfp4_matrix;

typedef enum nvfp4_activation {
    NVFP4_SWIGLU = 0,
    NVFP4_SITU = 1
} nvfp4_activation;

/* rows, cols and slots are positive; slots <= 65535. input_stride is in
   FP16 elements: 0 broadcasts x[cols], otherwise >= cols. Results are
   contiguous FP32 [slots][rows]. All calls enqueue on the supplied stream. */
NVFP4_API int nvfp4_expert_gemv(const nvfp4_matrix *bank, const int32_t *ids,
    int rows, int cols, int slots, const uint16_t *x, int input_stride,
    float *out, void *stream);

/* Separate banks may reference separate, stacked or interleaved weights.
   Both project the same FP16 x[cols] and return FP32 out[slots][rows].
   SITU requires positive finite beta and limit; SwiGLU ignores them. */
NVFP4_API int nvfp4_gate_up(const nvfp4_matrix *gate, const nvfp4_matrix *up,
    const int32_t *ids, int rows, int cols, int slots, const uint16_t *x,
    nvfp4_activation activation, float beta, float limit, float *out, void *stream);

/* Output is FP32 [rows]. router[slot] weights the projection in slot order. */
NVFP4_API int nvfp4_weighted_down(const nvfp4_matrix *bank, const int32_t *ids,
    int rows, int cols, int slots, const uint16_t *x, int input_stride,
    const float *router, float *out, void *stream);

/* Values match the corresponding GGML type IDs. */
typedef enum rdna_gguf_quant {
    RDNA_GGUF_Q4_K = 12,
    RDNA_GGUF_Q6_K = 14,
    RDNA_GGUF_MXFP4 = 39
} rdna_gguf_quant;

/* Dense Batch 1 GEMV on gfx1100. weights points to the original GGUF tensor
   payload with rows output rows and cols input elements per row. MXFP4 uses
   17 bytes per 32 elements, Q4_K uses 144 bytes per 256, and Q6_K uses 210
   bytes per 256. cols must be positive and divisible by the format's block
   width. row_stride is in bytes, or zero for tightly packed rows.
   x contains cols binary16 bit patterns. out receives rows cumulative FP32
   dot products. All buffers are device-resident, non-overlapping, and remain
   valid until the stream finishes. No caller workspace is needed. */
NVFP4_API int rdna_gguf_gemv(rdna_gguf_quant format, const uint8_t *weights,
    size_t row_stride, int rows, int cols, const uint16_t *x, float *out, void *stream);

/* Q4_K or Q6_K GEMV with an already quantized device input in GGML Q8_1
   layout (binary16 scale and scaled sum, followed by 32 signed bytes per
   block). All other arguments match rdna_gguf_gemv. */
NVFP4_API int rdna_gguf_gemv_q8_1(rdna_gguf_quant format, const uint8_t *weights,
    size_t row_stride, int rows, int cols, const void *x, float *out, void *stream);

/* Batch 1 routed MXFP4. Contiguous weights [experts][rows][cols], original
   GGUF tensor payload. IDs select matrices in slot order; invalid IDs
   yield zero output. Input stride is measured in FP16 elements (0 shares
   one vector); output is FP32 [slots][rows]. Device pointers and HIP stream
   follow the rdna_gguf_gemv contract. */
NVFP4_API int rdna_mxfp4_expert_gemv(const uint8_t *weights, const int32_t *ids,
    int experts, int rows, int cols, int slots, const uint16_t *x, int input_stride, float *out, void *stream);

enum {
    NVFP4_GROUPED_DOWN_COLUMNS = 1152,
    NVFP4_GROUPED_DOWN_ROWS = 2304,
    NVFP4_GROUPED_DOWN_TOP_K = 8,
    NVFP4_GROUPED_DOWN_MIN_TOKENS = 2,
    NVFP4_GROUPED_DOWN_MAX_TOKENS = 4,
    NVFP4_GROUPED_DOWN_Q8_1_MAX_TOKENS = 8
};

/* Size in bytes of an opaque, hipMalloc-aligned device workspace. One
   allocation of this size covers every supported token count. */
NVFP4_API size_t nvfp4_grouped_down_workspace_size(void);

/* Routed GGUF NVFP4 Down. `weights` points to a contiguous expert bank with
   expert_count matrices of 2304 rows and 1152 columns. Each row has 18 GGUF
   blocks of 36 bytes. `expert_scales` is a finite FP32 multiplier per expert,
   or NULL to use 1. `tokens` must be 2, 3, or 4. IDs are device int32_t
   [tokens][8], with an optional gap between rows. id_stride counts int32_t
   elements and must be >= 8.

   `input` and `output` are contiguous FP32 [tokens][8][1152] and
   [tokens][8][2304], respectively. Input is rounded to FP16 before FP32
   accumulation. Output retains the original slot order. An out-of-range
   ID yields a zero output vector. Repeated IDs are allowed and each slot
   still uses its own input vector. Apply router weights separately if needed.

   All buffers are device-resident, non-overlapping, and at least 4-byte
   aligned. Workspace may be reused in stream order. Concurrent launches on
   separate streams require separate workspace or external synchronization.
   This call enqueues work and returns a HIP launch status. Check completion
   on the given stream before accessing results or freeing buffers. A NULL
   stream selects the default stream. */
NVFP4_API int nvfp4_grouped_down_gguf_fp32(const uint8_t *weights, const float *expert_scales,
    int expert_count, const int32_t *ids, int id_stride, const float *input, float *output, int tokens,
    void *workspace, size_t workspace_bytes, void *stream);

/* Legacy device workspace size for the Q8_1 entry point at widths 2–4. */
NVFP4_API size_t nvfp4_grouped_down_q8_1_workspace_size(void);

/* Device workspace size for the given Q8_1 width, or 0 outside widths 2–8. */
NVFP4_API size_t nvfp4_grouped_down_q8_1_workspace_size_for_tokens(int tokens);

/* Grouped Down with prequantized GGML Q8_1 input. Each slot has 36 Q8_1
   blocks of 32 values. A block contains the binary16 scale and scaled sum
   followed by 32 signed bytes. q8_stride is the distance in blocks between
   adjacent slots, including across token boundaries. Use 36 for packed input
   or a larger value for padded input. The caller supplies the quantization.
   Supported token counts are 2–8. FP32 output, weights, IDs and stream
   behavior follow nvfp4_grouped_down_gguf_fp32. Query workspace for the
   intended width using nvfp4_grouped_down_q8_1_workspace_size_for_tokens. */
NVFP4_API int nvfp4_grouped_down_gguf_q8_1(const uint8_t *weights, const float *expert_scales,
    int expert_count, const int32_t *ids, int id_stride, const void *input_q8_1, int q8_stride, float *output,
    int tokens, void *workspace, size_t workspace_bytes, void *stream);

typedef enum rdna_grouped_gate_format {
    RDNA_GROUPED_GATE_NVFP4 = 0,
    RDNA_GROUPED_GATE_MXFP4 = 1
} rdna_grouped_gate_format;

typedef enum rdna_grouped_gate_activation {
    RDNA_GROUPED_GATE_SWIGLU = 0,
    RDNA_GROUPED_GATE_SITU = 1,
    RDNA_GROUPED_GATE_SWIGLU_OAI = 2
} rdna_grouped_gate_activation;

typedef struct rdna_grouped_gate_bank {
    const uint8_t *weights;
    size_t expert_stride;       /* bytes, 0 for a tightly packed bank */
    const float *expert_scales; /* optional [expert_count] */
    const float *bias;          /* optional contiguous [expert_count][rows] */
} rdna_grouped_gate_bank;

enum { RDNA_GROUPED_GATE_MAX_TOKENS = 8 };

/* Original workspace size for calls with 2–4 tokens. */
NVFP4_API size_t rdna_grouped_gate_up_workspace_size(void);

/* Workspace bytes for 2–8 tokens, or 0 for an unsupported token count. */
NVFP4_API size_t rdna_grouped_gate_up_workspace_size_for_tokens(int tokens);

/* Fused routed Gate + Up. Supply two host-side descriptors of device buffers.
   Weight rows are packed GGUF NVFP4 (cols a multiple of 64) or MXFP4 (multiple
   of 32). For each expert's stacked Gate and Up, point up.weights to the
   second half of expert zero and set both expert strides to the full expert
   size. Separate banks use their own strides. One prequantized GGML Q8_1
   vector per token is shared by all slots. q8_stride counts Q8_1 blocks.
   IDs are [tokens][top_k] with id_stride in int32_t elements. Supports 2–8
   tokens and top_k 1–8. Query workspace bytes with the token count above.
   FP32 output is [tokens][top_k][rows], with zero for
   an invalid expert ID. Repeated IDs are supported. SITU takes beta and
   limit, SWIGLU_OAI takes alpha and limit, and SWIGLU ignores both.
   All other buffer lifetime and stream rules follow Grouped Down. */
NVFP4_API int rdna_grouped_gate_up_q8_1(rdna_grouped_gate_format format,
    const rdna_grouped_gate_bank *gate, const rdna_grouped_gate_bank *up,
    int expert_count, int rows, int cols, int top_k, int tokens, const int32_t *ids, int id_stride,
    const void *input_q8_1, int q8_stride, rdna_grouped_gate_activation activation, float alpha_or_beta,
    float limit, float *output, void *workspace, size_t workspace_bytes, void *stream);

/* Dense NVFP4 projection on gfx1100. Original GGUF rows, cols a multiple of
   64. Supports 1–32 tokens. input_stride counts FP16 elements between tokens
   (>= cols). The finite multiplier applies after FP32 accumulation. Writes
   contiguous FP32 [tokens][rows]. No workspace is required. */
NVFP4_API int rdna_nvfp4_small_gemm_fp16(const uint8_t *weights, float scale,
    int rows, int cols, int tokens, const uint16_t *input, size_t input_stride,
    float *output, void *stream);

/* Routed NVFP4 projection on gfx1100. Workspace is reusable on the same
   stream, or independently allocated for each in-flight stream. */
NVFP4_API size_t rdna_nvfp4_grouped_gemm_workspace_size(void);

/* gfx1100 routed Split-K WMMA (v1.12). The packed GGUF NVFP4 weight
   bank is [experts][rows][cols / 64 blocks], with 36 bytes per block.
   Valid ranges are tokens 1..512, top_k 1..8, experts 1..256,
   rows 1..65536 and cols 64..65536 divisible by 64. IDs are [tokens][top_k]
   with id_stride in int32 elements. x contains contiguous binary16 bit
   patterns per token (per_slot=0) or per routing slot (per_slot=1).
   out is contiguous [tokens][top_k][rows] in FP32. Invalid expert IDs
   produce zero rows. gains optionally scales the output per expert.
   Scratch is reusable in stream order, must be 4-byte aligned, and the
   size query returns zero outside the supported ranges. All buffers are
   device memory and must remain live until the caller's HIP stream completes. */
NVFP4_API size_t rdna_nvfp4_routed_split_k_workspace_size(int tokens, int top_k, int experts);
NVFP4_API int rdna_nvfp4_routed_split_k_fp16(const uint8_t *weights, const float *gains, int experts,
    int rows, int cols, int tokens, int top_k, const int32_t *ids, size_t id_stride, const uint16_t *x,
    float *out, void *scratch, size_t scratch_bytes, int per_slot, void *stream);

/* Supports 1–32 tokens and 1–8 selections per token. All experts share rows
   and cols. expert_stride counts bytes (0 for tightly packed); expert_scales
   is an optional device array of finite multipliers. ids is token-major with
   id_stride >= top_k, in int32_t elements.
   input_stride counts FP16 elements between tokens when per_slot is 0,
   or between consecutive token/slot pairs when per_slot is 1. It must be
   >= cols. Outputs are contiguous FP32 [tokens][top_k][rows] in the original
   routing order. Repeated IDs are supported; invalid IDs produce zeros.
   Weight and workspace pointers require 4-byte alignment, and stride between
   weight matrices must be a multiple of 4. Use a separate output buffer.
   There is no router weighting. Calls enqueue on the passed HIP stream. */
NVFP4_API int rdna_nvfp4_grouped_gemm_fp16(const uint8_t *weights, size_t expert_stride,
    const float *expert_scales, int expert_count, int rows, int cols, int tokens, int top_k,
    const int32_t *ids, size_t id_stride, const uint16_t *input, size_t input_stride, int per_slot,
    float *output, void *workspace, size_t workspace_bytes, void *stream);

/* Adaptive variant with the same arguments and workspace. Uses independent
   per-slot GEMV below 8 tokens. At wider batches it selects grouped GEMM if
   grouping removes at least one quarter of the weight tiles. Route selection
   reads the device IDs on the passed stream and requires no host sync. */
NVFP4_API int rdna_nvfp4_grouped_gemm_auto_fp16(const uint8_t *weights, size_t expert_stride,
    const float *expert_scales, int expert_count, int rows, int cols, int tokens, int top_k,
    const int32_t *ids, size_t id_stride, const uint16_t *input, size_t input_stride, int per_slot,
    float *output, void *workspace, size_t workspace_bytes, void *stream);

/* Routed GGUF MXFP4 projection on gfx1100. Uses 17-byte blocks of 32 values
   (E8M0 scale, then E2M1 codes), with tightly packed rows and cols divisible
   by 32. Expert stride is in bytes, or 0 for tightly packed experts.
   Tokens, top_k, ID/input strides, per_slot, output order and invalid-ID
   handling follow rdna_nvfp4_grouped_gemm_fp16. MXFP4 has no expert scale
   argument. Workspace needs 4-byte alignment and can be reused on the same
   HIP stream. Results are FP32 and need not bit-match independent GEMV. */
NVFP4_API size_t rdna_mxfp4_grouped_gemm_workspace_size(void);
NVFP4_API int rdna_mxfp4_grouped_gemm_fp16(const uint8_t *weights, size_t expert_stride,
    int expert_count, int rows, int cols, int tokens, int top_k,
    const int32_t *ids, size_t id_stride, const uint16_t *input, size_t input_stride, int per_slot,
    float *output, void *workspace, size_t workspace_bytes, void *stream);

#ifdef __cplusplus
}
#endif
#endif
