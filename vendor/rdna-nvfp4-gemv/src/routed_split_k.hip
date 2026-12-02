#include "nvfp4_hip.h"
#include "nvfp4_routed_split_k.cuh"

#include <limits>

using namespace rdna_nvfp4_routed;

extern "C" size_t rdna_nvfp4_routed_split_k_workspace_size(int tokens, int top_k, int experts) {
    return workspace_size(tokens, top_k, experts);
}

extern "C" int rdna_nvfp4_routed_split_k_fp16(const uint8_t *weights, const float *gains, int experts,
    int rows, int cols, int tokens, int top_k, const int32_t *ids, size_t id_stride, const uint16_t *x,
    float *out, void *scratch, size_t scratch_bytes, int per_slot, void *stream) {
    const size_t required = workspace_size(tokens, top_k, experts);
    if (!required || !weights || !ids || !x || !out || !scratch || scratch_bytes < required ||
        reinterpret_cast<uintptr_t>(weights) % alignof(Nvfp4Block) ||
        reinterpret_cast<uintptr_t>(gains) % alignof(float) ||
        reinterpret_cast<uintptr_t>(ids) % alignof(int32_t) ||
        reinterpret_cast<uintptr_t>(x) % alignof(uint16_t) ||
        reinterpret_cast<uintptr_t>(out) % alignof(float) ||
        reinterpret_cast<uintptr_t>(scratch) % alignof(int) ||
        rows < 1 || rows > 65536 || cols < 64 || cols > 65536 || cols % 64 ||
        id_stride < size_t(top_k) || id_stride > size_t(std::numeric_limits<int>::max()) ||
        (per_slot != 0 && per_slot != 1))
        return hipErrorInvalidValue;

    const int assignments = tokens * top_k;
    const Routes routes = workspace_routes(scratch, assignments, experts);
    const auto hip_stream = static_cast<hipStream_t>(stream);
    auto status = hipMemsetAsync(routes.tile_count, 0, sizeof(int), hip_stream);
    if (status != hipSuccess)
        return status;
    prepare_routes<32><<<experts + 1, route_threads, 0, hip_stream>>>(
        ids, id_stride, top_k, assignments, experts, routes);
    status = hipGetLastError();
    if (status != hipSuccess)
        return status;

    const dim3 grid(1 + (rows - 1) / 16, min(assignments, assignments / 32 + experts + 1));
    project_split<4, false><<<grid, 128, 0, hip_stream>>>(reinterpret_cast<const Nvfp4Block *>(weights),
        gains, x, nullptr, out, rows, cols, per_slot ? 1 : top_k, routes);
    return hipGetLastError();
}
