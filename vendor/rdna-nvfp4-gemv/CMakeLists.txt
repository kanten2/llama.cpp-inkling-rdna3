enable_language(HIP)
add_library(nvfp4_hip SHARED src/nvfp4_gemv.hip src/expert.hip src/gguf_gemv.hip
    src/grouped_down.hip src/grouped_gate_up.hip src/grouped_gemm.hip src/routed_split_k.hip)
target_compile_definitions(nvfp4_hip PRIVATE NVFP4_BUILD_SHARED)
target_include_directories(nvfp4_hip PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
set_target_properties(nvfp4_hip PROPERTIES VERSION 1.12.0 SOVERSION 1 HIP_STANDARD 17
    HIP_STANDARD_REQUIRED YES HIP_ARCHITECTURES gfx1100 HIP_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES)
