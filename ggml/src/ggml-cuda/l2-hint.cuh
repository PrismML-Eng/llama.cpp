#pragma once

#include <cstddef>

// L2 prefetch hint: weights of the next PTQ1_0 mat-vec in the graph, set by the node loop before it dispatches a node,
// read by the PTQ1_0 mat-vec launcher (same thread). nullptr = no hint.
struct ggml_cuda_l2_hint_t {
    const char * ptr   = nullptr;
    size_t       bytes = 0;
};
extern thread_local ggml_cuda_l2_hint_t g_ggml_cuda_l2_hint;

// Optional fused out_scale pointer for PTQ1_G mat-vec (same thread-local pattern as g_ggml_cuda_l2_hint).
extern thread_local const float * g_ggml_cuda_ptq1_g_out_scale;
