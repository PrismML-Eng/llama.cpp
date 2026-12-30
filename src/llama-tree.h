#pragma once

// Tree check: one decode verifies a tree of draft tokens instead of a chain (llama_set_tree in llama-ext.h), for hybrid
// models (attention + gated delta net layers).
//   attention : a node sees the context and its own ancestors (the mask is patched after the normal one)
//   recurrent : the conv runs on each node's own window of time steps and the gated delta net walks the tree
//               (ggml_gated_delta_net_tree), so a node is computed as if its root-to-node path were decoded alone.
//               The decode writes nothing to the recurrent memory.
//   commit    : the accepted path keeps its KV cells, and the recurrent state after it is computed from the tensors
//               of the decode.
// The approach is ported from https://github.com/Tudor-projs/bonsai-2.5-speed (CUDA/HIP).

#include "ggml-cpp.h"

#include <cstdint>
#include <vector>

struct llama_tree {
    bool    active     = false; // armed for the next decode
    bool    evaluating = false; // the verified full ubatch is being submitted
    bool    ready      = false; // decoded successfully and awaiting commit
    int32_t n          = 0;
    std::vector<int32_t> parent, depth;
    std::vector<int32_t> walk; // [3 * n] see ggml_gated_delta_net_tree
    std::vector<int32_t> win;  // [n * d_conv] time steps of each node's conv window, oldest first: step w < d_conv - 1
                               // is step w of the stored conv state, the others are node w - (d_conv - 1)

    // set by the tree decode
    int32_t seq_id = -1; // sequence owning this tree pass
    int32_t pos0   = 0;  // position of the root
    int32_t s0_row = -1; // recurrent cache row the decode read its state from
    std::vector<uint32_t> cells; // KV cell of each node

    // graph tensors of the tree decode. The per layer ones are kept as outputs so the commit can read them.
    struct layer {
        ggml_tensor * q, * k, * v, * g, * b;
        ggml_tensor * conv; // [channels, d_conv - 1 + n] the time steps `win` indexes
    };
    ggml_tensor * inp_win  = nullptr;
    ggml_tensor * inp_walk = nullptr;
    std::vector<layer> layers; // by layer, q == nullptr for attention layers

    // the commit graph runs on the backend that holds the recurrent state
    ggml_backend_t   backend = nullptr;
    ggml_gallocr_ptr galloc;
};

bool llama_tree_build(llama_tree & t, const int32_t * parent, int32_t n, int32_t d_conv);

// among the cells of the tree, a node attends only to its ancestors and itself
void llama_tree_patch_mask(ggml_tensor * mask, const llama_tree & t);
