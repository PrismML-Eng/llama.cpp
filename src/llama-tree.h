#pragma once

// Tree check: one target pass over a tree of guesses instead of one chain (see llama_set_tree in llama.h), for hybrid
// models (attention + gated delta net layers).
//   attention : a node sees the context and its own ancestors (the mask is patched after the normal one)
//   recurrent : the short conv runs on each node's own window of time steps, and the gated delta net walks the tree once
//               from the committed state, so every node is computed as if its root-to-node path were decoded alone as a
//               chain. Nothing is written back to the recurrent memory.
//   commit    : the accepted path's KV cells stay and the other tree cells are freed; the recurrent and conv state after
//               the path are computed from the pass's own per-node tensors and written to the sequence's cache row.
//
// The tree logic is ported from https://github.com/Tudor-projs/bonsai-2.5-speed (CUDA/HIP).

#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdint>
#include <vector>

struct llama_ubatch;

// the tree of one context: its shape, what the pass recorded for the commit, and the commit graph
struct llama_tree {
    ~llama_tree();

    bool     active = false;   // the next decode of `n` tokens of one sequence is this tree
    int32_t  n = 0, d_conv = 4;
    int32_t  pos0 = 0;         // position of the root (set with the pass's inputs)
    uint64_t tag = 0;          // graph shape: graphs are reused across trees of the same size
    std::vector<int32_t> parent, depth;
    // [3 * n] the gated delta net's walk: the nodes depth-first | level to restore the state from before the node (-1: its
    // parent was just before) | level to save the state at after the node (-1: none)
    std::vector<int32_t> trav;
    // [n * d_conv] the time steps of each node's conv window, oldest first: w < d_conv - 1 is step w of the committed conv
    // state, w >= d_conv - 1 is node w - (d_conv - 1)
    std::vector<int32_t> win;
    std::vector<uint32_t> cells;   // KV cell of each node in the last tree decode
    int32_t s0_row = -1;           // recurrent cache row the pass read its state from (set with the pass's inputs)

    // per layer (nullptr for attention layers): the pass's own tensors, kept alive as outputs; the commit reads them in place
    std::vector<ggml_tensor *> rf_q, rf_k, rf_v, rf_g, rf_b, rf_cx;
    int64_t g_ne0 = 1;             // gate width seen by the graph (the tree needs scalar gates)

    // the commit graph (see llama_tree_commit); it points at the pass's tensors, so `sig` says where they were
    ggml_context * gc     = nullptr;
    ggml_cgraph *  gf     = nullptr;
    ggml_gallocr_t galloc = nullptr;
    ggml_backend_t be     = nullptr;
    ggml_tensor *  c_trav = nullptr, * c_cidx = nullptr, * c_rows = nullptr;
    uint64_t       sig    = 0;
};

// the saved states of the walk: a tree deeper than this is refused
#define LLAMA_TREE_MAX_LEVELS 16

// true when `ub` is the decode of the tree set on `t`
bool llama_tree_on(const llama_tree * t, const llama_ubatch & ub);
bool llama_tree_build(llama_tree & t, const int32_t * parent, int32_t n, int32_t d_conv);
void llama_tree_patch_mask(ggml_tensor * mask, const llama_tree & t);
