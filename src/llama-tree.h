#pragma once
// daily4b tree (2026-10-15): one target pass over a tree of guesses instead of one chain (see llama_set_tree in llama.h).
//   attention : a node sees the context and its own ancestors (mask patched after the normal one)
//   recurrent : per-token work once per node; short conv on each node's own window; the gated delta net once per root-to-leaf
//               path from the committed state (exact: every node as if its path were decoded alone); nothing written back
//   commit    : accepted path's KV cells stay, other tree cells freed; state after the path computed from kept per-node inputs
#include <cstdint>
#include <vector>

struct ggml_tensor;
struct ggml_context;
struct ggml_backend_buffer;
struct llama_ubatch;

struct llama_tree_info {
    bool     active = false;   // the next decode of `n` tokens of one sequence is this tree
    int32_t  n = 0, d_conv = 4, Dmax = 0;   // Dmax: 8 / 16 >= the deepest path (graph shape, commit length, walk levels)
    int32_t  pos0 = 0;         // position of the root (filled by the mask hook)
    uint64_t tag = 0;          // graph shape (n, Dmax): graphs are reused across trees of the same size
    std::vector<int32_t> parent, depth;
    std::vector<int32_t> trav;   // [3 * n] the gated delta net's walk (ggml-cuda gated_delta_net_tree_cuda): depth-first order |
                                 // level to restore the state from before the node (-1: its parent was just before) | level to save at
    std::vector<int32_t> win;    // [n * d_conv] rows of [conv state (d_conv-1, oldest first) | node 0 .. n-1], oldest first
    std::vector<uint32_t> cells; // KV cell of each node in the last tree decode
    // shapes seen by the graph (for the commit)
    int64_t q_heads = 0, g_ne0 = 1, conv_ch = 0;
    // per layer (nullptr for attention layers): each node's gated-delta-net inputs and conv input, the committed state and conv state
    int32_t n_cap = 0;
    ggml_context * st_ctx = nullptr;
    ggml_backend_buffer * st_buf = nullptr;
    std::vector<ggml_tensor *> st_q, st_k, st_v, st_g, st_b, st_cx, st_s0;   // st_cx [C, d_conv-1+cap]: conv state rows | node rows
    // daily4b tree_lean (DAILY4B_TREE_LEAN=1): the tree pass's own tensors the commit reads in place (kept alive as outputs), and the
    // cache row of the starting state the tree pass read (rs_direct)
    std::vector<ggml_tensor *> rf_q, rf_k, rf_v, rf_g, rf_b, rf_cx;
    int32_t s0_row = -1;
};
bool llama_tree_lean();

llama_tree_info & llama_tree_get();
bool llama_tree_on(const llama_ubatch & ub);
bool llama_tree_build(llama_tree_info & t, const int32_t * parent, int32_t n, int32_t d_conv);
void llama_tree_patch_mask(ggml_tensor * mask, const llama_tree_info & t);
