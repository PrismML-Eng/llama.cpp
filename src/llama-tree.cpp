// tree check: see llama-tree.h
#include "llama-tree.h"
#include "llama-batch.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

llama_tree_info & llama_tree_get() { static llama_tree_info t; return t; }

bool llama_tree_lean() {
    static const bool on = [] { const char * v = getenv("DAILY4B_TREE_LEAN"); return v && atoi(v) == 1; }();
    return on;
}

bool llama_tree_on(const llama_ubatch & ub) {
    const auto & t = llama_tree_get();
    return t.active && (int32_t) ub.n_tokens == t.n && ub.n_seqs == 1;
}

bool llama_tree_build(llama_tree_info & t, const int32_t * parent, int32_t n, int32_t d_conv) {
    if (n < 1 || parent[0] != -1 || d_conv < 1) { return false; }
    t.n = n; t.d_conv = d_conv; t.parent.assign(parent, parent + n); t.depth.assign(n, 0);
    std::vector<int32_t> nch(n, 0);
    for (int32_t i = 1; i < n; ++i) {
        const int32_t p = parent[i];
        if (p < 0 || p >= i) { return false; }
        t.depth[i] = t.depth[p] + 1;
        if (t.depth[i] < t.depth[i - 1]) { return false; }   // breadth-first: positions never decrease
        nch[p]++;
    }
    // the gated delta net's walk: depth first, children in row order; before a node whose parent was not the node just before, the
    // state is restored from level depth(parent); after a node with 2+ children it is saved at level depth(node) (that level is
    // only reused after the node's whole subtree)
    std::vector<std::vector<int32_t>> ch(n);
    for (int32_t i = 1; i < n; ++i) { ch[parent[i]].push_back(i); }
    std::vector<int32_t> ord, todo = { 0 };
    while (!todo.empty()) {
        const int32_t u = todo.back(); todo.pop_back(); ord.push_back(u);
        for (auto it = ch[u].rbegin(); it != ch[u].rend(); ++it) { todo.push_back(*it); }
    }
    int32_t d_real = 0;
    for (int32_t i = 0; i < n; ++i) { d_real = std::max(d_real, t.depth[i] + 1); }
    // the walk keeps at most 16 levels of saved states. Dmax is fixed so that the shape of the graph (and of the commit) does
    // not depend on how deep this tree is: a deeper or shallower tree reuses the same graphs
    t.Dmax = 16;
    if (d_real > t.Dmax) { return false; }
    t.trav.assign((size_t) 3 * n, -1);
    for (int32_t j = 0; j < n; ++j) {
        const int32_t u = ord[j];
        t.trav[j] = u;
        if (j > 0 && parent[u] != ord[j - 1]) { t.trav[n + j] = t.depth[parent[u]]; }
        if (ch[u].size() >= 2) { t.trav[2 * n + j] = t.depth[u]; }
    }
    t.win.assign((size_t) n * d_conv, 0);
    for (int32_t i = 0; i < n; ++i) {
        std::vector<int32_t> anc;   // newest first: the node, its parent, ...
        for (int32_t j = i; j >= 0; j = t.parent[j]) { anc.push_back(j); }
        for (int32_t k = 0; k < d_conv; ++k) {
            const int32_t row = k < (int32_t) anc.size() ? (d_conv - 1) + anc[k] : (d_conv - 1) - (k - (int32_t) anc.size() + 1);
            t.win[(size_t) i * d_conv + (d_conv - 1 - k)] = row;
        }
    }
    t.tag = (((uint64_t) n << 32) ^ (uint64_t) d_conv) | 1ull;   // the shape only
    return true;
}

void llama_tree_patch_mask(ggml_tensor * mask, const llama_tree_info & t) {
    const int64_t n_kv = mask->ne[0];
    std::vector<char> anc(t.n);
    for (int32_t i = 0; i < t.n; ++i) {
        std::fill(anc.begin(), anc.end(), 0);
        for (int32_t j = i; j >= 0; j = t.parent[j]) { anc[j] = 1; }
        for (int32_t j = 0; j < t.n; ++j) {
            if (anc[j]) { continue; }
            const int64_t idx = (int64_t) i * n_kv + (int64_t) t.cells[j];
            if (mask->type == GGML_TYPE_F16) {
                ((ggml_fp16_t *) mask->data)[idx] = ggml_fp32_to_fp16(-INFINITY);
            } else {
                ((float *) mask->data)[idx] = -INFINITY;
            }
        }
    }
}
