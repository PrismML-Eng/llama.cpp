#include "llama-tree.h"

#include "ggml.h"

#include <cmath>

bool llama_tree_build(llama_tree & t, const int32_t * parent, int32_t n, int32_t d_conv) {
    if (!parent || n < 1 || d_conv < 1 || parent[0] != -1) {
        return false;
    }
    t.n = n;
    t.parent.assign(parent, parent + n);
    t.depth.assign(n, 0);

    std::vector<std::vector<int32_t>> children(n);
    for (int32_t i = 1; i < n; ++i) {
        const int32_t p = parent[i];
        if (p < 0 || p >= i) {
            return false;
        }
        t.depth[i] = t.depth[p] + 1;
        if (t.depth[i] < t.depth[i - 1] || t.depth[i] >= GGML_GDN_TREE_MAX_LEVELS) {
            return false; // breadth-first order, so that positions never decrease
        }
        children[p].push_back(i);
    }

    // depth-first walk. A node whose parent was not the step before loads the state its parent saved, and a node with
    // several children saves its state at the level of its depth, which is free until its subtree is done.
    t.walk.assign((size_t) 3 * n, -1);
    std::vector<int32_t> todo = { 0 };
    for (int32_t j = 0, prev = -1; !todo.empty(); prev = t.walk[j++]) {
        const int32_t u = todo.back();
        todo.pop_back();
        todo.insert(todo.end(), children[u].rbegin(), children[u].rend());
        t.walk[j] = u;
        if (j > 0 && parent[u] != prev) {
            t.walk[n + j] = t.depth[parent[u]];
        }
        if (children[u].size() > 1) {
            t.walk[2 * n + j] = t.depth[u];
        }
    }

    // the window of a node, newest step first: the node, its ancestors, then the stored conv state
    t.win.resize((size_t) n * d_conv);
    for (int32_t i = 0; i < n; ++i) {
        int32_t node = i, state = d_conv - 1;
        for (int32_t k = d_conv - 1; k >= 0; --k) {
            t.win[(size_t) i * d_conv + k] = node >= 0 ? d_conv - 1 + node : --state;
            node = node >= 0 ? parent[node] : node;
        }
    }
    return true;
}

void llama_tree_patch_mask(ggml_tensor * mask, const llama_tree & t) {
    const int64_t n_kv = mask->ne[0];
    std::vector<bool> anc(t.n);
    for (int32_t i = 0; i < t.n; ++i) {
        anc.assign(t.n, false);
        for (int32_t j = i; j >= 0; j = t.parent[j]) {
            anc[j] = true;
        }
        for (int32_t j = 0; j < t.n; ++j) {
            if (anc[j]) {
                continue;
            }
            const int64_t idx = i * n_kv + t.cells[j];
            if (mask->type == GGML_TYPE_F16) {
                ((ggml_fp16_t *) mask->data)[idx] = ggml_fp32_to_fp16(-INFINITY);
            } else {
                ((float *) mask->data)[idx] = -INFINITY;
            }
        }
    }
}
