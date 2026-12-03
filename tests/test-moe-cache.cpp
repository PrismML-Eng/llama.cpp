// unit tests of the slot planning of the MoE expert cache (src/llama-moe-cache-slru.h)
//
// the cache keeps the experts of host-resident MoE layers in a pool of device slots. for each ubatch, plan() maps the
// selected experts of a layer to slots, returns the experts that must be uploaded, and the slot map of the layer then
// remaps the expert ids to slot indices for MUL_MAT_ID. these tests simulate the device banks to check that the remapped
// ids always read the right expert, and check the replacement policy.

#include "../src/llama-moe-cache-slru.h"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <vector>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
            exit(1);                                                             \
        }                                                                        \
    } while (0)

namespace {

// a cache over n_layer layers with a simulated bank: bank[slot] = key of the expert uploaded to the slot
struct sim {
    int32_t n_layer;
    int32_t n_expert;
    moe_cache_slru slru;
    std::vector<std::vector<int32_t>> maps; // slot maps, -1 = not cached
    std::vector<int32_t> bank;
    std::vector<moe_cache_slru::fill> fills;
    size_t n_hit  = 0;
    size_t n_fill = 0;

    sim(int32_t n_layer, int32_t n_expert, int32_t n_slots) : n_layer(n_layer), n_expert(n_expert) {
        slru.init(n_layer, n_expert, n_slots);
        maps.assign(n_layer, std::vector<int32_t>(n_expert, -1));
        for (int32_t il = 0; il < n_layer; ++il) {
            slru.slot_map[il] = maps[il].data();
        }
        bank.assign(n_slots, -1);
    }

    // plan, upload, then check that every remapped id reads its expert
    bool step(int32_t il, const std::vector<int32_t> & ids) {
        if (!slru.plan(il, ids.data(), ids.size(), fills, n_hit)) {
            return false;
        }
        n_fill = fills.size();
        for (const auto & f : fills) {
            CHECK(f.slot >= 0 && f.slot < slru.n_slots);
            bank[f.slot] = il*n_expert + f.expert;
        }
        for (int32_t e : ids) {
            const int32_t s = maps[il][e]; // the remapped id seen by MUL_MAT_ID
            CHECK(s >= 0 && s < slru.n_slots);
            CHECK(bank[s] == il*n_expert + e);
        }
        check_invariants();
        return true;
    }

    // the slot maps and key_of describe the same one-to-one mapping
    void check_invariants() const {
        std::set<int32_t> used;
        for (int32_t il = 0; il < n_layer; ++il) {
            for (int32_t e = 0; e < n_expert; ++e) {
                const int32_t s = maps[il][e];
                if (s < 0) {
                    continue;
                }
                CHECK(used.insert(s).second);
                CHECK(slru.key_of[s] == il*n_expert + e);
            }
        }
        for (int32_t s = 0; s < slru.n_slots; ++s) {
            if (slru.key_of[s] >= 0) {
                CHECK(used.count(s) == 1);
            }
        }
        CHECK(slru.n_protected <= slru.n_slots/2);
    }

    bool cached(int32_t il, int32_t e) const { return maps[il][e] >= 0; }
};

void test_fill_and_hit() {
    sim c(1, 16, 4);

    // duplicates are uploaded once, misses are sorted so consecutive experts get consecutive slots
    CHECK(c.step(0, { 3, 1, 3, 2 }));
    CHECK(c.n_fill == 3 && c.n_hit == 0);
    CHECK(c.fills[0].expert == 1 && c.fills[1].expert == 2 && c.fills[2].expert == 3);
    CHECK(c.fills[1].slot == c.fills[0].slot + 1 && c.fills[2].slot == c.fills[1].slot + 1);

    CHECK(c.step(0, { 2, 3, 1 }));
    CHECK(c.n_fill == 0 && c.n_hit == 3);

    CHECK(c.step(0, { 1, 9 }));
    CHECK(c.n_fill == 1 && c.n_hit == 1);
    printf("  fill and hit: OK\n");
}

void test_never_evict_selected() {
    sim c(1, 32, 4);
    CHECK(c.step(0, { 0, 1, 2, 3 }));
    // the oldest slots hold 0 and 1, but they are selected again, so 2 and 3 must be evicted
    CHECK(c.step(0, { 0, 1, 10, 11 }));
    CHECK(c.n_fill == 2 && c.n_hit == 2);
    CHECK(c.cached(0, 0) && c.cached(0, 1) && !c.cached(0, 2) && !c.cached(0, 3));
    // a full turnover
    CHECK(c.step(0, { 20, 21, 22, 23 }));
    CHECK(c.n_fill == 4 && c.n_hit == 0);
    printf("  never evict selected experts: OK\n");
}

void test_too_many_distinct() {
    sim c(1, 32, 4);
    CHECK(c.step(0, { 1, 2, 3, 4 }));
    // 5 distinct experts do not fit: plan fails and leaves the cache unchanged
    CHECK(!c.step(0, { 5, 6, 7, 8, 9 }));
    CHECK(c.step(0, { 1, 2, 3, 4 }));
    CHECK(c.n_hit == 4);
    // repeated ids count once
    CHECK(c.step(0, { 5, 5, 6, 6, 7, 7, 8, 8 }));
    printf("  too many distinct experts: OK\n");
}

void test_layers_share_pool() {
    sim c(2, 8, 4);
    CHECK(c.step(0, { 0, 1, 2, 3 }));
    // layer 1 evicts slots of layer 0, which must be unmapped there
    CHECK(c.step(1, { 0, 1 }));
    int n0 = 0;
    for (int e = 0; e < 8; ++e) {
        n0 += c.cached(0, e);
    }
    CHECK(n0 == 2);
    CHECK(c.cached(1, 0) && c.cached(1, 1));
    printf("  layers share the slot pool: OK\n");
}

void test_scan_resistance() {
    // an expert hit twice is protected, a stream of one-off experts only cycles through probation
    sim c(1, 256, 8);
    CHECK(c.step(0, { 7 }));
    CHECK(c.step(0, { 7 }));
    for (int32_t e = 100; e < 140; ++e) {
        CHECK(c.step(0, { e }));
    }
    CHECK(c.cached(0, 7));
    printf("  scan resistance: OK\n");
}

void test_random() {
    std::mt19937 rng(42);
    for (int iter = 0; iter < 20; ++iter) {
        const int32_t n_layer  = 1 + rng() % 4;
        const int32_t n_expert = 8 + rng() % 120;
        const int32_t n_used   = 1 + rng() % 8;
        const int32_t n_slots  = n_used + rng() % (n_layer*n_expert);
        sim c(n_layer, n_expert, n_slots);

        // skewed routing, like real MoE layers
        std::vector<double> weights(n_expert);
        for (int32_t e = 0; e < n_expert; ++e) {
            weights[e] = 1.0/(1 + e);
        }
        std::discrete_distribution<int32_t> pick(weights.begin(), weights.end());

        size_t hits = 0;
        size_t total = 0;
        for (int step = 0; step < 2000; ++step) {
            const int32_t il       = rng() % n_layer;
            const int32_t n_tokens = 1 + rng() % 4;
            std::vector<int32_t> ids;
            for (int32_t t = 0; t < n_tokens; ++t) {
                std::set<int32_t> sel;
                while ((int32_t) sel.size() < std::min(n_used, n_expert)) {
                    sel.insert(pick(rng));
                }
                ids.insert(ids.end(), sel.begin(), sel.end());
            }
            const size_t n_distinct = std::set<int32_t>(ids.begin(), ids.end()).size();
            const bool ok = c.step(il, ids);
            CHECK(ok == (n_distinct <= (size_t) n_slots));
            if (ok) {
                CHECK(c.n_hit + c.n_fill == n_distinct);
                hits  += c.n_hit;
                total += n_distinct;
            }
        }
        if (n_slots >= n_layer*n_expert) {
            // everything fits: only cold misses
            CHECK(total - hits <= (size_t) n_layer*n_expert);
        }
    }
    printf("  random requests: OK\n");
}

} // namespace

int main() {
    printf("test-moe-cache:\n");
    test_fill_and_hit();
    test_never_evict_selected();
    test_too_many_distinct();
    test_layers_share_pool();
    test_scan_resistance();
    test_random();
    printf("all tests passed\n");
    return 0;
}
