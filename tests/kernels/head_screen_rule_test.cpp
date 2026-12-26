// tests/kernels/head_screen_rule_test.cpp - head_screen_rule (head_screen.hpp): which draws a list of the best rows
// suffices for, and which rows they need.
#include "basalt/kernels/head_screen.hpp"

#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <string>

namespace k = basalt::kernels;

namespace {
int g_fail = 0;
constexpr int kVocab = 1000;

k::SamplerParams plain() {   // every cut off: temperature alone
    k::SamplerParams p;
    p.top_k = 0;
    p.top_p = 1.0f;
    return p;
}
void takes(const std::string& what, const std::function<void(k::SamplerParams&)>& set, int rank, float below) {
    k::SamplerParams p = plain();
    set(p);
    k::HeadScreenRule r;
    const bool ok = k::head_screen_rule(p, kVocab, r) && r.rank == rank &&
                    (below < 0.0f ? r.below < 0.0f : r.below >= below && r.below <= below + 1e-3f);
    if (!ok) {
        ++g_fail;
        std::printf("FAIL %s: rank %d, below %g\n", what.c_str(), (int) r.rank, (double) r.below);
    }
}
void refuses(const std::string& what, const std::function<void(k::SamplerParams&)>& set) {
    k::SamplerParams p = plain();
    set(p);
    k::HeadScreenRule r;
    if (k::head_screen_rule(p, kVocab, r)) {
        ++g_fail;
        std::printf("FAIL %s: taken with rank %d, below %g\n", what.c_str(), (int) r.rank, (double) r.below);
    }
}
}  // namespace

int main() {
    using P = k::SamplerParams;
    const float none = -1.0f;
    static float bias[1];
    static uint32_t mask[1];
    static int32_t ids[1];
    static float probs[1];
    takes("greedy", [](P& p) { p.greedy = true; }, 0, 0.0f);
    takes("temperature 0, whatever the cuts", [](P& p) { p.temperature = 0.0f; p.top_k = 500; p.top_p = 0.5f; }, 0, 0.0f);
    takes("min_p alone", [](P& p) { p.min_p = 0.005f; }, 0, std::log(200.0f));
    takes("min_p 1", [](P& p) { p.min_p = 1.0f; }, 0, 0.0f);
    takes("min_p behind a long top_k", [](P& p) { p.min_p = 0.1f; p.top_k = 65; }, 0, std::log(10.0f));
    takes("min_p behind a short top_k", [](P& p) { p.min_p = 0.1f; p.top_k = 64; }, 64, std::log(10.0f));
    takes("min_p, then temperature's variants", [](P& p) { p.min_p = 0.1f; p.dyna_high = 2.0f; p.smooth_factor = 0.3f; p.xtc_prob = 0.5f; }, 0, std::log(10.0f));
    takes("top_k", [](P& p) { p.top_k = 20; }, 20, none);
    takes("top_k, top_p", [](P& p) { p.top_k = 40; p.top_p = 0.9f; }, 40, none);
    takes("top_p cuts before min_p", [](P& p) { p.top_k = 40; p.top_p = 0.9f; p.min_p = 0.1f; }, 40, none);
    takes("the list filters read the top_k list", [](P& p) { p.top_k = 30; p.min_p = 0.1f; p.typical_p = 0.9f; }, 30, none);
    takes("top_a", [](P& p) { p.top_k = 30; p.min_p = 0.1f; p.top_a = 0.2f; }, 30, none);
    takes("tail-free", [](P& p) { p.top_k = 30; p.min_p = 0.1f; p.tfs_z = 0.9f; }, 30, none);
    takes("filters at their off values", [](P& p) { p.top_k = 30; p.min_p = 0.1f; p.tfs_z = 1.0f; p.typical_p = 1.0f; }, 30, std::log(10.0f));
    refuses("temperature alone", [](P&) {});
    refuses("top_p over the vocabulary", [](P& p) { p.top_p = 0.95f; });
    refuses("top_p over the vocabulary, then min_p", [](P& p) { p.top_p = 0.95f; p.min_p = 0.05f; });
    refuses("a long top_k", [](P& p) { p.top_k = 65; });
    refuses("a long top_k under top_p", [](P& p) { p.top_k = 100; p.top_p = 0.9f; p.min_p = 0.1f; });
    refuses("a filter over a long list", [](P& p) { p.top_k = 100; p.min_p = 0.1f; p.typical_p = 0.5f; });
    refuses("top_k past the vocabulary", [](P& p) { p.top_k = kVocab + 1; });
    refuses("min_p above 1", [](P& p) { p.min_p = 1.5f; });
    refuses("min_p not a number", [](P& p) { p.min_p = std::numeric_limits<float>::quiet_NaN(); });
    refuses("temperature not a number", [](P& p) { p.min_p = 0.1f; p.temperature = std::numeric_limits<float>::quiet_NaN(); });
    // what moves the scores, or asks for more than a token, is refused even for the greedy draw
    refuses("a bias", [](P& p) { p.greedy = true; p.logit_bias = bias; });
    refuses("a mask", [](P& p) { p.greedy = true; p.allow_mask = mask; });
    refuses("penalties", [](P& p) { p.greedy = true; p.penalty_last_n = 64; });
    refuses("the kept list wanted", [](P& p) { p.top_k = 20; p.top_ids = ids; p.n_top = 1; });
    refuses("drawn drafts", [](P& p) { p.min_p = 0.1f; p.drafts = ids; p.q_ids = ids; p.q_p = probs; p.q_n = 1; p.n_drawn = 1; });
    std::printf(g_fail ? "head_screen_rule_test: %d failed\n" : "head_screen_rule_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
