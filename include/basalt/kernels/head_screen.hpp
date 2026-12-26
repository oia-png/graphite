// include/basalt/kernels/head_screen.hpp - the logits of an output head for a draw that only its best rows can reach.
//
// A 2-bit copy of the head's rows (head_proxy.cuh) gives every row an approximate score and a guard, how far the exact one
// is taken to lie above it at most (kHeadScreenGuard).  The exact scores of the rows the copy likes best give a floor under
// the scores the draw needs (HeadScreenRule); every row whose score and guard reach the floor is scored exactly, with the
// bits of the head's own product; the others are -infinity.  While no row the draw needs lies past its guard, sample_tokens
// over such logits picks the token it picks over the whole head's (head_screen_rule says for which draws).
#pragma once

#include "basalt/kernels/sampler.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// The rows the copy likes best that are scored first: the longest list a rule may ask for by rank.
constexpr int kHeadScreenSeeds = kSamplerNarrowMax;

/// A row's guard is this times sqrt(sum over its groups of 32 of (stored scale * length of the state's block)^2).  It follows
/// the row and the state, and is set from the errors of real states with a margin: an estimate, not a bound for every state.
/// The groups' errors add up with signs of their own unless the state points along the row's copy error (the row less its
/// copy); such a state can pass the guard, and nothing in the call shows it.  A bound that holds for it too adds the groups'
/// lengths themselves, and most of the head would reach the floor.
constexpr float kHeadScreenGuard = 2.8f;

/// Which rows a draw needs: those at or above the higher of two floors, the exact score of rank `rank` (0: no such floor)
/// and the best exact score less `below` (negative: no such floor).
struct HeadScreenRule {
    int32_t rank = 0;
    float below = -1.0f;
};

/// Whether sample_tokens with `p` over a vocabulary of `n_vocab` gives the same token when the rows outside `rule` read
/// -infinity.  False: the draw needs the whole head.  The chain's order decides (sampler.hpp): the bias, the mask and the
/// penalties move scores before anything is cut, so a draw with one of them is never screened; top_a, tail-free, typical
/// and top_p read the whole list, so they need every row of a bounded top_k; min_p cuts by the distance to the best
/// score, and what follows it (temperature, its variants, xtc, the draw) reads its survivors alone.
inline bool head_screen_rule(const SamplerParams& p, int n_vocab, HeadScreenRule& rule) {
    rule = HeadScreenRule{};
    if (p.logit_bias != nullptr || p.allow_mask != nullptr || p.penalty_last_n > 0 || p.top_ids != nullptr || p.n_top > 0 ||
        p.drafts != nullptr || p.q_ids != nullptr || p.q_p != nullptr || p.n_drawn > 0)
        return false;
    for (const float v : {p.temperature, p.top_p, p.min_p, p.top_a, p.tfs_z, p.typical_p, p.xtc_prob, p.xtc_thresh, p.dyna_low,
                          p.dyna_high, p.dyna_exp, p.smooth_factor, p.smooth_curve})
        if (!std::isfinite(v)) return false;
    if (p.greedy || p.temperature <= 0.0f) {
        rule.below = 0.0f;
        return true;
    }
    if (p.min_p > 1.0f) return false;   // nothing survives: the draw falls back on the list's first entries
    const int k = sampler_list_len(p.top_k, n_vocab);
    if (k <= kHeadScreenSeeds) rule.rank = k;
    const bool whole_list = p.top_p < 1.0f || p.top_a > 0.0f || (p.tfs_z > 0.0f && p.tfs_z < 1.0f) ||
                            (p.typical_p > 0.0f && p.typical_p < 1.0f);
    if (!whole_list && p.min_p > 0.0f) rule.below = -std::log(p.min_p) + 1e-4f;   // (the sum: the sampler rounds its own floor)
    return rule.rank > 0 || rule.below >= 0.0f;
}

/// The format of the exact head's rows: what a new one brings is its packing and its exact rows (head_screen.cu).
enum class HeadFormat { Mxfp8 };

/// Whether heads of this format with rows of `n_in` values have a screen.
bool head_screen_supported(HeadFormat format, int n_in) noexcept;
/// The copy of `n_rows` rows, and the scratch of a call with up to `ncols` columns and `cap` exact rows a column.
size_t head_screen_bytes(int n_in, int64_t n_rows);
size_t head_screen_scratch_bytes(int64_t n_rows, int ncols, int cap);
/// Packs the copy from the head's rows.
void head_screen_pack(HeadFormat format, const void* head, int n_in, int64_t n_rows, void* screen, void* stream);
/// logits[c][r] (ncols x n_rows) = the exact score of row r for column c of x_q8_1 (n_in values as q8_1 blocks) where the
/// rule (device, read when the kernels run) may need the row by its guard, -infinity elsewhere.  counts[c] = the rows
/// column c needed: past `cap` (a multiple of 16), or 0 (no finite score), the column's logits are not to be used and the
/// caller runs the whole head.  A column's result depends neither on its place nor on the columns beside it.  Capturable.
void head_screen_logits(HeadFormat format, const void* screen, const void* head, const void* x_q8_1, int n_in, int64_t n_rows,
                        int ncols, const HeadScreenRule* rule, int cap, void* scratch, float* logits, int32_t* counts,
                        void* stream);

}  // namespace basalt::kernels
