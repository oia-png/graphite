// include/basalt/kernels/kitty_attn.hpp - attention to the far tier's Kitty pages (kitty.hpp) on the tensor cores, straight
// from the blocks: the part of an attention call that the pages older than the exact cells give, as split slots of the
// decode attention's partials ([max in log2 units, sum, sum of p v]), merged with the exact cells' splits after.
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// The far pages of one attention layer of one sequence.
struct KittyPages {
    /// Blocks [slot][n_kv][layout(head_dim, n_boost).size] (kitty.hpp), on the card.
    const uint8_t* pool = nullptr;
    /// On the card: list[0] the pages listed, then their slots in pool (every listed page full, every position of it in
    /// every row's past). Read on the device, so a captured call follows the list as it grows.
    const int32_t* list = nullptr;
    int cap = 0;        ///< the most entries the list holds
    int splits = 0;     ///< the chunks the listed pages are dealt into (the call's extra split slots); 0: no far part
    int n_boost = 0;    ///< 0 or head_dim / 4
    /// Bytes from one slot to the next (0: n_kv blocks, the pool holding this layer alone; the far tier interleaves the
    /// layers, [slot][layer][n_kv]).
    uint64_t slot_bytes = 0;
};

/// For each of `rows` rows (q [rows][n_head][head_dim], fp32, unscaled) and each query head, chunk c of the listed pages into
/// partial slot s0 + c of the row and head, the partials being [rows][n_head][stride] slots of head_dim + 2 floats: the
/// chunk's largest logit (log2 units: logits are q.k scale_log2), the sum of exp2(logit - largest) and the sum of
/// exp2(logit - largest) v. A chunk with no page gives (-1e30, 0, zeros). head_dim 64 or 128, n_head / n_kv at most 16.
void kitty_attn_partials(const float* q, int rows, int n_head, int n_kv, int head_dim, float scale_log2, const KittyPages& pages,
                         float* part, int stride, int s0, void* stream);
/// The magnifier's probe: each listed page its own chunk (pages.splits = the pages listed, at most cap), for each of
/// `rows` rows and query head the page's share of the row's and head's attention to the listed pages, added to
/// score[the page's slot] (each row and head adds 1 over the pages). `ml`: scratch of 2 * pages.splits * rows * n_head
/// floats. Not for capture: the page count is the host's.
void kitty_attn_probe(const float* q, int rows, int n_head, int n_kv, int head_dim, float scale_log2, const KittyPages& pages,
                      float* ml, float* score, void* stream);
/// The kernels' shared-memory opt-in for head_dim and n_boost, done before a call is captured into a graph.
void kitty_attn_prepare(int head_dim, int n_boost);

/// A far-tier page coded on the card (src/kernels/cuda/kitty_encode.cu): positions [pos0, pos0 + 128) of `cells` (one
/// record of `stride` bytes a position, fp16), attention layer ai's K and V at byte offsets k_off[ai] and v_off[ai] of a
/// record (both arrays on the card), its n_kv heads of head_dim, into blocks [n_attn][n_kv][layout(head_dim, n_boost).size]
/// at `out` (kitty.hpp): the bytes kitty::encode_block_f16 writes for the same rows. False on a shape it does not take or a
/// launch that failed.
bool kitty_encode_page(const uint8_t* cells, int64_t stride, int64_t pos0, const int64_t* k_off, const int64_t* v_off, int n_attn,
                       int n_kv, int head_dim, int n_boost, uint8_t* out, void* stream);

}  // namespace basalt::kernels
