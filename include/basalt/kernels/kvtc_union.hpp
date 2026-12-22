// include/basalt/kernels/kvtc_union.hpp - the prompt path's packed blocks (the MEMORY mode, docs/design/kvtc-native.md):
// the blocks a prompt chunk's rows select that are packed (a KVTC record in the card's pool, entry <= -16 of the block
// table, kv_blocks.cuh) are counted, decoded into slots the tiers reserve, and their table entries point there while the
// chunk's attention reads them; then every entry goes back as it was. The prompt kernels never meet a packed entry.
//
// Device state, one set for every layer (they run in turn): votes[b] (0: untouched; > 0: rows that chose block b;
// -1: a packed block hidden for the chunk) and saved[b] (its entry before), both block-sized, votes zero between chunks.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// The rows' selections [rows][cap] (ids; a row whose width is its cell count reads its whole prefix): each packed
/// block chosen gets votes, its first vote saves its entry and appends it to list (at most list_cap; count[0] counts
/// them all).
void kvtc_union_votes(const int32_t* table, int page, const int32_t* ids, const int32_t* steps, int64_t rows, int64_t cap,
                      int step_stride, int width_at, int nkv_at, int32_t* votes, int32_t* saved, int32_t* list,
                      int64_t list_cap, int32_t* count, void* stream);
/// out[i] = votes[list[i]], i < n.
void kvtc_union_votes_of(const int32_t* votes, const int32_t* list, int64_t n, int32_t* out, void* stream);
/// The records of blocks[i] (their pool slots from saved entries) to out + i * rec_bytes, i < n.
void kvtc_union_gather(const uint8_t* pool, int64_t rec_bytes, const int32_t* saved, const int32_t* blocks, int64_t n,
                       uint8_t* out, void* stream);
/// table[blocks[i]] = (first + i) * mul, i < n: the decoded blocks on their slots.
void kvtc_union_point(int32_t* table, const int32_t* blocks, int64_t n, int64_t first, int64_t mul, void* stream);
/// Every packed block still in the table hidden (-3), its entry saved and marked (votes -1 where it had none).
void kvtc_union_hide(int32_t* table, int64_t blocks, int32_t* votes, int32_t* saved, void* stream);
/// Every touched block's entry back from saved, votes zeroed, count zeroed.
void kvtc_union_restore(int32_t* table, int64_t blocks, int32_t* votes, const int32_t* saved, int32_t* count,
                        void* stream);

}  // namespace basalt::kernels
