// include/basalt/kernels/kv_votes.hpp - a decode window's selections counted per block: the K/V tiers' magnifier chooses
// again from them while the model answers (core/kv_tiers). Runs inside the window's graph.
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// The counters after the blocks' own votes.
enum KvVoteSum : int64_t {
    kVoteRows = 0,     ///< rows that chose (a selection that is the whole prefix chooses nothing)
    kVotePicks = 1,    ///< blocks they named
    kVotePacked = 2,   ///< of them blocks read from the packed pool
    kVoteSums = 4,
};

/// votes[b] += 1 for each block b that a row's selection names, and the sums at votes[blocks + KvVoteSum]. Row r names
/// cells ids[r * cap + j], j < width (ascending, `cell` cells a block); its step row holds the width and the cells it
/// chose from (step[width_at], step[nkv_at]). `table` is the layer's block table (kernels/kv_blocks.cuh).
void kv_votes_add(const int32_t* ids, int64_t cap, const int32_t* steps, int step_stride, int width_at, int nkv_at,
                  int rows, int cell, const int32_t* table, uint32_t* votes, int64_t blocks, void* stream);

/// A window's search vectors kept for the magnifier's next choice: row r of q [rows, dim], at position
/// p = steps[r * step_stride + pos_at], goes to ring row p % ring_rows, its position to ring_pos there. A position
/// computed again (a refused draft's) writes over its earlier row.
void kv_rows_keep(const float* q, int dim, const int32_t* steps, int step_stride, int pos_at, int rows, float* ring,
                  int32_t* ring_pos, int ring_rows, void* stream);

}  // namespace basalt::kernels
