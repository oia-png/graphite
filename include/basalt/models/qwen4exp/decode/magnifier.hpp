// include/basalt/models/qwen4exp/decode/magnifier.hpp - the K/V archive's magnifier (kv_archive.hpp).
//
// Before each prompt chunk the magnifier takes a few of the chunk's own indexer queries (probe rows, spread evenly over
// the chunk, the last one included), lets each one choose its blocks over the whole conversation, and brings the
// archived blocks they chose most back into the window's magnifier pages (kv_archive::magnify). The archived blocks it
// leaves out are hidden from the selection by the layer's bias (archive_bias), so attention never reads a page that
// holds another block.
//
// Per layer, an archived block's heat is the share of a chunk's probe rows that chose it, added up over the chunks with
// a decay; the magnifier keeps the hottest blocks (ties: the newer block). Decoding keeps the last chunk's choice. The
// memory zone (blocks of earlier conversations, kv_archive::zone_probe) is chosen from the same probe rows first.
#pragma once
#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

struct QsaState;

namespace magnifier {

constexpr int64_t kProbeRows = 64;   ///< probe rows per prompt chunk
constexpr float kDecay = 0.5f;       ///< the share of the earlier chunks' heat a chunk keeps

/// Allocates st.archive_bias (all zero: nothing hidden) when the K/V archive is on; `max_blocks` is the state's capacity
/// in blocks.
bool attach(QsaState& st, int64_t max_blocks);
void release(QsaState& st);
/// A layer's heat per block (keyed by its bias buffer); null before its first probe.
const std::vector<float>* heat(const float* key);

/// The prompt path, before a chunk's selection: the magnifier's choice for the chunk [p0, p0 + T) of a prompt read
/// [pos0, end), loaded through kv_archive::magnify (the memory zone is chosen at a conversation's first read, every 16K
/// tokens read and at the end of a read that long, for reads of 64 tokens or more). q_idx [T, idxq] are the chunk's indexer queries, steps_dev /
/// steps_host its step records [T, kStepCount]; `scratch` holds scratch_rows score rows of max_blocks (the caller's
/// selection scores, free at this point); `cap` the selection's width capacity. Returns whether the chunk is masked (the
/// caller then adds the bias to every score row before its top-k); false with `err` set on a failure.
bool probe(const QsaState& st, int qsa_index, int64_t pos0, int64_t end, int64_t p0, int64_t T, const float* q_idx, int64_t idxq,
           const int32_t* steps_dev, const int32_t* steps_host, float* scratch, int64_t scratch_rows,
           int64_t max_blocks, int64_t cap, const basalt::kernels::QsaShapes& s, void* stream, std::string& err);

}  // namespace magnifier
}  // namespace basalt::core
