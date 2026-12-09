// include/basalt/models/qwen4exp/decode/lupa_sim.hpp - the magnifier experiment: every block older than a window is
// treated as if it had gone to disk (hidden from the indexer's selection), and per prompt chunk the magnifier brings
// back the archived blocks the chunk's queries want most. Nothing is moved: the blocks stay in VRAM and are only masked,
// so the answer quality of a real disk archive can be measured before one is built. Switched on by BASALT_LUPA_SIM;
// nothing changes without it.
//
//   BASALT_LUPA_SIM="win=16384,pages=8192,rows=64,from=0"
//     win    the newest cells a chunk always sees (its start minus win and older is the archive)
//     pages  cells per layer the magnifier brings back from the archive (whole indexer blocks); 0: none
//     rows   probe queries per chunk, spread evenly over it, the last one included
//     from   only prompts that start at or past this position are masked (1: turns that continue a cached
//            conversation; the first, uncached prompt reads everything)
//     decay  each probe keeps this share of the earlier probes' heat (0: only the latest chunk counts)
// Per layer, an archived block's heat is the share of a chunk's probe queries that put it in their own top-k, added
// up over the chunks with the decay; the magnifier holds the hottest blocks (ties: the larger margin over a query's
// cut-off in the latest chunk). Decoding keeps the last chunk's choice.
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

struct QsaState;

namespace lupa_sim {

struct Config {
    bool on = false;
    int64_t win = 16384;
    int64_t pages = 8192;
    int64_t rows = 64;
    int64_t from = 0;
    double decay = 0.5;
};

/// BASALT_LUPA_SIM, read once.
const Config& config();

/// Allocates st.lupa_bias (all zero: nothing hidden) when the experiment or the K/V archive (kv_archive.hpp) is on; the
/// state's capacity in blocks.
bool attach(QsaState& st, int64_t max_blocks);
void release(QsaState& st);
/// A layer's heat per block (keyed by its bias buffer); null before its first probe.
const std::vector<float>* heat(const float* key);

/// The prompt path, before a chunk's selection: the magnifier's choice for the chunk [p0, p0 + T) of a prompt that
/// started at pos0 - with the K/V archive on, the archived blocks it loads (kv_archive::magnify), else the experiment's
/// bias. q_idx [T, idxq] are the chunk's indexer queries, steps_dev / steps_host its step records [T, kStepCount];
/// `scratch` holds scratch_rows score rows of max_blocks (the caller's selection scores, free at this point); `cap` the
/// selection's width capacity. Returns whether the chunk is masked (the caller then adds the bias to every scores row
/// before its top-k).
bool probe(const QsaState& st, int qsa_index, int64_t pos0, int64_t p0, int64_t T, const float* q_idx, int64_t idxq,
           const int32_t* steps_dev, const int32_t* steps_host, float* scratch, int64_t scratch_rows,
           int64_t max_blocks, int64_t cap, const basalt::kernels::QsaShapes& s, void* stream, std::string& err);

}  // namespace lupa_sim
}  // namespace basalt::core
