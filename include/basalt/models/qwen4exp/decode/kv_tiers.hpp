// include/basalt/models/qwen4exp/decode/kv_tiers.hpp - Qwen4's QSA layers on the K/V tiers (core/kv_tiers/tiers.hpp),
// behind --kv-window: what the model provides and nothing else. A QSA page is one indexer block (4 cells); the block
// table is the state's page table; the block keys are the indexer's pooled FP16 keys; the magnifier's scores are the
// indexer's own selection over every block, taken from a few probe rows of each prompt chunk.
#pragma once

#include "basalt/core/kv_tiers/tiers.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

struct QsaState;
struct SessionState;

namespace qsa_tiers {

/// The model's tiers (one model instance a process).
kv_tiers::Tiers& tiers();

/// Before the sessions are built: the window in cells (0: off), the magnifier's cells per layer, the block (page) in
/// cells, the folder, a KVTC calibration (empty or "none": exact records), the MEMORY mode's cells on the card (0: off),
/// exact records beside the calibration's.
void configure(int64_t window_cells, int64_t magnifier_cells, int64_t page_cells, const std::string& dir,
               const std::string& codec, int64_t memory_cells, bool exact, bool parts, int64_t follow_every);
bool on();
/// The VRAM slots of a layer's ring, and those blocks may hold (the rest are the MEMORY mode's prompt slots).
int64_t ring_pages();
int64_t ring_blocks();
/// The prompt path decodes the packed blocks it selects (the MEMORY mode; kv_tiers::Tiers::prompt_union): after a
/// chunk's selection of a layer, before its attention; prompt_union_end after the attention.
bool prompt_reads_packed();
bool prompt_union(const QsaState& st, const int32_t* ids, const int32_t* steps, int64_t rows, int64_t cap, void* stream,
                  bool or_hide, bool& fits, bool& reselect, std::string& err);
void prompt_union_end(const QsaState& st, void* stream);
void prompt_union_chunk(int64_t groups);

/// qsa_state_init, for a layer whose pools live in the ring (the pool arrays: base, bytes a page): the layer joins the
/// tiers and the selection reads its block table (st.tier_blocks).
bool attach(QsaState& st, const std::vector<std::pair<uint8_t*, uint64_t>>& arrays, int64_t pages,
            const basalt::kernels::QsaShapes& s, std::string& err);
void release(QsaState& st);

/// The prompt chunk [lo, hi) of the session's sequence gets its slots (kv_tiers::Tiers::prepare); `unwritten` (-1: lo)
/// the first position no layer has written yet (a layered group's first chunk).
bool prepare(SessionState& s, int64_t lo, int64_t hi, const kv_tiers::Drain& drain, std::string& err,
             int64_t unwritten = -1);
/// The longest prompt chunk and whether a layered group of `group` chunks of `chunk` fits the tiers' ring
/// (kv_tiers::Tiers::read_chunk_max, read_group_fits).
int64_t read_chunk_max();
bool read_group_fits(int64_t chunk, int64_t group);
/// A decode window writing [lo, hi): a rewind into what the archive holds (kv_tiers::Tiers::rewind_window).
bool rewind_window(SessionState& s, int64_t lo, int64_t hi, const kv_tiers::Drain& drain, std::string& err);
/// Where a decode window keeps its rows' indexer queries (kernels/kv_votes.hpp, kv_rows_keep), or null: with
/// --kv-magnifier-follow N the magnifier chooses again every N answered positions, from the queries the answer itself made.
kv_tiers::AnswerRows answer_rows(int tier_layer);
bool following();
/// Between two decode windows: the magnifier following the answer (kv_tiers::Tiers::before_window).
bool before_window(SessionState& s, const kv_tiers::NextWindow& w, std::string& err);
/// A decode window ending at `hi` (kv_tiers::Tiers::ensure).
bool ensure(SessionState& s, int64_t hi, const kv_tiers::Drain& drain, std::string& err);

int64_t zone_max();
/// What the tokens of the read that follows are, for the magnifier's schedule.
void read_is(kv_tiers::ReadOf of);
/// The engine's normal exit: the run's live archive files go (kv_tiers::Tiers::close).
void close();
void enable_parts();
/// The tokens the sequence holds and reads (kv_tiers::Tiers::prompt_tokens, begins_anew, window_tokens).
void prompt_tokens(const int32_t* ids, int64_t n, int64_t from);
bool begins_anew(const int32_t* ids, int64_t n, int64_t from);
void window_tokens(int64_t pos, const int32_t* ids, int64_t n);
int64_t begin_conversation(SessionState& s, int64_t cells, const kv_tiers::Drain& drain, std::string& err);
bool keep_conversation(SessionState& s, int64_t cells, const kv_tiers::Drain& drain, std::string& err);

/// The prompt path, before a chunk's selection: the magnifier's probe for the chunk [p0, p0 + T) of a read [pos0, end)
/// when core's schedule says so. q_idx [T, idxq] are the chunk's indexer queries, steps_dev / steps_host its step
/// records [T, kStepCount]; `scratch` holds scratch_rows score rows of max_blocks (the caller's selection scores, free
/// at this point); `cap` the selection's width capacity. False with `err` set on a failure, else true.
bool probe(const QsaState& st, int qsa_index, int64_t pos0, int64_t end, int64_t p0, int64_t T, const float* q_idx,
           int64_t idxq, const int32_t* steps_dev, const int32_t* steps_host, float* scratch, int64_t scratch_rows,
           int64_t max_blocks, int64_t cap, const basalt::kernels::QsaShapes& s, void* stream, std::string& err);

}  // namespace qsa_tiers
}  // namespace basalt::core
