// include/basalt/models/qwen4exp/decode/kv_archive.hpp - the K/V archive behind --kv-window: each QSA layer keeps a
// ring of physical pages in VRAM (the newest `window` cells, the magnifier's blocks and a margin for the writes ahead);
// the page table maps every logical block that is resident to its page. Blocks that leave the window are written to one
// file per layer and give their page up when the ring needs it; the magnifier (magnifier.cpp) brings back the archived
// blocks a prompt chunk wants. A block that is not resident has the score bias -1e30, so no query selects it.
//
// Invariants per layer: blocks [0, archived) are on disk (resident or not: a resident one is a clean copy); blocks from
// `archived` on are resident. One slot, one GPU, the elastic grouped K/V pools (qsa_state_init opens the group's range as
// the ring). Conversations are not parked or restored while it is on.
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

struct QsaState;
struct SessionState;

namespace kv_archive {

/// Before the sessions are built: the window in cells (0: off), the magnifier's cells per layer, the folder for the files,
/// and a KVTC calibration (kvtc_codec.hpp; empty: the archive keeps the q4_0 pages as they are).
void configure(int64_t window_cells, int64_t magnifier_cells, int64_t page_cells, const std::string& dir,
               const std::string& codec = "");
bool on();
/// The physical pages of a layer's ring.
int64_t ring_pages();
/// The magnifier's blocks per layer.
int64_t magnifier_blocks();

/// qsa_state_init, for a layer whose pools live in the ring: the pool arrays (base, bytes per page), the page table's
/// multiplier and length. The layer's score bias must be allocated (st.archive_bias).
bool add_layer(const QsaState& st, const std::vector<std::pair<uint8_t*, uint64_t>>& arrays, int64_t mul,
               int64_t n_pages, int idx_dim, int n_rot, std::string& err);

/// Waits until no queued work reads the pages about to move (called once, before the first page moves). It must not wait
/// for the whole device: a stream may be waiting for the host.
using Drain = std::function<bool(std::string&)>;

/// A prompt chunk writes positions [lo, hi): every block there gets a page (window blocks older than lo - window go to
/// disk, the coldest archived blocks give their pages up). lo below the last end: the sequence was cut back to lo.
bool prepare(SessionState& s, int64_t lo, int64_t hi, const Drain& drain, std::string& err);
/// Before a decode window that ends at `hi`: pages for the blocks up to it (and a little past). Ignored when `hi` is far
/// past the last end (a prompt's admission: its chunks prepare their own).
bool ensure(SessionState& s, int64_t hi, const Drain& drain, std::string& err);

/// Blocks [0, archived) of this layer are on disk (0: not an archive layer).
int64_t archived(const QsaState& st);

// ---- parts and the memory zone (with the codec). When a conversation is over (the slot starts another from position
// 0), its blocks stay on disk as a part: the KVTC records and the indexer keys with RoPE removed (parts\part-<id>.*),
// found again at the next start. Each new conversation begins after a zone of up to zone_max() cells: its positions are
// shifted by the zone (the session translates), and the magnifier fills the zone with the parts' blocks its prompt wants
// most, rotated to the zone's positions.

/// The most cells a zone takes: the server's context is max-context less this.
int64_t zone_max();
/// The current conversation's zone, in blocks.
int64_t zone_blocks();
/// How many conversations began (begin_conversation): a new one's first read chooses its memory zone.
int64_t conversation_epoch();
/// After the start's warm-up: conversations become parts from now on.
void enable_parts();
/// A new conversation in the slot: the one before (`cells` positions long, zone included) becomes a part when it is long
/// enough, and the new one gets a zone sized by the parts there are. Returns the zone in cells (the position shift).
int64_t begin_conversation(SessionState& s, int64_t cells, const Drain& drain, std::string& err);
/// The conversation in the slot (`cells` positions, zone included) becomes a part now when it is long enough, and the
/// next begin_conversation does not keep it again (the server's shutdown). False only when the card's work could not
/// be waited for; a part that could not be written is a warning.
bool keep_conversation(SessionState& s, int64_t cells, const Drain& drain, std::string& err);
/// The prompt path, per layer, after the probe rows' indexer queries q [R][idxq] (device, the caller's stream idle):
/// the parts' blocks those rows want most are loaded into the zone.
bool zone_probe(const QsaState& st, const float* q, int64_t R, const basalt::kernels::QsaShapes& s, std::string& err);
/// The magnifier's choice for one layer (archived blocks, most wanted first): loads those not resident, in place of the
/// least wanted resident archived blocks, and writes the layer's page table and bias. The caller's stream must be idle
/// (no queued work may read this layer's pages).
bool magnify(const QsaState& st, const int32_t* blocks, int64_t n, std::string& err);

}  // namespace kv_archive
}  // namespace basalt::core
