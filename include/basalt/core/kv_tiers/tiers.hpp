// include/basalt/core/kv_tiers/tiers.hpp - the K/V tiers of one model instance (docs/design/kv-tiers.md): the window,
// the archive, the magnifier and the parts, for the attention layers a model registers.
//
// Each layer keeps a ring of VRAM slots (BlockRing): the newest `window` cells, the magnifier's blocks, a margin for the
// writes ahead and, with a codec, the memory zone. Its block table (TierTable) names each logical block's slot, or says
// the block is hidden: the cache-reading kernels read it (kernels/kv_blocks.cuh). Blocks that leave the window go to the
// archive: exact records (the slot's bytes of every pool array, one file per layer) or, with a KVTC codec, one record a
// block for every layer (kvtc_codec.hpp); they give their slot up when the ring needs it. Before a prompt chunk the
// magnifier brings back the archived blocks the chunk's probe rows chose most (Magnifier).
//
// While the model answers the magnifier follows it (follow(), before_window()): every few positions the answer's own rows
// choose again. The scores, the choice and the reads run beside a decode window; the pages change owner between two windows.
//
// With the codec a finished conversation stays on disk as a part (PartStore); each new conversation begins after a
// zone of up to zone_max() cells, its positions shifted by the zone (the model's session translates), which the
// magnifier fills with the parts' blocks its prompt wants, their keys turned to the zone's positions.
//
// Invariants: blocks [0, archived()) of every layer are in the archive (a resident one is a clean copy); blocks from
// archived() on are resident. One sequence, one GPU. All host state; the copies run on the tiers' own stream.
#pragma once
#include "basalt/core/kv_tiers/block_ring.hpp"
#include "basalt/core/kv_tiers/kvtc_codec.hpp"
#include "basalt/core/kv_tiers/magnifier.hpp"
#include "basalt/core/kv_tiers/part_store.hpp"
#include "basalt/core/kv_tiers/tier_table.hpp"
#include "basalt/kernels/kv_pages.hpp"

#include <cuda_fp16.h>

#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core::kv_tiers {

struct Config {
    int64_t window_cells = 0;      ///< --kv-window (0: no tiers)
    int64_t magnifier_cells = 0;   ///< --kv-magnifier-cells, per layer
    int64_t block_cells = 4;       ///< the model's block
    std::string dir;               ///< --kv-archive-dir (empty: the temporary folder)
    std::string codec;             ///< --kv-archive-codec (empty: exact records)
    bool parts = true;             ///< --kv-archive-memory: room in the ring for a zone of earlier conversations (needs a codec)
    int64_t memory_cells = 0;      ///< --memory: cells past the window kept coded on the card (0: off; needs a codec)
    bool exact = false;            ///< --kv-archive-exact: with a codec, exact records beside its own (blocks come back exact)
    int64_t follow_every = 0;      ///< --kv-magnifier-follow: the answer's rows choose every N positions (0: prompts only)
};

/// What a model registers per layer (its hooks as data).
struct LayerSpec {
    int32_t* table = nullptr;                              ///< the block table on the card (QSA: the page table)
    int64_t blocks = 0;                                    ///< logical blocks
    int64_t slot_mul = 1;                                  ///< an exact entry is slot * slot_mul
    std::vector<std::pair<uint8_t*, uint64_t>> arrays;     ///< the pool arrays: base, bytes a slot
    bool nvfp4 = false;                                    ///< the arrays are NVFP4 K and V (the codec's pages)
    __half* keys = nullptr;      ///< the block keys the selection scores ([block][key_dim] FP16; the zone fills them)
    int key_dim = 0;
    const float* cos_tab = nullptr;   ///< the RoPE tables [pos][n_rot / 2] of keys and block keys
    const float* sin_tab = nullptr;
    int n_rot = 0;
    double rope_base = 0;             ///< their base: block keys are stored without RoPE in parts
    bool packed = false;              ///< its decode attention reads packed blocks (the MEMORY mode shows them)
    bool prompt_packed = false;       ///< its prompt path calls prompt_union() (the MEMORY mode shows them to prompts)
};

/// Scores `n` block keys (device, FP16 [n + 2][key_dim], turned to mid-zone positions; rows n and n + 1 zero: the tail
/// and the spare) for the zone on `stream`: the first `rows` probe rows' scores into `scores` [rows][stride] (device),
/// which has room for no more. False with `err` on a failure.
using ScoreKeys = std::function<bool(const __half* keys, int64_t n, int64_t rows, float* scores, int64_t stride,
                                     void* stream, std::string& err)>;

/// Waits until no queued work reads the slots about to move. It must not wait for the whole device: a stream may be
/// waiting for the host.
using Drain = std::function<bool(std::string&)>;

/// Where a layer's decode windows keep the queries of their rows (kernels/kv_votes.hpp, kv_rows_keep; device, at one
/// address as long as the layer lives), or null.
struct AnswerRows {
    float* q = nullptr;       ///< [rows][row_dim]: position p's at p % rows
    int32_t* pos = nullptr;   ///< the positions
    int rows = 0;
};

/// The magnifier following an answer: the sizes of a model's selection.
struct FollowSpec {
    int64_t row_dim = 0;      ///< floats of a row's query
    int64_t cap = 0;          ///< cells a row's selection has room for
    int64_t best_cells = 0;   ///< cells of a row's best archived blocks at most (0: the common vote alone)
};
/// The scoring of one layer for a choice.
struct FollowAsk {
    int layer = -1;   ///< the tier layer
    int index = 0;    ///< its place in this choice (0: the first)
    const __half* keys = nullptr;
    int key_dim = 0;
    const float* q = nullptr;                        ///< device [rows][row_dim]: the queries of positions [first, first + rows)
    int64_t first = 0, rows = 0, archived = 0;       ///< blocks [0, archived) are in the archive
    int32_t *ids = nullptr, *best = nullptr;         ///< page-locked [rows][cap], [rows][best_cells]
    int32_t *width = nullptr, *n_kv = nullptr;       ///< page-locked [rows]
    void* stream = nullptr;
};
/// Queues on the ask's stream the selection of every row over all blocks, archived ones included, into `ids` and the rows'
/// best archived cells into `best`, both ascending a row, and fills `width` and `n_kv` (count_votes) at once. It waits
/// for nothing and allocates nothing. Returns the best cells a row (0: none), -1 with an error.
using FollowScore = std::function<int64_t(const FollowAsk&, std::string&)>;

/// The decode window about to run.
struct NextWindow {
    int64_t lo = 0, hi = 0;    ///< its positions; `lo`: the end of what was accepted
    bool keeps_rows = false;   ///< its rows' queries go to answer_rows()
    bool reading = false;      ///< it reads tokens of a prompt
    /// Orders a stream behind the queued work that writes the block keys of the accepted positions.
    std::function<bool(void* stream, std::string&)> settle;
};

class Tiers {
public:
    Tiers();
    ~Tiers();
    Tiers(const Tiers&) = delete;
    Tiers& operator=(const Tiers&) = delete;

    /// At the engine's normal exit: the run's live files are closed and removed (parts stay); the tiers are off after.
    void close();

    /// Before the layers are built.
    void configure(const Config& c);
    bool on() const;
    int64_t ring_slots() const;
    /// The ring's slots blocks may hold: [0, ring_blocks()); the MEMORY mode reserves the last union_slots() for the
    /// packed blocks a prompt chunk decodes (a layer's table starts with blocks [0, ring_blocks()) on their own slots).
    int64_t ring_blocks() const;
    int64_t union_slots() const;
    /// The MEMORY mode is on and every layer's prompt path calls prompt_union().
    bool prompt_reads_packed() const;
    int64_t magnifier_blocks() const;
    /// A layer's id, or -1 with `err`. Its table must hold the ring's start (blocks [0, ring_slots()) on their own
    /// slots, the rest hidden).
    int add_layer(const LayerSpec& spec, std::string& err);
    /// Forgets a layer (its memory is going away).
    void remove_layer(int layer);

    /// A prompt chunk writes positions [lo, hi) of the sequence in `layers`: every block there gets a slot (window
    /// blocks older than lo - window go to the archive, the coldest archived blocks give their slots up). lo below
    /// the last end: the sequence was cut back to lo. `unwritten` (-1: lo): the first position no layer has written
    /// yet, the start of a group of chunks prepared before their layers run; nothing from its block on is archived or
    /// gives its slot up, and a chunk the ring cannot then hold is refused.
    bool prepare(const std::vector<int>& layers, int64_t lo, int64_t hi, const Drain& drain, std::string& err,
                 int64_t unwritten = -1);
    /// The longest prompt chunk the ring holds beside a whole window, and whether a group of `group` chunks of
    /// `chunk` positions may be prepared before their layers run (each chunk's window then starts at or below the
    /// group's first position, so none of the group is archived).
    int64_t read_chunk_max() const;
    bool read_group_fits(int64_t chunk, int64_t group) const;
    /// A decode window that writes [lo, hi) (a short read folded into the windows): when lo lies inside what the
    /// archive holds (a rewind past the window), as prepare() does for a prompt chunk from lo: the stale records and
    /// packed copies go and the window below lo comes back. Nothing otherwise (a decode window after the last one).
    bool rewind_window(const std::vector<int>& layers, int64_t lo, int64_t hi, const Drain& drain, std::string& err);
    /// Before a decode window that ends at `hi`: slots for the blocks up to it (and a little past). Ignored when `hi` is
    /// far past the last end (a prompt's admission: its chunks prepare their own).
    bool ensure(const std::vector<int>& layers, int64_t hi, const Drain& drain, std::string& err);
    /// Blocks [0, archived()) are in the archive.
    int64_t archived() const;

    /// Before the first add_layer(): the model's scoring for the magnifier following its answers (Config::follow_every).
    void follow(const FollowSpec& spec, FollowScore score);
    bool following() const;
    AnswerRows answer_rows(int layer) const;
    /// Between two decode windows, the last one ended and the next not launched: a choice under way lands or a new one is
    /// asked for, by the positions alone (FollowRule). Before every window, whatever it does.
    bool before_window(const std::vector<int>& layers, const NextWindow& w, std::string& err);
    /// Every layer's ring and table agree (tests).
    bool consistent() const;

    /// The prompt path of a layer that reads packed blocks (LayerSpec::prompt_packed), after the selection of a group of
    /// a chunk's rows (ids [rows][cap], steps [rows][step_stride] on the card): the packed blocks the rows chose are
    /// decoded into the layer's reserved slots as the magnifier restores a block, and their entries point there until
    /// prompt_union_end() (fits). More than `slots` (at most union_slots(); 0: none can be decoded now) chosen: with
    /// `or_hide` false nothing changes (fits false: a smaller group may fit); with it the most chosen are decoded, every
    /// other packed block is hidden until prompt_union_end(), and `reselect` says the group's selection must run again.
    bool prompt_union(int layer, const int32_t* ids, const int32_t* steps, int64_t rows, int64_t cap, int step_stride,
                      int width_at, int nkv_at, int64_t slots, void* stream, bool or_hide, bool& fits, bool& reselect,
                      std::string& err);
    /// After the group's attention of that layer: its entries back as they were (on `stream`).
    void prompt_union_end(int layer, void* stream);
    /// A layer's chunk read in `groups` row groups (for the log line at the next prepare).
    void prompt_union_chunk(int64_t groups);

    /// The MEMORY mode's pool that decode attention reads (pool null: the mode is off): the records, their size, the
    /// codec's tables and the blocks of a layer's table.
    struct Packed {
        const uint8_t* pool = nullptr;
        int64_t rec_bytes = 0;
        int64_t blocks = 0;
        basalt::kernels::KvtcTables tables;
    };
    Packed packed() const;
    /// Where a decode window counts the blocks its rows chose (kernels/kv_votes.hpp; device, packed().blocks counters
    /// and the sums), or null: the magnifier chooses again from them every few windows (ensure).
    uint32_t* votes(int layer) const;
    /// A layer's place in the codec's layer order (-1: none).
    int layer_index(int layer) const;

    /// The magnifier of a prompt chunk [p0, p0 + T) of a read [pos0, end): what to choose now (the zone and the own
    /// archive), by core's schedule.
    ProbeSchedule::Due probe_due(int layer, int64_t pos0, int64_t end, int64_t p0, int64_t T);
    /// What the tokens of the read that follows are.
    void read_is(ReadOf of);
    /// The own archive's choice from the probe rows' selections (count_votes's arguments): the hottest archived blocks
    /// come back exact in place of the least wanted ones. The caller's stream must be idle. `log` writes the chunk's
    /// line (with the caller's probe time). `best` (or null): the rows' few best archived cells, `best_cells` a row
    /// (add_row_best): they come first.
    bool magnify(int layer, const int32_t* ids, int64_t rows, int64_t stride, const int32_t* width, const int32_t* n_kv,
                 int64_t p0, int64_t T, double probe_ms, bool log, std::string& err, const int32_t* best = nullptr,
                 int64_t best_cells = 0);
    static constexpr int64_t kZoneRows = 64;   ///< the probe rows a zone's choice takes at most
    /// The zone's choice: the parts' blocks the R probe rows (scored by `score`; the first kZoneRows of them) want most
    /// come into the zone.
    bool zone_probe(int layer, int64_t R, const ScoreKeys& score, std::string& err);

    /// The most cells a zone takes: the server's context is max-context less this.
    int64_t zone_max() const;
    /// The current conversation's zone, in blocks.
    int64_t zone_blocks() const;
    /// After the start's warm-up: conversations become parts from now on.
    void enable_parts();
    /// The prompt whose positions from `from` on are read next, all of it (one id a position; a picture's rows as ids made
    /// of its content): with `from` 0 it begins the next conversation. So a part knows which tokens it holds, and a zone
    /// takes nothing the conversation holds itself. Without these calls the tokens are not known: nothing is told apart.
    void prompt_tokens(const int32_t* ids, int64_t n, int64_t from);
    /// The conversation could go on as this prompt from position `from`, cut back there: whether it had better be begun
    /// anew. The zone keeps the size it had room for at its start, and what the conversation was cut out of may be in the
    /// parts, no memory then and one now. True when a new zone would take as many blocks more as are worth a part, and the
    /// text it can then be chosen from is no shorter than what is read again.
    bool begins_anew(const int32_t* ids, int64_t n, int64_t from);
    /// The tokens of a decode window at `pos` (from the conversation's start, the zone not counted).
    void window_tokens(int64_t pos, const int32_t* ids, int64_t n);
    /// A new conversation in the sequence: the one before (`cells` positions long, zone included) becomes a part when it
    /// is long enough and no part holds it, the new one gets a zone sized by what the parts hold besides its own prompt
    /// (every slot of it is filled: a block without cells would be read by the prompt path).
    /// Returns the zone in cells (the position shift), -1 on a failure.
    int64_t begin_conversation(const std::vector<int>& layers, int64_t cells, const Drain& drain, std::string& err);
    /// The conversation (`cells` positions, zone included) becomes a part now when it is long enough; the next
    /// begin_conversation does not keep it again (the server's shutdown). False only when the card's work could not be
    /// waited for; a part that could not be written is a warning.
    bool keep_conversation(const std::vector<int>& layers, int64_t cells, const Drain& drain, std::string& err);

private:
    struct State;
    std::unique_ptr<State> s_;
};

}  // namespace basalt::core::kv_tiers
