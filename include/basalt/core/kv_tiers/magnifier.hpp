// include/basalt/core/kv_tiers/magnifier.hpp - the magnifier's choice for one layer of the K/V tiers: which blocks
// that are not exact come back exact. Host logic only.
//
// A probe gives each block a share: the share of probe rows whose selection named it. The heat of a block is that
// share added up over the probes with a decay between them, so the blocks a question wanted stay while the turn's later
// parts add theirs. The hottest blocks are chosen within the magnifier's slots (equal heat: the newer block); a held
// block may keep its slot against a newcomer within a margin (`hold`).
//
// The schedule (when a prompt read probes) is core's too: the memory zone at a conversation's first read, at the end of
// the part that holds the prompt's last message, at a new turn's first part (what the last turn asked for is not what this
// one does), every kZoneEvery tokens read and at a long read's last chunk; the conversation's own archive at a read's
// first and last chunk and every kOwnEvery tokens between.
#pragma once
#include "basalt/core/kv_tiers/token_chain.hpp"

#include <cstdint>
#include <vector>

namespace basalt::core::kv_tiers {

class Magnifier {
public:
    /// `blocks` blocks; `decay` the share of the earlier heat a probe keeps; `hold` the margin of a held block.
    void init(int64_t blocks, float decay, float hold);
    int64_t blocks() const { return (int64_t) heat_.size(); }
    void clear();
    /// No heat left outside `among` (ascending, apart).
    void clear_outside(const std::vector<BlockRange>& among);
    /// A probe of `rows` rows: every heat decayed, then votes[b] / rows added for each b of `votes`.
    void add(const std::vector<int32_t>& votes, int64_t rows);
    const std::vector<float>& heat() const { return heat_; }
    /// The `keep` hottest blocks of [lo, hi), hottest first (equal heat: the newer). A block marked in `held` ranks
    /// with its heat times (1 + hold).
    std::vector<int32_t> hottest(int64_t lo, int64_t hi, int64_t keep, const std::vector<uint8_t>* held = nullptr) const {
        return hottest({{lo, hi}}, keep, held);
    }
    /// The same among the blocks of several ranges (ascending, apart).
    std::vector<int32_t> hottest(const std::vector<BlockRange>& among, int64_t keep,
                                 const std::vector<uint8_t>* held = nullptr) const;

    /// The heat a probe would leave, worked out beside the heat in use (the magnifier following an answer: follow_choice.hpp):
    /// add() of the votes tally[b] of the blocks in `touched`, bit for bit. take_planned() makes it the heat in use. Memory
    /// for it is there after reserve_plan().
    void reserve_plan() { planned_.assign(heat_.size(), 0.0f); }
    void plan(const std::vector<int32_t>& touched, const std::vector<int32_t>& tally, int64_t rows);
    const std::vector<float>& planned() const { return planned_; }
    void take_planned() { heat_.swap(planned_); }

private:
    std::vector<float> heat_, planned_;
    float decay_ = 0.5f, hold_ = 0.0f;
};

/// A probe's selections as votes: probe row r names cells ids[r * stride + j], j < width[r] (ascending, `block_cells`
/// cells a block); a row whose selection is the identity (n_kv[r] <= width[r]) chooses nothing and is skipped. Each
/// block of [lo, hi) a row names gets one vote from it.
struct VoteCount {
    int64_t probed = 0;   ///< rows that chose
    int64_t picks = 0;    ///< blocks the rows named
    int64_t wanted = 0;   ///< of them in [lo, hi)
};
VoteCount count_votes(const int32_t* ids, int64_t rows, int64_t stride, const int32_t* width, const int32_t* n_kv,
                      int64_t block_cells, int64_t lo, int64_t hi, std::vector<int32_t>& votes);

/// A probe row's few best blocks, so that what one word of a question asks for is not outvoted by what all its words ask
/// for a little. Every distinct block of [lo, hi) among the rows' best cells (ids[r * cells + j], `cells` a row,
/// ascending) gets `rows` more votes: more than the common picks can add up to in one probe. Returns how many did.
int64_t add_row_best(const int32_t* ids, int64_t rows, int64_t cells, int64_t block_cells, int64_t lo, int64_t hi,
                     std::vector<int32_t>& votes);

/// What a probe changes in a zone: the blocks that come in and the slots they take, a slot each.
struct ZoneSwap {
    std::vector<int32_t> incoming, slots;
};
/// The wanted blocks `order` (hottest first) against what the zone's slots hold (`src`, -1: empty). Empty slots are all
/// filled, the hottest newcomers first; then at most `swap_max` more take the places of the coldest blocks (`heat`) no
/// longer wanted. `slots` has every slot open to a newcomer, in the order they are taken.
ZoneSwap zone_swap(const std::vector<int32_t>& order, const std::vector<int32_t>& src, const std::vector<float>& heat,
                   int64_t swap_max);

/// What the tokens of a prompt read are, as far as the server tells.
enum class ReadOf {
    Text,       ///< the conversation up to some place, or not told
    Question,   ///< they end with the prompt's last message
    Reply,      ///< they go on with the model's own reply
};

/// When a prompt read probes, per layer.
class ProbeSchedule {
public:
    static constexpr int64_t kZoneEvery = 16384;   ///< tokens read between two choices of the memory zone
    static constexpr int64_t kOwnEvery = 8192;     ///< tokens read between two choices of the own archive
    static constexpr int64_t kZoneMinRead = 64;    ///< a later read shorter than this keeps the zone it has
    static constexpr int64_t kZoneTurn = 16;       ///< but not a new turn's of this many tokens or more, nor a question

    struct Due {
        bool zone = false;
        bool own = false;
    };
    /// The chunk [p0, p0 + T) of a read [pos0, end) in conversation `epoch`, with a memory zone and with blocks of the
    /// conversation's own archived: what is chosen now (the stamps of what is due move). A question chooses the zone at
    /// its end whatever its length, though the text read before it did; a read that goes on with the model's own reply is
    /// no new turn.
    Due at(int64_t pos0, int64_t end, int64_t p0, int64_t T, int64_t epoch, bool has_zone, bool has_own,
           ReadOf of = ReadOf::Text);

private:
    int64_t zone_at_ = -1, zone_epoch_ = -1;
    bool zone_short_ = false;   // the zone was chosen by a read shorter than kZoneMinRead
    int64_t own_at_ = -1, own_epoch_ = -1;
    int64_t read_to_ = -1, read_epoch_ = -1;   // where the read under way, or the last one, ends
    bool turn_ = false;                        // a new turn that has not chosen its zone yet
};

}  // namespace basalt::core::kv_tiers
