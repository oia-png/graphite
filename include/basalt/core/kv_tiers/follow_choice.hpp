// include/basalt/core/kv_tiers/follow_choice.hpp - how the magnifier follows an answer (Tiers::before_window): when it
// chooses again (FollowRule) and what the answer's rows choose in one layer (Chooser). Host logic only.
//
// A choice is asked for at the boundary between two decode windows, worked out beside the next one and landed at a later
// boundary. What a boundary does follows from the sequence's positions alone, so the same tokens choose at the same places
// however long the work takes. From the ask to the landing nobody changes the ring or the heat the choice read.
#pragma once
#include "basalt/core/kv_tiers/block_ring.hpp"
#include "basalt/core/kv_tiers/magnifier.hpp"

#include <cstdint>
#include <vector>

namespace basalt::core::kv_tiers {

class FollowRule {
public:
    static constexpr int64_t kKept = 64;   ///< the rows a layer keeps: position p's at p % kKept
    static constexpr int64_t kRows = 16;   ///< the newest of them that make a choice, at most

    /// A choice every `every` positions; it lands `lag` positions after its ask or later (0: at the boundary that asks).
    void init(int64_t every, int64_t lag);
    /// The sequence was read up to `at`: an answer's rows start there.
    void restart(int64_t at);

    /// What a boundary does, in this order.
    struct Step {
        bool drop = false;       ///< the choice under way is forgotten
        bool land = false;       ///< it lands
        int64_t rows = 0;        ///< a new one is asked of the newest `rows` positions (0: none)
        bool land_now = false;   ///< and lands at once
    };
    /// Before the window [lo, hi), where `lo` is the end of what was accepted. `keeps_rows`: the window keeps its rows (a
    /// batch window does not); `reading`: it reads tokens of a prompt; `busy`: a choice is under way; `archive`: there are
    /// archived blocks to choose from. The same window asked about again does nothing more.
    Step window(int64_t lo, int64_t hi, bool keeps_rows, bool reading, bool busy, bool archive);

private:
    int64_t every_ = 0, lag_ = 1;
    int64_t from_ = 0;               // the first position whose row may choose
    int64_t last_ = 0;               // where the last choice was asked
    int64_t asked_ = 0, rows_ = 0;   // the choice under way: its boundary and its rows
    int64_t lo_ = 0, hi_ = 0;        // the last window
    bool reading_ = false;           // it read a prompt
};

/// What a layer's rows chose.
struct ChoiceIn {
    const int32_t* ids = nullptr;   ///< row r's cells: ids[r * stride + j], j < width[r], ascending (count_votes)
    int64_t rows = 0, stride = 0;
    const int32_t* width = nullptr;
    const int32_t* n_kv = nullptr;
    const int32_t* best = nullptr;   ///< its few best archived cells: best[r * best_cells + j] (add_row_best), or null
    int64_t best_cells = 0;
    int64_t page = 4;                  ///< cells a block
    int64_t zone = 0, archived = 0;    ///< the blocks to choose from: [zone, archived)
    int64_t keep = 0;                  ///< the blocks the magnifier holds
    int64_t fresh = 0;                 ///< the most blocks one choice brings back
    const BlockRing* ring = nullptr;   ///< which of them hold a page
};

struct Choice {
    std::vector<int32_t> in;    ///< the blocks to bring back, ascending
    std::vector<int32_t> out;   ///< the blocks whose pages they take once no page is free, the least wanted first
    int64_t probed = 0;         ///< rows that chose
    int64_t picks = 0;          ///< blocks the rows named
    int64_t named = 0;          ///< of them in [zone, archived)
    int64_t firsts = 0;         ///< blocks that are among a row's best
    int64_t left = 0;           ///< wanted blocks left out: no room, or past `fresh`
};

/// One layer's choice: the blocks count_votes, add_row_best, Magnifier::add, Magnifier::hottest and BlockRing::coldest
/// give, without a pass that sorts the whole archive. Its memory is kept from choice to choice.
class Chooser {
public:
    void init(int64_t blocks);
    void reset();   // after a choice that ended in the middle: no votes and no marks are left
    /// Leaves the new heat in `heat`'s plan (Magnifier::take_planned at the landing) and changes nothing else.
    void choose(Magnifier& heat, const ChoiceIn& c, Choice& out);

private:
    std::vector<int32_t> tally_;                         // votes a block, zero between two calls
    std::vector<uint8_t> marked_;                        // a set of blocks, empty between two uses
    std::vector<int32_t> touched_, best_, want_, miss_, cold_;
};

}  // namespace basalt::core::kv_tiers
