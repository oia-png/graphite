// include/basalt/core/window_uses.hpp - what a decode window's rows chose, until their sessions say which rows they keep.
//
// ExpertTier::lookup counts the picks of every row as used. The rows of a draft that is not accepted say nothing about the
// text, and neither does what the routers almost chose for them. A model whose host looks up layer by layer records its
// windows here and hands the record to the tier once the kept rows are known (ModelSession::decode_kept); a doorbell's
// windows go through core::TierExperts::settle_rows. One for each card's tier.
#pragma once

#include "basalt/core/expert_tier.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::model {
class ModelSession;
}

namespace basalt::core {

class NearMisses;

class WindowUses {
public:
    /// A new window, without rows yet. What was recorded of the one before stays counted as its lookups counted it.
    void begin();
    /// The window's next row is row `row` of `session`'s share of it.
    void add(const model::ModelSession* session, int row) { rows_.emplace_back(session, row); }
    int rows() const { return (int) rows_.size(); }

    /// Right before the lookup of the tier's layer `l`: the picks `ids` ([rows][k]) of the window's rows and the `n` distinct
    /// ones the lookup names (below 0: none). Records nothing where the lookups do not read the file, for one row alone, which
    /// is always kept, and for `rows` that are not the window's.
    void before(const ExpertTier& tier, int l, const int32_t* ids, int rows, int k, const int32_t* distinct, int n);
    /// What it recorded of layer `l`: [rows][k], empty for nothing.
    std::vector<int32_t> picks(int l) const { return (size_t) l < layers_.size() ? layers_[(size_t) l].ids : std::vector<int32_t>(); }

    /// `sessions[i]` keeps the first `kept[i]` of its rows: the picks of all others count as used no more, and
    /// `near_misses` (null: none) notes the kept ones' ages. The record is empty after it; without rows nothing happens.
    void keep(ExpertTier& tier, NearMisses* near_misses, model::ModelSession* const* sessions, const int* kept, int n);

private:
    struct Layer {
        int k = 0;
        std::vector<int32_t> ids, seen;            ///< [rows][k], and the distinct ones among them
        std::vector<ExpertTier::Recency> before;   ///< [seen] their uses before the lookup
    };

    std::vector<std::pair<const model::ModelSession*, int>> rows_;   ///< each row's session, and its place there
    std::vector<uint8_t> keep_;                                      ///< [rows]
    std::vector<Layer> layers_;   ///< [the tier's layer], one without ids: not looked up by this window
};

}  // namespace basalt::core
