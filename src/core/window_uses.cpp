// src/core/window_uses.cpp
#include "basalt/core/window_uses.hpp"

#include "basalt/core/near_misses.hpp"

namespace basalt::core {

void WindowUses::begin() {
    rows_.clear();
    for (Layer& x : layers_) x.ids.clear();
}

void WindowUses::before(const ExpertTier& tier, int l, const int32_t* ids, int rows, int k, const int32_t* distinct, int n) {
    if (rows < 2 || (size_t) rows != rows_.size() || !tier.visit_reads()) return;
    if (layers_.size() <= (size_t) l) layers_.resize((size_t) l + 1);
    Layer& x = layers_[(size_t) l];
    x.k = k;
    x.ids.assign(ids, ids + (size_t) rows * (size_t) k);
    x.seen.clear();
    for (int i = 0; i < n; ++i)
        if (distinct[i] >= 0 && distinct[i] < tier.experts_per_layer()) x.seen.push_back(distinct[i]);
    x.before.resize(x.seen.size());
    tier.stamps_of(l, x.seen.data(), (int) x.seen.size(), x.before.data());
}

void WindowUses::keep(ExpertTier& tier, NearMisses* near_misses, model::ModelSession* const* sessions, const int* kept, int n) {
    if (rows_.empty()) return;
    keep_.assign(rows_.size(), 0);
    for (size_t r = 0; r < rows_.size(); ++r)
        for (int i = 0; i < n; ++i)
            if (rows_[r].first == sessions[i] && rows_[r].second < kept[i]) keep_[r] = 1;
    for (size_t l = 0; l < layers_.size(); ++l)
        if (const Layer& x = layers_[l]; !x.ids.empty())
            tier.stamp_rows((int) l, x.ids.data(), rows(), x.k, keep_.data(), x.seen.data(), (int) x.seen.size(),
                            x.before.data());
    if (near_misses) {
        for (int l = 0; l < near_misses->layers(); ++l)
            for (int r = 0; r < near_misses->rows() && r < rows(); ++r)
                if (keep_[(size_t) r]) near_misses->note(tier, l, r);
        near_misses->done();
    }
    begin();
}

}  // namespace basalt::core
