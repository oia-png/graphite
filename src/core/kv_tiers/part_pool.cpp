// src/core/kv_tiers/part_pool.cpp - see include/basalt/core/kv_tiers/part_pool.hpp.
#include "basalt/core/kv_tiers/part_pool.hpp"
#include "basalt/log.hpp"

#include <algorithm>

namespace basalt::core::kv_tiers {
namespace {

// the keys [layer][want][dim] out of those of `have`, a range that holds it
std::vector<uint16_t> part_of(std::vector<uint16_t> keys, BlockRange have, BlockRange want, int64_t layers, int64_t dim) {
    if (want.size() == have.size()) return keys;
    std::vector<uint16_t> out((size_t) (layers * want.size() * dim));
    for (int64_t l = 0; l < layers; ++l)
        std::copy_n(keys.begin() + (l * have.size() + want.first - have.first) * dim, want.size() * dim,
                    out.begin() + l * want.size() * dim);
    return out;
}

}  // namespace

void PartPool::refresh(const PartStore& store, int64_t most, int64_t id, std::vector<uint16_t> fresh) {
    std::vector<Part> old;
    old.swap(parts_);
    const std::vector<PartInfo>& all = store.parts();
    int64_t room = most;
    unread_ = 0;
    for (size_t i = all.size(); i-- > 0 && room > 0;) {   // the newest first
        const PartInfo& p = all[i];
        Part t;
        t.info = p;
        t.kept = {std::max(p.first, p.end - room), p.end};
        const auto was = std::find_if(old.begin(), old.end(), [&](const Part& o) {
            return o.info.id == p.id && o.kept.end == p.end && o.kept.first <= t.kept.first;
        });
        if (was != old.end()) {
            t.keys = part_of(std::move(was->keys), was->kept, t.kept, layers_, dim_);
        } else if (p.id == id) {
            t.keys = part_of(std::move(fresh), {p.first, p.end}, t.kept, layers_, dim_);
        } else if (!store.read_keys(p, t.kept.first, t.kept.end, t.keys)) {
            basalt::log::warn("basalt", "K/V archive: the keys of part %lld cannot be read: left out", (long long) p.id);
            unread_ += p.end - p.first;
            continue;
        }
        t.own = {t.kept};
        if (p.chain)
            for (const Part& newer : parts_) {
                BlockRange both = newer.info.shared_with(*p.chain);
                both.first = std::max(both.first, newer.kept.first);
                cut_range(t.own, both);
            }
        room -= t.kept.size();
        parts_.push_back(std::move(t));
    }
    std::reverse(parts_.begin(), parts_.end());
    blocks_ = 0;
    for (Part& t : parts_) {
        t.base = blocks_;
        blocks_ += t.kept.size();
    }
    beside({});
}

void PartPool::beside(const std::vector<uint64_t>& live) {
    open_.clear();
    before_.clear();
    candidates_ = 0;
    for (const Part& t : parts_) {
        std::vector<BlockRange> own = t.own;
        cut_range(own, t.info.shared_with(live));
        for (const BlockRange& r : own) {
            const int64_t at = t.base - t.kept.first;
            open_.push_back({at + r.first, at + r.end});
            before_.push_back(candidates_);
            candidates_ += r.size();
        }
    }
}

int64_t PartPool::number(int64_t i) const {
    const size_t k = (size_t) (std::upper_bound(before_.begin(), before_.end(), i) - before_.begin()) - 1;
    return open_[k].first + i - before_[k];
}

PartPool::Place PartPool::place(int64_t number) const {
    const auto next = std::upper_bound(parts_.begin(), parts_.end(), number,
                                       [](int64_t n, const Part& t) { return n < t.base; });
    const Part& t = *(next - 1);
    return {&t.info, t.kept.first + number - t.base, t.keys.data() + (number - t.base) * dim_, t.kept.size() * dim_};
}

void PartPool::copy_keys(int64_t layer, int64_t i, int64_t n, uint16_t* out) const {
    size_t k = (size_t) (std::upper_bound(before_.begin(), before_.end(), i) - before_.begin()) - 1;
    for (; n > 0; ++k) {
        const int64_t first = open_[k].first + i - before_[k], step = std::min(n, open_[k].end - first);
        const Place at = place(first);
        std::copy_n(at.keys + layer * at.stride, step * dim_, out);
        out += step * dim_;
        i += step;
        n -= step;
    }
}

}  // namespace basalt::core::kv_tiers
