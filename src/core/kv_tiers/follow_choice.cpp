// src/core/kv_tiers/follow_choice.cpp - see include/basalt/core/kv_tiers/follow_choice.hpp.
#include "basalt/core/kv_tiers/follow_choice.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::core::kv_tiers {

void FollowRule::init(int64_t every, int64_t lag) {
    every_ = every;
    lag_ = lag;
    restart(0);
}

void FollowRule::restart(int64_t at) {
    from_ = lo_ = hi_ = at;
    last_ = at - every_ / 2;   // the first choice comes after half the distance: an answer's first words differ most from
                               // what its prompt looked for
    reading_ = false;
}

FollowRule::Step FollowRule::window(int64_t lo, int64_t hi, bool keeps_rows, bool reading, bool busy, bool archive) {
    Step s;
    if (lo < lo_ || lo > hi_) {   // a rewind, or a gap no window of this answer wrote
        s.drop = busy;
        busy = false;
        restart(lo);
    }
    lo_ = lo;
    hi_ = hi;
    if (!keeps_rows || reading) {
        s.drop = s.drop || busy;
        if (!keeps_rows) from_ = last_ = hi;
        else if (!reading_) from_ = lo;
        reading_ = reading;
        return s;
    }
    const bool first = reading_;   // an answer to a prompt that was read in windows: nothing was chosen for it yet
    reading_ = false;
    // the window about to run must not write over a row the choice may still copy
    if (busy && (lo >= asked_ + std::max<int64_t>(lag_, 1) || hi - (asked_ - rows_) > kKept)) {
        s.land = true;
        busy = false;
    }
    const int64_t rows = std::min(kRows, lo - from_);
    const bool due = first ? lo > last_ : lo - last_ >= every_;
    if (busy || !archive || rows <= 0 || rows + hi - lo > kKept || !due) return s;
    s.rows = rows_ = rows;
    s.land_now = first || lag_ == 0;
    asked_ = last_ = lo;
    return s;
}

namespace {
// a heat's bits: heats are never negative, so their order is that of these
uint32_t bits_of(float h) {
    uint32_t u;
    std::memcpy(&u, &h, 4);
    return u;
}
}  // namespace

void Chooser::init(int64_t blocks) {
    const size_t n = (size_t) std::max<int64_t>(blocks, 0);
    if (tally_.size() >= n) return;
    tally_.assign(n, 0);
    marked_.assign(n, 0);
}

void Chooser::reset() {
    std::fill(tally_.begin(), tally_.end(), 0);
    std::fill(marked_.begin(), marked_.end(), 0);
}

void Chooser::choose(Magnifier& heat, const ChoiceIn& c, Choice& out) {
    out.in.clear();
    out.out.clear();
    out.probed = out.picks = out.named = out.firsts = out.left = 0;
    const int64_t lo = c.zone, hi = std::min(c.archived, heat.blocks());
    // the votes, as count_votes and add_row_best give them
    touched_.clear();
    const auto vote = [&](int64_t b, int64_t n) {
        if (tally_[(size_t) b] == 0) touched_.push_back((int32_t) b);
        tally_[(size_t) b] += (int32_t) n;
    };
    for (int64_t r = 0; r < c.rows; ++r) {
        const int64_t w = std::min<int64_t>(c.width[r], c.stride);
        if (c.n_kv[r] <= w) continue;   // the identity selection: nothing is chosen
        ++out.probed;
        const int32_t* row = c.ids + r * c.stride;
        int64_t cell = 0, end = 0;   // the cells of the block named last
        for (int64_t j = 0; j < w; ++j) {
            if (row[j] < 0 || (row[j] >= cell && row[j] < end)) continue;
            const int64_t b = row[j] / c.page;
            cell = b * c.page;
            end = cell + c.page;
            ++out.picks;
            if (b >= lo && b < hi) {
                vote(b, 1);
                ++out.named;
            }
        }
    }
    if (c.best != nullptr) {
        best_.clear();
        for (int64_t j = 0; j < c.rows * c.best_cells; ++j) {
            const int64_t b = c.best[j] / c.page;
            if (b < lo || b >= hi || marked_[(size_t) b]) continue;
            marked_[(size_t) b] = 1;
            best_.push_back((int32_t) b);
        }
        for (int32_t b : best_) {
            marked_[(size_t) b] = 0;
            vote(b, c.rows);
        }
        out.firsts = (int64_t) best_.size();
    }
    heat.plan(touched_, tally_, out.probed);
    for (int32_t b : touched_) tally_[(size_t) b] = 0;
    if (hi <= lo) return;

    const std::vector<float>& h = heat.planned();
    const auto hotter = [&h](int32_t a, int32_t b) {
        const float x = h[(size_t) a], y = h[(size_t) b];
        return x != y ? x > y : a > b;   // the newer block
    };
    const auto colder = [&h](int32_t a, int32_t b) {
        const float x = h[(size_t) a], y = h[(size_t) b];
        return x != y ? x < y : a < b;
    };
    // the `keep` hottest: the heats counted by their exponent, then only the blocks from the exponent on that fills `keep`
    const int64_t keep = std::clamp<int64_t>(c.keep, 0, hi - lo);
    int64_t count[2][256] = {};
    for (int64_t b = lo; b < hi; ++b) ++count[b & 1][bits_of(h[(size_t) b]) >> 23];
    uint32_t least = 1;   // the smallest bits that may be chosen: 1 any heat at all, zero is left to the fill below
    for (int64_t e = 255, n = 0; e > 0; --e)
        if ((n += count[0][e] + count[1][e]) >= keep) {
            least = (uint32_t) e << 23;
            break;
        }
    want_.clear();
    for (int64_t b = lo; b < hi; ++b)
        if (bits_of(h[(size_t) b]) >= least) want_.push_back((int32_t) b);
    if ((int64_t) want_.size() > keep) {
        std::nth_element(want_.begin(), want_.begin() + keep, want_.end(), hotter);
        want_.resize((size_t) keep);
    }
    for (int64_t b = hi - 1; b >= lo && (int64_t) want_.size() < keep; --b)
        if (bits_of(h[(size_t) b]) == 0) want_.push_back((int32_t) b);

    miss_.clear();
    for (int32_t b : want_) {
        marked_[(size_t) b] = 1;
        if (!c.ring->resident(b)) miss_.push_back(b);
    }
    // the pages: the free ones, then those of the coldest archived blocks nobody wants (block 0 keeps its page)
    const int64_t free = c.ring->free_pages();
    cold_.clear();
    if ((int64_t) miss_.size() > free) {
        const int64_t first = std::max<int64_t>(1, lo);
        for (int64_t p = 0; p < c.ring->usable(); ++p) {
            const int32_t b = c.ring->block_on(p);
            if (b >= first && b < hi && !marked_[(size_t) b]) cold_.push_back(b);
        }
        const int64_t k = std::min((int64_t) miss_.size() - free, (int64_t) cold_.size());
        std::partial_sort(cold_.begin(), cold_.begin() + k, cold_.end(), colder);
        cold_.resize((size_t) k);
    }
    for (int32_t b : want_) marked_[(size_t) b] = 0;
    const int64_t n = std::min({(int64_t) miss_.size(), free + (int64_t) cold_.size(), std::max<int64_t>(c.fresh, 0)});
    if (n < (int64_t) miss_.size()) {
        std::nth_element(miss_.begin(), miss_.begin() + n, miss_.end(), hotter);
        out.left = (int64_t) miss_.size() - n;
        miss_.resize((size_t) n);
    }
    if ((int64_t) cold_.size() > std::max<int64_t>(n - free, 0)) cold_.resize((size_t) std::max<int64_t>(n - free, 0));
    out.in.assign(miss_.begin(), miss_.end());
    std::sort(out.in.begin(), out.in.end());
    out.out.assign(cold_.begin(), cold_.end());
}

}  // namespace basalt::core::kv_tiers
