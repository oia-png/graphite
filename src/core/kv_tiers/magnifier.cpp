// src/core/kv_tiers/magnifier.cpp - see include/basalt/core/kv_tiers/magnifier.hpp.
#include "basalt/core/kv_tiers/magnifier.hpp"

#include <algorithm>

namespace basalt::core::kv_tiers {

void Magnifier::init(int64_t blocks, float decay, float hold) {
    heat_.assign((size_t) std::max<int64_t>(blocks, 0), 0.0f);
    decay_ = decay;
    hold_ = hold;
}

void Magnifier::clear() { std::fill(heat_.begin(), heat_.end(), 0.0f); }

void Magnifier::clear_outside(const std::vector<BlockRange>& among) {
    int64_t at = 0;
    for (const BlockRange& r : among) {
        std::fill(heat_.begin() + at, heat_.begin() + r.first, 0.0f);
        at = r.end;
    }
    std::fill(heat_.begin() + at, heat_.end(), 0.0f);
}

void Magnifier::add(const std::vector<int32_t>& votes, int64_t rows) {
    for (float& h : heat_) h *= decay_;
    if (rows <= 0) return;
    const size_t n = std::min(votes.size(), heat_.size());
    for (size_t b = 0; b < n; ++b)
        if (votes[b] > 0) heat_[b] += (float) votes[b] / (float) rows;
}

void Magnifier::plan(const std::vector<int32_t>& touched, const std::vector<int32_t>& tally, int64_t rows) {
    const size_t n = heat_.size();
    for (size_t b = 0; b < n; ++b) planned_[b] = heat_[b] * decay_;
    if (rows <= 0) return;
    for (int32_t b : touched) planned_[(size_t) b] += (float) tally[(size_t) b] / (float) rows;
}

std::vector<int32_t> Magnifier::hottest(const std::vector<BlockRange>& among, int64_t keep,
                                        const std::vector<uint8_t>* held) const {
    keep = std::max<int64_t>(keep, 0);
    std::vector<BlockRange> in = among;
    for (BlockRange& r : in) r = {std::max<int64_t>(r.first, 0), std::min<int64_t>(r.end, blocks())};
    std::vector<int32_t> order;   // the blocks with heat; most have none and rank by their number alone
    for (const BlockRange& r : in)
        for (int64_t b = r.first; b < r.end; ++b)
            if (heat_[(size_t) b] > 0.0f) order.push_back((int32_t) b);
    const auto rank = [&](int32_t b) {
        const float h = heat_[(size_t) b];
        return held != nullptr && (size_t) b < held->size() && (*held)[(size_t) b] ? h * (1.0f + hold_) : h;
    };
    const auto hotter = [&](int32_t a, int32_t b) {
        const float ra = rank(a), rb = rank(b);
        if (ra != rb) return ra > rb;
        return a > b;   // the newer block
    };
    if (keep < (int64_t) order.size()) {
        std::nth_element(order.begin(), order.begin() + keep, order.end(), hotter);
        order.resize((size_t) keep);
    }
    std::sort(order.begin(), order.end(), hotter);
    for (size_t i = in.size(); i-- > 0;)
        for (int64_t b = in[i].end; b-- > in[i].first && (int64_t) order.size() < keep;)
            if (!(heat_[(size_t) b] > 0.0f)) order.push_back((int32_t) b);
    return order;
}

VoteCount count_votes(const int32_t* ids, int64_t rows, int64_t stride, const int32_t* width, const int32_t* n_kv,
                      int64_t block_cells, int64_t lo, int64_t hi, std::vector<int32_t>& votes) {
    VoteCount c;
    votes.assign((size_t) std::max<int64_t>(hi, 0), 0);
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t w = std::min<int64_t>(width[r], stride);
        if (n_kv[r] <= w) continue;   // the identity selection: nothing is chosen
        ++c.probed;
        const int32_t* row = ids + r * stride;
        int64_t prev = -1;
        for (int64_t j = 0; j < w; ++j) {
            const int64_t b = row[j] / block_cells;
            if (b == prev || b < 0) continue;
            prev = b;
            ++c.picks;
            if (b >= lo && b < hi) {
                ++votes[(size_t) b];
                ++c.wanted;
            }
        }
    }
    return c;
}

ZoneSwap zone_swap(const std::vector<int32_t>& order, const std::vector<int32_t>& src, const std::vector<float>& heat,
                   int64_t swap_max) {
    ZoneSwap s;
    std::vector<uint8_t> want(heat.size(), 0), held(heat.size(), 0);
    for (int32_t g : order) want[(size_t) g] = 1;
    int64_t empty = 0;
    for (size_t z = 0; z < src.size(); ++z) {
        const int32_t g = src[z];
        if (g >= 0 && want[(size_t) g]) {
            held[(size_t) g] = 1;
            continue;
        }
        s.slots.push_back((int32_t) z);
        empty += g < 0;
    }
    for (int32_t g : order)
        if (!held[(size_t) g]) s.incoming.push_back(g);
    const size_t most = std::min((size_t) (empty + std::max<int64_t>(swap_max, 0)), s.slots.size());
    if (s.incoming.size() > most) s.incoming.resize(most);
    std::stable_sort(s.slots.begin(), s.slots.end(), [&](int32_t x, int32_t y) {
        const int32_t gx = src[(size_t) x], gy = src[(size_t) y];
        const float hx = gx < 0 ? -1.0f : heat[(size_t) gx], hy = gy < 0 ? -1.0f : heat[(size_t) gy];
        return hx < hy;
    });
    return s;
}

int64_t add_row_best(const int32_t* ids, int64_t rows, int64_t cells, int64_t block_cells, int64_t lo, int64_t hi,
                     std::vector<int32_t>& votes) {
    std::vector<int32_t> best;
    hi = std::min<int64_t>(hi, (int64_t) votes.size());
    for (int64_t j = 0; j < rows * cells; ++j) {
        const int64_t b = ids[j] / block_cells;
        if (b >= lo && b < hi) best.push_back((int32_t) b);
    }
    std::sort(best.begin(), best.end());
    best.erase(std::unique(best.begin(), best.end()), best.end());
    for (int32_t b : best) votes[(size_t) b] += (int32_t) rows;
    return (int64_t) best.size();
}

ProbeSchedule::Due ProbeSchedule::at(int64_t pos0, int64_t end, int64_t p0, int64_t T, int64_t epoch, bool has_zone,
                                     bool has_own, ReadOf of) {
    Due d;
    const int64_t at = p0 + T;
    if (p0 == pos0) {   // a read starts: after an answer or a rewind it is a new turn, not the last read's next part
        turn_ = read_epoch_ == epoch &&   // (until it has chosen: its first part may be a few tokens)
                (turn_ || (pos0 != read_to_ && of != ReadOf::Reply));
        read_epoch_ = epoch;
    }
    read_to_ = end;
    if (has_zone) {
        // a conversation's first read chooses its zone whatever its length (a short first question too); a read of
        // kZoneMinRead or more chooses again when the choice came from a shorter one (a short opener, then the real
        // question), after a rewind, every kZoneEvery tokens and at the end of a long read; a new turn's first chunk
        // chooses from kZoneTurn tokens on, a question's last chunk at any length; another short read keeps the zone (a
        // turn is read in parts: the text before the question, the question, the reply's header, the wrap-up after
        // thinking)
        const bool first = zone_at_ < 0 || zone_epoch_ != epoch;
        const bool longer = end - pos0 >= kZoneMinRead;
        const bool rewind = !first && at < zone_at_;
        const bool due = !first && at - zone_at_ >= kZoneEvery;
        const bool long_end = at >= end && end - pos0 >= kZoneEvery;
        const bool turn = turn_ && p0 == pos0 && end - pos0 >= kZoneTurn;
        const bool question = of == ReadOf::Question && at >= end;
        if (first || turn || question || (longer && (zone_short_ || rewind || due || long_end))) {
            d.zone = true;
            zone_at_ = at;
            zone_epoch_ = epoch;
            zone_short_ = !longer;
            turn_ = false;
        }
    }
    if (has_own) {
        const bool fresh = own_at_ < 0 || own_epoch_ != epoch || at < own_at_;
        if (fresh || p0 == pos0 || at >= end || at - own_at_ >= kOwnEvery) {
            d.own = true;
            own_at_ = at;
            own_epoch_ = epoch;
        }
    }
    return d;
}

}  // namespace basalt::core::kv_tiers
