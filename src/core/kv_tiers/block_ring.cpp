// src/core/kv_tiers/block_ring.cpp - see include/basalt/core/kv_tiers/block_ring.hpp.
#include "basalt/core/kv_tiers/block_ring.hpp"

#include <algorithm>
#include <functional>

namespace basalt::core::kv_tiers {
namespace {
// the free pages are a min-heap: the lowest free page is handed out first
void push_free(std::vector<int32_t>& h, int32_t p) {
    h.push_back(p);
    std::push_heap(h.begin(), h.end(), std::greater<int32_t>());
}
int32_t pop_lowest(std::vector<int32_t>& h) {
    std::pop_heap(h.begin(), h.end(), std::greater<int32_t>());
    const int32_t p = h.back();
    h.pop_back();
    return p;
}
}  // namespace

void BlockRing::init(int64_t blocks, int64_t pages, int64_t reserved) {
    page_of_.assign((size_t) std::max<int64_t>(blocks, 0), -1);
    block_on_.assign((size_t) std::max<int64_t>(pages, 0), -1);
    reserved_ = std::min(std::max<int64_t>(reserved, 0), std::max<int64_t>(pages, 0));
    reset();
    mark_clean();
}

void BlockRing::reset() {
    std::fill(page_of_.begin(), page_of_.end(), -1);
    std::fill(block_on_.begin(), block_on_.end(), -1);
    free_.clear();
    const int64_t n = std::min(usable(), blocks());
    for (int64_t i = 0; i < n; ++i) {
        page_of_[(size_t) i] = (int32_t) i;
        block_on_[(size_t) i] = (int32_t) i;
    }
    for (int64_t p = n; p < usable(); ++p) push_free(free_, (int32_t) p);   // page n is taken first
    dirty_lo_ = 0;
    dirty_hi_ = blocks() - 1;
}

void BlockRing::touch(int64_t b) {
    dirty_lo_ = std::min(dirty_lo_, b);
    dirty_hi_ = std::max(dirty_hi_, b);
}

int32_t BlockRing::take(int64_t b) {
    const int32_t p = pop_lowest(free_);
    assign(b, p);
    return p;
}

void BlockRing::give_up(int64_t b) {
    const int32_t p = page_of_[(size_t) b];
    if (p < 0) return;
    page_of_[(size_t) b] = -1;
    block_on_[(size_t) p] = -1;
    push_free(free_, p);
    touch(b);
}

std::vector<int32_t> BlockRing::pop_free(size_t n) {
    n = std::min(n, free_.size());
    std::vector<int32_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = pop_lowest(free_);
    return out;
}

void BlockRing::assign(int64_t b, int32_t page) {
    page_of_[(size_t) b] = page;
    block_on_[(size_t) page] = (int32_t) b;
    touch(b);
}

void BlockRing::put_back(const std::vector<int32_t>& pages) {
    for (int32_t p : pages) push_free(free_, p);
}

int32_t BlockRing::hand_over(int64_t from, int64_t to) {
    const int32_t p = page_of_[(size_t) from];
    page_of_[(size_t) from] = -1;
    touch(from);
    assign(to, p);
    return p;
}

int64_t BlockRing::missing(int64_t lo, int64_t hi) const {
    int64_t m = 0;
    for (int64_t b = lo; b < hi; ++b) m += page_of_[(size_t) b] < 0;
    return m;
}

int64_t BlockRing::resident_in(int64_t lo, int64_t hi) const {
    return std::max<int64_t>(hi - lo, 0) - missing(lo, std::max(lo, hi));
}

std::vector<int32_t> BlockRing::coldest(int64_t lo, int64_t hi, const std::vector<float>* heat,
                                        const std::vector<uint8_t>* keep, int64_t k) const {
    std::vector<int32_t> cand;
    for (int64_t b = lo; b < hi; ++b)
        if (page_of_[(size_t) b] >= 0 && !(keep && (*keep)[(size_t) b])) cand.push_back((int32_t) b);
    const auto colder = [&](int32_t x, int32_t y) {
        const float hx = heat && (size_t) x < heat->size() ? (*heat)[(size_t) x] : 0.0f;
        const float hy = heat && (size_t) y < heat->size() ? (*heat)[(size_t) y] : 0.0f;
        if (hx != hy) return hx < hy;
        return x < y;
    };
    if (k < (int64_t) cand.size()) {
        std::partial_sort(cand.begin(), cand.begin() + std::max<int64_t>(k, 0), cand.end(), colder);
        cand.resize((size_t) std::max<int64_t>(k, 0));
    } else {
        std::sort(cand.begin(), cand.end(), colder);
    }
    return cand;
}

void BlockRing::mark_clean() {
    dirty_lo_ = INT64_MAX;
    dirty_hi_ = -1;
}

bool BlockRing::consistent() const {
    std::vector<uint8_t> seen(block_on_.size(), 0);
    for (int32_t p : free_) {
        if (p < 0 || p >= (int32_t) block_on_.size() || block_on_[(size_t) p] != -1 || seen[(size_t) p]) return false;
        seen[(size_t) p] = 1;
    }
    for (size_t b = 0; b < page_of_.size(); ++b) {
        const int32_t p = page_of_[b];
        if (p < 0) continue;
        if (p >= (int32_t) block_on_.size() || block_on_[(size_t) p] != (int32_t) b || seen[(size_t) p]) return false;
        seen[(size_t) p] = 1;
    }
    for (int64_t p = 0; p < usable(); ++p)
        if (!seen[(size_t) p]) return false;   // a page neither free nor held: lost
    for (int64_t p = usable(); p < pages(); ++p)
        if (seen[(size_t) p]) return false;    // a reserved page in use
    return true;
}

}  // namespace basalt::core::kv_tiers
