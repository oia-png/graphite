// include/basalt/core/kv_tiers/token_chain.hpp - which blocks two conversations have in common: a K/V block depends on
// every token up to its end, so a block is named by a hash of all of them, and two conversations share their blocks up
// to the first name that differs. Host logic only.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::core::kv_tiers {

/// Blocks [first, end).
struct BlockRange {
    int64_t first = 0, end = 0;
    int64_t size() const { return end > first ? end - first : 0; }
};

/// Goes on with `chain` up to the last whole block of the `n` tokens `ids`: chain[b] names the tokens [0, (b + 1) *
/// cells). What `chain` holds already must be of the same tokens.
inline void extend_chain(std::vector<uint64_t>& chain, const int32_t* ids, int64_t n, int64_t cells) {
    const auto mix = [](uint64_t x) {   // splitmix64's finalizer
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    };
    uint64_t h = chain.empty() ? 0x9e3779b97f4a7c15ull : chain.back();
    for (int64_t b = (int64_t) chain.size(); (b + 1) * cells <= n; ++b) {
        for (int64_t j = 0; j < cells; ++j) h = mix(h + 0x9e3779b97f4a7c15ull + (uint32_t) ids[b * cells + j]);
        chain.push_back(h);
    }
}

/// The blocks from the start that both chains name the same.
inline int64_t common_blocks(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
    int64_t lo = 0, hi = (int64_t) std::min(a.size(), b.size());
    while (lo < hi) {   // equal at b: equal at every block before it
        const int64_t mid = (lo + hi + 1) / 2;
        if (a[(size_t) mid - 1] == b[(size_t) mid - 1]) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

/// Takes the blocks of `what` out of `from` (ascending, apart).
inline void cut_range(std::vector<BlockRange>& from, BlockRange what) {
    if (what.size() == 0) return;
    std::vector<BlockRange> left;
    for (const BlockRange& r : from) {
        const BlockRange before{r.first, std::min(r.end, what.first)}, after{std::max(r.first, what.end), r.end};
        if (before.size() > 0) left.push_back(before);
        if (after.size() > 0) left.push_back(after);
    }
    from.swap(left);
}

inline int64_t blocks_in(const std::vector<BlockRange>& ranges) {
    int64_t n = 0;
    for (const BlockRange& r : ranges) n += r.size();
    return n;
}

}  // namespace basalt::core::kv_tiers
