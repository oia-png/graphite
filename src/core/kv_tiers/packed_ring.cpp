// src/core/kv_tiers/packed_ring.cpp - see include/basalt/core/kv_tiers/packed_ring.hpp.
#include "basalt/core/kv_tiers/packed_ring.hpp"

#include <algorithm>

namespace basalt::core::kv_tiers {

void PackedRing::init(int64_t blocks, int64_t slots) {
    slot_of_.assign((size_t) std::max<int64_t>(blocks, 0), -1);
    block_on_.assign((size_t) std::max<int64_t>(slots, 0), -1);
    next_ = 0;
}

void PackedRing::reset() {
    std::fill(slot_of_.begin(), slot_of_.end(), -1);
    std::fill(block_on_.begin(), block_on_.end(), -1);
    next_ = 0;
}

int32_t PackedRing::put(int64_t b, int32_t& evicted) {
    evicted = -1;
    if (slots() == 0 || b < 0 || b >= blocks()) return -1;
    const int32_t s = (int32_t) next_;
    next_ = (next_ + 1) % slots();
    evicted = block_on_[(size_t) s];
    if (evicted >= 0) slot_of_[(size_t) evicted] = -1;
    block_on_[(size_t) s] = (int32_t) b;
    slot_of_[(size_t) b] = s;
    return s;
}

void PackedRing::drop_from(int64_t b0, std::vector<int32_t>& dropped) {
    dropped.clear();
    for (int64_t s = 0; s < slots(); ++s) {
        const int32_t b = block_on_[(size_t) s];
        if (b >= 0 && b >= b0) {
            dropped.push_back(b);
            slot_of_[(size_t) b] = -1;
            block_on_[(size_t) s] = -1;
        }
    }
    // the turn back over the free slots just behind it
    for (int64_t k = 0; k < slots(); ++k) {
        const int64_t prev = (next_ + slots() - 1) % slots();
        if (block_on_[(size_t) prev] >= 0) break;
        next_ = prev;
    }
}

bool PackedRing::consistent() const {
    for (int64_t s = 0; s < slots(); ++s) {
        const int32_t b = block_on_[(size_t) s];
        if (b >= 0 && (b >= blocks() || slot_of_[(size_t) b] != s)) return false;
    }
    for (int64_t b = 0; b < blocks(); ++b) {
        const int32_t s = slot_of_[(size_t) b];
        if (s >= 0 && (s >= slots() || block_on_[(size_t) s] != b)) return false;
    }
    return true;
}

}  // namespace basalt::core::kv_tiers
