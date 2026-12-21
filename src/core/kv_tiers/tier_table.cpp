// src/core/kv_tiers/tier_table.cpp - see include/basalt/core/kv_tiers/tier_table.hpp.
#include "basalt/core/kv_tiers/tier_table.hpp"
#include "basalt/kernels/kv_blocks.cuh"

#include <algorithm>

namespace basalt::core::kv_tiers {

void TierTable::init(int32_t* device, int64_t blocks, int64_t slot_mul, const BlockRing& ring) {
    device_ = device;
    mul_ = std::max<int64_t>(slot_mul, 1);
    host_.assign((size_t) std::max<int64_t>(blocks, 0), basalt::kernels::kKvBlockHidden);
    for (int64_t b = 0; b < this->blocks() && b < ring.blocks(); ++b)
        if (ring.resident(b)) host_[(size_t) b] = (int32_t) (ring.page_of(b) * mul_);
    mark_uploaded();
}

void TierTable::set(int64_t b, int32_t entry) {
    if (host_[(size_t) b] == entry) return;
    host_[(size_t) b] = entry;
    lo_ = std::min(lo_, b);
    hi_ = std::max(hi_, b);
}

void TierTable::set_exact(int64_t b, int64_t slot) { set(b, (int32_t) (slot * mul_)); }

void TierTable::set_hidden(int64_t b) { set(b, basalt::kernels::kKvBlockHidden); }

void TierTable::refresh(int64_t b, const BlockRing& ring, const PackedView& packed) {
    if (b < 0 || b >= blocks()) return;
    if (b < ring.blocks() && ring.resident(b)) {
        set_exact(b, ring.page_of(b));
        return;
    }
    const int32_t s = packed.shown && packed.ring != nullptr ? packed.ring->slot_of(b) : -1;
    if (s >= 0) set(b, basalt::kernels::kv_block_packed_entry(s));
    else set_hidden(b);
}

void TierTable::sync(BlockRing& ring, const PackedView& packed) {
    if (!ring.dirty()) return;
    const int64_t hi = std::min(ring.dirty_hi(), blocks() - 1);
    for (int64_t b = ring.dirty_lo(); b <= hi; ++b) refresh(b, ring, packed);
    ring.mark_clean();
}

void TierTable::mark_uploaded() {
    lo_ = INT64_MAX;
    hi_ = -1;
}

}  // namespace basalt::core::kv_tiers
