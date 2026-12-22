// include/basalt/core/kv_tiers/tier_table.hpp - the block table of one layer (kernels/kv_blocks.cuh): one int32 per
// logical block at a fixed device address, which the cache-reading kernels read (QSA: the layer's page table). The
// table's host copy is its only writer: entries change here and the changed range goes to the card (Tiers::upload).
// Host logic only.
#pragma once
#include "basalt/core/kv_tiers/block_ring.hpp"
#include "basalt/core/kv_tiers/packed_ring.hpp"

#include <cstdint>
#include <vector>

namespace basalt::core::kv_tiers {

/// Where the entries of blocks without a slot come from: the card's packed copies (MEMORY mode) and whether the table
/// shows them (decode reads them) or hides them (the prompt path does not read them).
struct PackedView {
    const PackedRing* ring = nullptr;
    bool shown = false;
};

class TierTable {
public:
    /// `blocks` entries of the table at `device` (null: a host-only table, for tests); an exact entry is the slot times
    /// `slot_mul`. The entries start as the ring's view after `BlockRing::init` (the card's table is written so when the
    /// layer is built), nothing changed.
    void init(int32_t* device, int64_t blocks, int64_t slot_mul, const BlockRing& ring);

    int64_t blocks() const { return (int64_t) host_.size(); }
    int32_t* device() const { return device_; }
    int32_t entry(int64_t b) const { return host_[(size_t) b]; }
    const int32_t* host() const { return host_.data(); }

    /// Block b's entry (kv_blocks.cuh): exact at a slot, hidden, or any other form.
    void set_exact(int64_t b, int64_t slot);
    void set_hidden(int64_t b);
    void set(int64_t b, int32_t entry);

    /// The entries of the ring's changed blocks from its view: a block with a slot exact there, the others packed when
    /// `packed` shows a copy of them, else hidden; the ring is clean after.
    void sync(BlockRing& ring, const PackedView& packed = {});
    /// Block b's entry from the ring and the packed copies, as sync() writes it.
    void refresh(int64_t b, const BlockRing& ring, const PackedView& packed);

    /// The entries changed since the last mark_uploaded(): [changed_lo(), changed_hi()], none when hi < lo.
    bool changed() const { return hi_ >= lo_; }
    int64_t changed_lo() const { return lo_; }
    int64_t changed_hi() const { return hi_; }
    void mark_uploaded();

private:
    std::vector<int32_t> host_;
    int32_t* device_ = nullptr;
    int64_t mul_ = 1;
    int64_t lo_ = INT64_MAX, hi_ = -1;
};

}  // namespace basalt::core::kv_tiers
