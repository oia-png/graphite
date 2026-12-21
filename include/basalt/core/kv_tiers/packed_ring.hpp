// include/basalt/core/kv_tiers/packed_ring.hpp - the card's copy of the coded blocks in the MEMORY mode (--memory;
// docs/design/kvtc-native.md): which block's KVTC record each slot of the packed pool holds. Blocks take slots in turn;
// when every slot is taken the oldest copy leaves the card (its block keeps the archive's record). Host logic only: the
// caller copies the records and writes the block table (kv_blocks.cuh: a packed entry names the slot).
#pragma once
#include <cstdint>
#include <vector>

namespace basalt::core::kv_tiers {

class PackedRing {
public:
    /// `blocks` blocks of the sequence at most, `slots` records on the card; every slot free.
    void init(int64_t blocks, int64_t slots);
    /// A new sequence: every slot free, the turn from slot 0.
    void reset();

    int64_t blocks() const { return (int64_t) slot_of_.size(); }
    int64_t slots() const { return (int64_t) block_on_.size(); }
    /// The slot block `b` holds, -1 when it holds none.
    int32_t slot_of(int64_t b) const { return b >= 0 && b < blocks() ? slot_of_[(size_t) b] : -1; }
    /// The block slot `s` holds, -1 when it is free.
    int32_t block_on(int64_t s) const { return block_on_[(size_t) s]; }

    /// The next slot in turn for block `b`, which holds none; `evicted` is the block that held it (-1: none).
    int32_t put(int64_t b, int32_t& evicted);
    /// Blocks from `b0` on give their slots up (a rewind: their records are stale); `dropped` gets them. The turn goes
    /// back over the slots freed at its end, so the next blocks take them again.
    void drop_from(int64_t b0, std::vector<int32_t>& dropped);

    /// Every held slot's block holds it back (for tests and checks).
    bool consistent() const;

private:
    std::vector<int32_t> slot_of_;    // block -> slot, -1: none
    std::vector<int32_t> block_on_;   // slot -> block, -1: free
    int64_t next_ = 0;                // the slot the next block takes
};

}  // namespace basalt::core::kv_tiers
