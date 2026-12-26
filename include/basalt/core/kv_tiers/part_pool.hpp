// include/basalt/core/kv_tiers/part_pool.hpp - the block keys of the earlier conversations' parts in RAM, and which of
// them a memory zone may take blocks from. Host logic only.
//
// The searched blocks are numbered from 0, the parts longest without use first, a part's blocks in order, so of two
// blocks the higher number is the newer. When there is no room for all of them the newest are searched, a part of a part
// too. A zone's candidates are the searched blocks but two kinds: those a newer part holds as well (a block counts
// once), and those the conversation being read or written holds itself (beside()).
#pragma once
#include "basalt/core/kv_tiers/part_store.hpp"

#include <cstdint>
#include <vector>

namespace basalt::core::kv_tiers {

class PartPool {
public:
    void init(int64_t layers, int64_t key_dim) { layers_ = layers, dim_ = key_dim; }
    /// The store's parts, at most `most` blocks of them. Keys in RAM already are kept, `fresh` are those of all blocks of
    /// part `id` (just kept), the others are read; a part whose keys cannot be read is left out with a warning.
    void refresh(const PartStore& store, int64_t most, int64_t id = 0, std::vector<uint16_t> fresh = {});
    int64_t blocks() const { return blocks_; }
    /// The blocks of the parts left out because their keys could not be read.
    int64_t unread() const { return unread_; }
    /// The RAM a searched block's keys take, all layers.
    uint64_t block_bytes() const { return (uint64_t) (layers_ * dim_) * 2; }

    /// The candidates of a conversation whose tokens have the chain `live` (its whole prompt, read or not).
    void beside(const std::vector<uint64_t>& live);
    int64_t candidates() const { return candidates_; }
    /// The candidates' numbers, ascending.
    const std::vector<BlockRange>& open() const { return open_; }
    /// The number of candidate `i` (candidates counted in the order of their numbers).
    int64_t number(int64_t i) const;
    /// The keys of layer `layer` of the candidates [i, i + n) to `out`.
    void copy_keys(int64_t layer, int64_t i, int64_t n, uint16_t* out) const;

    struct Place {
        const PartInfo* part = nullptr;
        int64_t block = 0;               ///< of the part
        const uint16_t* keys = nullptr;  ///< layer 0's key
        int64_t stride = 0;              ///< values between two layers' keys
    };
    Place place(int64_t number) const;

private:
    struct Part {
        PartInfo info;
        BlockRange kept;               // its searched blocks
        int64_t base = 0;              // the number of the first of them
        std::vector<uint16_t> keys;    // [layer][kept][dim]
        std::vector<BlockRange> own;   // of `kept`, those no newer part holds
    };
    int64_t layers_ = 0, dim_ = 0, blocks_ = 0, unread_ = 0, candidates_ = 0;
    std::vector<Part> parts_;
    std::vector<BlockRange> open_;   // each within one part
    std::vector<int64_t> before_;    // the candidates before each of them
};

}  // namespace basalt::core::kv_tiers
