// include/basalt/core/kv_tiers/block_ring.hpp - which blocks of a conversation hold a VRAM page, for one attention
// layer of the K/V tiers (the ring slot strategy: the block table maps a block to its slot).
//
// The conversation is cut into blocks of a few cells (the page size); a layer's K/V lives in a ring of `pages` VRAM
// pages, fewer than the conversation's blocks. A block is resident when it holds a page. The ring keeps the map both
// ways, the free pages, and the range of blocks whose page-table entries changed since the caller last wrote the table
// to the card. Host logic only: the caller moves the bytes and writes the table.
#pragma once
#include <cstdint>
#include <vector>

namespace basalt::core::kv_tiers {

class BlockRing {
public:
    /// `blocks` blocks of the conversation at most, `pages` VRAM pages of which the last `reserved` are the caller's
    /// own (never a block's, never free); starts as reset() leaves it, nothing dirty.
    void init(int64_t blocks, int64_t pages, int64_t reserved = 0);

    /// A new conversation: blocks [0, min(usable(), blocks)) on the pages of the same number, the other usable pages
    /// free, every block's entry dirty.
    void reset();
    /// The pages blocks may hold: [0, usable()); the reserved ones follow.
    int64_t usable() const { return pages() - reserved_; }

    int64_t blocks() const { return (int64_t) page_of_.size(); }
    int64_t pages() const { return (int64_t) block_on_.size(); }
    int64_t free_pages() const { return (int64_t) free_.size(); }

    /// The page block `b` holds, -1 when it holds none.
    int32_t page_of(int64_t b) const { return page_of_[(size_t) b]; }
    bool resident(int64_t b) const { return page_of_[(size_t) b] >= 0; }
    /// The block page `p` holds, -1 when it is free.
    int32_t block_on(int64_t p) const { return block_on_[(size_t) p]; }

    /// The lowest free page for block `b`, which holds none; the ring must have a free page. Lowest first, a page past
    /// the cells a sequence has written is taken only when every lower one is held: the caller backs the pages up to
    /// its end (a rewind's freed pages and a decode window's look-ahead are not handed to a lower block before them).
    int32_t take(int64_t b);
    /// Block `b` gives its page back (nothing when it holds none).
    void give_up(int64_t b);

    /// The `n` lowest free pages, ascending, taken off the free list for blocks the caller fills first (a read from
    /// disk); each then goes to its block with assign(), or back with put_back() when the fill fails.
    std::vector<int32_t> pop_free(size_t n);
    void assign(int64_t b, int32_t page);
    void put_back(const std::vector<int32_t>& pages);
    /// Block `to`, which holds no page, takes the page of `from`, which holds one and has none after. Returns the page.
    int32_t hand_over(int64_t from, int64_t to);

    /// Blocks in [lo, hi) without a page.
    int64_t missing(int64_t lo, int64_t hi) const;
    /// Blocks in [lo, hi) with a page.
    int64_t resident_in(int64_t lo, int64_t hi) const;
    /// The `k` coldest blocks in [lo, hi) that hold a page and are not marked in `keep`, coldest first. `heat` is per
    /// block (a block past its end is cold); equal heat: the older block first. Null `heat` or `keep`: none.
    std::vector<int32_t> coldest(int64_t lo, int64_t hi, const std::vector<float>* heat, const std::vector<uint8_t>* keep,
                                 int64_t k) const;

    /// The blocks whose entries changed since mark_clean(): [dirty_lo(), dirty_hi()], empty when dirty_hi() < dirty_lo().
    bool dirty() const { return dirty_hi_ >= dirty_lo_; }
    int64_t dirty_lo() const { return dirty_lo_; }
    int64_t dirty_hi() const { return dirty_hi_; }
    void mark_clean();

    /// Every resident block's page holds it back and no page is both free and held (for tests and checks).
    bool consistent() const;

private:
    void touch(int64_t b);

    std::vector<int32_t> page_of_;    // block -> page, -1: none
    std::vector<int32_t> block_on_;   // page -> block, -1: free
    std::vector<int32_t> free_;       // a min-heap: the next page taken is the lowest free one
    int64_t dirty_lo_ = INT64_MAX, dirty_hi_ = -1;
    int64_t reserved_ = 0;
};

}  // namespace basalt::core::kv_tiers
