// src/dense/far_tier.hpp - the far tier of a dense session's K/V (docs/design/kv-archive.md): the newest positions stay
// exact fp16 cells (a window of --kv-window cells plus the magnifier's --kv-magnifier-cells below it); a page of 128
// positions that falls behind them is coded as Kitty blocks (include/basalt/kernels/kitty.hpp, about 2.5 bits a value) that
// the attention reads straight (kitty_attn.cu), its exact cells are kept in an archive file and given back to the KV pool.
// A rewind below the exact cells brings them back from the archive. Version 1: the magnifier's pages are the newest coded
// ones (no probe yet).
//
// The session's caches are one pooled range, a position's cells of every layer side by side (core::PooledKv), so a page
// is one contiguous run of 128 x stride bytes: one copy to the host, one record in the archive.
#pragma once

#include "basalt/core/elastic_array.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/kernels/kitty.hpp"
#include "basalt/kernels/kitty_attn.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace basalt::dense {

class FarTier {
public:
    static constexpr int kPage = kernels::kitty::kPage;   ///< positions a page holds
    static constexpr int kResShift = 7;                   ///< the residency map's block: a page
    static constexpr int kSplits = 8;                     ///< the decode attention's split slots for the pages
    static constexpr int kPromptRows = 512;               ///< the rows of a prompt chunk's part over the pages

    FarTier() = default;
    ~FarTier();
    FarTier(const FarTier&) = delete;
    FarTier& operator=(const FarTier&) = delete;

    /// Set up for one session: `window` exact cells behind the newest position, `mag` more below them, pages coded
    /// beyond; n_attn attention layers of n_kv heads of head_dim (64 or 128); max_positions; the pooled range's base and
    /// stride and each layer's K and V byte offsets in a position's record; `dir` for the archive file (empty: the temp
    /// directory).
    bool init(int64_t window, int64_t mag, const std::string& dir, int n_attn, int n_kv, int head_dim, int64_t max_positions,
              const uint8_t* cells, int64_t stride, const std::vector<int64_t>& k_off, const std::vector<int64_t>& v_off,
              std::string& err);
    bool on() const { return on_; }
    /// The kernels' view of attention layer ai (pool, list, splits).
    const kernels::KittyPages* pages(int ai) const { return on_ ? &kp_[(size_t) ai] : nullptr; }
    /// The residency map on the card (blocks of 1 << kResShift positions).
    const uint8_t* res() const { return d_res_; }
    /// The first position whose cells are on the card.
    int64_t floor() const { return (int64_t) far_ * kPage; }
    int64_t coded() const { return (int64_t) coded_ * kPage; }

    /// After a window or a chunk that left `end` positions (the stream has finished): codes the pages that fell behind
    /// the exact cells and gives the cells under the magnifier back to `kv`'s pool.
    bool advance(int64_t end, core::PooledKv& kv, core::SharedKvPool& pool, cudaStream_t s, std::string& err);
    /// A rewind to `pos`: the pages from pos's on are dropped, and the cells from max(0, pos's page - the magnifier)
    /// on come back exact from the archive.
    bool rewind(int64_t pos, core::PooledKv& kv, core::SharedKvPool& pool, cudaStream_t s, std::string& err);
    /// A new conversation: nothing coded, every cell back on the card (zeroed, not read from the archive).
    bool reset(core::PooledKv& kv, core::SharedKvPool& pool, cudaStream_t s, std::string& err);

private:
    bool code_page(int page, std::string& err);
    bool sync_device(std::string& err);   // the list and the residency map to the card
    bool restore_pages(int from, int to, core::PooledKv& kv, core::SharedKvPool& pool, cudaStream_t s, std::string& err);

    bool on_ = false;
    int64_t window_ = 0, mag_pages_ = 0, max_positions_ = 0, stride_ = 0;
    int n_attn_ = 0, n_kv_ = 0, hd_ = 0, max_pages_ = 0;
    const uint8_t* cells_ = nullptr;
    std::vector<int64_t> k_off_, v_off_;
    kernels::kitty::Layout L_{};
    uint64_t slot_bytes_ = 0, page_bytes_ = 0;
    core::ElasticArray pool_;            // [page][layer][n_kv] blocks
    int32_t* d_list_ = nullptr;          // [1 + max_pages]: the far pages (the coded ones under the magnifier)
    uint8_t* d_res_ = nullptr;           // [max_pages + 1]
    std::vector<int32_t> h_list_;
    std::vector<uint8_t> h_res_;
    std::vector<kernels::KittyPages> kp_;
    int coded_ = 0, far_ = 0;            // pages coded; pages off the card (read as Kitty), far_ <= coded_
    std::FILE* archive_ = nullptr;
    std::string archive_path_;
    std::vector<uint8_t> h_page_, h_blocks_;
};

}  // namespace basalt::dense
