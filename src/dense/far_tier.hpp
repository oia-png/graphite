// src/dense/far_tier.hpp - the far tier of a dense session's K/V (docs/design/kv-archive.md): the newest positions stay
// exact fp16 cells (a window of --kv-window cells); a page of 128 positions that falls behind them is coded as Kitty
// blocks (include/basalt/kernels/kitty.hpp, about 2.5 bits a value) that the attention reads straight (kitty_attn.cu),
// its exact cells are kept in an archive file and given back to the KV pool. A rewind below the exact cells brings them
// back from the archive.
//
// The magnifier (--kv-magnifier-cells): a probe scores every coded page by the share of attention the queries give it
// (the last rows of each prompt chunk, every kProbeEvery decode windows), the scores decay from probe to probe, and the
// hottest pages come back exact from the archive to their own addresses (islands of the pooled range below its front).
// The residency map then has the attention read their cells, the list of Kitty pages leaves them out. Pages are
// magnified in units of whole allocation granules; when a unit would be larger than kMaxUnit pages the magnifier keeps
// the newest coded pages exact instead (the cells under the window).
//
// The session's caches are one pooled range, a position's cells of every layer side by side (core::PooledKv), so a page
// is one contiguous run of 128 x stride bytes: one copy to the host, one record in the archive. A page is coded on the card
// (kitty_encode_page, the CPU encoder's bytes) and its exact cells copied to page-locked memory, from which a thread of the
// tier writes them to the archive behind the forward passes; a read of the archive waits for the writes before it.
#pragma once

#include "basalt/core/elastic_array.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/kernels/kitty.hpp"
#include "basalt/kernels/kitty_attn.hpp"

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::dense {

/// Removes the archive files in `dir` whose process has ended without removing them (init calls it).
void remove_stale_archives(const std::string& dir);

class FarTier {
public:
    static constexpr int kPage = kernels::kitty::kPage;   ///< positions a page holds
    static constexpr int kResShift = 7;                   ///< the residency map's block: a page
    static constexpr int kSplits = 8;                     ///< the decode attention's split slots for the pages
    static constexpr int kPromptRows = 512;               ///< the rows of a prompt chunk's part over the pages
    static constexpr int kProbeRows = 16;                 ///< the last rows of a chunk the probe reads
    static constexpr int kProbeEvery = 32;                ///< decode windows from one probe to the next
    static constexpr int kMaxUnit = 8;                    ///< the most pages a magnified unit spans

    FarTier() = default;
    ~FarTier();
    FarTier(const FarTier&) = delete;
    FarTier& operator=(const FarTier&) = delete;

    /// Set up for one session: `window` exact cells behind the newest position, `mag` cells for the magnifier, pages coded
    /// beyond; n_attn attention layers of n_head query heads and n_kv K/V heads of head_dim (64 or 128); max_positions; the
    /// pooled range's base, stride and allocation granule, each layer's K and V byte offsets in a position's record; `dir`
    /// for the archive file (empty: the temp directory).
    bool init(int64_t window, int64_t mag, const std::string& dir, int n_attn, int n_head, int n_kv, int head_dim,
              int64_t max_positions, const uint8_t* cells, int64_t stride, uint64_t granule, const std::vector<int64_t>& k_off,
              const std::vector<int64_t>& v_off, std::string& err);
    bool on() const { return on_; }
    /// The kernels' view of attention layer ai (pool, list, splits).
    const kernels::KittyPages* pages(int ai) const { return on_ ? &kp_[(size_t) ai] : nullptr; }
    /// The residency map on the card (blocks of 1 << kResShift positions).
    const uint8_t* res() const { return d_res_; }
    /// The first position from which every cell is on the card (below it: Kitty pages and the magnified ones).
    int64_t floor() const { return (int64_t) far_ * kPage; }
    int64_t coded() const { return (int64_t) coded_ * kPage; }
    /// The positions rewind(pos) brings back from the archive.
    int64_t rewind_cost(int64_t pos) const;
    /// How many of `positions` a session backs in `kv` now, when the pool holds `exact` cells (exact_positions): a long
    /// prompt a chunk at a time from the floor on, the cells the magnifier's islands may take under the floor left to them.
    /// 0 while the run is gone (a trim into the released front took it): the read's rewind or reset maps its cells.
    int64_t backable(int64_t positions, int64_t exact, const core::PooledKv& kv) const;
    /// A write at `pos` needs rewind() first: it lies below what is coded, or the cells before it are gone.
    bool behind(int64_t pos, const core::PooledKv& kv) const { return on_ && (pos < coded() || (coded_ > 0 && kv.backed() < pos)); }

    /// After a window or a chunk that left `end` positions (the stream has finished): codes the pages that fell behind
    /// the exact cells and gives their cells back to `kv`'s pool.
    bool advance(int64_t end, core::PooledKv& kv, core::SharedKvPool& pool, cudaStream_t s, std::string& err);
    /// A rewind to `pos`: the magnified pages let go, the cells from pos on given back, and the window behind pos (the
    /// magnifier's pages under it without the probe) back exact from the archive. No more is mapped than that window: when
    /// pos lies in the released front the run starts again under it. False with `refused` when the pool or the card has no
    /// room: nothing coded is lost, and the same rewind can be asked again.
    bool rewind(int64_t pos, core::PooledKv& kv, core::SharedKvPool& pool, cudaStream_t s, bool& refused, std::string& err);
    /// A new conversation: nothing coded, no cell kept (the caller backs the ones it writes).
    bool reset(core::PooledKv& kv, core::SharedKvPool& pool, cudaStream_t s, std::string& err);
    /// The magnified pages let go (their islands unmapped, the pages read as Kitty again).
    bool unmagnify(core::PooledKv& kv, core::SharedKvPool& pool, std::string& err);

    /// The probe of the next forward (a prompt chunk or a window run outside its graph): on only with pages to score.
    void set_probe(bool on) { probing_ = on && probes(); }
    bool probing() const { return probing_; }
    /// A decode window is due to probe (kProbeEvery windows since the last probe).
    bool probe_due() const { return probes() && windows_ >= kProbeEvery; }
    void tick() { ++windows_; }
    /// Inside the forward, attention layer ai: the last rows of q ([rows][n_head][head_dim], fp32) score the coded pages.
    void probe_layer(int ai, const float* q, int rows, cudaStream_t s);
    /// After a probed forward (the stream finished): the scores decay into the heat, the hottest units come back exact,
    /// the cooled ones go. Nothing without a probe since the last call.
    bool magnify(core::PooledKv& kv, core::SharedKvPool& pool, cudaStream_t s, std::string& err);

private:
    int rewind_page(int64_t pos) const;
    static int page_end(int64_t pos) { return (int) ((pos + kPage - 1) / kPage); }   // the pages with a cell before pos
    bool probes() const { return on_ && slots_ > 0 && far_ > 0; }
    // the hottest units by heat brought back exact, the others let go
    bool select(core::PooledKv& kv, core::SharedKvPool& pool, std::string& err);
    bool code_page(int page, cudaStream_t s, std::string& err);
    // the archive's writer: a page's cells in page-locked memory, written by the tier's thread (wait_writes: every write
    // queued is done, false when one failed)
    bool queue_write(int page, cudaStream_t s, std::string& err);
    bool wait_writes(std::string& err);
    void writer();
    // the residency map and the Kitty list from far_ and the magnified pages, both to the card; the probe's list too
    bool rebuild(std::string& err);
    bool read_page(int page, std::string& err);   // archive page -> its cells on the card
    // archive pages from..to-1 (and those below that the run now maps whole) to their cells, the stream finished first
    bool restore_pages(int from, int to, const core::PooledKv& kv, cudaStream_t s, std::string& err);
    int front_page(const core::PooledKv& kv) const;   // pages from it on have every cell mapped in the pooled run
    void drop_held(core::PooledKv& kv, core::SharedKvPool& pool);

    bool on_ = false;
    int64_t window_ = 0, mag_pages_ = 0, max_positions_ = 0, stride_ = 0;
    int n_attn_ = 0, n_head_ = 0, n_kv_ = 0, hd_ = 0, max_pages_ = 0;
    int unit_ = 0, slots_ = 0;           // pages a magnified unit spans; units the magnifier holds (0: no probe)
    const uint8_t* cells_ = nullptr;
    std::vector<int64_t> k_off_, v_off_;
    kernels::kitty::Layout L_{};
    uint64_t slot_bytes_ = 0, page_bytes_ = 0;
    core::ElasticArray pool_;            // [page][layer][n_kv] blocks
    int32_t* d_list_ = nullptr;          // [1 + max_pages]: the pages read as Kitty
    int32_t* d_plist_ = nullptr;         // [1 + max_pages]: the pages the probe scores (every coded one off the card)
    uint8_t* d_res_ = nullptr;           // [max_pages + 1]
    float* d_score_ = nullptr;           // [max_pages]: the probe's scores since the last magnify
    float* d_ml_ = nullptr;              // the probe's scratch
    std::vector<int32_t> h_list_, h_plist_;
    std::vector<uint8_t> h_res_, held_;  // held_: a page is magnified
    std::vector<int> units_;             // the magnified units
    std::vector<float> heat_, h_score_;
    std::vector<kernels::KittyPages> kp_;
    int coded_ = 0, far_ = 0;            // pages coded; pages with cells off the card (far_ <= coded_)
    int n_list_ = 0;
    bool probing_ = false, scored_ = false;
    int windows_ = 0;
    std::FILE* archive_ = nullptr;
    std::string archive_path_;
    std::vector<uint8_t> h_page_;
    int64_t *d_koff_ = nullptr, *d_voff_ = nullptr;   // k_off_, v_off_ on the card (the encoder's)
    static constexpr int kWriteBufs = 4;               // pages in page-locked memory on their way to the archive
    uint8_t* wbuf_[kWriteBufs] = {};
    cudaEvent_t wdone_[kWriteBufs] = {};               // a buffer's copy from the card has landed
    std::vector<int> wfree_;
    std::deque<std::pair<int, int>> wqueue_;           // (page, buffer)
    int wbusy_ = 0;
    bool wstop_ = false, wfailed_ = false;
    std::mutex wmu_;
    std::condition_variable wcv_;
    std::thread wthread_;
};

}  // namespace basalt::dense
