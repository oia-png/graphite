// src/dense/far_tier.cpp - the far tier of a dense session's K/V (far_tier.hpp).
#include "far_tier.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/shared_memory.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <thread>

namespace basalt::dense {
namespace {

int seek(std::FILE* f, uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, (int64_t) off, SEEK_SET);
#else
    return fseeko(f, (off_t) off, SEEK_SET);
#endif
}

constexpr char kArchivePrefix[] = "graphite-far-";
constexpr int64_t kUnnamedAgeSeconds = 60;

constexpr float kDecay = 0.5f;   // the heat a probe leaves for the next
constexpr float kKeep = 1.25f;   // a held unit's edge over a new one (no swap for a near tie)

}  // namespace

// Archives are named <prefix><pid>-<id>.bin; earlier builds' <prefix><id>.bin name no process and go by their age.
void remove_stale_archives(const std::string& dir) {
    std::vector<platform::DirFile> files;
    if (!platform::list_files(dir, files)) return;
    const size_t head = sizeof kArchivePrefix - 1;
    const int64_t now = platform::file_time_now();
    for (const auto& f : files) {
        if (f.name.compare(0, head, kArchivePrefix) != 0 || f.name.size() < head + 5 || f.name.compare(f.name.size() - 4, 4, ".bin") != 0) continue;
        const size_t dash = f.name.find('-', head);
        bool stale = false;
        if (dash == std::string::npos) {
            stale = now - f.mtime > kUnnamedAgeSeconds;
        } else {
            char* end = nullptr;
            const long long pid = std::strtoll(f.name.c_str() + head, &end, 10);
            stale = end == f.name.c_str() + dash && pid > 0 && pid != platform::process_id() &&
                    !platform::SharedMemoryRegion::pid_alive((uint64_t) pid);
        }
        if (stale) (void) platform::remove_file((std::filesystem::path(dir) / f.name).string());   // refused while in use
    }
}

FarTier::~FarTier() {
    if (wthread_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(wmu_);
            wstop_ = true;
        }
        wcv_.notify_all();
        wthread_.join();
    }
    for (int i = 0; i < kWriteBufs; ++i) {
        if (wbuf_[i]) cudaFreeHost(wbuf_[i]);
        if (wdone_[i]) cudaEventDestroy(wdone_[i]);
    }
    if (archive_) {
        std::fclose(archive_);
        std::error_code ec;
        std::filesystem::remove(archive_path_, ec);
    }
    for (void* p : {(void*) d_list_, (void*) d_plist_, (void*) d_res_, (void*) d_score_, (void*) d_ml_, (void*) d_koff_, (void*) d_voff_})
        if (p) cudaFree(p);
}

bool FarTier::init(int64_t window, int64_t mag, const std::string& dir, int n_attn, int n_head, int n_kv, int head_dim,
                   int64_t max_positions, const uint8_t* cells, int64_t stride, uint64_t granule, const std::vector<int64_t>& k_off,
                   const std::vector<int64_t>& v_off, std::string& err) {
    if (window <= 0) return true;
    if ((head_dim != 64 && head_dim != 128) || n_attn < 1 || (int) k_off.size() != n_attn || (int) v_off.size() != n_attn || !cells ||
        n_kv < 1 || n_head % n_kv) {
        err = "the far tier (--kv-window) takes the fp16 cache at head widths 64 and 128";
        return false;
    }
    window_ = std::max<int64_t>(window, kPage);
    mag_pages_ = std::max<int64_t>(0, (mag + kPage - 1) / kPage);
    max_positions_ = max_positions;
    n_attn_ = n_attn;
    n_head_ = n_head;
    n_kv_ = n_kv;
    hd_ = head_dim;
    cells_ = cells;
    stride_ = stride;
    k_off_ = k_off;
    v_off_ = v_off;
    max_pages_ = (int) ((max_positions + kPage - 1) / kPage);
    L_ = kernels::kitty::layout(head_dim, kernels::kitty::boost(head_dim));
    slot_bytes_ = ((uint64_t) n_attn * n_kv * L_.size + 255) / 256 * 256;
    page_bytes_ = (uint64_t) kPage * (uint64_t) stride;
    // the magnifier's unit: the fewest pages that are whole granules (an island maps whole granules at a page's address)
    if (granule > 0) {
        const uint64_t u = granule / std::gcd(granule, page_bytes_);
        if (u <= (uint64_t) kMaxUnit) unit_ = (int) u;
    }
    slots_ = unit_ > 0 ? (int) (mag_pages_ / unit_) : 0;
    if (!pool_.open((uint64_t) max_pages_ * slot_bytes_, err, 4)) {
        err = "the far tier's pages: " + err;
        return false;
    }
    const size_t ml_floats = (size_t) 2 * kProbeRows * n_head * max_pages_;
    if (cudaMalloc(&d_list_, (size_t) (1 + max_pages_) * 4) != cudaSuccess ||
        cudaMalloc(&d_plist_, (size_t) (1 + max_pages_) * 4) != cudaSuccess || cudaMalloc(&d_res_, (size_t) max_pages_ + 1) != cudaSuccess ||
        (slots_ > 0 && (cudaMalloc(&d_score_, (size_t) max_pages_ * 4) != cudaSuccess || cudaMalloc(&d_ml_, ml_floats * 4) != cudaSuccess))) {
        (void) cudaGetLastError();
        err = "no device memory for the far tier's tables";
        return false;
    }
    if (d_score_) cudaMemset(d_score_, 0, (size_t) max_pages_ * 4);
    h_list_.assign((size_t) 1 + max_pages_, 0);
    h_plist_.assign((size_t) 1 + max_pages_, 0);
    for (int p = 0; p < max_pages_; ++p) h_plist_[(size_t) 1 + p] = p;
    h_res_.assign((size_t) max_pages_ + 1, 1);
    held_.assign((size_t) max_pages_, 0);
    heat_.assign((size_t) max_pages_, 0.0f);
    h_score_.assign((size_t) max_pages_, 0.0f);
    kp_.resize((size_t) n_attn);
    for (int ai = 0; ai < n_attn; ++ai) {
        kernels::KittyPages& k = kp_[(size_t) ai];
        k.pool = pool_.data() + (size_t) ai * n_kv * L_.size;
        k.list = d_list_;
        k.cap = max_pages_;
        k.splits = kSplits;
        k.n_boost = L_.n_boost;
        k.slot_bytes = slot_bytes_;
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path base = dir.empty() ? fs::temp_directory_path(ec) : fs::path(dir);
    fs::create_directories(base, ec);
    remove_stale_archives(base.string());   // of runs that ended without their exit
    char name[96];
    std::snprintf(name, sizeof name, "%s%lld-%llx.bin", kArchivePrefix, (long long) platform::process_id(),
                  (unsigned long long) (uintptr_t) this ^ (unsigned long long) stride * 2654435761ull);
    archive_path_ = (base / name).string();
    archive_ = std::fopen(archive_path_.c_str(), "w+b");
    if (!archive_) {
        err = "cannot create the far tier's archive " + archive_path_;
        return false;
    }
    h_page_.resize((size_t) page_bytes_);
    // the encoder's offsets on the card; the writer's page-locked buffers and its thread
    if (cudaMalloc(&d_koff_, (size_t) n_attn * 8) != cudaSuccess || cudaMalloc(&d_voff_, (size_t) n_attn * 8) != cudaSuccess ||
        cudaMemcpy(d_koff_, k_off.data(), (size_t) n_attn * 8, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_voff_, v_off.data(), (size_t) n_attn * 8, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "no device memory for the far tier's offsets";
        return false;
    }
    for (int i = 0; i < kWriteBufs; ++i) {
        if (cudaHostAlloc((void**) &wbuf_[i], (size_t) page_bytes_, cudaHostAllocDefault) != cudaSuccess ||
            cudaEventCreateWithFlags(&wdone_[i], cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "no page-locked memory for the far tier's archive writes";
            return false;
        }
        wfree_.push_back(i);
    }
    wthread_ = std::thread([this] { writer(); });
    kernels::kitty_attn_prepare(head_dim, L_.n_boost);   // the kernels' shared memory, before any window is captured
    on_ = true;
    if (!rebuild(err)) return false;
    char how[160];
    if (slots_ > 0)
        std::snprintf(how, sizeof how, "a magnifier of %d units of %d page%s, probed", slots_, unit_, unit_ == 1 ? "" : "s");
    else
        std::snprintf(how, sizeof how, "the newest %lld coded positions exact (pages are not whole granules: no probe)",
                      (long long) (mag_pages_ * kPage));
    basalt::log::info("basalt dense", "far tier: %lld exact cells, %s; older pages as Kitty blocks (%.1f KiB a position against %.1f), "
                                      "archive %s",
                      (long long) window_, how, slot_bytes_ / 1024.0 / kPage, stride / 1024.0, archive_path_.c_str());
    return true;
}

bool FarTier::rebuild(std::string& err) {
    int n = 0;
    for (int p = 0; p < max_pages_; ++p) {
        const bool kitty = p < far_ && !held_[(size_t) p];
        h_res_[(size_t) p] = kitty ? 0 : 1;
        if (kitty) h_list_[(size_t) 1 + n++] = p;
    }
    h_list_[0] = n;
    n_list_ = n;
    h_plist_[0] = far_;
    if (cudaMemcpy(d_list_, h_list_.data(), (size_t) (1 + n) * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_plist_, h_plist_.data(), 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        (far_ > 0 && cudaMemcpy(d_plist_ + 1, h_plist_.data() + 1, (size_t) far_ * 4, cudaMemcpyHostToDevice) != cudaSuccess) ||
        cudaMemcpy(d_res_, h_res_.data(), h_res_.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = std::string("the far tier's tables: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

int FarTier::front_page(const core::PooledKv& kv) const {
    const int64_t f = kv.front();   // rounded down: a page from (f + kPage) / kPage on starts past the true front
    return f <= 0 ? 0 : (int) std::min<int64_t>(coded_, (f + kPage) / kPage);
}

// a page's blocks coded on the card from its cells, and its cells on their way to the archive (both on the stream s)
bool FarTier::code_page(int page, cudaStream_t s, std::string& err) {
    if (!pool_.ensure((uint64_t) (page + 1) * slot_bytes_, 0, err)) {
        err = "the far tier's pages: " + err;
        return false;
    }
    if (!kernels::kitty_encode_page(cells_, stride_, (int64_t) page * kPage, d_koff_, d_voff_, n_attn_, n_kv_, hd_, L_.n_boost,
                                    pool_.data() + (size_t) page * slot_bytes_, s)) {
        err = std::string("coding a page on the card: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return queue_write(page, s, err);
}

bool FarTier::queue_write(int page, cudaStream_t s, std::string& err) {
    int b;
    {
        std::unique_lock<std::mutex> lk(wmu_);
        wcv_.wait(lk, [&] { return !wfree_.empty() || wfailed_; });
        if (wfailed_) {
            err = "writing the far tier's archive " + archive_path_;
            return false;
        }
        b = wfree_.back();
        wfree_.pop_back();
    }
    if (cudaMemcpyAsync(wbuf_[b], cells_ + (size_t) page * page_bytes_, (size_t) page_bytes_, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaEventRecord(wdone_[b], s) != cudaSuccess) {
        err = std::string("reading a page's cells: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(wmu_);
        wqueue_.emplace_back(page, b);
    }
    wcv_.notify_all();
    return true;
}

void FarTier::writer() {
    for (;;) {
        std::pair<int, int> job;
        {
            std::unique_lock<std::mutex> lk(wmu_);
            wcv_.wait(lk, [&] { return wstop_ || !wqueue_.empty(); });
            if (wqueue_.empty()) return;   // stopping, nothing left
            job = wqueue_.front();
            wqueue_.pop_front();
            ++wbusy_;
        }
        const auto [page, b] = job;
        const bool ok = cudaEventSynchronize(wdone_[b]) == cudaSuccess && !seek(archive_, (uint64_t) page * page_bytes_) &&
                        std::fwrite(wbuf_[b], 1, (size_t) page_bytes_, archive_) == (size_t) page_bytes_;
        {
            std::lock_guard<std::mutex> lk(wmu_);
            if (!ok) wfailed_ = true;
            wfree_.push_back(b);
            --wbusy_;
        }
        wcv_.notify_all();
    }
}

bool FarTier::wait_writes(std::string& err) {
    std::unique_lock<std::mutex> lk(wmu_);
    wcv_.wait(lk, [&] { return (wqueue_.empty() && wbusy_ == 0) || wfailed_; });
    if (wfailed_) {
        err = "writing the far tier's archive " + archive_path_;
        return false;
    }
    if (archive_) std::fflush(archive_);
    return true;
}

bool FarTier::read_page(int page, std::string& err) {
    if (!wait_writes(err)) return false;   // its own write may still be on its way
    if (seek(archive_, (uint64_t) page * page_bytes_) || std::fread(h_page_.data(), 1, (size_t) page_bytes_, archive_) != (size_t) page_bytes_) {
        err = "reading the far tier's archive " + archive_path_;
        return false;
    }
    if (cudaMemcpy(const_cast<uint8_t*>(cells_) + (size_t) page * page_bytes_, h_page_.data(), (size_t) page_bytes_, cudaMemcpyHostToDevice) !=
        cudaSuccess) {
        err = std::string("bringing a page's cells back: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool FarTier::advance(int64_t end, core::PooledKv& kv, core::SharedKvPool& pool, cudaStream_t s, std::string& err) {
    if (!on_ || coded_ >= max_pages_ || (int64_t) (coded_ + 1) * kPage + window_ > end) return true;   // no page to code
    if (cudaStreamSynchronize(s) != cudaSuccess) {
        err = std::string("the far tier: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    while (coded_ < max_pages_ && (int64_t) (coded_ + 1) * kPage + window_ <= end) {
        if (!code_page(coded_, s, err)) return false;
        ++coded_;
    }
    // the blocks and the copies for the archive read the cells: done before any of them goes back to the pool
    if (cudaStreamSynchronize(s) != cudaSuccess) {
        err = std::string("coding the far tier's pages: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // with the probe every coded page leaves the card (the magnifier brings the wanted ones back); without it the newest
    // mag_pages_ stay
    const int target = slots_ > 0 ? coded_ : (int) std::max<int64_t>(0, coded_ - mag_pages_);
    if (target <= 0) return true;
    kv.release_front((int64_t) target * kPage, pool);
    const int far = front_page(kv);
    if (far == far_) return true;
    far_ = far;
    return rebuild(err);
}

void FarTier::drop_held(core::PooledKv& kv, core::SharedKvPool& pool) {
    if (units_.empty()) return;
    kv.drop_islands(pool);
    units_.clear();
    std::fill(held_.begin(), held_.end(), (uint8_t) 0);
}

bool FarTier::unmagnify(core::PooledKv& kv, core::SharedKvPool& pool, std::string& err) {
    if (!on_ || units_.empty()) return true;
    drop_held(kv, pool);
    return rebuild(err);
}

void FarTier::probe_layer(int ai, const float* q, int rows, cudaStream_t s) {
    if (!probing_ || far_ <= 0 || rows <= 0) return;
    const int r = std::min(rows, kProbeRows);
    kernels::KittyPages k = kp_[(size_t) ai];
    k.list = d_plist_;
    k.splits = far_;
    const float scale = 1.4426950408889634f / std::sqrt((float) hd_);
    kernels::kitty_attn_probe(q + (size_t) (rows - r) * n_head_ * hd_, r, n_head_, n_kv_, hd_, scale, k, d_ml_, d_score_, s);
    scored_ = true;
}

bool FarTier::magnify(core::PooledKv& kv, core::SharedKvPool& pool, cudaStream_t s, std::string& err) {
    if (!scored_) return true;
    scored_ = false;
    windows_ = 0;
    const int n = far_;
    if (cudaMemcpyAsync(h_score_.data(), d_score_, (size_t) n * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaMemsetAsync(d_score_, 0, (size_t) max_pages_ * 4, s) != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess) {
        err = std::string("the magnifier's scores: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    for (int p = 0; p < n; ++p) heat_[(size_t) p] = kDecay * heat_[(size_t) p] + h_score_[(size_t) p];
    return select(kv, pool, err);
}

bool FarTier::select(core::PooledKv& kv, core::SharedKvPool& pool, std::string& err) {
    if (!probes()) return true;
    const int n = far_;
    // the units wholly below the front (an island maps under it), by heat; a held one keeps its place against a near tie
    const int64_t front = kv.front();
    std::vector<std::pair<float, int>> cand;
    for (int u = 0; (int64_t) (u + 1) * unit_ * kPage <= front && (u + 1) * unit_ <= n; ++u) {
        float h = 0.0f;
        for (int p = u * unit_; p < (u + 1) * unit_; ++p) h += heat_[(size_t) p];
        if (h <= 0.0f) continue;
        const bool held = std::find(units_.begin(), units_.end(), u) != units_.end();
        cand.push_back({held ? h * kKeep : h, u});
    }
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<int> want;
    for (size_t i = 0; i < cand.size() && (int) want.size() < slots_; ++i) want.push_back(cand[i].second);
    std::vector<int> drop, add;
    for (int u : units_)
        if (std::find(want.begin(), want.end(), u) == want.end()) drop.push_back(u);
    for (int u : want)
        if (std::find(units_.begin(), units_.end(), u) == units_.end()) add.push_back(u);
    if (drop.empty() && add.empty()) return true;
    for (int u : drop) {
        kv.unmap_island((int64_t) u * unit_ * kPage, pool);
        for (int p = u * unit_; p < (u + 1) * unit_; ++p) held_[(size_t) p] = 0;
        units_.erase(std::find(units_.begin(), units_.end(), u));
    }
    int added = 0;
    for (int u : add) {
        bool refused = false;
        std::string e;
        if (!kv.map_island((int64_t) u * unit_ * kPage, (int64_t) unit_ * kPage, pool, refused, e)) {
            if (refused) break;   // the pool is short: the magnifier holds fewer units for now
            err = "the magnifier: " + e;
            return false;
        }
        for (int p = u * unit_; p < (u + 1) * unit_; ++p)
            if (!read_page(p, err)) return false;
        for (int p = u * unit_; p < (u + 1) * unit_; ++p) held_[(size_t) p] = 1;
        units_.push_back(u);
        ++added;
    }
    if (!rebuild(err)) return false;
    std::string pages;
    std::vector<int> sorted = units_;
    std::sort(sorted.begin(), sorted.end());
    for (int u : sorted) pages += (pages.empty() ? "" : " ") + std::to_string(u * unit_);
    basalt::log::info("basalt dense", "far tier: the magnifier holds page%s %s (%d in, %d out, %d of %d pages read as Kitty)",
                      unit_ == 1 ? "s" : " units at", pages.c_str(), added, (int) drop.size(), n_list_, far_);
    return true;
}

bool FarTier::restore_pages(int from, int to, const core::PooledKv& kv, cudaStream_t s, std::string& err) {
    if (from >= to) return true;
    if (cudaStreamSynchronize(s) != cudaSuccess) {
        err = std::string("the far tier: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // every page the run now maps in full, from the archive (the front is a step, maybe below `from`)
    for (int p = std::min(from, front_page(kv)); p < to; ++p)
        if (!read_page(p, err)) return false;
    return true;
}

// the first page rewind(pos) has exact again: the window behind pos (and the newest pages under it without the probe)
int FarTier::rewind_page(int64_t pos) const {
    return (int) std::max<int64_t>(0, std::max<int64_t>(0, pos - window_) / kPage - (slots_ > 0 ? 0 : mag_pages_));
}

int64_t FarTier::rewind_cost(int64_t pos) const {
    if (!on_) return 0;
    const int want = rewind_page(pos), end = std::min(far_, page_end(pos));
    return want < end && want < coded_ ? (int64_t) (end - want) * kPage : 0;
}

int64_t FarTier::backable(int64_t positions, int64_t exact, const core::PooledKv& kv) const {
    if (!on_) return positions;
    if (kv.backed() < floor()) return 0;
    const int64_t islands = std::min<int64_t>((int64_t) slots_ * unit_ * kPage, floor());   // the most they take now
    return std::min<int64_t>(positions, std::max<int64_t>(kv.backed(), floor() - islands + exact));
}

bool FarTier::rewind(int64_t pos, core::PooledKv& kv, core::SharedKvPool& pool, cudaStream_t s, bool& refused, std::string& err) {
    refused = false;
    if (!on_) return true;
    // the window behind pos exact again: its pages come back from the archive and count as uncoded (coded again, the
    // same cells, when they fall behind)
    const int want = rewind_page(pos);
    if (want >= coded_) return true;   // nothing coded from there on
    drop_held(kv, pool);
    const int end = page_end(pos);   // the pages with a cell before pos: the cells after them are written again
    if (kv.backed() < pos || pos <= kv.front()) {
        // no cell of the run is before pos (or a trim took the run): it starts again under the window behind pos, rather
        // than the whole prefix mapped, which the pool is not sized for
        if (end > coded_) {
            err = "the far tier: the cells before position " + std::to_string((long long) pos) + " are gone";
            return false;
        }
        kv.drop_cells(pool, (int64_t) want * kPage);
        if (!kv.back((int64_t) end * kPage, pool, s, refused, err)) {
            kv.drop_cells(pool);
            coded_ = far_ = end;   // every page before pos stays coded and archived
            std::string e;
            (void) rebuild(e);
            return false;
        }
        if (!restore_pages(want, end, kv, s, err)) return false;
    } else {
        kv.trim(std::max<int64_t>(pos, (int64_t) far_ * kPage), pool);
        if (want < far_) {
            if (!kv.restore_front((int64_t) want * kPage, pool, s, refused, err)) {
                kv.release_front((int64_t) far_ * kPage, pool);   // what it mapped holds nothing
                std::string e;
                (void) rebuild(e);
                return false;
            }
            if (!restore_pages(want, far_, kv, s, err)) return false;
        }
    }
    coded_ = want;
    far_ = std::min(front_page(kv), coded_);
    std::fill(heat_.begin() + std::min<int64_t>(coded_, max_pages_), heat_.end(), 0.0f);
    // the magnifier as the heat had it (a regenerated answer reads what the first one read)
    return rebuild(err) && select(kv, pool, err);
}

bool FarTier::reset(core::PooledKv& kv, core::SharedKvPool& pool, cudaStream_t s, std::string& err) {
    if (!on_ || (coded_ == 0 && far_ == 0)) return true;
    (void) s;
    drop_held(kv, pool);
    // a new conversation: no cell is kept (the caller backs the ones it writes), rather than the whole front mapped again
    if (far_ > 0) kv.drop_cells(pool);
    coded_ = far_ = 0;
    std::fill(heat_.begin(), heat_.end(), 0.0f);
    scored_ = false;
    windows_ = 0;
    if (d_score_) cudaMemset(d_score_, 0, (size_t) max_pages_ * 4);
    return rebuild(err);
}

}  // namespace basalt::dense
