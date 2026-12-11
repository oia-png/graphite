// src/dense/far_tier.cpp - the far tier of a dense session's K/V (far_tier.hpp).
#include "far_tier.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <filesystem>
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

// f(i) for i in [0, n) over a few threads
template <class F>
void parallel(int n, F&& f) {
    const int t = std::max(1, std::min(n, (int) std::thread::hardware_concurrency() / 2));
    std::atomic<int> next{0};
    std::vector<std::thread> ts;
    for (int k = 1; k < t; ++k)
        ts.emplace_back([&] {
            for (int i; (i = next.fetch_add(1)) < n;) f(i);
        });
    for (int i; (i = next.fetch_add(1)) < n;) f(i);
    for (auto& th : ts) th.join();
}

}  // namespace

FarTier::~FarTier() {
    if (archive_) {
        std::fclose(archive_);
        std::error_code ec;
        std::filesystem::remove(archive_path_, ec);
    }
    if (d_list_) cudaFree(d_list_);
    if (d_res_) cudaFree(d_res_);
}

bool FarTier::init(int64_t window, int64_t mag, const std::string& dir, int n_attn, int n_kv, int head_dim, int64_t max_positions,
                   const uint8_t* cells, int64_t stride, const std::vector<int64_t>& k_off, const std::vector<int64_t>& v_off,
                   std::string& err) {
    if (window <= 0) return true;
    if ((head_dim != 64 && head_dim != 128) || n_attn < 1 || (int) k_off.size() != n_attn || (int) v_off.size() != n_attn || !cells) {
        err = "the far tier (--kv-window) takes the fp16 cache at head widths 64 and 128";
        return false;
    }
    window_ = std::max<int64_t>(window, kPage);
    mag_pages_ = std::max<int64_t>(0, (mag + kPage - 1) / kPage);
    max_positions_ = max_positions;
    n_attn_ = n_attn;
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
    if (!pool_.open((uint64_t) max_pages_ * slot_bytes_, err, 4)) {
        err = "the far tier's pages: " + err;
        return false;
    }
    if (cudaMalloc(&d_list_, (size_t) (1 + max_pages_) * 4) != cudaSuccess || cudaMalloc(&d_res_, (size_t) max_pages_ + 1) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "no device memory for the far tier's tables";
        return false;
    }
    h_list_.assign((size_t) 1 + max_pages_, 0);
    h_res_.assign((size_t) max_pages_ + 1, 1);
    for (int p = 0; p < max_pages_; ++p) h_list_[(size_t) 1 + p] = p;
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
    char name[96];
    std::snprintf(name, sizeof name, "graphite-far-%llx.bin", (unsigned long long) (uintptr_t) this ^ (unsigned long long) stride * 2654435761ull);
    archive_path_ = (base / name).string();
    archive_ = std::fopen(archive_path_.c_str(), "w+b");
    if (!archive_) {
        err = "cannot create the far tier's archive " + archive_path_;
        return false;
    }
    h_page_.resize((size_t) page_bytes_);
    h_blocks_.resize((size_t) n_attn * n_kv * L_.size);
    kernels::kitty_attn_prepare(head_dim, L_.n_boost);   // the kernels' shared memory, before any window is captured
    on_ = true;
    if (!sync_device(err)) return false;
    basalt::log::info("basalt dense", "far tier: %lld exact cells + %lld under them, older pages as Kitty blocks (%.1f KiB a position "
                                      "against %.1f), archive %s",
                      (long long) window_, (long long) (mag_pages_ * kPage), slot_bytes_ / 1024.0 / kPage, stride / 1024.0,
                      archive_path_.c_str());
    return true;
}

bool FarTier::sync_device(std::string& err) {
    h_list_[0] = far_;
    if (cudaMemcpy(d_list_, h_list_.data(), h_list_.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_res_, h_res_.data(), h_res_.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = std::string("the far tier's tables: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool FarTier::code_page(int page, std::string& err) {
    if (cudaMemcpy(h_page_.data(), cells_ + (size_t) page * page_bytes_, (size_t) page_bytes_, cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = std::string("reading a page's cells: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (seek(archive_, (uint64_t) page * page_bytes_) || std::fwrite(h_page_.data(), 1, (size_t) page_bytes_, archive_) != (size_t) page_bytes_) {
        err = "writing the far tier's archive " + archive_path_;
        return false;
    }
    const size_t row = (size_t) stride_ / 2;   // a position's record in halves
    parallel(n_attn_ * n_kv_, [&](int i) {
        const int ai = i / n_kv_, h = i % n_kv_;
        const uint16_t* k = reinterpret_cast<const uint16_t*>(h_page_.data() + k_off_[(size_t) ai]) + (size_t) h * hd_;
        const uint16_t* v = reinterpret_cast<const uint16_t*>(h_page_.data() + v_off_[(size_t) ai]) + (size_t) h * hd_;
        kernels::kitty::encode_block_f16(L_, k, row, v, row, 0, kPage, h_blocks_.data() + (size_t) i * L_.size);
    });
    if (!pool_.ensure((uint64_t) (page + 1) * slot_bytes_, 0, err)) {
        err = "the far tier's pages: " + err;
        return false;
    }
    if (cudaMemcpy(pool_.data() + (size_t) page * slot_bytes_, h_blocks_.data(), h_blocks_.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = std::string("writing a page's blocks: ") + cudaGetErrorString(cudaGetLastError());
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
        if (!code_page(coded_, err)) return false;
        ++coded_;
    }
    const int want = (int) std::max<int64_t>(0, coded_ - mag_pages_);
    if (want <= far_) return true;
    for (int p = far_; p < want; ++p) h_res_[(size_t) p] = 0;
    far_ = want;
    if (!sync_device(err)) return false;
    kv.release_front(floor(), pool);
    return true;
}

bool FarTier::restore_pages(int from, int to, core::PooledKv& kv, core::SharedKvPool& pool, cudaStream_t s, std::string& err) {
    if (from >= to) return true;
    bool refused = false;
    // the pages' cells mapped again: below the front, or from the end when a trim took every cell
    if (kv.backed() < (int64_t) to * kPage && !kv.back((int64_t) to * kPage, pool, s, refused, err)) return false;
    if (!kv.restore_front((int64_t) from * kPage, pool, s, refused, err)) return false;
    if (cudaStreamSynchronize(s) != cudaSuccess) {
        err = std::string("the far tier: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    for (int p = from; p < to; ++p) {
        if (seek(archive_, (uint64_t) p * page_bytes_) || std::fread(h_page_.data(), 1, (size_t) page_bytes_, archive_) != (size_t) page_bytes_) {
            err = "reading the far tier's archive " + archive_path_;
            return false;
        }
        if (cudaMemcpy(const_cast<uint8_t*>(cells_) + (size_t) p * page_bytes_, h_page_.data(), (size_t) page_bytes_, cudaMemcpyHostToDevice) !=
            cudaSuccess) {
            err = std::string("bringing a page's cells back: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        h_res_[(size_t) p] = 1;
    }
    return true;
}

bool FarTier::rewind(int64_t pos, core::PooledKv& kv, core::SharedKvPool& pool, cudaStream_t s, std::string& err) {
    if (!on_) return true;
    const int page = (int) std::max<int64_t>(0, pos / kPage);
    if (page >= coded_) return true;   // nothing coded from there on
    const int want = (int) std::max<int64_t>(0, page - mag_pages_);
    if (want < far_ && !restore_pages(want, far_, kv, pool, s, err)) return false;
    coded_ = page;
    far_ = std::min(far_, want);
    return sync_device(err);
}

bool FarTier::reset(core::PooledKv& kv, core::SharedKvPool& pool, cudaStream_t s, std::string& err) {
    if (!on_ || (coded_ == 0 && far_ == 0)) return true;
    (void) s;
    // a new conversation: no cell is kept (the caller backs the ones it writes), rather than the whole front mapped again
    if (far_ > 0) kv.drop_cells(pool);
    std::fill(h_res_.begin(), h_res_.end(), (uint8_t) 1);
    coded_ = far_ = 0;
    return sync_device(err);
}

}  // namespace basalt::dense
