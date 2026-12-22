// src/core/kv_tiers/kvtc_tap.cpp - see include/basalt/core/kv_tiers/kvtc_tap.hpp.
#include "basalt/core/kv_tiers/kvtc_tap.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <filesystem>

namespace basalt::core::kv_tiers::kvtc {
namespace {

constexpr int kHeads = 2, kHeadDim = 256;

uint64_t next_random(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

template <class T>
bool alloc(T** p, size_t n) {
    return cudaMalloc((void**) p, n * sizeof(T)) == cudaSuccess;
}

}  // namespace

Tap::~Tap() { release(); }

void Tap::release() {
    cudaFree(d_X_);
    cudaFree(d_blocks_);
    cudaFree(d_phys_);
    d_X_ = nullptr;
    d_blocks_ = d_phys_ = nullptr;
    for (int t = 0; t < 2; ++t) {
        cudaFree(d_G_[t]);
        cudaFree(d_s1_[t]);
        cudaFree(d_shift_[t]);
        d_G_[t] = nullptr;
        d_s1_[t] = nullptr;
        d_shift_[t] = nullptr;
    }
    ready_ = false;
}

bool Tap::reserve(int layers, int n_rot, double rope_base, std::string& err) {
    if (ready_ && layers <= g_.layers) return true;   // a layer that joins again after leaving
    if (n_ > 0 || held_count_ > 0) {
        err = "KVTC tap: a layer joined after the sums began";
        return false;
    }
    release();
    g_ = Geometry{layers, kHeads, kHeadDim, kCells, n_rot, rope_base};
    dims_ = g_.dims();
    const int64_t T = dims_ / 64;
    tiles_ = T * (T + 1) / 2;
    bool ok = alloc(&d_X_, (size_t) (kBatch * kCells * dims_)) && alloc(&d_blocks_, (size_t) kBatch) &&
              alloc(&d_phys_, (size_t) (kBatch * layers));
    for (int t = 0; t < 2 && ok; ++t)
        ok = alloc(&d_G_[t], (size_t) (tiles_ * 4096)) && alloc(&d_s1_[t], (size_t) dims_) &&
             alloc(&d_shift_[t], (size_t) dims_) &&
             cudaMemset(d_G_[t], 0, (size_t) (tiles_ * 4096) * sizeof(float)) == cudaSuccess &&
             cudaMemset(d_s1_[t], 0, (size_t) dims_ * sizeof(double)) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        release();
        err = "KVTC tap: no room for its buffers";
        return false;
    }
    shifted_ = false;
    pending_ = 0;
    ready_ = true;
    return true;
}

// the first m blocks of d_blocks_ / d_phys_, one table, gathered with no shift, to the host
bool Tap::gather_host(const basalt::kernels::KvtcPools& pools, bool keys, int64_t m, const float* cos_tab,
                      const float* sin_tab, void* stream, std::vector<float>& out, std::string& err) {
    const cudaStream_t cs = (cudaStream_t) stream;
    basalt::kernels::kvtc_gather(pools, d_blocks_, d_phys_, m, keys, cos_tab, sin_tab, nullptr, d_X_, cs);
    out.resize((size_t) (m * kCells * dims_));
    if (cudaMemcpyAsync(out.data(), d_X_, out.size() * sizeof(float), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
        cudaStreamSynchronize(cs) != cudaSuccess) {
        err = std::string("KVTC tap: reading rows failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool Tap::add(const basalt::kernels::KvtcPools& kp, const basalt::kernels::KvtcPools& vp, const int32_t* blocks,
              const int32_t* phys, int64_t n, const float* cos_tab, const float* sin_tab, void* stream, std::string& err) {
    if (!ready_ || n <= 0) return true;
    if (kp.layers != g_.layers || vp.layers != g_.layers) {
        err = "KVTC tap: the layers are not the ones it was sized for";
        return false;
    }
    const cudaStream_t cs = (cudaStream_t) stream;
    const int L = g_.layers;
    std::vector<int32_t> sb, sp, hb, hp;
    std::vector<float> rows[2];
    auto upload = [&](const std::vector<int32_t>& b, const std::vector<int32_t>& p) {
        return cudaMemcpyAsync(d_blocks_, b.data(), b.size() * 4, cudaMemcpyHostToDevice, cs) == cudaSuccess &&
               cudaMemcpyAsync(d_phys_, p.data(), p.size() * 4, cudaMemcpyHostToDevice, cs) == cudaSuccess;
    };
    for (int64_t at = 0; at < n; at += kBatch) {
        const int64_t m = std::min(kBatch, n - at);
        // a block whose keys are all exactly zero holds pages nothing wrote: counted and left out of the sums and the
        // held-out rows (a read that archived blocks before writing them would otherwise calibrate on empty pages)
        std::vector<uint8_t> empty((size_t) m, 0);
        {
            const std::vector<int32_t> ab(blocks + at, blocks + at + m), ap(phys + at * L, phys + (at + m) * L);
            if (!upload(ab, ap)) break;
            if (!gather_host(kp, true, m, cos_tab, sin_tab, stream, rows[0], err)) return false;
            const size_t per = (size_t) (kCells * dims_);
            for (int64_t i = 0; i < m; ++i) {
                const float* r = rows[0].data() + (size_t) i * per;
                empty[(size_t) i] = std::all_of(r, r + per, [](float v) { return v == 0.0f; }) ? 1 : 0;
            }
        }
        sb.clear();
        sp.clear();
        hb.clear();
        hp.clear();
        for (int64_t i = 0; i < m; ++i) {
            if (empty[(size_t) i]) {
                ++empty_;
                continue;
            }
            const bool held = next_random(rng_) % kHeldOneIn == 0;
            (held ? hb : sb).push_back(blocks[at + i]);
            std::vector<int32_t>& p = held ? hp : sp;
            p.insert(p.end(), phys + (at + i) * L, phys + (at + i + 1) * L);
        }
        if (!sb.empty()) {
            const int64_t ms = (int64_t) sb.size();
            if (!upload(sb, sp)) break;
            if (!shifted_) {
                // the shift: this batch's mean of each table
                for (int t = 0; t < 2; ++t) {
                    if (!gather_host(t == 0 ? kp : vp, t == 0, ms, cos_tab, sin_tab, stream, rows[t], err)) return false;
                    std::vector<double> mean((size_t) dims_, 0.0);
                    const int64_t r = ms * kCells;
                    for (int64_t i = 0; i < r; ++i)
                        for (int64_t d = 0; d < dims_; ++d) mean[(size_t) d] += rows[t][(size_t) (i * dims_ + d)];
                    shift_[t].resize((size_t) dims_);
                    for (int64_t d = 0; d < dims_; ++d) shift_[t][(size_t) d] = (float) (mean[(size_t) d] / (double) r);
                    if (cudaMemcpyAsync(d_shift_[t], shift_[t].data(), (size_t) dims_ * sizeof(float),
                                        cudaMemcpyHostToDevice, cs) != cudaSuccess)
                        break;
                }
                shifted_ = true;
            }
            for (int t = 0; t < 2; ++t) {
                basalt::kernels::kvtc_gather(t == 0 ? kp : vp, d_blocks_, d_phys_, ms, t == 0, cos_tab, sin_tab,
                                             d_shift_[t], d_X_, cs);
                basalt::kernels::kvtc_gram(d_X_, ms * kCells, dims_, d_G_[t], d_s1_[t], cs);
            }
            n_ += ms * kCells;
            if (++pending_ >= kFlushBatches && !flush(stream, err)) return false;
        }
        if (!hb.empty()) {
            const int64_t mh = (int64_t) hb.size();
            if (!upload(hb, hp)) break;
            for (int t = 0; t < 2; ++t)
                if (!gather_host(t == 0 ? kp : vp, t == 0, mh, cos_tab, sin_tab, stream, rows[t], err)) return false;
            const size_t per = (size_t) (kCells * dims_);
            for (int t = 0; t < 2; ++t)
                if (held_[t].empty()) held_[t].resize((size_t) kHeldBlocks * per);
            for (int64_t j = 0; j < mh; ++j) {
                // algorithm R over every block held out so far
                ++held_seen_;
                int64_t slot = -1;
                if (held_count_ < kHeldBlocks)
                    slot = held_count_++;
                else if (const int64_t r = (int64_t) (next_random(rng_) % (uint64_t) held_seen_); r < kHeldBlocks)
                    slot = r;
                if (slot < 0) continue;
                for (int t = 0; t < 2; ++t)
                    std::memcpy(held_[t].data() + (size_t) slot * per, rows[t].data() + (size_t) j * per,
                                per * sizeof(float));
            }
        }
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        err = std::string("KVTC tap: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool Tap::flush(void* stream, std::string& err) {
    if (pending_ == 0) return true;
    const cudaStream_t cs = (cudaStream_t) stream;
    const size_t n = (size_t) (tiles_ * 4096);
    tile_.resize(n);
    for (int t = 0; t < 2; ++t) {
        if (S2_[t].empty()) S2_[t].assign(n, 0.0);
        if (cudaMemcpyAsync(tile_.data(), d_G_[t], n * sizeof(float), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
            cudaMemsetAsync(d_G_[t], 0, n * sizeof(float), cs) != cudaSuccess || cudaStreamSynchronize(cs) != cudaSuccess) {
            err = std::string("KVTC tap: reading the sums failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        double* s = S2_[t].data();
        for (size_t i = 0; i < n; ++i) s[i] += (double) tile_[i];
    }
    pending_ = 0;
    return true;
}

bool Tap::write(const std::string& path, void* stream, std::string& err) {
    if (empty_ > empty_said_) {
        basalt::log::warn("basalt", "KVTC tap: %lld blocks with empty pages (nothing had written them) left out",
                          (long long) empty_);
        empty_said_ = empty_;
    }
    if (!ready_ || n_ < 2) return true;
    if (!flush(stream, err)) return false;
    const cudaStream_t cs = (cudaStream_t) stream;
    Moments M;
    M.g = g_;
    M.held_rows = held_count_ * kCells;
    const int64_t D = dims_, T = D / 64;
    const double n = (double) n_;
    for (int t = 0; t < 2; ++t) {
        std::vector<double> s1((size_t) D);
        if (cudaMemcpyAsync(s1.data(), d_s1_[t], (size_t) D * sizeof(double), cudaMemcpyDeviceToHost, cs) !=
                cudaSuccess ||
            cudaStreamSynchronize(cs) != cudaSuccess) {
            err = std::string("KVTC tap: reading the sums failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        Stats& s = M.t[t];
        s.n = n_;
        s.mean.resize((size_t) D);
        for (int64_t d = 0; d < D; ++d) s.mean[(size_t) d] = (double) shift_[t][(size_t) d] + s1[(size_t) d] / n;
        // the scatter around the mean: S2 - s1 s1^T / n (the shift drops out)
        s.m2.resize((size_t) (D * (D + 1) / 2));
        size_t at = 0;
        for (int64_t i = 0; i < D; ++i) {
            const int64_t ti = i / 64;
            for (int64_t j = i; j < D; ++j) {
                const int64_t tj = j / 64;
                const double g = S2_[t][(size_t) ((ti * T - ti * (ti - 1) / 2 + (tj - ti)) * 4096 + (i % 64) * 64 + j % 64)];
                s.m2[at++] = g - s1[(size_t) i] * s1[(size_t) j] / n;
            }
        }
        s.held.assign(held_[t].begin(), held_[t].begin() + (size_t) (M.held_rows * D));
    }
    const std::string tmp = path + ".tmp";
    if (!write_moments(tmp, M, err)) return false;
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(path, ec);
        std::filesystem::rename(tmp, path, ec);
    }
    if (ec) {
        err = "KVTC tap: cannot rename " + tmp + ": " + ec.message();
        return false;
    }
    return true;
}

}  // namespace basalt::core::kv_tiers::kvtc
