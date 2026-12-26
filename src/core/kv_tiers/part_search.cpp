// src/core/kv_tiers/part_search.cpp - see part_search.hpp.
#include "part_search.hpp"
#include "basalt/kernels/best_rows.hpp"
#include "basalt/kernels/kvtc.hpp"

#include <algorithm>

namespace basalt::core::kv_tiers {

PartSearch::~PartSearch() {
    cudaFree(d_half_);
    cudaFree(d_keys_);
    cudaFree(d_scores_);
    cudaFree(d_best_);
    if (h_keys_) cudaFreeHost(h_keys_);
    if (h_best_) cudaFreeHost(h_best_);
    for (cudaEvent_t e : {sent_[0], sent_[1], turned_})
        if (e) cudaEventDestroy(e);
    if (up_) cudaStreamDestroy(up_);
}

bool PartSearch::reserve(int64_t key_dim, std::string& err) {
    dim_ = key_dim;
    const size_t piece = (size_t) (kPiece * dim_) * 2;
    const size_t best = (size_t) basalt::kernels::BestRows{kRows, kKeep}.bytes();
    const bool ok = cudaMalloc((void**) &d_half_, piece) == cudaSuccess &&
                    cudaMalloc((void**) &d_keys_, piece + (size_t) (2 * dim_) * 2) == cudaSuccess &&
                    cudaMalloc((void**) &d_scores_, (size_t) (kRows * (kPiece + 2)) * 4) == cudaSuccess &&
                    cudaMalloc(&d_best_, best) == cudaSuccess &&
                    cudaHostAlloc((void**) &h_keys_, 2 * piece, cudaHostAllocDefault) == cudaSuccess &&
                    cudaHostAlloc(&h_best_, best, cudaHostAllocDefault) == cudaSuccess &&
                    cudaStreamCreateWithFlags(&up_, cudaStreamNonBlocking) == cudaSuccess &&
                    cudaEventCreateWithFlags(&sent_[0], cudaEventDisableTiming) == cudaSuccess &&
                    cudaEventCreateWithFlags(&sent_[1], cudaEventDisableTiming) == cudaSuccess &&
                    cudaEventCreateWithFlags(&turned_, cudaEventDisableTiming) == cudaSuccess;
    if (ok) return true;
    (void) cudaGetLastError();
    err = "K/V archive: no room for the search of the parts";
    return false;
}

bool PartSearch::run(const PartPool& pool, int64_t layer, int64_t rows, const Turn& turn, const ScoreKeys& score,
                     cudaStream_t stream, std::vector<Picks>& picks, std::string& err) {
    const basalt::kernels::BestRows best{std::min(rows, kRows), kKeep};
    const int64_t all = pool.candidates();
    picks.assign((size_t) best.rows, {});
    if (all == 0 || best.rows <= 0) return true;
    bool ok = true;
    for (int64_t at = 0; ok && at < all; at += kPiece) {
        const int64_t n = std::min(kPiece, all - at), stride = n + 2;
        const int half = (int) (at / kPiece & 1);
        uint16_t* const from = h_keys_ + half * kPiece * dim_;
        ok = cudaEventSynchronize(sent_[half]) == cudaSuccess;   // (at once where it was never recorded)
        if (!ok) break;
        pool.copy_keys(layer, at, n, from);
        ok = cudaStreamWaitEvent(up_, turned_, 0) == cudaSuccess &&
             cudaMemcpyAsync(d_half_, from, (size_t) (n * dim_) * 2, cudaMemcpyHostToDevice, up_) == cudaSuccess &&
             cudaEventRecord(sent_[half], up_) == cudaSuccess &&
             cudaStreamWaitEvent(stream, sent_[half], 0) == cudaSuccess &&
             cudaMemsetAsync(d_keys_ + n * dim_, 0, (size_t) (2 * dim_) * sizeof(__half), stream) == cudaSuccess;
        if (!ok) break;
        basalt::kernels::kvtc_pooled_rope(d_half_, n, (int) dim_, turn.n_rot, turn.cos_tab, turn.sin_tab, turn.pos, 0,
                                          d_keys_, stream);
        ok = cudaEventRecord(turned_, stream) == cudaSuccess;
        if (!score(d_keys_, n, best.rows, d_scores_, stride, stream, err)) return false;
        basalt::kernels::best_rows_take(d_scores_, stride, n, at, best, d_best_, at == 0, stream);
    }
    ok = ok && cudaMemcpyAsync(h_best_, d_best_, (size_t) best.bytes(), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
         cudaStreamSynchronize(stream) == cudaSuccess;
    const cudaError_t e = cudaGetLastError();
    if (!ok || e != cudaSuccess) {
        err = std::string("K/V archive: scoring the parts failed: ") + cudaGetErrorString(e);
        return false;
    }
    for (int64_t r = 0; r < best.rows; ++r) {
        const float* sc = best.score(h_best_) + r * best.room();
        const int32_t* id = best.number(h_best_) + r * best.room();
        for (int32_t j = 0; j < best.count(h_best_)[r]; ++j) picks[(size_t) r].emplace_back(sc[j], id[j]);
    }
    return true;
}

}  // namespace basalt::core::kv_tiers
