// include/basalt/models/qwen4exp/kernels/archive_mask.hpp - the magnifier's kernels: a per-block bias added to the
// indexer's block scores before the top-k (decode/magnifier.hpp; 0 keeps a block selectable, -1e30 hides it), and the
// copies of whole K/V pages between a layer's pools and a contiguous staging buffer (decode/kv_archive.hpp).
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// scores [nq, stride] += bias[b] for each query's completed blocks b < min(n_bid, n_cap) (steps [nq, kStepCount]);
/// the tail block n_bid is left alone. Capturable: the counts come from device memory.
void archive_mask_scores(float* scores, const int32_t* steps, int64_t nq, int64_t stride, const float* bias,
                      int64_t n_cap, void* stream);

/// A layer's pool arrays: array a's physical page p starts at base[a] + p * mul * pb[a] (pb a multiple of 16 bytes).
/// One block's record is its pages of every array back to back (rec bytes).
struct KvPages {
    static constexpr int kMax = 6;
    uint8_t* base[kMax] = {};
    uint64_t pb[kMax] = {};
    int n = 0;
    uint64_t mul = 1;
    uint64_t rec = 0;
};

/// out [n, rec] <- the physical pages phys[0..n) of every array
void kv_pages_gather(const KvPages& a, const int32_t* phys, int64_t n, uint8_t* out, void* stream);
/// the physical pages phys[0..n) of every array <- in [n, rec]
void kv_pages_scatter(const KvPages& a, const int32_t* phys, int64_t n, const uint8_t* in, void* stream);

}  // namespace basalt::kernels
