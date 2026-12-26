// include/basalt/kernels/kv_pages.hpp - copies of whole K/V pages between a layer's pool arrays and a contiguous
// buffer: the K/V tiers' exact records (core/kv_tiers) are a block's pages of every array back to back.
#pragma once

#include <cstdint>

namespace basalt::kernels {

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

/// out [n, rec] <- the physical pages phys[0..n) of every array; a negative page is skipped, here and below
void kv_pages_gather(const KvPages& a, const int32_t* phys, int64_t n, uint8_t* out, void* stream);
/// the physical pages phys[0..n) of every array <- in [n, rec]
void kv_pages_scatter(const KvPages& a, const int32_t* phys, int64_t n, const uint8_t* in, void* stream);

/// A block table's changed entries: table[pairs[2 i]] = pairs[2 i + 1] for i < n, each block named once at most.
void kv_table_set(int32_t* table, const int32_t* pairs, int64_t n, void* stream);

}  // namespace basalt::kernels
