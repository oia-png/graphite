// include/basalt/kernels/kv_blocks.cuh - where a block of a cache lives, as the K/V tiers' block table says
// (docs/design/kv-tiers.md): one int32 per logical block of a layer, at a fixed device address. A layer without tiers
// has no table (null) and every lookup below says exact.
//
//   >= 0    exact: the block's cells are in VRAM at slot e (QSA: the table is the layer's page table)
//   -1      host copy (upstream's KV streaming: a resolve copies it into a slot first)
//   -2      claimed by a resolve in flight (upstream's value)
//   -3      hidden: on no tier a kernel reaches; the selection gives it no score, attention reads none of its cells
//   <= -16  packed: page -16 - e of the packed pool
//
// Host and device inlines only, no kernel.
#pragma once

#include <limits>
#include <cstdint>

#if defined(__CUDACC__)
#define KV_BLOCKS_HD __host__ __device__ __forceinline__
#else
#define KV_BLOCKS_HD inline
#endif

namespace basalt::kernels {

inline constexpr int32_t kKvBlockHost = -1;
inline constexpr int32_t kKvBlockClaimed = -2;
inline constexpr int32_t kKvBlockHidden = -3;
inline constexpr int32_t kKvBlockPacked0 = -16;

enum class KvBlockForm : int { exact = 0, host = 1, claimed = 2, hidden = 3, packed = 4 };

KV_BLOCKS_HD KvBlockForm kv_block_form(int32_t e) {
    return e >= 0                 ? KvBlockForm::exact
           : e == kKvBlockHost    ? KvBlockForm::host
           : e == kKvBlockClaimed ? KvBlockForm::claimed
           : e <= kKvBlockPacked0 ? KvBlockForm::packed
                                  : KvBlockForm::hidden;
}
/// The slot of an exact block's entry.
KV_BLOCKS_HD int32_t kv_block_slot(int32_t e) { return e; }
/// The packed page of a packed block's entry, and the entry of packed page p.
KV_BLOCKS_HD int32_t kv_block_packed(int32_t e) { return kKvBlockPacked0 - e; }
KV_BLOCKS_HD int32_t kv_block_packed_entry(int32_t page) { return kKvBlockPacked0 - page; }
/// Block b of `table` (null: no tiers) is hidden.
KV_BLOCKS_HD bool kv_block_hidden(const int32_t* table, int64_t b) {
    return table != nullptr && table[b] == kKvBlockHidden;
}
/// A selection score as the table allows it: a hidden block's is -inf, no query selects it while others are visible.
KV_BLOCKS_HD float kv_block_score(const int32_t* table, int64_t b, float score) {
#if defined(__CUDA_ARCH__)
    return kv_block_hidden(table, b) ? __int_as_float((int) 0xff800000u) : score;
#else
    return kv_block_hidden(table, b) ? -std::numeric_limits<float>::infinity() : score;
#endif
}

}  // namespace basalt::kernels

#undef KV_BLOCKS_HD
