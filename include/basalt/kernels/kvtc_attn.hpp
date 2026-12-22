// include/basalt/kernels/kvtc_attn.hpp - decode attention over KVTC-coded blocks read in place (the MEMORY mode's packed
// pool, docs/design/kvtc-native.md): for the selected cells of packed blocks, one more partial of the softmax that the
// decode merge folds in beside the exact cells' chunks.
//
// A record holds a block's keys (RoPE removed) and values of every layer as PCA coefficients. For the cells a row selects:
//   score = q_pass . (mu_pass + y B_pass) + q_rot . R(pos) (mu_rot + y B_rot)
// with q brought out of the Hadamard domain; the pass part is y times the query projected on the basis once per row, the
// rotated part is rebuilt per cell (row-independent, once per window for the union of the rows' blocks) and turned by
// the cell's position. The values stay coefficients: z = sum_j p_j y_j per head, projected once through the layer's value
// basis taken into the Hadamard domain, so the partial joins the rotated exact chunks as they are. Tensor-core GEMMs
// (fp16 operands, fp32 sums) whose loaders unpack the coefficients from the records into shared memory, eight
// components at a time (one group's symbols are contiguous within a position). A row's arithmetic depends only on its
// own cells (their order is the selection's), not on the window's other rows.
//
// Geometry: 256-wide heads, 8 query heads per KV head, 2 KV heads, 64 rotated dims (NEOX pairs, rope tables [pos][32]).
#pragma once

#include <vector_types.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// A KVTC calibration on the card for reading records in place (core/kv_tiers/kvtc_codec.hpp fills it). Components are
/// read in groups of eight; past `kept` a group's widths are 0 and its levels 0, so the padding reads as zeros.
struct KvtcTables {
    int dims = 0;                      ///< layers * 2 * 256
    int payload_bits = 0;              ///< one position's symbols, K's then V's
    int kept[2] = {};                  ///< components of K, V
    int kept_pad[2] = {};              ///< rounded up to 32
    /// [kept_pad / 8]: a group's first bit within a position (V's after K's), and its eight widths (4 bits each)
    const uint2* grp[2] = {};
    /// [kept_pad]: a component's level of symbol s is x + s * y (x = lo + step / 2, y = step)
    const float2* ls[2] = {};
    const uint16_t* basis_k = nullptr;    ///< half [kept K][dims]
    const float* mean_k = nullptr;        ///< [dims]
    const uint16_t* basis_vh = nullptr;   ///< half [kept V][dims]: each head's 256 values through the Hadamard
    const float* mean_vh = nullptr;       ///< [dims], likewise
};

/// Bytes past the last record a pool keeps readable: the loaders read whole words around a group's symbols.
inline constexpr size_t kKvtcPoolTail = 16;
/// The low bits of a position in KvtcAttnArgs::rope_lo.
inline constexpr int kKvtcRopeLoBits = 10;

/// The packed path's scratch, carved from one allocation (kvtc_attn_scratch_bytes); `mark` starts all -1.
struct KvtcAttnScratch {
    int rows = 0, cap = 0, ucap = 0;   ///< window rows, selection width, union cells
    int32_t* n_list = nullptr;         ///< [rows]
    int32_t* cells = nullptr;          ///< [rows][cap]
    int32_t* upos = nullptr;           ///< [rows][cap]: each listed cell's union cell, -1 dropped
    int32_t* mark = nullptr;           ///< [blocks]: block -> union block, -1 none
    int32_t* ublocks = nullptr;        ///< [ucap / 4]
    int32_t* counts = nullptr;         ///< [4]: union blocks, overflowed blocks, dropped cells (this window, total)
    int32_t* over = nullptr;           ///< [rows * cap]: blocks that found the union full
    float* kr = nullptr;               ///< [ucap][128]: the rotated dims rebuilt, KV head-major
    uint16_t* pt = nullptr;            ///< half [rows][16][kept_pad K]: the queries' pass dims on the basis
    float* qpass = nullptr;            ///< [rows][16][192]: the queries' pass dims out of the Hadamard domain
    float* qrot = nullptr;             ///< [rows][16][64]
    float* qmean = nullptr;            ///< [rows][16]
    float* sp = nullptr;               ///< [rows][cap][16]: pass scores, then the log2-domain logits
    uint16_t* pr = nullptr;            ///< half [rows][cap][16]: probabilities
    float* lsum = nullptr;             ///< [rows][16]
    float* z = nullptr;                ///< [rows][16][kept_pad V]
    uint64_t* pbit = nullptr;          ///< [rows][cap]: each listed cell's first bit in the pool (all ones: dropped)
    float* tmax = nullptr;             ///< [rows][2][cap / 256 rounded up][8]: the logits' maximum of each 256 cells
};

/// The union holds every row's blocks (a selection of `cap` cells names at most cap / 4 + 1 blocks of 4), so no cell is
/// dropped for a window of `rows` rows.
size_t kvtc_attn_scratch_bytes(int rows, int cap, int64_t blocks, const KvtcTables& t);
/// Carves `base` (kvtc_attn_scratch_bytes long, 256-byte aligned) and sets `mark` to -1 on `stream`.
bool kvtc_attn_scratch_init(void* base, int rows, int cap, int64_t blocks, const KvtcTables& t, KvtcAttnScratch& s,
                            void* stream);

struct KvtcAttnArgs {
    KvtcTables t;
    const uint8_t* pool = nullptr;   ///< [slots][rec_bytes], kKvtcPoolTail readable bytes after, 4-byte aligned
    int64_t rec_bytes = 0;
    int layer = 0;                   ///< the layer's place in the calibration
    const int32_t* table = nullptr;  ///< the layer's block table: <= -16 packed (kv_blocks.cuh)
    int page = 4;                    ///< cells a block
    const float* q = nullptr;        ///< [rows][16][256], Hadamard-rotated
    const int32_t* ids = nullptr;    ///< [rows][cap], ascending cell ids
    const int32_t* steps = nullptr;  ///< [rows][step_stride]
    int step_stride = 0, width_at = 0, nkv_at = 0;   ///< a row's selection width and cell count in its step row
    int rows = 0, cap = 0;
    const float* cos_tab = nullptr;  ///< [pos][32]
    const float* sin_tab = nullptr;
    /// Optional: the rotation of a cell composed from two small tables in place of cos_tab / sin_tab (which may then be
    /// far from the card): rope_hi [pos >> kKvtcRopeLoBits][32] holds (cos, sin) of the high part's angle times the
    /// table's scale, rope_lo [1 << kKvtcRopeLoBits][32] (cos, sin) of the low part's.
    const float2* rope_hi = nullptr;
    const float2* rope_lo = nullptr;
    /// The merge's partials: row r's at part + r * stride: acc [n_chunks * 2][8][256], m [n_chunks * 2][8], l likewise;
    /// KV head h's packed chunk is slot h * n_chunks + chunk.
    float* part = nullptr;
    long long stride = 0;
    int n_chunks = 0, chunk = 0;
    KvtcAttnScratch s;
};

/// The packed cells' partial of every row (l = 0 where a row selects none).
void kvtc_packed_attn(const KvtcAttnArgs& a, void* stream);
/// The same, timed by stage (a microbench): ms[i] the time of stage i of kKvtcAttnStages (kvtc_attn_stage(i) names it).
inline constexpr int kKvtcAttnStages = 10;
void kvtc_packed_attn_timed(const KvtcAttnArgs& a, void* stream, float* ms);
const char* kvtc_attn_stage(int i);

/// out [rows][dims] half <- in [rows][dims] half, each 256-value head through the normalized Hadamard (the value basis
/// into the domain of the rotated pages); in == out allowed.
void kvtc_hadamard_rows(const uint16_t* in, uint16_t* out, int64_t rows, int64_t dims, void* stream);
/// The same for fp32 rows.
void kvtc_hadamard_rows_f32(const float* in, float* out, int64_t rows, int64_t dims, void* stream);

}  // namespace basalt::kernels
