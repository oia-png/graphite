// include/basalt/kernels/kvtc.hpp - the KVTC transform coder's kernels for the K/V tiers' archive (core/kv_tiers/kvtc_codec.hpp;
// arXiv 2511.01815): the keys (RoPE undone) or values of every layer and head of a position concatenated, projected on
// a PCA basis, each component quantized with its own bit width, packed; and back. The pages they read and write are
// NVFP4 (kv_fp4.cuh: Hadamard-rotated rows, [page][head][cell][144 B], a row eight slots of an E4M3 scale pair and 16
// bytes of E2M1 codes); a page is decoded in fp32 and written with the NVFP4 writer's group rules.
#pragma once
#include <cuda_fp16.h>

#include "basalt/kernels/kv_pages.hpp"

#include <cstdint>
#include <vector>

namespace basalt::kernels {

inline constexpr int kKvtcMaxLayers = 16;

/// The NVFP4 K or V pools of every layer: page p of layer l at base[l] + p * mul[l] * page_bytes.
struct KvtcPools {
    uint8_t* base[kKvtcMaxLayers] = {};
    uint64_t mul[kKvtcMaxLayers] = {};
    int layers = 0;
};

/// One table's quantizers (device arrays of `kept` entries).
struct KvtcQuant {
    const uint8_t* bits = nullptr;
    const float* lo = nullptr;
    const float* step = nullptr;
    int kept = 0;
    int payload_bits = 0;   ///< sum of bits: one position's symbols
    /// The reader's form (kvtc_reading_groups, the same arrays kvtc_attn.hpp's KvtcTables reads): groups of eight
    /// components, the first one's bit within a position (K's components, then V's) and the eight 4-bit widths;
    /// per component lo + step / 2 and step. kvtc_unpack reads these.
    const uint2* grp = nullptr;
    const float2* ls = nullptr;
};

/// The reader's form of one table (host): `kept` components of the given widths, levels lo and steps, the table's first
/// bit within a position (0 for K, K's payload for V); padded to 32 components (width 0, levels 0).
void kvtc_reading_groups(const uint8_t* bits, const float* lo, const float* step, int kept, uint32_t first_bit,
                         std::vector<uint2>& grp, std::vector<float2>& ls);

/// X [n_pos][layers * 2 * 256] (n_pos = 4 * n_blocks) <- the NVFP4 rows of the given blocks decoded in fp32, Hadamard
/// undone, keys rotated back by -RoPE at their position (4 * block + cell, cos/sin tables [pos][32]), the mean
/// subtracted (null: none). phys [n_blocks][layers]: each block's physical page in each layer.
void kvtc_gather(const KvtcPools& pools, const int32_t* blocks, const int32_t* phys, int64_t n_blocks, bool keys,
                 const float* cos_tab, const float* sin_tab, const float* mean, float* X, void* stream);

/// C [M][N] = A [M][K] * B^T, B [N][K] half (the basis rows).
void kvtc_gemm_nt(const float* A, const uint16_t* B, float* C, int64_t M, int64_t N, int64_t K, void* stream);
/// C [M][N] = A [M][K] * B [K][col0 .. col0 + N) (row stride ldb, half) + mean[col0 + n], on tensor cores: A rounded
/// to fp16 as it is loaded (the decode attention's loaders round the coefficients so too), fp32 sums. Against
/// kvtc_gemm_nn_f32 an output moves by at most about 2^-11 of sum_k |A B| (kvtc_gemm_parity).
void kvtc_gemm_nn(const float* A, const uint16_t* B, int64_t ldb, int64_t col0, const float* mean, float* C, int64_t M,
                  int64_t N, int64_t K, void* stream);
/// The same in fp32 throughout (the parity test's reference).
void kvtc_gemm_nn_f32(const float* A, const uint16_t* B, int64_t ldb, int64_t col0, const float* mean, float* C,
                      int64_t M, int64_t N, int64_t K, void* stream);

/// Records [n_blocks][rec_bytes] <- the symbols of Yk / Yv [4 * n_blocks][kept]: per position K's then V's components,
/// LSB first, a block's 4 positions back to back.
void kvtc_pack(const float* Yk, const float* Yv, const KvtcQuant& qk, const KvtcQuant& qv, int64_t n_blocks,
               int64_t rec_bytes, uint8_t* out, void* stream);
/// Yk / Yv <- the components the records hold (each symbol at the middle of its step: fmaf(s, step, lo + step / 2), the
/// rounding the decode attention reads them with), from the reader's form (grp, ls), a thread a component.
void kvtc_unpack(const uint8_t* in, const KvtcQuant& qk, const KvtcQuant& qv, int64_t n_blocks, int64_t rec_bytes,
                 float* Yk, float* Yv, void* stream);

/// One layer's K or V pages <- Xl [4 * n_blocks][2 * 256] (that layer's slice): keys rotated by RoPE at their position,
/// Hadamard applied, written as NVFP4 (the writer's rules: an E4M3 scale per 16 values, E2M1 codes) to page phys[i]
/// (layer `layer` of `pools`).
void kvtc_scatter(const KvtcPools& pools, int layer, const int32_t* blocks, const int32_t* phys, int64_t n_blocks,
                  bool keys, const float* cos_tab, const float* sin_tab, const float* Xl, void* stream);

/// The calibration's sums (core/kv_tiers/kvtc_tap.hpp) over X [rows][dims] fp32 (dims a multiple of 64): G += the
/// upper 64 x 64 tiles of X^T X, tile (i, j), i <= j, at G + (i * T - i * (i - 1) / 2 + j - i) * 4096 row-major
/// (T = dims / 64); s1 [dims] (fp64) += the column sums.
void kvtc_gram(const float* X, int64_t rows, int64_t dims, float* G, double* s1, void* stream);

/// out [n][dim] fp16 <- in [n][dim] half (indexer keys with RoPE removed), rotated by RoPE at pos0 + i * pos_step (NEOX
/// pairs over the first n_rot dimensions, tables [pos][n_rot / 2]).
void kvtc_pooled_rope(const uint16_t* in, int64_t n, int dim, int n_rot, const float* cos_tab, const float* sin_tab,
                      int64_t pos0, int64_t pos_step, __half* out, void* stream);

}  // namespace basalt::kernels
