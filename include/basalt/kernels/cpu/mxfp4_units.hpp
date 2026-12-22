// include/basalt/kernels/cpu/mxfp4_units.hpp - an MXFP4 down matrix kept by hidden unit, for experts most of whose hidden
// values are zero (a squared ReLU's).
//
// A row of the down matrix is one output's weights for every hidden value, so a hidden value of zero saves no reading: its
// weights lie between the others'. Kept by unit, a block of 32 hidden values is one group, in the same number of bytes:
//
//     n_out scale bytes (output r's scale for these 32 values), then 32 units of n_out / 2 bytes of codes
//
// and a product reads the scales and the units whose activation code is not zero, nothing else. In a unit each 64 outputs
// are 32 bytes: byte j holds output j (low nibble) and output j + 32 (high nibble).
//
// The product's arithmetic is the row kernel's (mxfp4_avx2_rows.inc): the same integer sums over four hidden values, the
// same sixteen float chains per output over the even and the odd blocks and the same last additions. A sum of zeros leaves
// its chain as it is, so what is left out changes no bit of the result.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace basalt::kernels::cpu {

/// Whether a down matrix of `n_out` rows of `n_ff` values can be kept by unit.
bool mxfp4_units_fits(int64_t n_ff, int64_t n_out) noexcept;

/// The groups [b0, b1) of `n_out` rows of n_ff / 32 MXFP4 blocks, by unit, and back. Source and target do not overlap.
void mxfp4_rows_to_units(const uint8_t* rows, uint8_t* units, int n_ff, int n_out, int b0, int b1);
void mxfp4_units_to_rows(const uint8_t* units, uint8_t* rows, int n_ff, int n_out, int b0, int b1);

/// out[t][r] = w_r . a[t] for the outputs [r0, r1), both multiples of 64. The activations are Q8_0 rows without negative
/// codes. Each token's result is bitwise mxfp4_256_down_rows' for the same weights,
/// as long as the hidden values and the scales are numbers (a NaN spreads to other neighbours here).
void mxfp4_units_down(const uint8_t* units, int n_ff, int n_out, const void* const* act, int nt, float* const* out, int r0,
                      int r1);

/// A blob changes its down matrix's layout in place, a tile of this many outputs at a time (the last one may be shorter):
/// a tile keeps its own rows' bytes, so each tile is by unit or in rows whatever the others are.
inline constexpr int kMxfp4UnitTile = 256;
/// The outputs of the narrowest part a product is worth cutting into: a unit's codes for them are one cache line.
inline constexpr int kMxfp4UnitPart = 128;
inline constexpr int mxfp4_unit_tiles(int64_t n_out) noexcept { return (int) ((n_out + kMxfp4UnitTile - 1) / kMxfp4UnitTile); }
/// Tile `t`'s outputs, and the bytes of a whole one.
inline constexpr int mxfp4_tile_outputs(int64_t n_out, int t) noexcept {
    return (int) (n_out - (int64_t) t * kMxfp4UnitTile < kMxfp4UnitTile ? n_out - (int64_t) t * kMxfp4UnitTile : kMxfp4UnitTile);
}
size_t mxfp4_tile_bytes(int64_t n_ff) noexcept;

/// Tile `t` of the down matrix at `down` changes its layout in its place, to units or back to rows, through `tmp` (a tile's
/// bytes). With `stop`, it gives up when that reads true before the tile is written: false, with the tile as it was.
bool mxfp4_turn_tile(uint8_t* down, int n_ff, int n_out, int t, bool to_units, uint8_t* tmp,
                     const std::atomic<bool>* stop = nullptr);

/// The rungs behind it: portable (what the tests compare with) and AVX2 with FMA.
void mxfp4_units_down_scalar(const uint8_t* units, int n_ff, int n_out, const void* const* act, int nt, float* const* out,
                             int r0, int r1);
void mxfp4_units_down_avx2(const uint8_t* units, int n_ff, int n_out, const void* const* act, int nt, float* const* out,
                           int r0, int r1);
void mxfp4_rows_to_units_avx2(const uint8_t* rows, uint8_t* units, int n_ff, int n_out, int b0, int b1);
void mxfp4_units_to_rows_avx2(const uint8_t* units, uint8_t* rows, int n_ff, int n_out, int b0, int b1);

}  // namespace basalt::kernels::cpu
