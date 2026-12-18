// include/basalt/kernels/tile_format.hpp - graphite's tile format for GGUF weights (docs/design/tile-format.md): a
// Q4_K matrix rewritten for the tensor cores' 8-bit integer mma (m16n8k32), losslessly. CPU code (the model's load).
//
// A row tile is 16 rows; a pair is 64 values along a row (two mma blocks of 32, which are Q4_K's sub-blocks 2c and
// 2c + 1 of chunk c of a super-block). For each row tile and pair the weights take 512 bytes: 32 lanes x 16 bytes in
// lane order. Lane l (g = l / 4, q = l % 4), byte j:
//
//     row in the tile   g for j in 0..3 and 8..11, g + 8 for j in 4..7 and 12..15
//     column in block   4q + (j % 4), plus 16 for j >= 8
//     low nibble        that weight in the pair's first block, high nibble the same column in its second block
//
// which is the mma's A fragment: a lane's word r (bytes 4r .. 4r + 3) masked with 0x0F0F0F0F is A register r of the first
// block's instruction, shifted right by 4 and masked, of the second's. In Q4_K the byte holding the weights of column x
// of blocks 2c and 2c + 1 is qs[32c + x] (low nibble block 2c, high nibble block 2c + 1), so the weights move as whole
// bytes. Order of the 512-byte pairs: row tile, then pair along the row.
//
// Scales: for each row tile and super-block (256 values), 16 rows x 20 bytes: the row's d and dmin (the two FP16 of the
// Q4_K block, as stored), then its 8 scales and 8 minimums as bytes (Q4_K's 6-bit values, unpacked). Rows past the
// matrix's end (the last tile's padding) are zeros.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::tiles {

constexpr int kTileRows = 16;        ///< rows of a tile (the mma's M)
constexpr int kBlock = 32;           ///< values of an mma block along K (a Q4_K sub-block)
constexpr int kPair = 64;            ///< two blocks
constexpr int kPairBytes = 512;      ///< a pair of a row tile: 32 lanes x 16 bytes
constexpr int kSuper = 256;          ///< a Q4_K super-block
constexpr int kQ4KBytes = 144;       ///< a Q4_K block: d, dmin (FP16), 12 bytes of scales, 128 of weights
constexpr int kScaleRowBytes = 20;   ///< d, dmin, 8 scales, 8 minimums
constexpr int kScaleTileBytes = kTileRows * kScaleRowBytes;   ///< a row tile's scales for one super-block

/// The sizes of a matrix of `rows` x `cols` (cols a multiple of 256) in the tile format.
struct Q4KTileSizes {
    int64_t row_tiles = 0;     ///< rows / 16, rounded up
    int64_t pairs = 0;         ///< cols / 64
    int64_t supers = 0;        ///< cols / 256
    size_t weight_bytes = 0;   ///< row_tiles * pairs * 512
    size_t scale_bytes = 0;    ///< row_tiles * supers * 320
};
Q4KTileSizes q4k_tile_sizes(int64_t rows, int64_t cols);

/// Rewrites row tiles [tile0, tile1) of a Q4_K matrix (`rows` x `cols`, GGUF's row-major blocks) into the tile arrays
/// (whole arrays: `weights` and `scales` as q4k_tile_sizes gives them; only the given tiles' bytes are written, so
/// threads may split the tiles between them).
void q4k_to_tiles(const uint8_t* q4k, int64_t rows, int64_t cols, uint8_t* weights, uint8_t* scales, int64_t tile0,
                  int64_t tile1);

/// The inverse (the round-trip test): the tile arrays back to the Q4_K bytes of the `rows` real rows.
void q4k_from_tiles(const uint8_t* weights, const uint8_t* scales, int64_t rows, int64_t cols, uint8_t* q4k);

/// Where weight (row, col) of the matrix is in the tile arrays: its byte in `weights` and whether it is the byte's high
/// nibble; its row's 20 scale bytes in `scales`, and its block (0..7) within the super-block.
struct Q4KTileSpot {
    size_t weight_byte = 0;
    bool high = false;
    size_t scale_row = 0;
    int block = 0;
};
Q4KTileSpot q4k_tile_spot(int64_t row, int64_t col, int64_t cols);

// ---- Q6_K (ggml's block_q6_K: 128 bytes of low nibbles, 64 of high 2 bits, 16 int8 scales, FP16 d: 210 bytes a
// super-block), for the 8-bit integer mma.m16n8k16: one block of 16 values is one Q6_K scale group, its weights
// q - 32 (-32..31) exact as signed bytes. A row tile's super-block takes 3072 bytes of weights in 4 segments of 64
// values, each 512 bytes of low nibbles (32 lanes x 16) then 256 of high bits (32 lanes x 8). Lane l (g = l / 4,
// q = l % 4) holds in a segment the A fragments of its 4 blocks kb: register R(2 kb) the 4 values of row g at
// columns 16 kb + 4q .. + 3, R(2 kb + 1) those of row g + 8. Its 16 low bytes are 4 words, word i holding R(i)'s low
// nibbles in its low nibbles and R(i + 4)'s in its high ones; its 8 high bytes 2 words, word h holding in byte b bits
// 2r, 2r + 1 the high bits of value b of R(4h + r). R = ((lo | hi << 4) per byte) - 32 per byte.
// Scales: for each row tile and super-block, 16 rows x 18 bytes: the row's d (FP16 as stored), its 16 int8 scales.
// 6.5625 bits a weight: Q6_K's own size.
constexpr int kQ6KBytes = 210;
constexpr int kQ6SegBytes = 768;                       ///< 64 values of a row tile: 512 low + 256 high
constexpr int kQ6SuperBytes = 4 * kQ6SegBytes;         ///< 3072
constexpr int kQ6ScaleRowBytes = 18;
constexpr int kQ6ScaleTileBytes = kTileRows * kQ6ScaleRowBytes;   ///< 288

struct Q6KTileSizes {
    int64_t row_tiles = 0, supers = 0;
    size_t weight_bytes = 0, scale_bytes = 0;
};
Q6KTileSizes q6k_tile_sizes(int64_t rows, int64_t cols);
void q6k_to_tiles(const uint8_t* q6k, int64_t rows, int64_t cols, uint8_t* weights, uint8_t* scales, int64_t tile0, int64_t tile1);
void q6k_from_tiles(const uint8_t* weights, const uint8_t* scales, int64_t rows, int64_t cols, uint8_t* q6k);
/// Weight (row, col)'s 6-bit value read back through the tile arrays (0..63, before the - 32), and its row's d and scale.
struct Q6KTileValue {
    int q = 0;
    uint16_t d = 0;
    int8_t scale = 0;
};
Q6KTileValue q6k_tile_value(const uint8_t* weights, const uint8_t* scales, int64_t row, int64_t col, int64_t cols);

}  // namespace basalt::kernels::tiles
