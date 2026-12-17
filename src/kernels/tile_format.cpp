// src/kernels/tile_format.cpp - see include/basalt/kernels/tile_format.hpp.
#include "basalt/kernels/tile_format.hpp"

#include <cstring>

namespace basalt::kernels::tiles {
namespace {

// a Q4_K block's parts (ggml's block_q4_K: half d, half dmin, uint8 scales[12], uint8 qs[128])
constexpr int kDmOffset = 0, kScalesOffset = 4, kQsOffset = 16;

// ggml's get_scale_min_k4: block j's 6-bit scale and minimum from the 12 packed bytes
void scale_min(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (uint8_t) ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// the inverse: 8 scales and 8 minimums (6 bits each) packed as ggml packs them
void pack_scale_min(const uint8_t* sc, const uint8_t* m, uint8_t* q) {
    for (int j = 0; j < 4; ++j) {
        q[j] = (uint8_t) ((sc[j] & 63) | ((sc[j + 4] >> 4) << 6));
        q[j + 4] = (uint8_t) ((m[j] & 63) | ((m[j + 4] >> 4) << 6));
        q[j + 8] = (uint8_t) ((sc[j + 4] & 0xF) | ((m[j + 4] & 0xF) << 4));
    }
}

// lane l's byte j: its row in the tile and its column within the pair's first block (0..31)
int lane_row(int l, int j) { return l / 4 + (((j / 4) & 1) ? 8 : 0); }
int lane_col(int l, int j) { return 4 * (l % 4) + (j % 4) + (j >= 8 ? 16 : 0); }

}  // namespace

Q4KTileSizes q4k_tile_sizes(int64_t rows, int64_t cols) {
    Q4KTileSizes s;
    s.row_tiles = (rows + kTileRows - 1) / kTileRows;
    s.pairs = cols / kPair;
    s.supers = cols / kSuper;
    s.weight_bytes = (size_t) (s.row_tiles * s.pairs) * kPairBytes;
    s.scale_bytes = (size_t) (s.row_tiles * s.supers) * kScaleTileBytes;
    return s;
}

void q4k_to_tiles(const uint8_t* q4k, int64_t rows, int64_t cols, uint8_t* weights, uint8_t* scales, int64_t tile0,
                  int64_t tile1) {
    const Q4KTileSizes s = q4k_tile_sizes(rows, cols);
    const size_t row_bytes = (size_t) s.supers * kQ4KBytes;
    for (int64_t t = tile0; t < tile1 && t < s.row_tiles; ++t) {
        // the weights: for each pair, lane l's byte j is the Q4_K byte holding that row's weights at that column of
        // the pair's two blocks (block 2c in its low nibble, 2c + 1 in its high nibble)
        for (int64_t p = 0; p < s.pairs; ++p) {
            uint8_t* dst = weights + (size_t) (t * s.pairs + p) * kPairBytes;
            const int64_t sb = p / 4, c = p % 4;
            for (int l = 0; l < 32; ++l)
                for (int j = 0; j < 16; ++j) {
                    const int64_t row = t * kTileRows + lane_row(l, j);
                    dst[l * 16 + j] = row < rows ? q4k[(size_t) row * row_bytes + (size_t) sb * kQ4KBytes + kQsOffset +
                                                       (size_t) (32 * c + lane_col(l, j))]
                                                 : 0;
                }
        }
        // the scales: d and dmin as stored, the 8 scales and 8 minimums unpacked
        for (int64_t sb = 0; sb < s.supers; ++sb) {
            uint8_t* dst = scales + (size_t) (t * s.supers + sb) * kScaleTileBytes;
            for (int r = 0; r < kTileRows; ++r) {
                uint8_t* o = dst + r * kScaleRowBytes;
                const int64_t row = t * kTileRows + r;
                if (row >= rows) {
                    std::memset(o, 0, kScaleRowBytes);
                    continue;
                }
                const uint8_t* b = q4k + (size_t) row * row_bytes + (size_t) sb * kQ4KBytes;
                std::memcpy(o, b + kDmOffset, 4);
                for (int j = 0; j < 8; ++j) scale_min(j, b + kScalesOffset, o[4 + j], o[12 + j]);
            }
        }
    }
}

void q4k_from_tiles(const uint8_t* weights, const uint8_t* scales, int64_t rows, int64_t cols, uint8_t* q4k) {
    const Q4KTileSizes s = q4k_tile_sizes(rows, cols);
    const size_t row_bytes = (size_t) s.supers * kQ4KBytes;
    for (int64_t t = 0; t < s.row_tiles; ++t) {
        for (int64_t p = 0; p < s.pairs; ++p) {
            const uint8_t* src = weights + (size_t) (t * s.pairs + p) * kPairBytes;
            const int64_t sb = p / 4, c = p % 4;
            for (int l = 0; l < 32; ++l)
                for (int j = 0; j < 16; ++j) {
                    const int64_t row = t * kTileRows + lane_row(l, j);
                    if (row < rows)
                        q4k[(size_t) row * row_bytes + (size_t) sb * kQ4KBytes + kQsOffset + (size_t) (32 * c + lane_col(l, j))] =
                            src[l * 16 + j];
                }
        }
        for (int64_t sb = 0; sb < s.supers; ++sb) {
            const uint8_t* src = scales + (size_t) (t * s.supers + sb) * kScaleTileBytes;
            for (int r = 0; r < kTileRows; ++r) {
                const int64_t row = t * kTileRows + r;
                if (row >= rows) continue;
                const uint8_t* o = src + r * kScaleRowBytes;
                uint8_t* b = q4k + (size_t) row * row_bytes + (size_t) sb * kQ4KBytes;
                std::memcpy(b + kDmOffset, o, 4);
                pack_scale_min(o + 4, o + 12, b + kScalesOffset);
            }
        }
    }
}

Q4KTileSpot q4k_tile_spot(int64_t row, int64_t col, int64_t cols) {
    const Q4KTileSizes s = q4k_tile_sizes(row + 1, cols);
    const int64_t t = row / kTileRows, r = row % kTileRows, p = col / kPair, x = col % kPair;
    const int second = x >= kBlock ? 1 : 0;
    const int xb = (int) (x % kBlock);   // the column within its block
    // the lane and byte of (r, xb): rows g / g + 8 by the byte's word, columns by the lane's q and the byte
    const int g = (int) (r % 8), hi_row = r >= 8 ? 1 : 0;
    const int q = (xb % 16) / 4, jb = xb % 4, hi_col = xb >= 16 ? 1 : 0;
    const int l = 4 * g + q, j = 8 * hi_col + 4 * hi_row + jb;
    Q4KTileSpot spot;
    spot.weight_byte = (size_t) (t * s.pairs + p) * kPairBytes + (size_t) (l * 16 + j);
    spot.high = second != 0;
    spot.scale_row = (size_t) (t * s.supers + col / kSuper) * kScaleTileBytes + (size_t) r * kScaleRowBytes;
    spot.block = (int) ((col % kSuper) / kBlock);
    return spot;
}

}  // namespace basalt::kernels::tiles
