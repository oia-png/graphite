// include/basalt/kernels/tile_gemm.hpp - the product of a Q4_K matrix in the tile format (tile_format.hpp,
// docs/design/tile-format.md) with a window of 1 to 32 tokens, on the tensor cores' 8-bit integer mma (m16n8k32).
//
// The activations are the Q8_1 blocks native_quantize_q8_1 (and its fused variants) write: token t's blocks at
// x + t * (cols / 32). The output is y [tokens][rows] (row r of token t at y[t * rows + r]), as native_mmvq writes it.
//
// Every block of 32 values gives an exact integer sum S (the mma) and the token's exact sum of its 32 activation
// integers A; the block adds d8 * (d * sc * S - dmin * m * A) to the row's float sum. A warp walks its share of the
// row tile's super-blocks in order; the 4 warps of a block are added in warp order; when K is split across blocks
// (narrow matrices), the last block to finish a row tile adds the blocks' sums in block order. The split depends on the
// matrix's shape and the card only, so a token's output is the same bits alone and in any window.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::tiles {

constexpr int kMaxTokens = 128;   ///< 16 column tiles of the mma's 8: a decode window or a slice of a prompt chunk

/// The split of K across blocks for a matrix of `rows` x `cols` on a card of `sms` multiprocessors (1: none).
int q4k_tile_ksplit(int64_t rows, int64_t cols, int sms);

/// Bytes of the workspace a product needs (0 when K is not split) and of its ticket counters (one int a row tile,
/// zeroed once by the caller; the kernel leaves them zero).
size_t q4k_tile_workspace_bytes(int64_t rows, int64_t cols, int sms);
size_t q4k_tile_ticket_bytes(int64_t rows);

/// y = W x for `tokens` (1..128) tokens. `weights`, `scales`: the tile arrays (q4k_to_tiles); `x_q8_1`: the Q8_1 blocks;
/// `workspace`, `tickets`: as above (may be null when q4k_tile_ksplit is 1). `sms`: the card's multiprocessors (the
/// same value every call, or the split changes). Returns false when `tokens` or the shapes are out of range.
bool q4k_tile_gemm(const void* weights, const void* scales, int64_t rows, int64_t cols, const void* x_q8_1, int tokens,
                   float* y, float* workspace, int* tickets, int sms, void* stream);

/// q4k_to_tiles (tile_format.hpp) on the card, byte for byte: the Q4_K matrix `q4k` (device) into the tile arrays
/// (device, sized by q4k_tile_sizes; they must not overlap `q4k`). False on shapes out of range or a failed launch.
bool q4k_tiles_on_device(const void* q4k, int64_t rows, int64_t cols, void* weights, void* scales, void* stream);

}  // namespace basalt::kernels::tiles
