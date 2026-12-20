// include/basalt/kernels/tile_gemm.hpp - the product of a Q4_K or Q6_K matrix in the tile format (tile_format.hpp,
// docs/design/tile-format.md) with a window of 1 to 128 tokens, on the tensor cores' 8-bit integer mma (m16n8k32 for
// Q4_K's blocks of 32, m16n8k16 for Q6_K's scale groups of 16).
//
// The activations are the Q8_1 blocks native_quantize_q8_1 (and its fused variants) write: token t's blocks at
// x + t * (cols / 32). The output is y [tokens][rows] (row r of token t at y[t * rows + r]), as native_mmvq writes it.
//
// Every block gives an exact integer sum S (the mma); with the token's Q8_1 block (d8, s: its scale and the sum of its
// values, as MMQ reads them) a Q4_K block adds d * sc * d8 * S - dmin * m * s to the row's float sum, a Q6_K block
// (weights q - 32, exact as signed bytes) d * sc * d8 * S. A warp walks its share of the row tile's super-blocks in
// order; when K is split across blocks (narrow matrices), the last block to finish a row tile adds the blocks' sums in
// block order. The split depends on the matrix's shape and the card only, so a token's output is the same bits alone
// and in any window of up to 16 tokens; wider windows (prompts) run on a second kernel in calls of 64 tokens, the same
// bits for a token in any of them.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::tiles {

constexpr int kMaxTokens = 128;   ///< 16 column tiles of the mma's 8: a decode window or a slice of a prompt chunk

/// The GGUF type a matrix was in before the tile format.
enum class Format { Q4K, Q6K };

/// The split of K across blocks for a matrix of `rows` x `cols` on a card of `sms` multiprocessors (1: none), for
/// windows of up to 16 tokens.
int tile_ksplit(int64_t rows, int64_t cols, int sms);

/// Bytes of the workspace a product needs (0 when K is not split) and of its ticket counters (one int a row tile,
/// zeroed once by the caller; the kernels leave them zero). The same for both formats.
size_t tile_workspace_bytes(int64_t rows, int64_t cols, int sms);
size_t tile_ticket_bytes(int64_t rows);

/// y = W x for `tokens` (1..128) tokens. `weights`, `scales`: the tile arrays (q4k_to_tiles, q6k_to_tiles); `x_q8_1`:
/// the Q8_1 blocks; `workspace`, `tickets`: as above (may be null when no split is needed). `sms`: the card's
/// multiprocessors (the same value every call, or the split changes). Returns false when `tokens` or the shapes are
/// out of range.
bool tile_gemm(Format f, const void* weights, const void* scales, int64_t rows, int64_t cols, const void* x_q8_1, int tokens,
               float* y, float* workspace, int* tickets, int sms, void* stream);

/// q4k_to_tiles or q6k_to_tiles (tile_format.hpp) on the card, byte for byte: the GGUF matrix `raw` (device) into the
/// tile arrays (device, sized by q4k_tile_sizes / q6k_tile_sizes; they must not overlap `raw`). False on shapes out of
/// range or a failed launch.
bool tiles_on_device(Format f, const void* raw, int64_t rows, int64_t cols, void* weights, void* scales, void* stream);

/// The inverse, q4k_from_tiles or q6k_from_tiles on the card, byte for byte: the tile arrays back into the GGUF matrix
/// `raw` (device, rows x the format's row bytes; 16-byte aligned for Q4_K, 2-byte for Q6_K; the tile arrays 4-byte
/// aligned). A prompt chunk multiplies a tiled matrix on MMQ this way: unpacking is a byte permutation, far cheaper than
/// the chunk's product.
bool tiles_to_raw(Format f, const void* weights, const void* scales, int64_t rows, int64_t cols, void* raw, void* stream);

}  // namespace basalt::kernels::tiles
