// include/basalt/core/far/kitty.hpp - the Kitty page codec of a far cache tier: one block per (attention layer, page of
// 128 positions, key/value head), about 2.5 bits a value. The codec is the same for every model; a block's size follows
// the head's dimension.
//   Keys per channel over the page's rows: the n_boost channels with the largest sum |x| in the page at 4 bits, the rest
//   at 2. Values per row at 2 bits. Each group has an fp16 scale and minimum; code c decodes to min + scale * c (min
//   when the scale is 0).
// A block's words hold 16 codes each in mma.m16n8k16 B-fragment order (code 2u+e at bit 16e+4u, code 8+2u+e at bit
// 16e+4u+2), so a tensor-core reader's thread t takes its four codes as (w >> 4t) & 0x00030003 and
// (w >> (4t+2)) & 0x00030003; a reader of single rows uses code_shift().
//
// Block layout for a head of D values (D a multiple of 32) and B boosted channels (a multiple of 16, or 0, which drops
// kmask and khi). D = 128, B = 32: 10256 bytes; D = 256, B = 64: 20000 bytes.
//   kmask u32[D/32]       bit c set: key channel c is boosted
//   kmeta u16[D][2]       (scale, min) of each key channel, fp16
//   vmeta u16[128][2]     (scale, min) of each value row, fp16
//   klo   u32[128][D/16]  the low 2 bits of the keys, row-major, word w holding channels 16w..16w+15
//   khi   u32[128][B/16]  the high 2 bits of the boosted channels, in ascending channel order
//   vc    u32[D][8]       the value codes, a line per dimension, word w holding rows 16w..16w+15
// For D = 128 the encoder gives the bytes of the reference implementation this format comes from (the test holds its
// values).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::core::far::kitty {

constexpr int kPage = 128;     ///< positions a page holds
constexpr int kBits = 2;       ///< bits of a code; a boosted key channel takes twice as many
constexpr int kMaxDim = 512;   ///< the largest head dimension a block codes

/// Byte offsets of a block's parts and its size.
struct Layout {
    int dim = 0, n_boost = 0;
    size_t kmask = 0, kmeta = 0, vmeta = 0, klo = 0, khi = 0, vc = 0, size = 0;
};
/// `dim`: a multiple of 32 up to kMaxDim. `n_boost`: a multiple of 16 up to dim, or 0.
Layout layout(int dim, int n_boost);
/// The boosted channels a head of `dim` values takes by default: a quarter of them.
constexpr int default_boost(int dim) { return dim / 4; }

/// IEEE fp32 <-> fp16, round to nearest even.
uint16_t float_to_half(float f);
float half_to_float(uint16_t h);

/// The codes of 16 values (each 0..3) <-> one word in B-fragment order.
uint32_t pack16(const uint8_t* c);
void unpack16(uint32_t w, uint8_t* c);
/// The bit a word keeps code j (0..15) at: its 2 bits are (w >> code_shift(j)) & 3.
constexpr int code_shift(int j) { return 16 * (j & 1) + 4 * ((j & 7) >> 1) + ((j & 8) ? 2 : 0); }

/// `bits`-wide codes of the n values v[0], v[stride], ... between their minimum and maximum, with the fp16 scale and
/// minimum the codes decode against.
void encode_group(const float* v, size_t stride, uint32_t n, int bits, uint8_t* codes, size_t codes_stride, uint16_t& s16,
                  uint16_t& m16);
float decode(uint16_t s16, uint16_t m16, int code);

/// The keys of one head over the m rows of a page (row r's channel c at rows[r * stride + c]): codes[r * L.dim + c], a
/// scale and minimum per channel, and which channels are boosted.
void encode_k_head(const Layout& L, const float* rows, size_t stride, uint32_t m, int bits, uint8_t* codes, uint16_t* s16,
                   uint16_t* m16, bool* boosted);

/// One block from the codes of the page's rows [r0, r0 + m); the other rows stay zero.
void pack_block(const Layout& L, int r0, int m, const uint8_t* kcodes, const uint16_t* ks16, const uint16_t* km16,
                const bool* boosted, const uint8_t* vcodes, const uint16_t* vs16, const uint16_t* vm16, uint8_t* block);

/// One head's block from the keys and values of the page's rows [r0, r0 + m): row i's key channel c at
/// k[i * k_stride + c] and its value dimension d at v[i * v_stride + d].
void encode_block(const Layout& L, const float* k, size_t k_stride, const float* v, size_t v_stride, int r0, int m,
                  uint8_t* block);

/// The values of rows [r0, r0 + m) back from a block: k[i * L.dim + c], v[i * L.dim + d], i counted from r0.
void decode_block(const Layout& L, const uint8_t* block, int r0, int m, float* k, float* v);

}  // namespace basalt::core::far::kitty
