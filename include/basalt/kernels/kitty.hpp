// include/basalt/kernels/kitty.hpp - the Kitty page codec of the far K/V tier: one block per (attention layer, page of 128
// positions, key/value head), about 2.5 bits a value. Keys per channel over the page's rows: the n_boost channels with
// the largest sum |x| in the page at 4 bits, the rest at 2. Values per row at 2 bits. Each group has an fp16 scale and
// minimum; code c decodes to min + scale * c (min when the scale is 0). Head widths 128 (n_boost 32) and 64 (n_boost 16).
//
// The block is laid out for the tensor-core reader: 16 codes a word in mma.m16n8k16 B-fragment order (code 2u+e at bit
// 16e+4u, code 8+2u+e at bit 16e+4u+2), so thread t reads its four codes as (w >> 4t) & 0x00030003 and
// (w >> (4t+2)) & 0x00030003.
//
// Block layout for head width D (D = 128, n_boost = 32: 10256 bytes; n_boost = 0 drops kmask and khi):
//   kmask u32[4]          bit c set: key channel c is boosted
//   kmeta u16[D][2]       (scale, min) of each key channel, fp16
//   vmeta u16[128][2]     (scale, min) of each value row, fp16
//   klo   u32[128][D/16]  the low 2 bits of the keys, row-major, word w holding channels 16w..16w+15
//   khi   u32[128][nb/16] the high 2 bits of the boosted channels, in ascending channel order
//   vc    u32[D][8]       the value codes, a line per dimension, word w holding rows 16w..16w+15
// At D = 128 the encoder gives the bytes of the reference implementation the format comes from (tests/kernels/kitty_test.cpp
// holds its hashes). Ported from the Inkling 2 fork of Basalt 0.6.2 (its far tier), generalised over the head width.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::kitty {

constexpr int kPage = 128;     ///< positions a page holds
constexpr int kMaxDim = 128;   ///< the widest head
constexpr int kBits = 2;       ///< bits of a code; a boosted key channel takes twice as many

/// Byte offsets of a block's parts and its size.
struct Layout {
    int dim = 128, n_boost = 0;
    size_t kmask = 0, kmeta = 0, vmeta = 0, klo = 0, khi = 0, vc = 0, size = 0;
};
/// dim 64 or 128; n_boost 0 or a multiple of 16 up to dim (boost(dim): dim / 4).
Layout layout(int dim, int n_boost);
constexpr int boost(int dim) { return dim / 4; }

/// IEEE fp32 <-> fp16, round to nearest even.
uint16_t float_to_half(float f);
float half_to_float(uint16_t h);

/// The codes of 16 values (each 0..3) <-> one word in B-fragment order.
uint32_t pack16(const uint8_t* c);
void unpack16(uint32_t w, uint8_t* c);

/// `bits`-wide codes of the n values v[0], v[stride], ... between their minimum and maximum, with the fp16 scale and
/// minimum the codes decode against.
void encode_group(const float* v, size_t stride, uint32_t n, int bits, uint8_t* codes, size_t codes_stride, uint16_t& s16,
                  uint16_t& m16);
float decode(uint16_t s16, uint16_t m16, int code);

/// One head's block from the keys and values of the page's rows [r0, r0 + m): row i's key channel c at
/// k[i * k_stride + c] and its value dimension d at v[i * v_stride + d]. The other rows stay zero.
void encode_block(const Layout& L, const float* k, size_t k_stride, const float* v, size_t v_stride, int r0, int m,
                  uint8_t* block);
/// The same from fp16 values (the cache's cells as they are).
void encode_block_f16(const Layout& L, const uint16_t* k, size_t k_stride, const uint16_t* v, size_t v_stride, int r0, int m,
                      uint8_t* block);

/// The values of rows [r0, r0 + m) back from a block: k[i * dim + c], v[i * dim + d], i counted from r0.
void decode_block(const Layout& L, const uint8_t* block, int r0, int m, float* k, float* v);

}  // namespace basalt::kernels::kitty
