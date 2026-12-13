// src/kernels/kitty.cpp - the Kitty page codec (include/basalt/kernels/kitty.hpp). The arithmetic follows the reference
// encoder step for step (the order of the float operations is part of the format: the test compares bytes).
#include "basalt/kernels/kitty.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace basalt::kernels::kitty {

Layout layout(int dim, int n_boost) {
    Layout L;
    L.dim = dim;
    L.n_boost = n_boost;
    size_t o = 0;
    if (n_boost > 0) {
        L.kmask = o;
        o += 16;
    }
    L.kmeta = o;
    o += 4 * (size_t) dim;
    L.vmeta = o;
    o += 4 * kPage;
    L.klo = o;
    o += 4 * (size_t) kPage * (dim / 16);
    if (n_boost > 0) {
        L.khi = o;
        o += 4 * (size_t) kPage * (n_boost / 16);
    }
    L.vc = o;
    o += 4 * (size_t) dim * (kPage / 16);
    L.size = o;
    return L;
}

uint16_t float_to_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof x);
    const uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t mant = x & 0x007FFFFFu;
    int exp = (int) ((x >> 23) & 0xFFu);
    if (exp == 0xFF) return (uint16_t) (sign | 0x7C00u | (mant ? 0x200u | (mant >> 13) : 0u));   // infinity, NaN
    exp += 15 - 127;
    if (exp >= 0x1F) return (uint16_t) (sign | 0x7C00u);
    if (exp <= 0) {
        // subnormal or zero: below half of the smallest subnormal everything rounds to zero
        if (exp < -10) return (uint16_t) sign;
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        uint32_t half = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u), mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1u))) ++half;
        return (uint16_t) (sign | half);
    }
    uint32_t half = ((uint32_t) exp << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;   // a carry runs into the exponent, up to infinity
    return (uint16_t) (sign | half);
}

float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu, x;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {
            exp = 127 - 15 + 1;
            while (!(mant & 0x400u)) {
                mant <<= 1;
                --exp;
            }
            x = sign | (exp << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 0x1F) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, sizeof f);
    return f;
}

uint32_t pack16(const uint8_t* c) {
    uint32_t w = 0;
    for (int u = 0; u < 4; ++u) {
        for (int e = 0; e < 2; ++e) {
            w |= (uint32_t) (c[2 * u + e] & 3) << (16 * e + 4 * u);
            w |= (uint32_t) (c[8 + 2 * u + e] & 3) << (16 * e + 4 * u + 2);
        }
    }
    return w;
}

void unpack16(uint32_t w, uint8_t* c) {
    for (int u = 0; u < 4; ++u) {
        for (int e = 0; e < 2; ++e) {
            c[2 * u + e] = (uint8_t) ((w >> (16 * e + 4 * u)) & 3);
            c[8 + 2 * u + e] = (uint8_t) ((w >> (16 * e + 4 * u + 2)) & 3);
        }
    }
}

void encode_group(const float* v, size_t stride, uint32_t n, int bits, uint8_t* codes, size_t codes_stride, uint16_t& s16,
                  uint16_t& m16) {
    const float top = (float) ((1 << bits) - 1);
    float lo = v[0], hi = v[0];
    for (uint32_t i = 1; i < n; ++i) {
        lo = std::min(lo, v[i * stride]);
        hi = std::max(hi, v[i * stride]);
    }
    s16 = float_to_half((hi - lo) / top);
    m16 = float_to_half(lo);
    const float s = half_to_float(s16), mn = half_to_float(m16);
    for (uint32_t i = 0; i < n; ++i)
        codes[i * codes_stride] =
            s > 0.0f ? (uint8_t) std::min(top, std::max(0.0f, std::nearbyint((v[i * stride] - mn) / s))) : (uint8_t) 0;
}

float decode(uint16_t s16, uint16_t m16, int code) {
    const float s = half_to_float(s16), mn = half_to_float(m16);
    return s > 0.0f ? mn + s * (float) code : mn;
}

namespace {

// the keys of one head over the m rows of a page (row r's channel c at rows[r * stride + c]): codes[r * dim + c], a scale
// and minimum per channel, and which channels are boosted (the largest sum |x| over the rows, summed in double and
// compared as float, equal sums to the lower channel: the card's encoder picks the same ones)
void encode_k_head(const float* rows, size_t stride, uint32_t m, int bits, int n_boost, int dim, uint8_t* codes, uint16_t* s16,
                   uint16_t* m16, bool* boosted) {
    float score[kMaxDim];
    int order[kMaxDim];
    for (int c = 0; c < dim; ++c) {
        double s = 0.0;
        for (uint32_t r = 0; r < m; ++r) s += std::fabs(rows[(size_t) r * stride + c]);
        score[c] = (float) s;
        order[c] = c;
        boosted[c] = false;
    }
    std::partial_sort(order, order + n_boost, order + dim,
                      [&](int a, int b) { return score[a] > score[b] || (score[a] == score[b] && a < b); });
    for (int k = 0; k < n_boost; ++k) boosted[order[k]] = true;
    const int bits_hi = std::min(8, 2 * bits);
    for (int c = 0; c < dim; ++c)
        encode_group(rows + c, stride, m, boosted[c] ? bits_hi : bits, codes + c, (size_t) dim, s16[c], m16[c]);
}

// a block's words are little-endian; memcpy keeps the accesses free of alignment and aliasing assumptions
inline void put32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
inline uint32_t get32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline void put16(uint8_t* p, uint16_t v) { std::memcpy(p, &v, 2); }
inline uint16_t get16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

void pack_block(const Layout& L, int r0, int m, const uint8_t* kcodes, const uint16_t* ks16, const uint16_t* km16,
                const bool* boosted, const uint8_t* vcodes, const uint16_t* vs16, const uint16_t* vm16, uint8_t* block) {
    const int D = L.dim;
    std::memset(block, 0, L.size);
    uint8_t* kmeta = block + L.kmeta;
    uint8_t* vmeta = block + L.vmeta;
    uint8_t* klo = block + L.klo;
    uint8_t* vc = block + L.vc;

    int bidx[kMaxDim];   // the boosted channels in ascending order
    int nb = 0;
    if (L.n_boost > 0) {
        uint32_t mask[4] = {};
        for (int c = 0; c < D; ++c)
            if (boosted[c]) {
                mask[c / 32] |= 1u << (c % 32);
                bidx[nb++] = c;
            }
        for (int i = 0; i < 4; ++i) put32(block + L.kmask + 4 * i, mask[i]);
    }
    for (int c = 0; c < D; ++c) {
        put16(kmeta + 4 * c, ks16[c]);
        put16(kmeta + 4 * c + 2, km16[c]);
    }
    uint8_t c16[16];
    for (int i = 0; i < m; ++i) {
        const int r = r0 + i;
        put16(vmeta + 4 * r, vs16[i]);
        put16(vmeta + 4 * r + 2, vm16[i]);
        const uint8_t* kr = kcodes + (size_t) i * D;
        for (int w = 0; w < D / 16; ++w) {
            for (int j = 0; j < 16; ++j) c16[j] = kr[16 * w + j] & 3;
            put32(klo + 4 * ((size_t) r * (D / 16) + w), pack16(c16));
        }
        if (L.n_boost > 0) {
            uint8_t* khi = block + L.khi;
            for (int w = 0; w < L.n_boost / 16; ++w) {
                for (int j = 0; j < 16; ++j) {
                    const int k = 16 * w + j;
                    c16[j] = k < nb ? (uint8_t) (kr[bidx[k]] >> 2) : (uint8_t) 0;
                }
                put32(khi + 4 * ((size_t) r * (L.n_boost / 16) + w), pack16(c16));
            }
        }
    }
    for (int d = 0; d < D; ++d) {
        for (int w = 0; w < kPage / 16; ++w) {
            for (int j = 0; j < 16; ++j) {
                const int i = 16 * w + j - r0;
                c16[j] = i >= 0 && i < m ? vcodes[(size_t) i * D + d] : (uint8_t) 0;
            }
            put32(vc + 4 * ((size_t) d * (kPage / 16) + w), pack16(c16));
        }
    }
}

}  // namespace

void encode_block(const Layout& L, const float* k, size_t k_stride, const float* v, size_t v_stride, int r0, int m,
                  uint8_t* block) {
    const int D = L.dim;
    std::vector<uint8_t> kcodes((size_t) m * D), vcodes((size_t) m * D);
    uint16_t ks16[kMaxDim], km16[kMaxDim], vs16[kPage], vm16[kPage];
    bool boosted[kMaxDim];
    encode_k_head(k, k_stride, (uint32_t) m, kBits, L.n_boost, D, kcodes.data(), ks16, km16, boosted);
    for (int i = 0; i < m; ++i)
        encode_group(v + (size_t) i * v_stride, 1, (uint32_t) D, kBits, vcodes.data() + (size_t) i * D, 1, vs16[i], vm16[i]);
    pack_block(L, r0, m, kcodes.data(), ks16, km16, boosted, vcodes.data(), vs16, vm16, block);
}

void encode_block_f16(const Layout& L, const uint16_t* k, size_t k_stride, const uint16_t* v, size_t v_stride, int r0, int m,
                      uint8_t* block) {
    const int D = L.dim;
    std::vector<float> kf((size_t) m * D), vf((size_t) m * D);
    for (int i = 0; i < m; ++i)
        for (int d = 0; d < D; ++d) {
            kf[(size_t) i * D + d] = half_to_float(k[(size_t) i * k_stride + d]);
            vf[(size_t) i * D + d] = half_to_float(v[(size_t) i * v_stride + d]);
        }
    encode_block(L, kf.data(), (size_t) D, vf.data(), (size_t) D, r0, m, block);
}

void decode_block(const Layout& L, const uint8_t* block, int r0, int m, float* k, float* v) {
    const int D = L.dim;
    const uint8_t* kmeta = block + L.kmeta;
    const uint8_t* vmeta = block + L.vmeta;
    const uint8_t* klo = block + L.klo;
    const uint8_t* vc = block + L.vc;

    int hpos[kMaxDim];   // channel -> its index among the boosted channels, -1 when it is not one
    int nb = 0;
    for (int c = 0; c < D; ++c) {
        hpos[c] = -1;
        if (L.n_boost > 0 && ((get32(block + L.kmask + 4 * (c / 32)) >> (c % 32)) & 1u)) hpos[c] = nb++;
    }
    uint8_t c16[16], h16[16];
    for (int i = 0; i < m; ++i) {
        const int r = r0 + i;
        for (int w = 0; w < D / 16; ++w) {
            unpack16(get32(klo + 4 * ((size_t) r * (D / 16) + w)), c16);
            for (int j = 0; j < 16; ++j) {
                const int c = 16 * w + j;
                int code = c16[j];
                if (hpos[c] >= 0) {
                    unpack16(get32(block + L.khi + 4 * ((size_t) r * (L.n_boost / 16) + hpos[c] / 16)), h16);
                    code += 4 * h16[hpos[c] % 16];
                }
                k[(size_t) i * D + c] = decode(get16(kmeta + 4 * c), get16(kmeta + 4 * c + 2), code);
            }
        }
    }
    for (int d = 0; d < D; ++d) {
        for (int w = 0; w < kPage / 16; ++w) {
            unpack16(get32(vc + 4 * ((size_t) d * (kPage / 16) + w)), c16);
            for (int j = 0; j < 16; ++j) {
                const int i = 16 * w + j - r0;
                if (i >= 0 && i < m) {
                    const int r = r0 + i;
                    v[(size_t) i * D + d] = decode(get16(vmeta + 4 * r), get16(vmeta + 4 * r + 2), c16[j]);
                }
            }
        }
    }
}

}  // namespace basalt::kernels::kitty
