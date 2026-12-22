// src/kernels/cpu/mxfp4_units_avx2.cpp - the down matrix by hidden unit in 256-bit lanes (see mxfp4_units.hpp). Compiled
// for AVX2 with FMA and F16C, called behind cpu_avx2_ok().
#include "basalt/kernels/cpu/mxfp4_units.hpp"

#if defined(__x86_64__) || defined(_M_X64)

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <algorithm>
#include <bit>

namespace basalt::kernels::cpu {
namespace {

constexpr int kUnits = QK_MXFP4;
constexpr int kMaxBlocks = 16384 / kUnits;
constexpr int kSlice = 256;       // outputs of one pass over the units: the chains of a pass stay in the first cache
constexpr int kAhead = 6;         // units asked for before they are used
constexpr int kMaxT = 8;
constexpr size_t kBlock = sizeof(block_mxfp4);

alignas(32) constexpr int8_t kValues[32] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
                                            0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

struct Chains {
    alignas(64) float v[2][8][kSlice];
};

inline void put(float* acc, const float* ds, __m128i p) {
    const __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(p));
    _mm256_store_ps(acc, _mm256_fmadd_ps(_mm256_load_ps(ds), f, _mm256_load_ps(acc)));
}

/// One lane (four hidden values, M of them not zero): u[i] their codes from the slice's first output on, q[i] the
/// activation's. A sum of four products is at most 4 * 127 * 12, so sixteen bits hold it.
template <int M>
void add_lane(const uint8_t* const* u, const int* q, const float* ds, float* acc, int n) {
    const __m256i values = _mm256_load_si256((const __m256i*) kValues), m4 = _mm256_set1_epi8(0x0f);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i c01 = _mm256_set1_epi16((short) (q[0] | (M > 1 ? q[1] << 8 : 0)));
    const __m256i c23 = M > 2 ? _mm256_set1_epi16((short) (q[2] | (M > 3 ? q[3] << 8 : 0))) : zero;
    for (int k = 0; k < n; k += 64) {
        __m256i w[2][4];
        for (int i = 0; i < M; ++i) {
            const __m256i c = _mm256_loadu_si256((const __m256i*) (u[i] + k / 2));
            w[0][i] = _mm256_shuffle_epi8(values, _mm256_and_si256(c, m4));
            w[1][i] = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(c, 4), m4));
        }
        for (int h = 0; h < 2; ++h) {
            const __m256i w1 = M > 1 ? w[h][1] : zero;
            __m256i lo = _mm256_maddubs_epi16(c01, _mm256_unpacklo_epi8(w[h][0], w1));
            __m256i hi = _mm256_maddubs_epi16(c01, _mm256_unpackhi_epi8(w[h][0], w1));
            if constexpr (M > 2) {
                const __m256i w3 = M > 3 ? w[h][3] : zero;
                lo = _mm256_add_epi16(lo, _mm256_maddubs_epi16(c23, _mm256_unpacklo_epi8(w[h][2], w3)));
                hi = _mm256_add_epi16(hi, _mm256_maddubs_epi16(c23, _mm256_unpackhi_epi8(w[h][2], w3)));
            }
            float* a = acc + k + 32 * h;
            const float* s = ds + k + 32 * h;
            put(a, s, _mm256_castsi256_si128(lo));
            put(a + 8, s + 8, _mm256_castsi256_si128(hi));
            put(a + 16, s + 16, _mm256_extracti128_si256(lo, 1));
            put(a + 24, s + 24, _mm256_extracti128_si256(hi, 1));
        }
    }
}

/// d * 2^(e - 128) of n outputs, the row kernel's product.
inline void scales(const uint8_t* e, float d, float* ds, int n) {
    const __m256 dv = _mm256_set1_ps(d);
    const __m256i one = _mm256_set1_epi32(1), two = _mm256_set1_epi32(2), low = _mm256_set1_epi32(0x00200000);
    for (int r = 0; r < n; r += 8) {
        const __m256i x = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (e + r)));
        const __m256i big = _mm256_slli_epi32(_mm256_sub_epi32(x, one), 23), small = _mm256_sllv_epi32(low, x);
        const __m256i bits = _mm256_blendv_epi8(big, small, _mm256_cmpgt_epi32(two, x));
        _mm256_store_ps(ds + r, _mm256_mul_ps(dv, _mm256_castsi256_ps(bits)));
    }
}

void slice(const uint8_t* units, int blocks, int n_out, const block_q8_0* const* y, const uint32_t (*mask)[kMaxBlocks],
           const uint32_t* list, int n_list, int nt, float* const* out, int r0, int n) {
    alignas(64) static thread_local Chains chains[kMaxT];
    alignas(64) float ds[kSlice];
    const size_t group = (size_t) n_out * kBlock, unit = (size_t) (n_out / 2);
    const int lines = (n / 2 + 63) / 64;
    for (int t = 0; t < nt; ++t)
        for (auto& half : chains[t].v)
            for (auto& lane : half) std::fill_n(lane, n, 0.f);
    const auto ask = [&](int at) {
        if (at >= n_list) return;
        const uint8_t* p = units + (size_t) (list[at] >> 5) * group + (size_t) n_out + (size_t) (list[at] & 31) * unit + r0 / 2;
        for (int k = 0; k < lines; ++k) _mm_prefetch((const char*) p + 64 * k, _MM_HINT_T0);
    };
    for (int i = 0; i < kAhead; ++i) ask(i);
    int at = 0;
    for (int b = 0; b < blocks; ++b) {
        uint32_t any = 0;
        for (int t = 0; t < nt; ++t) any |= mask[t][b];
        if (b + 2 < blocks) {   // the scales of a block to come
            const uint8_t* p = units + (size_t) (b + 2) * group + r0;
            for (int k = 0; k < n; k += 64) _mm_prefetch((const char*) p + k, _MM_HINT_T0);
        }
        if (any == 0) continue;
        const uint8_t* g = units + (size_t) b * group;
        const uint8_t* codes = g + n_out + r0 / 2;
        const int used = std::popcount(any);
        for (int i = 0; i < used; ++i) ask(at + kAhead + i);
        at += used;
        for (int t = 0; t < nt; ++t) {
            const uint32_t m = mask[t][b];
            if (m == 0) continue;
            scales(g + r0, _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) y[t][b].d))), ds, n);
            for (int l = 0; l < 8; ++l) {
                uint32_t four = (m >> (4 * l)) & 15u;
                if (four == 0) continue;
                const uint8_t* u[4];
                int q[4], k = 0;
                for (; four != 0; four &= four - 1) {
                    const int i = 4 * l + std::countr_zero(four);
                    u[k] = codes + (size_t) i * unit;
                    q[k++] = y[t][b].qs[i];
                }
                float* acc = chains[t].v[b & 1][l];
                switch (k) {
                    case 1: add_lane<1>(u, q, ds, acc, n); break;
                    case 2: add_lane<2>(u, q, ds, acc, n); break;
                    case 3: add_lane<3>(u, q, ds, acc, n); break;
                    default: add_lane<4>(u, q, ds, acc, n); break;
                }
            }
        }
    }
    for (int t = 0; t < nt; ++t) {
        const auto& c = chains[t].v;
        for (int r = 0; r < n; r += 8) {
            __m256 v[8];
            for (int l = 0; l < 8; ++l) v[l] = _mm256_add_ps(_mm256_load_ps(c[0][l] + r), _mm256_load_ps(c[1][l] + r));
            const __m256 even = _mm256_add_ps(_mm256_add_ps(v[4], v[0]), _mm256_add_ps(v[6], v[2]));
            const __m256 odd = _mm256_add_ps(_mm256_add_ps(v[5], v[1]), _mm256_add_ps(v[7], v[3]));
            _mm256_storeu_ps(out[t] + r0 + r, _mm256_add_ps(even, odd));
        }
    }
}

/// 16 rows of 16 bytes, turned.
inline void turn16(__m128i* x) {
    __m128i a[16], b[16];
    for (int i = 0; i < 8; ++i) {
        a[2 * i] = _mm_unpacklo_epi8(x[i], x[i + 8]);
        a[2 * i + 1] = _mm_unpackhi_epi8(x[i], x[i + 8]);
    }
    for (int i = 0; i < 8; ++i) {
        b[2 * i] = _mm_unpacklo_epi8(a[i], a[i + 8]);
        b[2 * i + 1] = _mm_unpackhi_epi8(a[i], a[i + 8]);
    }
    for (int i = 0; i < 8; ++i) {
        a[2 * i] = _mm_unpacklo_epi8(b[i], b[i + 8]);
        a[2 * i + 1] = _mm_unpackhi_epi8(b[i], b[i + 8]);
    }
    for (int i = 0; i < 8; ++i) {
        x[2 * i] = _mm_unpacklo_epi8(a[i], a[i + 8]);
        x[2 * i + 1] = _mm_unpackhi_epi8(a[i], a[i + 8]);
    }
}

}  // namespace

void mxfp4_units_down_avx2(const uint8_t* units, int n_ff, int n_out, const void* const* act, int nt, float* const* out,
                           int r0, int r1) {
    static thread_local uint32_t mask[kMaxT][kMaxBlocks];
    static thread_local uint32_t list[kMaxBlocks * kUnits];
    const int blocks = n_ff / kUnits;
    const __m256i zero = _mm256_setzero_si256();
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = std::min(nt - t0, kMaxT);
        const block_q8_0* y[kMaxT];
        for (int t = 0; t < k; ++t) y[t] = (const block_q8_0*) act[t0 + t];
        int n_list = 0;
        for (int b = 0; b < blocks; ++b) {
            uint32_t any = 0;
            for (int t = 0; t < k; ++t) {
                const __m256i q = _mm256_loadu_si256((const __m256i*) y[t][b].qs);
                any |= mask[t][b] = ~(uint32_t) _mm256_movemask_epi8(_mm256_cmpeq_epi8(q, zero));
            }
            for (; any != 0; any &= any - 1) list[n_list++] = (uint32_t) (b << 5) | (uint32_t) std::countr_zero(any);
        }
        for (int r = r0; r < r1; r += kSlice)
            slice(units, blocks, n_out, y, mask, list, n_list, k, out + t0, r, std::min(r1 - r, kSlice));
    }
}

void mxfp4_rows_to_units_avx2(const uint8_t* rows, uint8_t* units, int n_ff, int n_out, int b0, int b1) {
    const size_t row = (size_t) (n_ff / kUnits) * kBlock, group = (size_t) n_out * kBlock, unit = (size_t) (n_out / 2);
    const __m128i low = _mm_set1_epi8(0x0f);
    // 128 outputs at a time, so that every line of a unit is written whole
    for (int r0 = 0; r0 < n_out; r0 += 128)
        for (int b = b0; b < b1; ++b) {
            uint8_t* g = units + (size_t) b * group;
            for (int r = r0; r < std::min(r0 + 128, n_out); r += 64)
                for (int part = 0; part < 32; part += 16) {   // outputs r + part .. + 15 and the same 32 further on
                    __m128i lo[16], hi[16];
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t* s = rows + (size_t) (r + part + j) * row + (size_t) b * kBlock;
                        const uint8_t* s2 = s + 32 * row;
                        g[r + part + j] = s[0];
                        g[r + part + j + 32] = s2[0];
                        lo[j] = _mm_loadu_si128((const __m128i*) (s + 1));
                        hi[j] = _mm_loadu_si128((const __m128i*) (s2 + 1));
                    }
                    turn16(lo);
                    turn16(hi);
                    for (int i = 0; i < 16; ++i) {
                        uint8_t* to = g + n_out + (size_t) i * unit + r / 2 + part;
                        const __m128i l0 = _mm_and_si128(lo[i], low), h0 = _mm_and_si128(hi[i], low);
                        const __m128i l1 = _mm_and_si128(_mm_srli_epi16(lo[i], 4), low), h1 = _mm_andnot_si128(low, hi[i]);
                        _mm_storeu_si128((__m128i*) to, _mm_or_si128(l0, _mm_slli_epi16(h0, 4)));
                        _mm_storeu_si128((__m128i*) (to + 16 * unit), _mm_or_si128(l1, h1));
                    }
                }
        }
}

void mxfp4_units_to_rows_avx2(const uint8_t* units, uint8_t* rows, int n_ff, int n_out, int b0, int b1) {
    const size_t row = (size_t) (n_ff / kUnits) * kBlock, group = (size_t) n_out * kBlock, unit = (size_t) (n_out / 2);
    const __m128i low = _mm_set1_epi8(0x0f);
    for (int r = 0; r < n_out; r += 64)
        for (int b = b0; b < b1; ++b) {
            const uint8_t* g = units + (size_t) b * group;
            for (int part = 0; part < 32; part += 16) {
                __m128i lo[16], hi[16];
                for (int i = 0; i < 16; ++i) {
                    const uint8_t* from = g + n_out + (size_t) i * unit + r / 2 + part;
                    const __m128i a = _mm_loadu_si128((const __m128i*) from);
                    const __m128i c = _mm_loadu_si128((const __m128i*) (from + 16 * unit));
                    lo[i] = _mm_or_si128(_mm_and_si128(a, low), _mm_slli_epi16(_mm_and_si128(c, low), 4));
                    hi[i] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(a, 4), low), _mm_andnot_si128(low, c));
                }
                turn16(lo);
                turn16(hi);
                for (int j = 0; j < 16; ++j) {
                    uint8_t* s = rows + (size_t) (r + part + j) * row + (size_t) b * kBlock;
                    uint8_t* s2 = s + 32 * row;
                    s[0] = g[r + part + j];
                    s2[0] = g[r + part + j + 32];
                    _mm_storeu_si128((__m128i*) (s + 1), lo[j]);
                    _mm_storeu_si128((__m128i*) (s2 + 1), hi[j]);
                }
            }
        }
}

}  // namespace basalt::kernels::cpu

#endif
