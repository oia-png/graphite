// src/kernels/cpu/mxfp4_units.cpp - the portable half of the down matrix by hidden unit (see the header).
#include "basalt/kernels/cpu/mxfp4_units.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <bit>
#include <cmath>
#include <cstring>

namespace basalt::kernels::cpu {
namespace {

constexpr int kMaxFF = 16384;
constexpr int kUnits = QK_MXFP4;
constexpr size_t kBlock = sizeof(block_mxfp4);

constexpr int8_t kValues[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

size_t group_bytes(int n_out) { return (size_t) n_out * kBlock; }

/// Where output r's code of unit i lies in a group: the byte, and whether it is the high nibble.
size_t code_at(int n_out, int i, int r) {
    return (size_t) n_out + (size_t) i * (size_t) (n_out / 2) + (size_t) (r / 64) * 32 + (size_t) (r % 32);
}

float scale_of(uint32_t e) { return std::bit_cast<float>(e < 2 ? 0x00200000u << e : (e - 1u) << 23); }

float half_to_float(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 31) return std::bit_cast<float>(s | 0x7f800000u | (m << 13));
    if (e != 0) return std::bit_cast<float>(s | ((e + 112u) << 23) | (m << 13));
    const float v = std::ldexp((float) m, -24);
    return s ? -v : v;
}

}  // namespace

bool mxfp4_units_fits(int64_t n_ff, int64_t n_out) noexcept {
    return n_ff > 0 && n_out > 0 && n_ff % 64 == 0 && n_ff <= kMaxFF && n_out % 64 == 0;
}

void mxfp4_rows_to_units(const uint8_t* rows, uint8_t* units, int n_ff, int n_out, int b0, int b1) {
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_avx2_ok()) return mxfp4_rows_to_units_avx2(rows, units, n_ff, n_out, b0, b1);
#endif
    const size_t row = (size_t) (n_ff / kUnits) * kBlock;
    for (int b = b0; b < b1; ++b) {
        uint8_t* g = units + (size_t) b * group_bytes(n_out);
        for (int r = 0; r < n_out; ++r) {
            const uint8_t* s = rows + (size_t) r * row + (size_t) b * kBlock;
            g[r] = s[0];
            for (int i = 0; i < kUnits; ++i) {
                const uint8_t c = (uint8_t) (i < 16 ? s[1 + i] & 15 : s[1 + i - 16] >> 4);
                uint8_t& to = g[code_at(n_out, i, r)];
                to = r % 64 < 32 ? (uint8_t) ((to & 0xf0) | c) : (uint8_t) ((to & 0x0f) | (c << 4));
            }
        }
    }
}

void mxfp4_units_to_rows(const uint8_t* units, uint8_t* rows, int n_ff, int n_out, int b0, int b1) {
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_avx2_ok()) return mxfp4_units_to_rows_avx2(units, rows, n_ff, n_out, b0, b1);
#endif
    const size_t row = (size_t) (n_ff / kUnits) * kBlock;
    for (int b = b0; b < b1; ++b) {
        const uint8_t* g = units + (size_t) b * group_bytes(n_out);
        for (int r = 0; r < n_out; ++r) {
            uint8_t* s = rows + (size_t) r * row + (size_t) b * kBlock;
            s[0] = g[r];
            for (int j = 0; j < 16; ++j) {
                const int high = r % 64 < 32 ? 0 : 4;
                const uint8_t lo = (uint8_t) ((g[code_at(n_out, j, r)] >> high) & 15);
                const uint8_t hi = (uint8_t) ((g[code_at(n_out, j + 16, r)] >> high) & 15);
                s[1 + j] = (uint8_t) (lo | (hi << 4));
            }
        }
    }
}

size_t mxfp4_tile_bytes(int64_t n_ff) noexcept { return (size_t) kMxfp4UnitTile * (size_t) (n_ff / kUnits) * kBlock; }

bool mxfp4_turn_tile(uint8_t* down, int n_ff, int n_out, int t, bool to_units, uint8_t* tmp, const std::atomic<bool>* stop) {
    constexpr int kStep = 16;   // blocks converted between two looks at `stop`
    uint8_t* const at = down + (size_t) t * mxfp4_tile_bytes(n_ff);
    const int outs = mxfp4_tile_outputs(n_out, t), blocks = n_ff / kUnits;
    for (int b = 0; b < blocks; b += kStep) {
        if (stop != nullptr && stop->load(std::memory_order_relaxed)) return false;
        const int e = b + kStep < blocks ? b + kStep : blocks;
        if (to_units) mxfp4_rows_to_units(at, tmp, n_ff, outs, b, e);
        else mxfp4_units_to_rows(at, tmp, n_ff, outs, b, e);
    }
    std::memcpy(at, tmp, (size_t) outs * (size_t) blocks * kBlock);
    return true;
}

void mxfp4_units_down_scalar(const uint8_t* units, int n_ff, int n_out, const void* const* act, int nt, float* const* out,
                             int r0, int r1) {
    for (int t = 0; t < nt; ++t) {
        const block_q8_0* y = (const block_q8_0*) act[t];
        for (int r = r0; r < r1; ++r) {
            float chain[2][8] = {};
            for (int b = 0; b < n_ff / kUnits; ++b) {
                const uint8_t* g = units + (size_t) b * group_bytes(n_out);
                const float ds = half_to_float(y[b].d) * scale_of(g[r]);
                for (int l = 0; l < 8; ++l) {
                    int32_t p = 0;
                    for (int i = 4 * l; i < 4 * l + 4; ++i)
                        if (y[b].qs[i] != 0) p += kValues[(g[code_at(n_out, i, r)] >> (r % 64 < 32 ? 0 : 4)) & 15] * y[b].qs[i];
                    chain[b & 1][l] = std::fma(ds, (float) p, chain[b & 1][l]);
                }
            }
            float v[8];
            for (int l = 0; l < 8; ++l) v[l] = chain[0][l] + chain[1][l];
            out[t][r] = ((v[4] + v[0]) + (v[6] + v[2])) + ((v[5] + v[1]) + (v[7] + v[3]));
        }
    }
}

void mxfp4_units_down(const uint8_t* units, int n_ff, int n_out, const void* const* act, int nt, float* const* out, int r0,
                      int r1) {
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_avx2_ok()) return mxfp4_units_down_avx2(units, n_ff, n_out, act, nt, out, r0, r1);
#endif
    mxfp4_units_down_scalar(units, n_ff, n_out, act, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu
