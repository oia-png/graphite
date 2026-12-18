// tests/kernels/tile_format_test.cpp - the Q4_K tile format (include/basalt/kernels/tile_format.hpp): random Q4_K
// matrices rewritten into tiles (in two halves, as threads would split them) and back give the same bytes; every weight
// read through the tiles dequantizes to the same float as ggml's dequantize_row_q4_K gives; each lane's 16 bytes are the
// mma.m16n8k32 A fragments (PTX ISA's layout for 8-bit A) of the pair's two blocks; padding rows are zeros. The Q6_K
// format the same way: round trip, dequantization against ggml's dequantize_row_q6_K's own reading, and each lane's 8
// registers rebuilt from its 16 low and 8 high bytes are the mma.m16n8k16 A fragments (q - 32 as signed bytes).
#include "basalt/kernels/tile_format.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace tf = basalt::kernels::tiles;

namespace {

int failures = 0;

void check(bool ok, const char* what, long long a = 0, long long b = 0, long long c = 0) {
    if (ok) return;
    if (++failures <= 20) std::printf("FAIL %s (%lld %lld %lld)\n", what, a, b, c);
}

float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31, exp = (h >> 10) & 31, man = h & 1023;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {   // subnormal
            int e = -1;
            uint32_t m = man;
            do {
                ++e;
                m <<= 1;
            } while ((m & 1024) == 0);
            bits = sign | ((uint32_t) (127 - 15 - e) << 23) | ((m & 1023) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// ggml's dequantize_row_q4_K for one weight
float q4k_weight(const uint8_t* q4k, int64_t cols, int64_t row, int64_t col) {
    const uint8_t* b = q4k + (size_t) row * (size_t) (cols / 256) * 144 + (size_t) (col / 256) * 144;
    uint16_t dh, mh;
    std::memcpy(&dh, b, 2);
    std::memcpy(&mh, b + 2, 2);
    const uint8_t* q = b + 4;
    const int j = (int) ((col % 256) / 32);
    uint8_t sc, m;
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (uint8_t) ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
    const int k = (int) (col % 256), chunk = k / 64, x = k % 64;
    const uint8_t byte = b[16 + 32 * chunk + (x % 32)];
    const int v = x < 32 ? (byte & 0xF) : (byte >> 4);
    return half_to_float(dh) * sc * v - half_to_float(mh) * m;
}

// the weight's 4-bit value alone (for the fragment check)
int q4k_value(const uint8_t* q4k, int64_t cols, int64_t row, int64_t col) {
    const uint8_t* b = q4k + (size_t) row * (size_t) (cols / 256) * 144 + (size_t) (col / 256) * 144;
    const int k = (int) (col % 256), chunk = k / 64, x = k % 64;
    const uint8_t byte = b[16 + 32 * chunk + (x % 32)];
    return x < 32 ? (byte & 0xF) : (byte >> 4);
}

// a random Q4_K matrix: any bytes are valid, but keep d and dmin finite (no exponent 31) so the floats compare
std::vector<uint8_t> random_q4k(int64_t rows, int64_t cols, std::mt19937& rng) {
    std::vector<uint8_t> q((size_t) rows * (size_t) (cols / 256) * 144);
    for (auto& v : q) v = (uint8_t) (rng() & 0xFF);
    for (size_t at = 0; at < q.size(); at += 144) {
        q[at + 1] &= 0x7B;   // d: exponent below 31 (bit 14 or 13 clear), sign kept positive
        q[at + 3] &= 0x7B;   // dmin
    }
    return q;
}

void run(int64_t rows, int64_t cols, std::mt19937& rng) {
    const std::vector<uint8_t> q = random_q4k(rows, cols, rng);
    const tf::Q4KTileSizes s = tf::q4k_tile_sizes(rows, cols);
    std::vector<uint8_t> w(s.weight_bytes, 0xAA), sc(s.scale_bytes, 0xAA);
    const int64_t half = s.row_tiles / 2;
    tf::q4k_to_tiles(q.data(), rows, cols, w.data(), sc.data(), half, s.row_tiles);   // two halves, the second first
    tf::q4k_to_tiles(q.data(), rows, cols, w.data(), sc.data(), 0, half);

    // 1. back to the same bytes
    std::vector<uint8_t> back(q.size(), 0x55);
    tf::q4k_from_tiles(w.data(), sc.data(), rows, cols, back.data());
    check(std::memcmp(back.data(), q.data(), q.size()) == 0, "round trip", rows, cols);

    // 2. every weight through the tiles dequantizes as ggml does
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < cols; ++c) {
            const tf::Q4KTileSpot sp = tf::q4k_tile_spot(r, c, cols);
            const uint8_t byte = w[sp.weight_byte];
            const int v = sp.high ? (byte >> 4) : (byte & 0xF);
            const uint8_t* o = sc.data() + sp.scale_row;
            uint16_t dh, mh;
            std::memcpy(&dh, o, 2);
            std::memcpy(&mh, o + 2, 2);
            const float t = half_to_float(dh) * o[4 + sp.block] * v - half_to_float(mh) * o[12 + sp.block];
            const float g = q4k_weight(q.data(), cols, r, c);
            check(t == g || (std::isnan(t) && std::isnan(g)), "dequant", r, c);
        }

    // 3. each lane's bytes are the A fragments of the pair's two m16n8k32 instructions (PTX: 8-bit A, element i of
    // the lane's 16: row g for i < 4 or 8 <= i < 12, else g + 8; column 4q + (i & 3), plus 16 for i >= 8)
    for (int64_t t = 0; t < s.row_tiles; ++t)
        for (int64_t p = 0; p < s.pairs; ++p)
            for (int l = 0; l < 32; ++l) {
                const uint8_t* lane = w.data() + (size_t) (t * s.pairs + p) * tf::kPairBytes + (size_t) l * 16;
                uint32_t reg[4];
                std::memcpy(reg, lane, 16);
                const int g = l / 4, qq = l % 4;
                for (int i = 0; i < 16; ++i) {
                    const int row_in = (i < 4 || (i >= 8 && i < 12)) ? g : g + 8;
                    const int col_in = 4 * qq + (i & 3) + (i >= 8 ? 16 : 0);
                    const int64_t row = t * 16 + row_in;
                    const uint32_t first = (reg[i / 4] & 0x0F0F0F0Fu) >> (8 * (i % 4)) & 0xFF;
                    const uint32_t second = ((reg[i / 4] >> 4) & 0x0F0F0F0Fu) >> (8 * (i % 4)) & 0xFF;
                    if (row < rows) {
                        check((int) first == q4k_value(q.data(), cols, row, p * 64 + col_in), "fragment, first block", t, p, l);
                        check((int) second == q4k_value(q.data(), cols, row, p * 64 + 32 + col_in), "fragment, second block", t, p, l);
                    } else {
                        check(first == 0 && second == 0, "padding row weights", t, p, l);
                    }
                }
            }

    // 4. padding rows' scales are zeros
    for (int64_t t = 0; t < s.row_tiles; ++t)
        for (int64_t sb = 0; sb < s.supers; ++sb)
            for (int r = 0; r < 16; ++r) {
                if (t * 16 + r < rows) continue;
                const uint8_t* o = sc.data() + (size_t) (t * s.supers + sb) * tf::kScaleTileBytes + (size_t) r * tf::kScaleRowBytes;
                bool zero = true;
                for (int i = 0; i < tf::kScaleRowBytes; ++i) zero = zero && o[i] == 0;
                check(zero, "padding row scales", t, sb, r);
            }
}

// ---- Q6_K

// value k of a Q6_K block as ggml's dequantize_row_q6_K reads it: (6 bits) - 32, and its scale
int q6k_ref(const uint8_t* b, int k, int* scale) {
    const int n = k / 128, kk = k % 128, l = kk % 32, part = kk / 32;
    const uint8_t* ql = b + 64 * n;
    const uint8_t* qh = b + 128 + 32 * n;
    const int8_t* sc = (const int8_t*) (b + 192) + 8 * n;
    int q = 0;
    switch (part) {
    case 0: q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4); break;
    case 1: q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4); break;
    case 2: q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4); break;
    default: q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4); break;
    }
    *scale = sc[l / 16 + 2 * part];
    return q - 32;
}

void run_q6(int64_t rows, int64_t cols, std::mt19937& rng) {
    const int64_t supers = cols / tf::kSuper;
    std::vector<uint8_t> q6((size_t) (rows * supers) * tf::kQ6KBytes);
    for (auto& b : q6) b = (uint8_t) rng();
    // finite d: a random FP16 of exponent 1..29
    for (int64_t i = 0; i < rows * supers; ++i) {
        uint8_t* b = q6.data() + (size_t) i * tf::kQ6KBytes;
        const uint16_t d = (uint16_t) ((rng() & 0x83FF) | ((1 + rng() % 29) << 10));
        std::memcpy(b + 208, &d, 2);
    }
    const tf::Q6KTileSizes z = tf::q6k_tile_sizes(rows, cols);
    std::vector<uint8_t> w(z.weight_bytes, 0xAB), sc(z.scale_bytes, 0xCD);
    const int64_t half = z.row_tiles / 2;
    tf::q6k_to_tiles(q6.data(), rows, cols, w.data(), sc.data(), 0, half);
    tf::q6k_to_tiles(q6.data(), rows, cols, w.data(), sc.data(), half, z.row_tiles);
    std::vector<uint8_t> back(q6.size(), 0);
    tf::q6k_from_tiles(w.data(), sc.data(), rows, cols, back.data());
    check(back == q6, "q6 round trip", rows, cols);
    // every weight through the tiles equals ggml's reading
    for (int64_t row = 0; row < rows; ++row)
        for (int64_t col = 0; col < cols; ++col) {
            const uint8_t* b = q6.data() + (size_t) (row * supers + col / tf::kSuper) * tf::kQ6KBytes;
            int scale = 0;
            const int ref = q6k_ref(b, (int) (col % tf::kSuper), &scale);
            const tf::Q6KTileValue v = tf::q6k_tile_value(w.data(), sc.data(), row, col, cols);
            uint16_t d = 0;
            std::memcpy(&d, b + 208, 2);
            const float want = half_to_float(d) * (float) scale * (float) ref;
            const float got = half_to_float(v.d) * (float) v.scale * (float) (v.q - 32);
            check(v.q - 32 == ref && v.scale == scale && v.d == d && got == want, "q6 value", row, col, v.q);
        }
    // each lane's registers rebuilt as a kernel would are the m16n8k16 A fragments: register 2kb row g, 2kb+1 row g+8,
    // byte b at column 16kb + 4q + b of the segment
    for (int64_t t = 0; t < z.row_tiles; ++t)
        for (int64_t sb = 0; sb < supers; ++sb)
            for (int s = 0; s < 4; ++s) {
                const uint8_t* seg = w.data() + (size_t) (t * supers + sb) * tf::kQ6SuperBytes + (size_t) s * tf::kQ6SegBytes;
                for (int l = 0; l < 32; ++l) {
                    uint32_t lo[4], hi[2];
                    std::memcpy(lo, seg + l * 16, 16);
                    std::memcpy(hi, seg + 512 + l * 8, 8);
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t nib = (i < 4 ? lo[i] : lo[i - 4] >> 4) & 0x0F0F0F0Fu;
                        const uint32_t top = ((hi[i / 4] >> (2 * (i % 4))) & 0x03030303u) << 4;
                        const uint32_t reg = (((nib | top) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;   // q - 32 per byte
                        const int g = l / 4, q = l % 4, kb = i / 2;
                        const int64_t row = t * tf::kTileRows + g + (i % 2 ? 8 : 0);
                        for (int b = 0; b < 4; ++b) {
                            const int8_t got = (int8_t) (reg >> (8 * b));
                            const int64_t col = sb * tf::kSuper + 64 * s + 16 * kb + 4 * q + b;
                            int scale = 0;
                            const int want = row < rows ? q6k_ref(q6.data() + (size_t) (row * supers + sb) * tf::kQ6KBytes,
                                                                  (int) (col % tf::kSuper), &scale)
                                                        : -32;
                            check(got == want, "q6 A fragment", row, col, got);
                        }
                    }
                }
            }
    // padding rows: zero scales (their d is 0, so they add nothing)
    for (int64_t t = 0; t < z.row_tiles; ++t)
        for (int64_t sb = 0; sb < supers; ++sb)
            for (int r = 0; r < tf::kTileRows; ++r) {
                if (t * tf::kTileRows + r < rows) continue;
                const uint8_t* o = sc.data() + (size_t) (t * supers + sb) * tf::kQ6ScaleTileBytes + (size_t) r * tf::kQ6ScaleRowBytes;
                bool zero = true;
                for (int i = 0; i < tf::kQ6ScaleRowBytes; ++i) zero = zero && o[i] == 0;
                check(zero, "q6 padding row scales", t, sb, r);
            }
}

}  // namespace

int main() {
    std::mt19937 rng(20261217);
    const int64_t shapes[][2] = {{1, 256}, {15, 256}, {16, 512}, {17, 768}, {100, 2048}, {333, 1024}, {1024, 4096}};
    int n = 0;
    for (const auto& sh : shapes) {
        run(sh[0], sh[1], rng);
        ++n;
    }
    for (const auto& sh : shapes) {
        run_q6(sh[0], sh[1], rng);
        ++n;
    }
    const tf::Q6KTileSizes s6 = tf::q6k_tile_sizes(4096, 4096);
    const double bits6 = 8.0 * (double) (s6.weight_bytes + s6.scale_bytes) / (4096.0 * 4096.0);
    check(std::fabs(bits6 - 6.5625) < 1e-9, "6.5625 bits a weight");
    // the size: 4.625 bits a weight (the padded rows aside)
    const tf::Q4KTileSizes s = tf::q4k_tile_sizes(4096, 4096);
    const double bits = 8.0 * (double) (s.weight_bytes + s.scale_bytes) / (4096.0 * 4096.0);
    check(std::fabs(bits - 4.625) < 1e-9, "4.625 bits a weight");
    if (failures) {
        std::printf("tile_format_test: %d failures\n", failures);
        return 1;
    }
    std::printf("tile_format_test: %d shapes, round trip, dequantization, A fragments and padding all PASS (Q4_K %.3f bits a weight, Q6_K %.4f)\n", n, bits, bits6);
    return 0;
}
