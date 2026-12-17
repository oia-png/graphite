// tests/kernels/tile_format_test.cpp - the Q4_K tile format (include/basalt/kernels/tile_format.hpp): random Q4_K
// matrices rewritten into tiles (in two halves, as threads would split them) and back give the same bytes; every weight
// read through the tiles dequantizes to the same float as ggml's dequantize_row_q4_K gives; each lane's 16 bytes are the
// mma.m16n8k32 A fragments (PTX ISA's layout for 8-bit A) of the pair's two blocks; padding rows are zeros.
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

}  // namespace

int main() {
    std::mt19937 rng(20261217);
    const int64_t shapes[][2] = {{1, 256}, {15, 256}, {16, 512}, {17, 768}, {100, 2048}, {333, 1024}, {1024, 4096}};
    int n = 0;
    for (const auto& sh : shapes) {
        run(sh[0], sh[1], rng);
        ++n;
    }
    // the size: 4.625 bits a weight (the padded rows aside)
    const tf::Q4KTileSizes s = tf::q4k_tile_sizes(4096, 4096);
    const double bits = 8.0 * (double) (s.weight_bytes + s.scale_bytes) / (4096.0 * 4096.0);
    check(std::fabs(bits - 4.625) < 1e-9, "4.625 bits a weight");
    if (failures) {
        std::printf("tile_format_test: %d failures\n", failures);
        return 1;
    }
    std::printf("tile_format_test: %d shapes, round trip, dequantization, A fragments and padding all PASS (%.3f bits a weight)\n", n, bits);
    return 0;
}
