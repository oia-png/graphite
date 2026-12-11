// tests/kernels/kitty_test.cpp - the Kitty page codec (include/basalt/kernels/kitty.hpp) against the reference implementation of the
// format: for the same rows the block's bytes and the decoded floats are the reference's (their FNV-1a hashes below were
// printed by the reference encoder), plus the codec's own invariants.
#include "basalt/kernels/kitty.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace basalt::kernels;

namespace {

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

struct Rng {
    uint64_t s;
    uint32_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        return (uint32_t) (z >> 32);
    }
};

// The reference generator's rows: every value is exact in fp32 (a 16-bit integer times a power of two times a small
// integer), so the rows do not depend on the compiler.
void fill(Rng& g, float* k, float* v, int m, int variant) {
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < 128; ++c) {
            const int a = (int) (g.next() & 0xFFFF) - 32768;
            k[r * 128 + c] = (float) a * (1.0f / 4096.0f) * (float) (1 + c % 7);
            const int b = (int) (g.next() & 0xFFFF) - 32768;
            v[r * 128 + c] = (float) b * (1.0f / 8192.0f) * (float) (1 + r % 3);
        }
    }
    if (variant == 1) {
        for (int r = 0; r < m; ++r) k[r * 128 + 5] = 0.75f;              // a constant channel: scale 0
        for (int c = 0; c < 128 && m > 3; ++c) v[3 * 128 + c] = -1.5f;   // a constant row
    }
}

uint64_t fnv(const void* p, size_t n) {
    const uint8_t* b = (const uint8_t*) p;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

struct Golden {
    int n_boost, r0, m, variant;
    uint64_t seed;
    size_t size;
    uint64_t block, k, v;
};
// printed by the reference encoder for these rows (a partial page, a page's tail, no boost, constant groups, one row)
const Golden kGolden[] = {
    {32, 0, 128, 0, 1, 10256, 0xd770b6d3c00b53feull, 0xeeab069d43dc4226ull, 0x175569465e57d49eull},
    {32, 0, 37, 0, 2, 10256, 0xaa6c8b45e282a00full, 0x0ce4db645cf8ae8aull, 0xc5204ffafe3af7c9ull},
    {32, 37, 91, 0, 3, 10256, 0xfa0e5a3dc4b04acaull, 0xc5ff2ff2f2aa9929ull, 0xba4843ecf6fd8e48ull},
    {0, 0, 128, 0, 4, 9216, 0x8320f30220e8324full, 0x6522104677cbd09bull, 0x4c52688ec204c9c7ull},
    {32, 0, 128, 1, 5, 10256, 0xfb46bd873f674222ull, 0x28ed65cfd3a28ab0ull, 0xf59ad12ca43f24f2ull},
    {32, 127, 1, 0, 6, 10256, 0x42859c058ef921e5ull, 0x332c3b8bf0908ac0ull, 0xa7216f4a854fadd1ull},
    {0, 16, 48, 1, 7, 9216, 0xe97483daa8c83112ull, 0x7052619475e0d443ull, 0xbc805d846821d803ull},
};

}  // namespace

int main() {
    // the layout
    expect(kitty::layout(128, 32).size == 10256, "a boosted block is 10256 bytes");
    expect(kitty::layout(128, 0).size == 9216, "a block without boost is 9216 bytes");
    {
        const kitty::Layout L = kitty::layout(128, 32);
        expect(L.kmask == 0 && L.kmeta == 16 && L.vmeta == 528 && L.klo == 1040 && L.khi == 5136 && L.vc == 6160,
               "the parts of a boosted block");
    }

    // fp16: every half survives the round trip; ties go to even; the ends
    {
        bool round_trip = true;
        for (uint32_t h = 0; h < 0x10000u; ++h) {
            if ((h & 0x7C00u) == 0x7C00u && (h & 0x3FFu)) continue;   // NaN payloads are not compared
            round_trip = round_trip && kitty::float_to_half(kitty::half_to_float((uint16_t) h)) == h;
        }
        expect(round_trip, "half -> float -> half is the identity");
        expect(kitty::float_to_half(1.0f) == 0x3C00u && kitty::float_to_half(-2.0f) == 0xC000u, "1 and -2");
        expect(kitty::float_to_half(1.0f + 0x1p-11f) == 0x3C00u, "a tie rounds to the even mantissa (down)");
        expect(kitty::float_to_half(1.0f + 3 * 0x1p-11f) == 0x3C02u, "a tie rounds to the even mantissa (up)");
        expect(kitty::float_to_half(1.0f + 0x1p-11f + 0x1p-20f) == 0x3C01u, "above a tie rounds up");
        expect(kitty::float_to_half(65520.0f) == 0x7C00u && kitty::float_to_half(65519.0f) == 0x7BFFu, "the largest half and the first infinity");
        expect(kitty::float_to_half(0x1p-24f) == 0x0001u && kitty::float_to_half(0x1p-25f) == 0x0000u, "the smallest subnormal and half of it");
        expect(kitty::float_to_half(0x1p-25f + 0x1p-40f) == 0x0001u, "just above half of the smallest subnormal");
        expect(kitty::float_to_half(-0.0f) == 0x8000u, "the sign of zero is kept");
    }

    // the word order of 16 codes
    {
        bool ok = true;
        Rng g{99};
        for (int t = 0; t < 2000; ++t) {
            uint8_t c[16], d[16];
            for (int j = 0; j < 16; ++j) c[j] = (uint8_t) (g.next() & 3);
            const uint32_t w = kitty::pack16(c);
            kitty::unpack16(w, d);
            ok = ok && std::memcmp(c, d, 16) == 0;
            // thread t of the reader takes its four codes with two shifts and one mask
            for (int th = 0; th < 4; ++th) {
                const uint32_t a = (w >> (4 * th)) & 0x00030003u, b = (w >> (4 * th + 2)) & 0x00030003u;
                ok = ok && (a & 3) == c[2 * th] && (a >> 16) == c[2 * th + 1] && (b & 3) == c[8 + 2 * th] && (b >> 16) == c[8 + 2 * th + 1];
            }
        }
        expect(ok, "16 codes pack to one word in the reader's fragment order and back");
    }

    // the reference's bytes and floats
    for (const Golden& c : kGolden) {
        const kitty::Layout L = kitty::layout(128, c.n_boost);
        std::vector<float> k((size_t) c.m * 128), v((size_t) c.m * 128), k2((size_t) c.m * 128), v2((size_t) c.m * 128);
        Rng g{c.seed};
        fill(g, k.data(), v.data(), c.m, c.variant);
        std::vector<uint8_t> block(L.size);
        kitty::encode_block(L, k.data(), 128, v.data(), 128, c.r0, c.m, block.data());
        kitty::decode_block(L, block.data(), c.r0, c.m, k2.data(), v2.data());
        char what[160];
        std::snprintf(what, sizeof what, "case seed %llu (boost %d, rows %d..%d): the block's bytes are the reference's",
                      (unsigned long long) c.seed, c.n_boost, c.r0, c.r0 + c.m - 1);
        expect(L.size == c.size && fnv(block.data(), block.size()) == c.block, what);
        std::snprintf(what, sizeof what, "case seed %llu: the decoded keys and values are the reference's", (unsigned long long) c.seed);
        expect(fnv(k2.data(), k2.size() * 4) == c.k && fnv(v2.data(), v2.size() * 4) == c.v, what);

        // a decoded value is within half a step of its group (plus the fp16 rounding of the scale and minimum)
        bool near = true;
        double worst = 0.0;
        for (int ch = 0; ch < 128 && near; ++ch) {
            float lo = k[ch], hi = k[ch];
            for (int r = 1; r < c.m; ++r) {
                lo = std::fmin(lo, k[r * 128 + ch]);
                hi = std::fmax(hi, k[r * 128 + ch]);
            }
            const double bound_lo = (hi - lo) / 3.0 * 0.5 + (std::fabs(lo) + std::fabs(hi)) * 0.004 + 1e-6;   // 2-bit step
            for (int r = 0; r < c.m; ++r) {
                const double e = std::fabs((double) k2[r * 128 + ch] - k[r * 128 + ch]);
                worst = std::fmax(worst, e / bound_lo);
                near = near && e <= bound_lo;
            }
        }
        for (int r = 0; r < c.m && near; ++r) {
            float lo = v[r * 128], hi = v[r * 128];
            for (int d = 1; d < 128; ++d) {
                lo = std::fmin(lo, v[r * 128 + d]);
                hi = std::fmax(hi, v[r * 128 + d]);
            }
            const double bound = (hi - lo) / 3.0 * 0.5 + (std::fabs(lo) + std::fabs(hi)) * 0.004 + 1e-6;
            for (int d = 0; d < 128; ++d) near = near && std::fabs((double) v2[r * 128 + d] - v[r * 128 + d]) <= bound;
        }
        std::snprintf(what, sizeof what, "case seed %llu: every decoded value is within half a 2-bit step of its group", (unsigned long long) c.seed);
        expect(near, what);

        // rows outside [r0, r0 + m) are zero in the block: a second head coded into the other rows does not collide
        if (c.m < 128) {
            bool zero = true;
            const uint32_t* klo = (const uint32_t*) (block.data() + L.klo);
            for (int r = 0; r < 128; ++r)
                if (r < c.r0 || r >= c.r0 + c.m)
                    for (int w = 0; w < 8; ++w) zero = zero && klo[r * 8 + w] == 0;
            std::snprintf(what, sizeof what, "case seed %llu: the key codes of the rows outside the range stay zero", (unsigned long long) c.seed);
            expect(zero, what);
        }
    }

    // a constant group decodes exactly
    {
        const kitty::Layout L = kitty::layout(128, 32);
        std::vector<float> k(128 * 128, 0.375f), v(128 * 128, -2.25f), k2(128 * 128), v2(128 * 128);
        std::vector<uint8_t> block(L.size);
        kitty::encode_block(L, k.data(), 128, v.data(), 128, 0, 128, block.data());
        kitty::decode_block(L, block.data(), 0, 128, k2.data(), v2.data());
        expect(k2 == k && v2 == v, "constant keys and values decode exactly");
    }

    // head width 64 (16 boosted channels): the layout, a round trip within half a step, the rows outside the range zero
    {
        const kitty::Layout L = kitty::layout(64, kitty::boost(64));
        expect(L.size == 16 + 4 * 64 + 4 * 128 + 4 * 128 * 4 + 4 * 128 * 1 + 4 * 64 * 8 && L.n_boost == 16, "the parts of a 64-wide block");
        Rng g{42};
        const int r0 = 5, m = 100;
        std::vector<float> k((size_t) m * 64), v((size_t) m * 64), k2(k.size()), v2(v.size());
        for (int r = 0; r < m; ++r)
            for (int c = 0; c < 64; ++c) {
                k[(size_t) r * 64 + c] = (float) ((int) (g.next() & 0xFFFF) - 32768) / 4096.0f * (float) (1 + c % 5);
                v[(size_t) r * 64 + c] = (float) ((int) (g.next() & 0xFFFF) - 32768) / 8192.0f;
            }
        std::vector<uint8_t> block(L.size);
        kitty::encode_block(L, k.data(), 64, v.data(), 64, r0, m, block.data());
        kitty::decode_block(L, block.data(), r0, m, k2.data(), v2.data());
        bool near = true;
        for (int ch = 0; ch < 64; ++ch) {
            float lo = k[ch], hi = k[ch];
            for (int r = 1; r < m; ++r) {
                lo = std::fmin(lo, k[(size_t) r * 64 + ch]);
                hi = std::fmax(hi, k[(size_t) r * 64 + ch]);
            }
            const double bound = (hi - lo) / 3.0 * 0.5 + (std::fabs(lo) + std::fabs(hi)) * 0.004 + 1e-6;
            for (int r = 0; r < m; ++r) near = near && std::fabs((double) k2[(size_t) r * 64 + ch] - k[(size_t) r * 64 + ch]) <= bound;
        }
        for (int r = 0; r < m; ++r) {
            float lo = v[(size_t) r * 64], hi = lo;
            for (int d = 1; d < 64; ++d) {
                lo = std::fmin(lo, v[(size_t) r * 64 + d]);
                hi = std::fmax(hi, v[(size_t) r * 64 + d]);
            }
            const double bound = (hi - lo) / 3.0 * 0.5 + (std::fabs(lo) + std::fabs(hi)) * 0.004 + 1e-6;
            for (int d = 0; d < 64; ++d) near = near && std::fabs((double) v2[(size_t) r * 64 + d] - v[(size_t) r * 64 + d]) <= bound;
        }
        expect(near, "width 64: every decoded value is within half a 2-bit step of its group");
        bool zero = true;
        const uint32_t* klo = (const uint32_t*) (block.data() + L.klo);
        for (int r = 0; r < 128; ++r)
            if (r < r0 || r >= r0 + m)
                for (int w = 0; w < 4; ++w) zero = zero && klo[r * 4 + w] == 0;
        expect(zero, "width 64: the key codes of the rows outside the range stay zero");
        // the fp16 entry gives the float entry's block for fp16 values
        std::vector<uint16_t> k16(k.size()), v16(v.size());
        std::vector<float> kr(k.size()), vr(v.size());
        for (size_t i = 0; i < k.size(); ++i) {
            k16[i] = kitty::float_to_half(k[i]);
            v16[i] = kitty::float_to_half(v[i]);
            kr[i] = kitty::half_to_float(k16[i]);
            vr[i] = kitty::half_to_float(v16[i]);
        }
        std::vector<uint8_t> b1(L.size), b2(L.size);
        kitty::encode_block(L, kr.data(), 64, vr.data(), 64, r0, m, b1.data());
        kitty::encode_block_f16(L, k16.data(), 64, v16.data(), 64, r0, m, b2.data());
        expect(b1 == b2, "the fp16 entry codes what the float entry codes");
    }

    if (failures) return 1;
    std::printf("kitty_test: ok (%zu reference cases)\n", sizeof(kGolden) / sizeof(kGolden[0]));
    return 0;
}
