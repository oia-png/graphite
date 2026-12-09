// tests/core/far/kitty_test.cpp - the Kitty page codec (include/basalt/core/far/kitty.hpp). For a head of 128 values the
// block's bytes and the decoded floats are those of the reference implementation of the format (their FNV-1a hashes
// below were printed by the reference encoder); for other dimensions the codec's own invariants.
#include "basalt/core/far/kitty.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace kitty = basalt::core::far::kitty;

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
void fill(Rng& g, float* k, float* v, int m, int dim, int variant) {
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < dim; ++c) {
            const int a = (int) (g.next() & 0xFFFF) - 32768;
            k[r * dim + c] = (float) a * (1.0f / 4096.0f) * (float) (1 + c % 7);
            const int b = (int) (g.next() & 0xFFFF) - 32768;
            v[r * dim + c] = (float) b * (1.0f / 8192.0f) * (float) (1 + r % 3);
        }
    }
    if (variant == 1) {
        for (int r = 0; r < m; ++r) k[r * dim + 5] = 0.75f;              // a constant channel: scale 0
        for (int c = 0; c < dim && m > 3; ++c) v[3 * dim + c] = -1.5f;   // a constant row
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

// every decoded value is within half a step of its group (plus the fp16 rounding of the scale and minimum); boosted key
// channels have 15 steps, the others 3
bool within_step(const kitty::Layout& L, const uint8_t* block, const float* k, const float* v, const float* k2,
                 const float* v2, int m) {
    const int dim = L.dim;
    bool ok = true;
    for (int ch = 0; ch < dim && ok; ++ch) {
        float lo = k[ch], hi = k[ch];
        for (int r = 1; r < m; ++r) {
            lo = std::fmin(lo, k[r * dim + ch]);
            hi = std::fmax(hi, k[r * dim + ch]);
        }
        uint32_t mask = 0;
        if (L.n_boost > 0) std::memcpy(&mask, block + L.kmask + 4 * (ch / 32), 4);
        const double steps = (mask >> (ch % 32)) & 1u ? 15.0 : 3.0;
        const double bound = (hi - lo) / steps * 0.5 + (std::fabs(lo) + std::fabs(hi)) * 0.004 + 1e-6;
        for (int r = 0; r < m; ++r) ok = ok && std::fabs((double) k2[r * dim + ch] - k[r * dim + ch]) <= bound;
    }
    for (int r = 0; r < m && ok; ++r) {
        float lo = v[r * dim], hi = v[r * dim];
        for (int d = 1; d < dim; ++d) {
            lo = std::fmin(lo, v[r * dim + d]);
            hi = std::fmax(hi, v[r * dim + d]);
        }
        const double bound = (hi - lo) / 3.0 * 0.5 + (std::fabs(lo) + std::fabs(hi)) * 0.004 + 1e-6;
        for (int d = 0; d < dim; ++d) ok = ok && std::fabs((double) v2[r * dim + d] - v[r * dim + d]) <= bound;
    }
    return ok;
}

}  // namespace

int main() {
    // the layout
    expect(kitty::layout(128, 32).size == 10256, "a boosted block of a 128-value head is 10256 bytes");
    expect(kitty::layout(128, 0).size == 9216, "a block of a 128-value head without boost is 9216 bytes");
    expect(kitty::layout(256, kitty::default_boost(256)).size == 20000, "a boosted block of a 256-value head is 20000 bytes");
    {
        const kitty::Layout L = kitty::layout(128, 32);
        expect(L.kmask == 0 && L.kmeta == 16 && L.vmeta == 528 && L.klo == 1040 && L.khi == 5136 && L.vc == 6160,
               "the parts of a boosted block of a 128-value head");
        const kitty::Layout W = kitty::layout(256, 64);
        expect(W.kmask == 0 && W.kmeta == 32 && W.vmeta == 1056 && W.klo == 1568 && W.khi == 9760 && W.vc == 11808,
               "the parts of a boosted block of a 256-value head");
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
        expect(kitty::float_to_half(65520.0f) == 0x7C00u && kitty::float_to_half(65519.0f) == 0x7BFFu,
               "the largest half and the first infinity");
        expect(kitty::float_to_half(0x1p-24f) == 0x0001u && kitty::float_to_half(0x1p-25f) == 0x0000u,
               "the smallest subnormal and half of it");
        expect(kitty::float_to_half(0x1p-25f + 0x1p-40f) == 0x0001u, "just above half of the smallest subnormal");
        expect(kitty::float_to_half(-0.0f) == 0x8000u, "the sign of zero is kept");
    }

    // the word order of 16 codes
    {
        bool ok = true, shifts = true;
        Rng g{99};
        for (int t = 0; t < 2000; ++t) {
            uint8_t c[16], d[16];
            for (int j = 0; j < 16; ++j) c[j] = (uint8_t) (g.next() & 3);
            const uint32_t w = kitty::pack16(c);
            kitty::unpack16(w, d);
            ok = ok && std::memcmp(c, d, 16) == 0;
            // thread t of the tensor-core reader takes its four codes with two shifts and one mask
            for (int th = 0; th < 4; ++th) {
                const uint32_t a = (w >> (4 * th)) & 0x00030003u, b = (w >> (4 * th + 2)) & 0x00030003u;
                ok = ok && (a & 3) == c[2 * th] && (a >> 16) == c[2 * th + 1] && (b & 3) == c[8 + 2 * th] &&
                     (b >> 16) == c[8 + 2 * th + 1];
            }
            // a reader of single codes
            for (int j = 0; j < 16; ++j) shifts = shifts && ((w >> kitty::code_shift(j)) & 3u) == c[j];
        }
        expect(ok, "16 codes pack to one word in the reader's fragment order and back");
        expect(shifts, "code_shift finds each code of a word");
    }

    // the reference's bytes and floats (a head of 128 values)
    for (const Golden& c : kGolden) {
        const kitty::Layout L = kitty::layout(128, c.n_boost);
        std::vector<float> k((size_t) c.m * 128), v((size_t) c.m * 128), k2((size_t) c.m * 128), v2((size_t) c.m * 128);
        Rng g{c.seed};
        fill(g, k.data(), v.data(), c.m, 128, c.variant);
        std::vector<uint8_t> block(L.size);
        kitty::encode_block(L, k.data(), 128, v.data(), 128, c.r0, c.m, block.data());
        kitty::decode_block(L, block.data(), c.r0, c.m, k2.data(), v2.data());
        char what[160];
        std::snprintf(what, sizeof what, "case seed %llu (boost %d, rows %d..%d): the block's bytes are the reference's",
                      (unsigned long long) c.seed, c.n_boost, c.r0, c.r0 + c.m - 1);
        expect(L.size == c.size && fnv(block.data(), block.size()) == c.block, what);
        std::snprintf(what, sizeof what, "case seed %llu: the decoded keys and values are the reference's",
                      (unsigned long long) c.seed);
        expect(fnv(k2.data(), k2.size() * 4) == c.k && fnv(v2.data(), v2.size() * 4) == c.v, what);
        std::snprintf(what, sizeof what, "case seed %llu: every decoded value is within half a step of its group",
                      (unsigned long long) c.seed);
        expect(within_step(L, block.data(), k.data(), v.data(), k2.data(), v2.data(), c.m), what);

        // rows outside [r0, r0 + m) are zero in the block: a second head coded into the other rows does not collide
        if (c.m < 128) {
            bool zero = true;
            const uint32_t* klo = (const uint32_t*) (block.data() + L.klo);
            for (int r = 0; r < 128; ++r)
                if (r < c.r0 || r >= c.r0 + c.m)
                    for (int w = 0; w < 8; ++w) zero = zero && klo[r * 8 + w] == 0;
            std::snprintf(what, sizeof what, "case seed %llu: the key codes of the rows outside the range stay zero",
                          (unsigned long long) c.seed);
            expect(zero, what);
        }
    }

    // other head dimensions: the round trip bound, and a single row decodes as it does inside the whole page
    for (const int dim : {64, 256, 512}) {
        for (const int boost : {0, kitty::default_boost(dim)}) {
            if (boost % 16) continue;
            const kitty::Layout L = kitty::layout(dim, boost);
            const int m = 128;
            std::vector<float> k((size_t) m * dim), v((size_t) m * dim), k2((size_t) m * dim), v2((size_t) m * dim);
            Rng g{(uint64_t) (1000 + dim + boost)};
            fill(g, k.data(), v.data(), m, dim, 1);
            std::vector<uint8_t> block(L.size);
            kitty::encode_block(L, k.data(), (size_t) dim, v.data(), (size_t) dim, 0, m, block.data());
            kitty::decode_block(L, block.data(), 0, m, k2.data(), v2.data());
            char what[160];
            std::snprintf(what, sizeof what, "a head of %d values, boost %d: every decoded value is within half a step", dim, boost);
            expect(within_step(L, block.data(), k.data(), v.data(), k2.data(), v2.data(), m), what);
            bool rows = true;
            std::vector<float> kr((size_t) dim), vr((size_t) dim);
            for (const int r : {0, 1, 17, 63, 64, 126, 127}) {
                kitty::decode_block(L, block.data(), r, 1, kr.data(), vr.data());
                rows = rows && std::memcmp(kr.data(), k2.data() + (size_t) r * dim, (size_t) dim * 4) == 0 &&
                       std::memcmp(vr.data(), v2.data() + (size_t) r * dim, (size_t) dim * 4) == 0;
            }
            std::snprintf(what, sizeof what, "a head of %d values, boost %d: one row decodes as it does in the page", dim, boost);
            expect(rows, what);
            // the boosted channels are the ones the mask names, n_boost of them
            if (boost > 0) {
                int set = 0;
                for (int c = 0; c < dim; ++c) {
                    uint32_t w;
                    std::memcpy(&w, block.data() + L.kmask + 4 * (c / 32), 4);
                    set += (w >> (c % 32)) & 1u;
                }
                std::snprintf(what, sizeof what, "a head of %d values: the mask names %d boosted channels", dim, boost);
                expect(set == boost, what);
            }
        }
    }

    // a constant group decodes exactly
    {
        const kitty::Layout L = kitty::layout(256, 64);
        std::vector<float> k(128 * 256, 0.375f), v(128 * 256, -2.25f), k2(128 * 256), v2(128 * 256);
        std::vector<uint8_t> block(L.size);
        kitty::encode_block(L, k.data(), 256, v.data(), 256, 0, 128, block.data());
        kitty::decode_block(L, block.data(), 0, 128, k2.data(), v2.data());
        expect(k2 == k && v2 == v, "constant keys and values decode exactly");
    }

    if (failures) return 1;
    std::printf("far_kitty_test: ok (%zu reference cases)\n", sizeof(kGolden) / sizeof(kGolden[0]));
    return 0;
}
