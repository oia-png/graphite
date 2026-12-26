// tests/kernels/head_screen_parity.cpp - the screened logits of an output head (head_screen.hpp) against the whole head's
// (native_mxfp8_mmvq), on random MXFP8 heads:
//   1. Planted and flat activations and ones along a few rows, 1 to 17 columns, every kind of draw head_screen_rule takes: a
//      listed row has the whole head's bits, every other row is -infinity, no row the draw needs is missing, and
//      sample_tokens gives the token it gives over the whole head for many seeds.  A column's logits and count do not
//      depend on the columns beside it.
//   2. The listed rows against a CPU reference (dequantize, accumulate in double).
//   3. Equal rows, a head of equal rows, an activation of zeros, one far winner, rows past the last whole tile, and more
//      rows needed than the capacity: counted past it, never dropped silently.
//   4. Activations along a row's copy error, which the guard (kHeadScreenGuard) does not cover: a needed row within its guard
//      is scored all the same, and every one missing lies past it.
//   5. A session's windows (core::ScreenedHead): the rule reaches the card with every window, also when the session's memory
//      was given back and came again between two of them; when the whole head is read for a while instead.
//   head_screen_parity [--bench [rows]]   (--bench: cold timings of the whole and of the screened head)
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/screened_head.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/head_screen.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/sampler.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {
constexpr int kBlk = 132;   // block_mxfp8: 4 scales, 128 codes
constexpr float kNinf = -std::numeric_limits<float>::infinity();
int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
void expect(bool ok, const std::string& what) {
    if (ok) return;
    if (++g_fail <= 40) std::printf("FAIL %s\n", what.c_str());
}
float e4m3(uint8_t c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const float v = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + m / 8.0f, e - 7);
    return s ? -v : v;
}

uint8_t code(float v) {   // the nearest E4M3 code
    const float a = std::fabs(v);
    int e = std::clamp((int) std::floor(std::log2(std::max(a, 1e-9f))), -6, 7);
    int m = (int) std::lrint((a / std::ldexp(1.0f, e) - 1.0f) * 8.0f);
    if (m > 7) ++e, m = 0;
    if (m < 0) return (uint8_t) ((v < 0.0f ? 128 : 0) | std::min(7, (int) std::lrint(std::ldexp(a, 9))));
    return (uint8_t) ((v < 0.0f ? 128 : 0) | ((e + 7) << 3) | m);
}

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count) : n(count) { ck(cudaMalloc((void**) &p, count * sizeof(T)), "cudaMalloc"); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void up(const T* h, size_t count, size_t at = 0) { ck(cudaMemcpy(p + at, h, count * sizeof(T), cudaMemcpyHostToDevice), "up"); }
    std::vector<T> host(size_t count) const {
        std::vector<T> v(count);
        ck(cudaMemcpy(v.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost), "down");
        return v;
    }
};

struct Head {
    int K, rows;
    size_t rb;
    double norm = 0;   // the rows' length, root mean square
    std::vector<uint8_t> h;
    Dev<uint8_t> w, copy;
    Head(int width, int n, std::mt19937& g, cudaStream_t s)
        : K(width), rows(n), rb((size_t) width / 128 * kBlk), h(rb * n), w(rb * n), copy(k::head_screen_bytes(width, n)) {
        std::normal_distribution<float> nd(0.f, 1.f);
        for (size_t b = 0; b < h.size() / kBlk; ++b) {   // normal weights, each block of 32 with a scale of its own
            uint8_t* p = &h[b * kBlk];
            for (int j = 0; j < 4; ++j) p[j] = (uint8_t) (118 + g() % 3);
            for (int i = 0; i < 128; ++i) p[4 + i] = code(std::ldexp(nd(g), 119 - p[i / 32]));
        }
        for (int r = 0; r < 64; ++r)
            for (float v : row(r)) norm += (double) v * v / 64;
        norm = std::sqrt(norm);
        pack(s);
    }
    void pack(cudaStream_t s) {
        w.up(h.data(), h.size());
        k::head_screen_pack(k::HeadFormat::Mxfp8, w.p, K, rows, copy.p, s);
        ck(cudaStreamSynchronize(s), "pack");
    }
    std::vector<float> row(int r) const {
        std::vector<float> v((size_t) K);
        for (int i = 0; i < K; ++i) {
            const uint8_t* p = &h[(size_t) r * rb + (size_t) (i / 128) * kBlk];
            v[(size_t) i] = std::ldexp(1.0f, p[i % 128 / 32] - 127) * e4m3(p[4 + i % 128]);
        }
        return v;
    }
    void copy_row(int from, int to) { std::memcpy(&h[(size_t) to * rb], &h[(size_t) from * rb], rb); }
    // row r as the copy `c` (its bytes) holds it, and its groups' stored scales (head_proxy.cuh's layout)
    std::vector<float> copied(const std::vector<uint8_t>& c, int r, std::vector<float>& scale) const {
        const size_t w4 = (size_t) K / 64, lines = (size_t) (rows + 31) / 32 * w4 * 32;
        std::vector<float> v((size_t) K);
        scale.assign((size_t) K / 32, 0.0f);
        for (size_t g = 0; g < scale.size(); ++g) {
            const size_t line = ((size_t) (r / 32) * w4 + g / 2) * 32 + (size_t) (r % 32);
            __half s;
            std::memcpy(&s, &c[lines * 16 + (line * 2 + g % 2) * 2], 2);
            scale[g] = __half2float(s);
            for (size_t i = 0; i < 32; ++i) {   // word i / 16, byte i % 4 of it, the two bits of i / 4 % 4
                const int code = c[line * 16 + g % 2 * 8 + i / 16 * 4 + i % 4] >> (2 * (i / 4 % 4)) & 3;
                v[g * 32 + i] = ((float) code - 1.5f) * scale[g];
            }
        }
        return v;
    }
};

// The values of one activation's q8_1 blocks.
std::vector<float> values(const uint8_t* q, int width) {
    std::vector<float> v((size_t) width);
    for (int j = 0; j < width; ++j) {
        __half d;
        std::memcpy(&d, q + (size_t) (j / 32) * 36, 2);
        v[(size_t) j] = __half2float(d) * (float) (int8_t) q[(size_t) (j / 32) * 36 + 4 + j % 32];
    }
    return v;
}

// How far row r's exact score `y` for the activation x lies above the copy's, in units of the row's guard.
double in_guards(const Head& h, const std::vector<uint8_t>& copy, int r, const std::vector<float>& x, float y) {
    std::vector<float> scale;
    const auto w = h.copied(copy, r, scale);
    double v = 0, sq = 0;
    for (size_t j = 0; j < x.size(); ++j) {
        v += (double) w[j] * x[j];
        sq += (double) scale[j / 32] * scale[j / 32] * x[j] * x[j];
    }
    return (y - v) / (k::kHeadScreenGuard * std::sqrt(sq));
}

struct Draw {
    const char* name;
    k::SamplerParams p;
};
std::vector<Draw> draws() {
    std::vector<Draw> d;
    const auto add = [&](const char* name, int top_k, float top_p, float min_p, auto more) {
        k::SamplerParams p;
        p.top_k = top_k;
        p.top_p = top_p;
        p.min_p = min_p;
        more(p);
        d.push_back({name, p});
    };
    const auto none = [](k::SamplerParams&) {};
    add("greedy", 0, 1.0f, 0.0f, [](k::SamplerParams& p) { p.greedy = true; });
    add("temperature 0", 20, 0.9f, 0.1f, [](k::SamplerParams& p) { p.temperature = 0.0f; });
    add("min_p 0.005", 0, 1.0f, 0.005f, none);
    add("min_p 0.1, hot", 0, 1.0f, 0.1f, [](k::SamplerParams& p) { p.temperature = 1.7f; });
    add("min_p 1", 0, 1.0f, 1.0f, none);
    add("top_k 1", 1, 1.0f, 0.0f, none);
    add("top_k 20, top_p 0.95", 20, 0.95f, 0.0f, none);
    add("top_k 40, top_p 0.9, min_p 0.05", 40, 0.9f, 0.05f, [](k::SamplerParams& p) { p.temperature = 0.8f; });
    add("top_k 64", 64, 1.0f, 0.0f, none);
    add("top_k 50, min_p 0.02", 50, 1.0f, 0.02f, none);
    add("top_k 200, min_p 0.02", 200, 1.0f, 0.02f, none);
    add("top_k 32, typical, tail-free, top_a", 32, 0.98f, 0.01f, [](k::SamplerParams& p) { p.typical_p = 0.9f; p.tfs_z = 0.95f; p.top_a = 0.05f; });
    add("top_k 24, xtc, dynamic temperature, smoothing", 24, 1.0f, 0.01f, [](k::SamplerParams& p) {
        p.xtc_prob = 0.5f;
        p.dyna_low = 0.5f;
        p.dyna_high = 1.5f;
        p.smooth_factor = 0.2f;
    });
    return d;
}

struct Seen {
    int columns = 0, over = 0, lists = 0, tokens = 0, differ = 0, missing = 0, past = 0, wrong_bits = 0, apart = 0;
    int64_t listed = 0;
    void print(const char* what) const {
        std::printf("%-34s %4d columns, %3d past the capacity; %.0f rows scored a column; %d rows without the head's bits, %d needed rows "
                    "missing (%d past their guard), %d of %d tokens differ, %d columns differ beside others\n",
                    what, columns, over, columns > over ? (double) listed / (columns - over) : 0.0, wrong_bits, missing, past, differ, tokens, apart);
    }
};

// `T` activations x against the head for every draw: see the file's comment. A column that lost a row past its guard is not
// drawn from.
void run(const Head& h, const std::vector<float>& x, int T, int cap, const std::vector<Draw>& ds, int seeds, cudaStream_t s, Seen& seen) {
    const int N = h.rows;
    Dev<float> dx(x.size()), full((size_t) T * N), scr((size_t) T * N), one((size_t) N);
    Dev<uint8_t> xq(k::native_q8_1_bytes(h.K, T)), tmp(k::head_screen_scratch_bytes(N, T, cap));
    Dev<k::HeadScreenRule> rule(1);
    Dev<int32_t> count(T), count1(1), tok((size_t) 2 * T);
    dx.up(x.data(), x.size());
    k::native_quantize_q8_1(dx.p, xq.p, h.K, T, s);
    k::native_mxfp8_mmvq(h.w.p, xq.p, full.p, h.K, N, T, s);
    const auto y = full.host((size_t) T * N);
    const auto q = xq.host(xq.n);
    std::vector<uint8_t> copy;
    for (const Draw& d : ds) {
        k::HeadScreenRule r;
        const bool ok = k::head_screen_rule(d.p, N, r);
        expect(ok, std::string("the rule takes ") + d.name);
        if (!ok) continue;
        rule.up(&r, 1);
        k::head_screen_logits(k::HeadFormat::Mxfp8, h.copy.p, h.w.p, xq.p, h.K, N, T, rule.p, cap, tmp.p, scr.p, count.p, s);
        ck(cudaStreamSynchronize(s), "screen");
        const auto z = scr.host((size_t) T * N);
        const auto n = count.host(T);
        std::vector<char> use(T), lost(T);
        for (int c = 0; c < T; ++c) {
            ++seen.columns;
            use[c] = n[c] > 0 && n[c] <= cap;
            if (!use[c]) { ++seen.over; continue; }
            const float *yc = &y[(size_t) c * N], *zc = &z[(size_t) c * N];
            std::vector<float> top(yc, yc + N);
            const int most = std::max(1, (int) r.rank);
            std::partial_sort(top.begin(), top.begin() + most, top.end(), std::greater<float>());
            float need = kNinf;
            if (r.rank > 0) need = top[(size_t) r.rank - 1];
            if (r.below >= 0.0f) need = std::max(need, top[0] - r.below);
            int listed = 0;
            for (int i = 0; i < N; ++i) {
                const bool in = zc[i] != kNinf;
                listed += in;
                seen.wrong_bits += in && std::memcmp(&zc[i], &yc[i], 4) != 0;
                if (in || !(yc[i] >= need)) continue;
                ++seen.missing;
                if (copy.empty()) copy = h.copy.host(h.copy.n);
                if (in_guards(h, copy, i, values(&q[(size_t) c * k::native_q8_1_bytes(h.K, 1)], h.K), yc[i]) < 0.999) continue;
                ++seen.past;
                lost[c] = 1;
            }
            expect(listed == n[c], "the count is the number of rows scored");
            seen.listed += listed;
        }
        // the same column alone
        const int c1 = (int) (seen.columns % T);
        k::head_screen_logits(k::HeadFormat::Mxfp8, h.copy.p, h.w.p, xq.p + (size_t) c1 * k::native_q8_1_bytes(h.K, 1), h.K, N, 1, rule.p,
                              cap, tmp.p, one.p, count1.p, s);
        ck(cudaStreamSynchronize(s), "screen of one column");
        seen.apart += count1.host(1)[0] != n[c1] || (use[c1] && std::memcmp(one.host(N).data(), &z[(size_t) c1 * N], (size_t) N * 4) != 0);
        // the draws
        for (int seed = 0; seed < (d.p.greedy || d.p.temperature <= 0.0f ? 1 : seeds); ++seed) {
            k::SamplerParams p = d.p;
            p.seed = 1000 + (uint64_t) seed;
            p.counter = (uint64_t) seed * 7;
            k::sample_tokens(full.p, T, N, nullptr, 0, p, tok.p, s);
            k::sample_tokens(scr.p, T, N, nullptr, 0, p, tok.p + T, s);
            ck(cudaStreamSynchronize(s), "sample");
            const auto t = tok.host((size_t) 2 * T);
            for (int c = 0; c < T; ++c)
                if (use[c] && !lost[c]) {
                    ++seen.tokens;
                    seen.differ += t[c] != t[T + c];
                }
        }
    }
}

// an activation under which the rows' scores spread by `spread`, plus `n` rows' directions: the first of those rows scores
// `high` more, the i-th `gap * i` less than it
std::vector<float> plant(const Head& h, int n, float high, float gap, float spread, std::mt19937& g) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) h.K);
    for (float& v : x) v = (float) (spread / h.norm) * nd(g);
    for (int i = 0; i < n; ++i) {
        const auto w = h.row((int) (g() % (unsigned) h.rows));
        double nn = 0;
        for (float v : w) nn += (double) v * v;
        const double a = (high - gap * i) / nn;
        for (int j = 0; j < h.K; ++j) x[(size_t) j] += (float) (a * w[(size_t) j]);
    }
    return x;
}

// an activation under which row r scores `high` and its copy misses `miss` more of it: the row's direction, its copy error's,
// and other rows' scores that spread by `spread`
std::vector<float> plant_error(const Head& h, const std::vector<uint8_t>& copy, int r, float high, float miss, float spread, std::mt19937& g) {
    std::vector<float> x = plant(h, 0, 0.0f, 0.0f, spread, g), scale;
    const auto w = h.row(r), c = h.copied(copy, r, scale);
    double ww = 0, ee = 0;
    for (size_t j = 0; j < w.size(); ++j) {
        ww += (double) w[j] * w[j];
        ee += (double) (w[j] - c[j]) * (w[j] - c[j]);
    }
    for (size_t j = 0; j < w.size(); ++j) x[j] += (float) (high / ww * w[j] + miss / ee * (w[j] - c[j]));
    return x;
}

// A session's words in its KV pool's memory, as a model's session has them.
void session_windows(const Head& h, cudaStream_t s, std::mt19937& g) {
    using namespace basalt::core;
    const int cap = (h.rows + 15) / 16 * 16;   // (every row, should a rule ask for it)
    SharedKvPool pool;
    pool.pool.set_budget(1ull << 30);
    PooledKv kv;
    std::string err;
    bool refused = false;
    int32_t* const dev = (int32_t*) kv.add_fixed(ScreenedHead::kWords * 4, err);
    int32_t* host = nullptr;
    ck(cudaHostAlloc((void**) &host, ScreenedHead::kWords * 4, cudaHostAllocDefault), "cudaHostAlloc");
    expect(dev && kv.back(1, pool, s, refused, err), "a session's words: " + err);
    if (g_fail) return;
    Dev<uint8_t> xq(k::native_q8_1_bytes(h.K, 1)), tmp(k::head_screen_scratch_bytes(h.rows, ScreenedHead::kRows, cap));
    Dev<float> dx((size_t) h.K), y((size_t) h.rows), full((size_t) h.rows);
    const auto x = plant(h, 1, 40.0f, 0.0f, 2.5f, g);   // one far winner: a rule by rank asks for the rows under it, one by distance not
    dx.up(x.data(), x.size());
    k::native_quantize_q8_1(dx.p, xq.p, h.K, 1, s);
    k::native_mxfp8_mmvq(h.w.p, xq.p, full.p, h.K, h.rows, 1, s);
    ScreenedHead screen;
    screen.init({k::HeadFormat::Mxfp8, h.w.p, h.copy.p, h.K, h.rows, cap, tmp.p}, dev, host);
    k::SamplerParams p, other, plain;
    p.top_k = 64, p.temperature = 2.0f;
    other.top_k = 20;
    plain.top_k = 0;
    const auto window = [&](std::vector<float>& z) {
        if (!screen.begin(p, false, s)) return false;
        screen.logits(xq.p, 1, y.p, s);
        screen.counts(1, s);
        ck(cudaStreamSynchronize(s), "a window");
        z = y.host((size_t) h.rows);
        return screen.held(1);
    };
    auto top = full.host((size_t) h.rows);
    std::sort(top.begin(), top.end(), std::greater<float>());
    const auto kept = [&](const std::vector<float>& z) {
        return (int) std::count_if(z.begin(), z.end(), [&](float v) { return v >= top[63]; });
    };
    std::vector<float> first, again;
    expect(window(first) && screen.on() && kept(first) == 64, "a window runs screened and has the rows its rule asks for");
    kv.trim(0, pool);   // the conversation leaves the card
    expect(kv.back(1, pool, s, refused, err), "the next one's: " + err);
    screen.logits(xq.p, 1, y.p, s);   // what the words hold now asks for: not this request's rows
    ck(cudaStreamSynchronize(s), "a window without its rule");
    const int bare = kept(y.host((size_t) h.rows));
    expect(bare < 64 || !vmm::supported(), "the words went with the session's memory (else this shows nothing)");
    expect(window(again) && kept(again) == 64, "its window has them too (" + std::to_string(kept(again)) + " of 64)");
    expect(first.size() == again.size() && std::memcmp(first.data(), again.data(), first.size() * 4) == 0,
           "the same settings give the same logits after the session's memory went and came back");
    expect(!screen.begin(p, true, s) && !screen.on() && !screen.begin(plain, false, s), "a window whose logits are read, and a draw no rule takes, run whole");
    int tries = 0, whole = 0;
    for (; tries < 100 && screen.begin(p, false, s); ++tries) screen.whole();
    for (whole = 1; whole < 1000 && !screen.begin(p, false, s); ++whole) {}
    screen.whole();
    expect(tries > 1 && tries < 100 && whole > tries && whole < 1000 && !screen.begin(p, false, s), "a request that keeps needing the whole head reads it at once for a while");
    expect(screen.begin(other, false, s), "another request's draws are tried at once");
    ck(cudaStreamSynchronize(s), "the session's windows");
    std::printf("a session's windows: 64 of the 64 rows its rule asks for after its memory came back (%d by the words that came with it); "
                "%d tries, then %d whole heads\n", bare, tries, whole);
    kv.trim(0, pool);
    cudaFreeHost(host);
}

void bench(int rows, cudaStream_t s) {
    std::mt19937 g(5);
    Head h(3072, rows, g, s);
    const int cap = (rows / 16 + 15) / 16 * 16, reps = 40;
    Dev<uint8_t> flush((size_t) 256 << 20);
    const Draw d = draws()[2];
    for (const int T : {1, 4}) {
        std::vector<float> x;
        for (int c = 0; c < T; ++c) {
            const auto v = plant(h, 12, 26.0f, 1.0f, 2.5f, g);
            x.insert(x.end(), v.begin(), v.end());
        }
        Dev<float> dx(x.size()), y((size_t) T * rows);
        Dev<uint8_t> xq(k::native_q8_1_bytes(h.K, T)), tmp(k::head_screen_scratch_bytes(rows, T, cap));
        Dev<k::HeadScreenRule> rule(1);
        Dev<int32_t> count(T);
        k::HeadScreenRule r;
        k::head_screen_rule(d.p, rows, r);
        rule.up(&r, 1);
        dx.up(x.data(), x.size());
        k::native_quantize_q8_1(dx.p, xq.p, h.K, T, s);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        std::vector<float> ms[2];
        for (int it = 0; it < reps + 4; ++it)
            for (int v = 0; v < 2; ++v) {
                cudaMemsetAsync(flush.p, it, flush.n, s);
                cudaEventRecord(e0, s);
                if (v == 0) k::native_mxfp8_mmvq(h.w.p, xq.p, y.p, h.K, rows, T, s);
                else k::head_screen_logits(k::HeadFormat::Mxfp8, h.copy.p, h.w.p, xq.p, h.K, rows, T, rule.p, cap, tmp.p, y.p, count.p, s);
                cudaEventRecord(e1, s);
                ck(cudaEventSynchronize(e1), "bench");
                float m = 0;
                cudaEventElapsedTime(&m, e0, e1);
                if (it >= 4) ms[v].push_back(m);
            }
        for (auto& v : ms) std::sort(v.begin(), v.end());
        std::printf("cold, %d rows of %d, %d columns: the whole head %.3f ms (%.1f MB), the screen %.3f ms (copy %.1f MB, %d rows scored in "
                    "column 0)\n",
                    rows, h.K, T, ms[0][reps / 2], (double) h.h.size() / 1e6, ms[1][reps / 2], (double) h.copy.n / 1e6, count.host(1)[0]);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
}
}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("head_screen_parity: no GPU\n");
        return 1;
    }
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        bench(argc > 2 ? std::atoi(argv[2]) : 262144, s);
        return 0;
    }
    std::mt19937 g(77);
    const auto ds = draws();
    // 1. planted and flat activations; the widths the kernels are built for
    for (const int width : {3072, 2048, 4096}) {
        const int rows = width == 3072 ? 32768 : 8208;   // (8,208: the last tile is half full)
        const int cap = rows / 64 * 16;
        Head h(width, rows, g, s);
        ck(k::sampler_wide_reserve(rows, s) ? cudaSuccess : cudaErrorMemoryAllocation, "the wide sampler's buffers");
        Seen planted, flat, along;
        for (const int T : {1, 2, 4, 8, 9, 16, 17}) {
            std::vector<float> x, z, a;
            const auto more = [](std::vector<float>& to, const std::vector<float>& v) { to.insert(to.end(), v.begin(), v.end()); };
            for (int c = 0; c < T; ++c) {
                more(x, plant(h, 1 + (int) (g() % 60), 14.0f + (float) (g() % 16), 0.05f * (float) (1 + g() % 20), 2.5f, g));
                more(z, plant(h, 0, 0.0f, 0.0f, 1.0f, g));
                more(a, plant(h, 1 + (int) (g() % 8), 30.0f, 1.0f, 0.05f, g));
            }
            run(h, x, T, cap, ds, 12, s, planted);
            if (T > 4) continue;
            run(h, z, T, cap, ds, 4, s, flat);
            run(h, a, T, cap, ds, 4, s, along);
        }
        planted.print(("planted, width " + std::to_string(width)).c_str());
        flat.print(("flat, width " + std::to_string(width)).c_str());
        along.print(("along a few rows, width " + std::to_string(width)).c_str());
        for (const Seen& e : {planted, flat, along}) {
            expect(e.wrong_bits == 0, "a scored row has the whole head's bits");
            expect(e.missing == 0, "every needed row is scored");
            expect(e.differ == 0, "the token over the screened logits is the token over the whole head's");
            expect(e.apart == 0, "a column is the same alone and beside others");
        }
        expect(planted.over < planted.columns / 2 && along.over < along.columns / 2, "most columns fit the capacity");
        if (width != 3072) continue;
        // 2. the scored rows against double arithmetic
        const auto x = plant(h, 30, 24.0f, 0.3f, 2.5f, g);
        Dev<float> dx(x.size()), y(rows);
        Dev<uint8_t> xq(k::native_q8_1_bytes(width, 1)), tmp(k::head_screen_scratch_bytes(rows, 1, 4096));
        Dev<k::HeadScreenRule> rule(1);
        Dev<int32_t> count(1);
        const k::HeadScreenRule r{0, 9.0f};
        rule.up(&r, 1);
        dx.up(x.data(), x.size());
        k::native_quantize_q8_1(dx.p, xq.p, width, 1, s);
        k::head_screen_logits(k::HeadFormat::Mxfp8, h.copy.p, h.w.p, xq.p, width, rows, 1, rule.p, 4096, tmp.p, y.p, count.p, s);
        ck(cudaStreamSynchronize(s), "reference");
        const auto z = y.host(rows);
        const auto q = xq.host(xq.n);
        double worst = 0;
        int scored = 0;
        for (int i = 0; i < rows; ++i) {
            if (z[(size_t) i] == kNinf) continue;
            const auto w = h.row(i);
            double ref = 0, mag = 0;
            for (int j = 0; j < width; ++j) {
                __half dh;
                std::memcpy(&dh, &q[(size_t) (j / 32) * 36], 2);
                const double t = (double) w[(size_t) j] * (double) __half2float(dh) * (double) (int8_t) q[(size_t) (j / 32) * 36 + 4 + j % 32];
                ref += t;
                mag += std::fabs(t);
            }
            worst = std::max(worst, std::fabs(z[(size_t) i] - ref) / std::max(mag, 1e-30));
            ++scored;
        }
        std::printf("%d scored rows against double arithmetic: max error relative to the sum of |terms| %.2e\n", scored, worst);
        expect(scored >= 30 && scored < 4096 && worst < 1e-5, "the scored rows are the exact ones");
    }
    // 3. adversarial heads and activations
    {
        const int rows = 8208, width = 3072;
        Head h(width, rows, g, s);
        // 4. rows the copy misses by more and more of their score
        {
            const auto copy = h.copy.host(h.copy.n);
            Seen error;
            for (const float miss : {2.0f, 5.0f, 8.0f, 12.0f, 20.0f, 30.0f, 40.0f, 60.0f}) {
                std::vector<float> x;
                for (int c = 0; c < 4; ++c) {
                    const auto v = plant_error(h, copy, (int) (g() % (unsigned) rows), 20.0f, miss, 2.5f, g);
                    x.insert(x.end(), v.begin(), v.end());
                }
                run(h, x, 4, 8208, ds, 8, s, error);
            }
            error.print("along a row's copy error");
            expect(error.wrong_bits == 0 && error.apart == 0, "along a copy error: the scored rows are the head's");
            expect(error.missing == error.past, "along a copy error: a needed row within its guard is scored");
            expect(error.differ == 0, "along a copy error: with every needed row the token is the whole head's");
            expect(error.past > 0, "along a copy error: some rows lie past their guard (else these states show nothing)");
        }
        session_windows(h, s, g);   // 5.
        Seen ties, equal, zeros, far, last, small;
        const auto w = h.row(4000);
        double nn = 0;
        for (float v : w) nn += (double) v * v;
        std::vector<float> x = plant(h, 0, 0.0f, 0.0f, 1.0f, g);
        for (int j = 0; j < width; ++j) x[(size_t) j] += (float) (60.0 / nn * w[(size_t) j]);
        run(h, x, 1, 4096, ds, 8, s, far);
        far.print("one far winner");
        expect(far.over < far.columns, "a far winner fits the capacity by distance");
        for (const int to : {17, 31, 32, 900, 4001, 8207}) h.copy_row(4000, to);
        for (int i = 0; i < 100; ++i) h.copy_row(5000, 5001 + i);   // more equal rows than seeds and than a tile keeps
        h.pack(s);
        run(h, x, 1, 4096, ds, 32, s, ties);
        const auto w2 = h.row(5000);
        double n2 = 0;
        for (float v : w2) n2 += (double) v * v;
        for (int j = 0; j < width; ++j) x[(size_t) j] += (float) (62.0 / n2 * w2[(size_t) j]);
        run(h, x, 1, 4096, ds, 32, s, ties);
        ties.print("equal rows");
        const auto wl = h.row(rows - 2);
        std::vector<float> xl = plant(h, 0, 0.0f, 0.0f, 1.0f, g);
        double nl = 0;
        for (float v : wl) nl += (double) v * v;
        for (int j = 0; j < width; ++j) xl[(size_t) j] += (float) (40.0 / nl * wl[(size_t) j]);
        run(h, xl, 1, 4096, ds, 8, s, last);
        last.print("a winner in the last tile");
        run(h, plant(h, 0, 0.0f, 0.0f, 1.0f, g), 1, 16, ds, 2, s, small);
        small.print("a capacity of 16 rows, flat");
        expect(small.over > 0, "more rows than the capacity are counted");
        run(h, std::vector<float>((size_t) width, 0.0f), 1, 8208, ds, 4, s, zeros);
        zeros.print("an activation of zeros");
        expect(zeros.over == 0 && zeros.listed == (int64_t) rows * zeros.columns, "equal scores need every row");
        run(h, std::vector<float>((size_t) width, 0.0f), 1, 4096, ds, 1, s, small);
        for (int i = 1; i < rows; ++i) h.copy_row(0, i);
        h.pack(s);
        run(h, x, 1, 8208, ds, 4, s, equal);
        equal.print("a head of equal rows");
        expect(equal.over == 0, "a head of equal rows needs every row");
        for (const Seen& e : {ties, equal, zeros, far, last, small}) {
            expect(e.wrong_bits == 0, "adversarial: a scored row has the whole head's bits");
            expect(e.missing == 0, "adversarial: every needed row is scored");
            expect(e.differ == 0, "adversarial: the token is the whole head's");
            expect(e.apart == 0, "adversarial: a column is the same in a second call");
        }
    }
    ck(cudaGetLastError(), "end");
    cudaStreamDestroy(s);
    std::printf(g_fail ? "head_screen_parity: %d failed\n" : "head_screen_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
