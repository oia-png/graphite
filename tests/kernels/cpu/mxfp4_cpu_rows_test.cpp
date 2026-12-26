// tests/kernels/cpu/mxfp4_cpu_rows_test.cpp - MXFP4 multi-token CPU expert rows on AVX2, AVX-VNNI, AVX-512 and NEON
// against ggml's single-token MXFP4 dot (bitwise equal) and a double-precision reference.
//
//     build/mxfp4_cpu_rows_test [--bench]
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/kernels/cpu/mxfp4_neon.hpp"
#include "basalt/kernels/cpu/mxfp4_units.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/platform/compiler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {

enum class Mode { Avx2Base, Avx2Vnni, Avx2Disp, Avx2BaseAhead, Avx2VnniAhead, Avx512, Neon };

constexpr int kAhead = 2048;   // the bytes the Ahead modes prefetch by

const char* mode_name(Mode m) {
    switch (m) {
        case Mode::Avx2Base: return "AVX2-base";
        case Mode::Avx2Vnni: return "AVX2-vnni";
        case Mode::Avx2Disp: return "AVX2";
        case Mode::Avx2BaseAhead: return "AVX2-base, prefetching";
        case Mode::Avx2VnniAhead: return "AVX2-vnni, prefetching";
        case Mode::Avx512: return "AVX512";
        case Mode::Neon: return "NEON";
    }
    return "";
}

void run_mode(Mode m, bool gate, const uint8_t* w, size_t stride, size_t up, int n, const void* const* act, int nt,
              float* const* out, int r0, int r1, const cpu::SwiGlu& glu = {}) {
    if (gate) {
        switch (m) {
            case Mode::Avx2Base: cpu::mxfp4_256_gu_rows_base(w, stride, up, n, glu, act, nt, out, r0, r1); break;
            case Mode::Avx2Vnni: cpu::mxfp4_256_gu_rows_vnni(w, stride, up, n, glu, act, nt, out, r0, r1); break;
            case Mode::Avx2Disp: cpu::mxfp4_256_gu_rows(w, stride, up, n, glu, act, nt, out, r0, r1); break;
            case Mode::Avx2BaseAhead: cpu::mxfp4_256_gu_rows_base(w, stride, up, n, glu, act, nt, out, r0, r1, kAhead); break;
            case Mode::Avx2VnniAhead: cpu::mxfp4_256_gu_rows_vnni(w, stride, up, n, glu, act, nt, out, r0, r1, kAhead); break;
            case Mode::Avx512: cpu::mxfp4_512_gu_rows(w, stride, up, n, glu, act, nt, out, r0, r1); break;
            case Mode::Neon: cpu::mxfp4_neon_gu_rows(w, stride, up, n, glu, act, nt, out, r0, r1); break;
        }
    } else {
        switch (m) {
            case Mode::Avx2Base: cpu::mxfp4_256_down_rows_base(w, stride, n, act, nt, out, r0, r1); break;
            case Mode::Avx2Vnni: cpu::mxfp4_256_down_rows_vnni(w, stride, n, act, nt, out, r0, r1); break;
            case Mode::Avx2Disp: cpu::mxfp4_256_down_rows(w, stride, n, act, nt, out, r0, r1); break;
            case Mode::Avx2BaseAhead: cpu::mxfp4_256_down_rows_base(w, stride, n, act, nt, out, r0, r1, kAhead); break;
            case Mode::Avx2VnniAhead: cpu::mxfp4_256_down_rows_vnni(w, stride, n, act, nt, out, r0, r1, kAhead); break;
            case Mode::Avx512: cpu::mxfp4_512_down_rows(w, stride, n, act, nt, out, r0, r1); break;
            case Mode::Neon: cpu::mxfp4_neon_down_rows(w, stride, n, act, nt, out, r0, r1); break;
        }
    }
}

double swiglu_d(const cpu::SwiGlu& glu, double g, double u) {
    if (glu.gelu) return 0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))) * u;
    if (glu.gate_softcap > 0.f) {
        const double cg = (double) glu.gate_softcap, cu = (double) glu.up_softcap;
        const double sg = 1.0 / (1.0 + std::exp(-g));
        return (cg * std::tanh(g / cg)) * sg * (cu * std::tanh(u / cu));
    }
    if (glu.limit > 0.f) {
        g = std::min(g, (double) glu.limit);
        u = std::max(std::min(u, (double) glu.limit), -(double) glu.limit);
    }
    return (g / (1.0 + std::exp(-g))) * u;
}

int check(int n, int rows, bool gate, bool edge_scales, Mode mode, const cpu::SwiGlu& glu = {}) {
    constexpr int T = 8;
    const bool wide = mode == Mode::Avx512;
    const size_t stride = ggml_row_size(GGML_TYPE_MXFP4, n), up = stride * (size_t) rows;
    std::vector<uint8_t> weights(up * (gate ? 2 : 1));
    std::mt19937 rng(91 + n + rows);
    for (size_t i = 0; i < weights.size(); i += 17) {
        // E8M0 scale byte: edge_scales sweeps 0..254 (avoiding 255 / huge exponent overflow in float sums).
        weights[i] = edge_scales ? (uint8_t) ((i / 17) % 140) : (uint8_t) (118 + rng() % 14);
        for (int k = 1; k < 17; ++k) weights[i + k] = (uint8_t) rng();
    }
    const auto traits = [&](ggml_type t) -> const ggml_type_traits_cpu* {
        if constexpr (basalt::platform::kArm64) {
            (void) wide;
            return ggml_get_type_traits_cpu(t);
        } else {
            return wide ? ggml_get_type_traits_cpu_avx512(t) : ggml_get_type_traits_cpu_avx2(t);
        }
    };
    const auto* q = traits(GGML_TYPE_Q8_0);
    const auto* dot = traits(GGML_TYPE_MXFP4);
    const auto* dw = ggml_get_type_traits(GGML_TYPE_MXFP4);
    const auto* dx = ggml_get_type_traits(GGML_TYPE_Q8_0);
    std::vector<std::vector<uint8_t>> packed(T, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_0, n)));
    std::vector<std::vector<float>> x(T, std::vector<float>(n));
    std::vector<std::vector<float>> ref(T, std::vector<float>(rows)), got(T, std::vector<float>(rows));
    std::vector<std::vector<double>> expected(T, std::vector<double>(rows));
    std::vector<std::vector<double>> exp_scale(T, std::vector<double>(rows));
    const void* act[T];
    float* out[T];
    std::normal_distribution<float> nd(0.f, 0.25f);
    for (int t = 0; t < T; ++t) {
        for (float& v : x[t]) v = nd(rng);
        q->from_float(x[t].data(), packed[t].data(), n);
        dx->to_float(packed[t].data(), x[t].data(), n);
        act[t] = packed[t].data();
        out[t] = got[t].data();
    }
    int bad = 0;
    double max_abs = 0, max_rel = 0;
    std::vector<float> w(n), u(n);
    for (int r = 0; r < rows; ++r) {
        dw->to_float(weights.data() + stride * (size_t) r, w.data(), n);
        if (gate) dw->to_float(weights.data() + up + stride * (size_t) r, u.data(), n);
        for (int t = 0; t < T; ++t) {
            float a = 0, b = 0;
            dot->vec_dot(n, &a, 0, weights.data() + stride * (size_t) r, 0, act[t], 0, 1);
            if (gate) dot->vec_dot(n, &b, 0, weights.data() + up + stride * (size_t) r, 0, act[t], 0, 1);
            ref[t][r] = gate ? cpu::swiglu(glu, a, b) : a;
            double da = 0, db = 0;
            for (int i = 0; i < n; ++i) {
                da += (double) w[i] * (double) x[t][i];
                if (gate) db += (double) u[i] * (double) x[t][i];
            }
            expected[t][r] = gate ? swiglu_d(glu, da, db) : da;
            exp_scale[t][r] = gate ? std::max(std::abs(expected[t][r]), std::abs(da * db)) : std::abs(da);
        }
    }
    if (gate && glu.gelu) {
        // gelu's g + 0.044715*g^3 contracts to FMA inside AVX2/AVX-512 TUs; compare bitwise against this mode's
        // single-token run (token-count, offset and row-slice invariance) while checking against double precision below.
        for (int t = 0; t < T; ++t) {
            const void* a1[1] = {act[t]};
            float* o1[1] = {ref[t].data()};
            run_mode(mode, true, weights.data(), stride, up, n, a1, 1, o1, 0, rows, glu);
        }
    }
    for (int nt = 1; nt <= T; ++nt) {
        for (int offset = 0; offset + nt <= T; ++offset) {
            auto run = [&](int r0, int r1) {
                run_mode(mode, gate, weights.data(), stride, up, n, act + offset, nt, out, r0, r1, glu);
            };
            run(0, rows);
            for (int t = 0; t < nt; ++t) {
                if (std::memcmp(out[t], ref[t + offset].data(), (size_t) rows * sizeof(float)) != 0) ++bad;
                for (int r = 0; r < rows; ++r) {
                    const double want = expected[t + offset][r];
                    const double sc = exp_scale[t + offset][r];
                    const double err = std::abs((double) out[t][r] - want);
                    max_abs = std::max(max_abs, err);
                    max_rel = std::max(max_rel, err / std::max(1e-8, sc));
                    const double tol = 1e-4 + 2e-4 * sc;
                    if (!std::isfinite(out[t][r]) || err > tol) ++bad;
                }
            }
            for (int t = 0; t < T; ++t) std::fill(got[t].begin(), got[t].end(), -12345.f);
            int r0 = 0;
            for (int width : {1, 2, 7, 13, rows}) {
                const int r1 = std::min(rows, r0 + width);
                run(r0, r1);
                for (int t = 0; t < nt; ++t) {
                    if (std::memcmp(out[t], ref[t + offset].data(), (size_t) r1 * sizeof(float)) != 0) ++bad;
                    for (int r = r1; r < rows; ++r)
                        if (out[t][r] != -12345.f) ++bad;
                }
                r0 = r1;
                if (r0 == rows) break;
            }
        }
    }
    std::printf("  %-9s %-4s n=%4d rows=%3d%s%s: max_abs=%.3e max_rel=%.3e %s\n", mode_name(mode),
                gate ? "gu" : "down", n, rows, edge_scales ? " edge" : "",
                glu.gelu ? " gelu" : glu.gate_softcap > 0.f ? " softcap" : glu.limit > 0.f ? " limited" : "", max_abs,
                max_rel, bad ? "FAIL" : "ok");
    return bad;
}

int check_extremes(Mode mode) {
    // Sweeps all 16 MXFP4 nibble codes (including -6 and +6) against extreme Q8_0 activations (-127/+127)
    // to guard the biased +12 vpdpbusd non-saturation boundary against ggml's single-token dot, bit for bit.
    constexpr int n = 256, rows = 9, T = 8;
    const bool wide = mode == Mode::Avx512;
    const size_t stride = ggml_row_size(GGML_TYPE_MXFP4, n), up = stride * (size_t) rows;
    std::vector<uint8_t> weights(up * 2);
    for (int r = 0; r < rows * 2; ++r) {
        uint8_t* rp = weights.data() + (size_t) r * stride;
        for (int b = 0; b < n / 32; ++b) {
            uint8_t* blk = rp + (size_t) b * 17;
            blk[0] = (uint8_t) (125 + ((r + b) & 3));
            for (int k = 0; k < 16; ++k) {
                const uint8_t lo = (uint8_t) ((r + b + k) & 0xF);
                const uint8_t hi = (uint8_t) ((15 - ((r + b + k) & 0xF)) & 0xF);
                blk[1 + k] = (uint8_t) (lo | (hi << 4));
            }
        }
    }
    const size_t q8_row = ggml_row_size(GGML_TYPE_Q8_0, n);
    const uint16_t one_h = 0x3c00u;   // fp16 1.0
    const int8_t pats[4] = {-127, 127, -126, 126};
    std::vector<std::vector<uint8_t>> acts(T, std::vector<uint8_t>(q8_row));
    const void* ap[T];
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < n / 32; ++b) {
            uint8_t* blk = acts[t].data() + (size_t) b * 34;
            std::memcpy(blk, &one_h, 2);
            for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t) pats[(t + b + j) & 3];
        }
        ap[t] = acts[t].data();
    }
    const ggml_type_traits_cpu* dot = nullptr;
    if constexpr (basalt::platform::kArm64) {
        (void) wide;
        dot = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
    } else {
        const auto traits = wide ? ggml_get_type_traits_cpu_avx512 : ggml_get_type_traits_cpu_avx2;
        dot = traits(GGML_TYPE_MXFP4);
    }
    const cpu::SwiGlu glu{};
    std::vector<std::vector<float>> ref_gu(T, std::vector<float>(rows)), ref_dn(T, std::vector<float>(rows));
    for (int r = 0; r < rows; ++r) {
        for (int t = 0; t < T; ++t) {
            float g = 0.f, u = 0.f;
            dot->vec_dot(n, &g, 0, weights.data() + (size_t) r * stride, 0, ap[t], 0, 1);
            dot->vec_dot(n, &u, 0, weights.data() + up + (size_t) r * stride, 0, ap[t], 0, 1);
            ref_gu[t][r] = cpu::swiglu(glu, g, u);
            ref_dn[t][r] = g;
        }
    }
    int bad = 0;
    std::vector<std::vector<float>> got(T, std::vector<float>(rows));
    float* op[T];
    for (int t = 0; t < T; ++t) op[t] = got[t].data();
    for (int nt = 1; nt <= T; ++nt) {
        run_mode(mode, true, weights.data(), stride, up, n, ap, nt, op, 0, rows, glu);
        for (int t = 0; t < nt; ++t)
            if (std::memcmp(op[t], ref_gu[t].data(), (size_t) rows * sizeof(float)) != 0) ++bad;
        run_mode(mode, false, weights.data(), stride, up, n, ap, nt, op, 0, rows);
        for (int t = 0; t < nt; ++t)
            if (std::memcmp(op[t], ref_dn[t].data(), (size_t) rows * sizeof(float)) != 0) ++bad;
    }
    std::printf("  %-9s extremes n=%d rows=%d: %s\n", mode_name(mode), n, rows, bad ? "FAIL" : "ok");
    return bad;
}

int check_dispatch() {
    // Check native_gu_rows and native_down_rows dispatch at both ERNIE-5.5 (2048x2048, SiTU-GLU softcap) and
    // DeepSeek-V4.1-Flash (5120x2304, plain SwiGLU) geometries against ggml's single-token dot, bit for bit.
    int bad = 0;
    const auto* tc = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.f, 0.25f);
    for (auto cfg : {std::pair<int, int>{2048, 2048}, {5120, 2304}}) {
        const int H = cfg.first, FF = cfg.second;
        cpu::NativeFmt f{};
        std::string err;
        if (!cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, H, FF, f, err)) {
            std::printf("native_fmt fail: %s\n", err.c_str());
            return 1;
        }
        if (H == 2048) { f.gate_softcap = 4.f; f.up_softcap = 25.f; }
        std::vector<uint8_t> blob(f.bytes);
        for (size_t i = 0; i < blob.size(); i += 17) {
            blob[i] = (uint8_t) (118 + rng() % 12);
            for (int k = 1; k < 17 && i + k < blob.size(); ++k) blob[i + k] = (uint8_t) rng();
        }
        constexpr int T = 6;
        std::vector<std::vector<uint8_t>> act(T, std::vector<uint8_t>(cpu::kNativeActBytes));
        std::vector<std::vector<uint8_t>> hq(T, std::vector<uint8_t>(cpu::kNativeHBytes));
        const void *ap[T], *hp[T];
        std::vector<float> xv(H), hv(FF);
        for (int t = 0; t < T; ++t) {
            for (float& v : xv) v = nd(rng);
            for (float& v : hv) v = nd(rng);
            cpu::native_quant_act(f, xv.data(), act[t].data());
            cpu::native_quant_h(f, hv.data(), hq[t].data());
            ap[t] = act[t].data();
            hp[t] = hq[t].data();
        }
        constexpr int kCheckRows = 64;
        std::vector<std::vector<float>> ff(T, std::vector<float>(FF)), out(T, std::vector<float>(H));
        float *ffp[T], *outp[T];
        for (int t = 0; t < T; ++t) { ffp[t] = ff[t].data(); outp[t] = out[t].data(); }
        cpu::native_gu_rows(f, blob.data(), ap, T, ffp, 0, kCheckRows);
        cpu::native_down_rows(f, blob.data(), hp, T, outp, 0, kCheckRows);
        const cpu::SwiGlu glu{f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
        size_t diff_gu = 0, diff_dn = 0;
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < kCheckRows; ++r) {
                float g = 0, u = 0, d = 0;
                tc->vec_dot(H, &g, 0, blob.data() + (size_t) r * f.gu_row, 0, ap[t], 0, 1);
                tc->vec_dot(H, &u, 0, blob.data() + f.up_off + (size_t) r * f.gu_row, 0, ap[t], 0, 1);
                const float want_gu = cpu::swiglu(glu, g, u);
                diff_gu += std::memcmp(&ff[t][r], &want_gu, 4) != 0;
                tc->vec_dot(FF, &d, 0, blob.data() + f.down_off + (size_t) r * f.d_row, 0, hp[t], 0, 1);
                diff_dn += std::memcmp(&out[t][r], &d, 4) != 0;
            }
        }
        std::printf("  dispatch (%dx%d, nt=%d): gu_diff=%zu dn_diff=%zu\n", H, FF, T, diff_gu, diff_dn);
        if (diff_gu || diff_dn) ++bad;
    }
    return bad;
}

void run_bench() {
    const int hw = std::max(1, (int) std::thread::hardware_concurrency());
    const int threads = std::min(24, hw);
    std::printf("\nbench (%s, threads=%d):\n", cpu::cpu_name().c_str(), threads);
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.f, 0.25f);
    for (auto cfg : {std::pair<int, int>{2048, 2048}, {5120, 2304}}) {
        const int H = cfg.first, FF = cfg.second;
        cpu::NativeFmt f{};
        std::string err;
        cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, H, FF, f, err);
        const int n_exp = 64;   // ~250-400 MB working set, larger than L3
        std::vector<uint8_t> arena((size_t) n_exp * f.bytes);
        for (size_t i = 0; i < arena.size(); i += 17) arena[i] = 122;
        constexpr int T = 8;
        std::vector<std::vector<uint8_t>> act(T, std::vector<uint8_t>(cpu::kNativeActBytes));
        std::vector<std::vector<uint8_t>> hq(T, std::vector<uint8_t>(cpu::kNativeHBytes));
        const void *ap[T], *hp[T];
        std::vector<float> xv(H), hv(FF);
        for (int t = 0; t < T; ++t) {
            for (float& v : xv) v = nd(rng);
            for (float& v : hv) v = nd(rng);
            cpu::native_quant_act(f, xv.data(), act[t].data());
            cpu::native_quant_h(f, hv.data(), hq[t].data());
            ap[t] = act[t].data();
            hp[t] = hq[t].data();
        }
        const cpu::SwiGlu glu{0.f, 4.f, 25.f, false};
        auto bench_one = [&](const char* label, bool gate, Mode m, int nt, int nthr) {
            const int rows = gate ? FF : H;
            const size_t bytes = gate ? 2 * f.up_off : f.d_row * (size_t) H;
            const int reps = nthr == 1 ? 6 : 4;
            const int cnt = nthr == 1 ? 1 : n_exp;
            std::vector<std::vector<float>> out((size_t) nthr * (size_t) nt, std::vector<float>(rows));
            std::atomic<int> ready{0}, go{0};
            const int per = (rows + nthr - 1) / nthr;
            std::vector<std::thread> th;
            std::vector<double> secs(nthr);
            for (int tid = 0; tid < nthr; ++tid) th.emplace_back([&, tid] {
                const int r0 = tid * per, r1 = std::min(rows, r0 + per);
                float* op[T];
                for (int t = 0; t < nt; ++t) op[t] = out[(size_t) tid * nt + t].data();
                ready.fetch_add(1);
                while (!go.load()) {}
                const auto t0 = std::chrono::steady_clock::now();
                for (int rep = 0; rep < reps; ++rep)
                    for (int e = 0; e < cnt; ++e) {
                        const uint8_t* b = arena.data() + (size_t) e * f.bytes;
                        run_mode(m, gate, gate ? b : b + f.down_off, gate ? f.gu_row : f.d_row, f.up_off,
                                 gate ? H : FF, gate ? ap : hp, nt, op, r0, r1, glu);
                    }
                secs[tid] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            });
            while (ready.load() < nthr) {}
            go.store(1);
            for (auto& x : th) x.join();
            double mx = 0;
            for (double s : secs) mx = std::max(mx, s);
            const double us_per = mx * 1e6 / ((double) cnt * reps);
            const double gbps = (double) bytes * cnt * reps / mx / 1e9;
            std::printf("  %dx%d %-4s nt=%d %2dT %-9s: %7.1f us/expert  %6.2f GB/s\n", H, FF, gate ? "gu" : "down", nt,
                        nthr, label, us_per, gbps);
        };
        for (bool gate : {true, false}) {
            for (int nt : {1, 4, 6}) {
                if constexpr (basalt::platform::kArm64) {
                    bench_one("NEON", gate, Mode::Neon, nt, 1);
                    if (threads > 1) bench_one("NEON", gate, Mode::Neon, nt, threads);
                } else {
                    const bool vnni = cpu::cpu_avxvnni_ok(), avx512 = cpu::cpu_avx512_ok();
                    bench_one("AVX2-base", gate, Mode::Avx2Base, nt, 1);
                    if (vnni) bench_one("AVX2-vnni", gate, Mode::Avx2Vnni, nt, 1);
                    if (vnni) bench_one("... prefetching", gate, Mode::Avx2VnniAhead, nt, 1);
                    if (avx512) bench_one("AVX512", gate, Mode::Avx512, nt, 1);
                    if (threads > 1) {
                        bench_one("AVX2-base", gate, Mode::Avx2Base, nt, threads);
                        if (vnni) bench_one("AVX2-vnni", gate, Mode::Avx2Vnni, nt, threads);
                        if (vnni) bench_one("... prefetching", gate, Mode::Avx2VnniAhead, nt, threads);
                        if (avx512) bench_one("AVX512", gate, Mode::Avx512, nt, threads);
                    }
                }
            }
        }
    }
}

// The down matrix kept by hidden unit (mxfp4_units.hpp): there and back gives the rows again, a product has the row
// kernel's bits whatever share of the hidden values is zero, and a gateless expert's blob with tiles in either layout
// computes and copies as the pack's blob does.
int check_units(int n_out, int n_ff) {
    constexpr size_t kBlock = 17;
    int bad = 0;
    const auto differs = [&](const char* what, int kind, double share, int nt) {
        std::printf("MISMATCH by unit: %s (%d outputs, %d hidden, scales %d, share %g, %d tokens)\n", what, n_out, n_ff, kind, share, nt);
        ++bad;
    };
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, n_out, n_ff, f, err)) {
        std::printf("native_fmt: %s\n", err.c_str());
        return 1;
    }
    cpu::native_fmt_gateless(f, 16.f);
    const bool in_blobs = cpu::native_units_fit(f);   // (not where another row kernel runs, nor for uneven parts)
    if (!cpu::mxfp4_units_fits(n_ff, n_out) || in_blobs != (!cpu::cpu_avx512_ok() && n_out % cpu::kMxfp4UnitPart == 0)) {
        std::printf("FAIL: which layouts fit %d outputs of %d hidden values\n", n_out, n_ff);
        return 1;
    }
    const size_t row = (size_t) n_ff / 32 * kBlock, bytes = (size_t) n_out * row;
    std::mt19937 rng((uint32_t) (n_out * 31 + n_ff));
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::vector<uint8_t> blob(f.bytes), units(bytes), back(bytes), whole(f.bytes), tmp(cpu::mxfp4_tile_bytes(n_ff));
    const int blocks = n_ff / 32, tiles = cpu::mxfp4_unit_tiles(n_out);
    for (int kind = 0; kind < 3; ++kind) {   // ordinary scales, the smallest ones, any
        for (size_t i = 0; i < f.bytes; ++i) {
            blob[i] = (uint8_t) rng();
            if (i % kBlock == 0) blob[i] = kind == 0 ? (uint8_t) (110 + rng() % 30) : kind == 1 ? (uint8_t) (rng() % 4) : (uint8_t) (rng() % 200);
        }
        const uint8_t* rows = blob.data() + f.down_off;
        for (int b = 0; b < blocks; b += 5) cpu::mxfp4_rows_to_units(rows, units.data(), n_ff, n_out, b, std::min(b + 5, blocks));
        cpu::mxfp4_units_to_rows(units.data(), back.data(), n_ff, n_out, 0, blocks);
        if (std::memcmp(rows, back.data(), bytes) != 0) differs("there and back", kind, 0, 0);

        // a blob's tiles in their places: one told to stop stays as it was, one turned there and back leaves the pack's blob
        std::vector<uint8_t> mixed = blob;
        uint8_t* down = mixed.data() + f.down_off;
        const std::atomic<bool> stop{true};
        for (int t = 0; t < tiles; ++t) {
            if (cpu::mxfp4_turn_tile(down, n_ff, n_out, t, true, tmp.data(), &stop) || mixed != blob) differs("a stopped tile", kind, 0, 0);
            if (!cpu::mxfp4_turn_tile(down, n_ff, n_out, t, true, tmp.data())) differs("a tile that did not turn", kind, 0, 0);
            cpu::native_blob_rows(f, mixed.data(), 1u << t, whole.data());
            if (whole != blob) differs("a blob with a tile by unit", kind, 0, 0);
            cpu::mxfp4_turn_tile(down, n_ff, n_out, t, false, tmp.data());
            if (mixed != blob) differs("a tile turned back", kind, 0, 0);
        }
        uint32_t mask = 0;   // every other tile by unit
        for (int t = 0; t < tiles; t += 2)
            if (cpu::mxfp4_turn_tile(down, n_ff, n_out, t, true, tmp.data())) mask |= 1u << t;
        cpu::native_blob_rows(f, mixed.data(), mask, whole.data());
        if (whole != blob) differs("a blob of both layouts", kind, 0, 0);

        for (const double share : {0.0, 0.02, 0.15, 0.5, 1.0})
            for (const int nt : {1, 2, 3, 8}) {
                std::vector<std::vector<uint8_t>> q((size_t) nt, std::vector<uint8_t>(f.h_bytes + 64));
                std::vector<const void*> act;
                std::vector<float> h((size_t) n_ff);
                for (auto& t : q) {
                    for (float& v : h) {
                        const float x = 0.2f + u(rng);
                        v = u(rng) < share ? x * x : 0.f;
                    }
                    cpu::native_quant_h(f, h.data(), t.data());
                    act.push_back(t.data());
                }
                std::vector<std::vector<float>> want((size_t) nt, std::vector<float>((size_t) n_out, -1.25e30f)), got(want), portable(want), of_blob(want);
                std::vector<float*> w, g, p, b;
                for (size_t t = 0; t < (size_t) nt; ++t) {
                    w.push_back(want[t].data());
                    g.push_back(got[t].data());
                    p.push_back(portable[t].data());
                    b.push_back(of_blob[t].data());
                }
                cpu::mxfp4_256_down_rows(rows, row, n_ff, act.data(), nt, w.data(), 0, n_out);
                for (int r = 0; r < n_out; r += 64) cpu::mxfp4_units_down(units.data(), n_ff, n_out, act.data(), nt, g.data(), r, r + 64);
                cpu::mxfp4_units_down_scalar(units.data(), n_ff, n_out, act.data(), nt, p.data(), 0, n_out);
                if (in_blobs)
                    for (int r = 0; r < n_out; r += 128) cpu::native_down_units(f, mixed.data(), mask, act.data(), nt, b.data(), r, r + 128);
                const size_t len = (size_t) n_out * sizeof(float);
                for (size_t t = 0; t < (size_t) nt; ++t) {
                    if (std::memcmp(w[t], g[t], len) != 0) differs("the product", kind, share, nt);
                    if (std::memcmp(w[t], p[t], len) != 0) differs("the portable product", kind, share, nt);
                    if (in_blobs && std::memcmp(w[t], b[t], len) != 0) differs("the product of a blob of both layouts", kind, share, nt);
                }
            }
    }
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--bench") bench = true;
    std::vector<Mode> modes;
    if constexpr (basalt::platform::kArm64) {
        if (!cpu::cpu_neon_ok()) {
            std::printf("mxfp4_cpu_rows_test SKIPPED: this CPU lacks Arm64 NEON dotprod\n");
            return 77;
        }
        modes.push_back(Mode::Neon);
    } else {
        if (!cpu::cpu_avx2_ok()) {
            std::printf("mxfp4_cpu_rows_test SKIPPED: this CPU lacks AVX2\n");
            return 77;
        }
        modes = {Mode::Avx2Base, Mode::Avx2Disp, Mode::Avx2BaseAhead};
        if (cpu::cpu_avxvnni_ok()) modes.push_back(Mode::Avx2Vnni), modes.push_back(Mode::Avx2VnniAhead);
        if (cpu::cpu_avx512_ok()) modes.push_back(Mode::Avx512);
    }

    int bad = 0;
    for (Mode m : modes) {
        bad += check(256, 33, true, false, m);
        bad += check(256, 33, false, false, m);
        bad += check(256, 33, true, true, m);
        bad += check(256, 33, false, true, m);
        bad += check(256, 33, true, false, m, cpu::SwiGlu{7.f, 0.f, 0.f, false});
        bad += check(256, 33, true, false, m, cpu::SwiGlu{0.f, 4.f, 25.f, false});
        bad += check(256, 33, true, false, m, cpu::SwiGlu{0.f, 0.f, 0.f, true});
        bad += check(2048, 37, true, false, m, cpu::SwiGlu{0.f, 4.f, 25.f, false});
        bad += check(2304, 37, false, false, m);
        if (m == Mode::Neon) {   // odd block counts (nb = 1, 3, 5) exercise the 1..3 block tail loop
            bad += check(32, 17, false, false, m);
            bad += check(96, 17, true, false, m);
            bad += check(160, 17, false, true, m);
        }
        bad += check_extremes(m);
    }
    if constexpr (!basalt::platform::kArm64) {
        if (cpu::mxfp4_256_fits(0, 64) || cpu::mxfp4_256_fits(64, 0) || cpu::mxfp4_256_fits(-64, 64) ||
            !cpu::mxfp4_256_fits(64, 64))
            ++bad;
        for (const auto [n_out, n_ff] : {std::pair<int, int>{64, 128}, {128, 64}, {320, 192}, {640, 1024}, {768, 4096}})
            bad += check_units(n_out, n_ff);
    }
    for (Mode m : modes) {
        if (m == Mode::Avx512) continue;
        run_mode(m, true, nullptr, 0, 0, 256, nullptr, 0, nullptr, 0, 1);
        run_mode(m, false, nullptr, 0, 0, 256, nullptr, 0, nullptr, 0, 1);
        run_mode(m, true, nullptr, 0, 0, 256, nullptr, 4, nullptr, 3, 3);
        run_mode(m, false, nullptr, 0, 0, 256, nullptr, 4, nullptr, 5, 2);
    }
    if constexpr (basalt::platform::kArm64) {
        cpu::mxfp4_neon_gu_rows(nullptr, 0, 0, 256, cpu::SwiGlu{}, nullptr, 0, nullptr, 0, 1);
        cpu::mxfp4_neon_down_rows(nullptr, 0, 256, nullptr, 0, nullptr, 0, 1);
    } else if (cpu::cpu_avx512_ok()) {
        cpu::mxfp4_512_gu_rows(nullptr, 0, 0, 256, cpu::SwiGlu{}, nullptr, 0, nullptr, 0, 1);
        cpu::mxfp4_512_down_rows(nullptr, 0, 256, nullptr, 0, nullptr, 0, 1);
    }
    bad += check_dispatch();
    std::printf("mxfp4_cpu_rows_test: %s\n", bad ? "FAIL" : "PASS");
    if (bench) run_bench();
    return bad ? 1 : 0;
}
