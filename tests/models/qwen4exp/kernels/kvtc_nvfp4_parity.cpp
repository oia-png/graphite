// tests/models/qwen4exp/kernels/kvtc_nvfp4_parity.cpp - the KVTC codec's NVFP4 pages (kernels/kvtc.hpp) against the
// engine's NVFP4 writer and reader (kv_q4.hpp with fp4), at the real QSA geometry (2 KV heads of 256, 4-cell pages):
//   1. writer: rows written by kvtc_scatter equal, byte for byte, the pages fwht256 + kv_append_q4 (fp4) write;
//   2. reader: kvtc_gather's rows (fp32, Hadamard undone) against kv_gather_q4_step's fp16 rows turned back on the host
//      in double: within the fp16 rounding of the reader;
//   3. keys: kvtc_scatter with RoPE at the block's positions, then kvtc_gather with RoPE removed: within the code's error;
//   4. round trip: pages -> gather -> PCA (an identity basis, 14 bits a component) -> pack -> unpack -> scatter into other
//      pages: the decoded rows' error against the original rows, beside one NVFP4 code's (writing NVFP4 again from its
//      own decoded values rounds a second time).
//   kvtc_nvfp4_parity
#include "basalt/kernels/kvtc.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
template <typename T> void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}

// the orthonormal Hadamard of 256 values in double
void fwht_host(double* x) {
    for (int h = 1; h < 256; h <<= 1)
        for (int i = 0; i < 256; ++i)
            if ((i & h) == 0) {
                const double a = x[i], b = x[i + h];
                x[i] = a + b;
                x[i + h] = a - b;
            }
    for (int i = 0; i < 256; ++i) x[i] /= 16.0;
}

constexpr int NKV = 2, HD = 256, CELLS = 4, PAGE = NKV * CELLS * 144;
constexpr int NB = 96, T = NB * CELLS;   // blocks, cells
int g_fail = 0;

void report(const char* label, bool ok, const char* fmt, double a, double b) {
    g_fail += !ok;
    std::printf("%-44s ", label);
    std::printf(fmt, a, b);
    std::printf("  %s\n", ok ? "ok" : "FAIL");
}
}  // namespace

int main() {
    const k::QsaShapes s = k::qsa_real_shapes();
    std::mt19937 rng(5);
    std::student_t_distribution<float> td(4.0f);   // heavy tails, as K/V rows have
    // rows [T][NKV][HD] before the Hadamard; a few loud channels
    std::vector<float> K((size_t) T * NKV * HD), V(K.size());
    for (size_t i = 0; i < K.size(); ++i) {
        const float loud = (i % HD) % 37 == 0 ? 6.0f : 1.0f;
        K[i] = td(rng) * loud;
        V[i] = td(rng) * 0.5f;
    }
    float *d_K = dalloc<float>(K.size()), *d_V = dalloc<float>(V.size());
    float *d_Kr = dalloc<float>(K.size()), *d_Vr = dalloc<float>(V.size());
    up(d_K, K);
    up(d_V, V);
    std::vector<int32_t> table((size_t) NB), blocks((size_t) NB), phys((size_t) NB);
    for (int b = 0; b < NB; ++b) table[(size_t) b] = blocks[(size_t) b] = phys[(size_t) b] = b;
    int32_t *d_table = dalloc<int32_t>(NB), *d_blocks = dalloc<int32_t>(NB), *d_phys = dalloc<int32_t>(NB);
    up(d_table, table);
    up(d_blocks, blocks);
    up(d_phys, phys);
    const size_t pool = (size_t) NB * PAGE;
    uint8_t *kA = dalloc<uint8_t>(pool), *vA = dalloc<uint8_t>(pool), *kB = dalloc<uint8_t>(pool), *vB = dalloc<uint8_t>(pool);
    // RoPE tables [pos][32] at the artifact's base
    std::vector<float> cs((size_t) T * 32), sn((size_t) T * 32);
    for (int p = 0; p < T; ++p)
        for (int i = 0; i < 32; ++i) {
            const double ang = (double) p * std::pow(1e7, -2.0 * i / 64.0);
            cs[(size_t) p * 32 + i] = (float) std::cos(ang);
            sn[(size_t) p * 32 + i] = (float) std::sin(ang);
        }
    float *d_cos = dalloc<float>(cs.size()), *d_sin = dalloc<float>(sn.size());
    up(d_cos, cs);
    up(d_sin, sn);
    const auto pools = [](uint8_t* base) {
        k::KvtcPools p;
        p.base[0] = base;
        p.mul[0] = 1;
        p.layers = 1;
        return p;
    };

    // 1. writer: the engine's (Hadamard on the card, then the NVFP4 append) against kvtc_scatter of the same rows
    k::fwht256_cuda(d_K, d_Kr, (int64_t) T * NKV, nullptr);
    k::fwht256_cuda(d_V, d_Vr, (int64_t) T * NKV, nullptr);
    k::kv_append_q4(kA, vA, d_table, 0, T, d_Kr, d_Vr, s, nullptr, nullptr, nullptr, true);
    k::kvtc_scatter(pools(kB), 0, d_blocks, d_phys, NB, false, d_cos, d_sin, d_K, nullptr);
    k::kvtc_scatter(pools(vB), 0, d_blocks, d_phys, NB, false, d_cos, d_sin, d_V, nullptr);
    ck(cudaDeviceSynchronize(), "writer");
    {
        const auto a = down(kA, pool), b = down(kB, pool), c = down(vA, pool), d = down(vB, pool);
        int64_t diff = 0;
        for (size_t i = 0; i < pool; ++i) diff += (a[i] != b[i]) + (c[i] != d[i]);
        report("1. writer: kvtc_scatter vs kv_append_q4 fp4", diff == 0, "%.0f bytes differ of %.0f", (double) diff,
               (double) (2 * pool));
    }

    // 2. reader: kvtc_gather (no RoPE, no mean) of the engine's pages against kv_gather_q4_step turned back on the host
    float* d_X = dalloc<float>((size_t) T * NKV * HD);
    std::vector<int32_t> ids((size_t) T), step((size_t) k::kStepCount, 0);
    for (int i = 0; i < T; ++i) ids[(size_t) i] = i;
    step[k::kStepWidth] = T;
    int32_t *d_ids = dalloc<int32_t>(T), *d_step = dalloc<int32_t>(k::kStepCount);
    up(d_ids, ids);
    up(d_step, step);
    uint16_t *ks = dalloc<uint16_t>((size_t) T * NKV * HD), *vs = dalloc<uint16_t>((size_t) T * NKV * HD);
    k::kv_gather_q4_step(kA, vA, d_table, d_ids, d_step, T, s, ks, vs, nullptr, true);
    for (int t = 0; t < 2; ++t) {
        k::kvtc_gather(pools(t == 0 ? kA : vA), d_blocks, d_phys, NB, false, d_cos, d_sin, nullptr, d_X, nullptr);
        ck(cudaDeviceSynchronize(), "reader");
        const auto X = down(d_X, (size_t) T * NKV * HD);
        const auto R = down(t == 0 ? ks : vs, (size_t) T * NKV * HD);
        double max_abs = 0, max_ref = 0;
        std::vector<double> row(HD);
        for (int r = 0; r < T * NKV; ++r) {
            for (int i = 0; i < HD; ++i) {
                __half_raw hr;
                hr.x = R[(size_t) r * HD + i];
                row[(size_t) i] = (double) __half2float(__half(hr));
            }
            fwht_host(row.data());
            for (int i = 0; i < HD; ++i) {
                max_abs = std::max(max_abs, std::fabs(row[(size_t) i] - X[(size_t) r * HD + i]));
                max_ref = std::max(max_ref, std::fabs(row[(size_t) i]));
            }
        }
        // the reader rounds every value to fp16 once: at most 2^-11 of the largest |value| a row adds up to, turned
        report(t == 0 ? "2. reader K: kvtc_gather vs kv_gather_q4 fp4" : "2. reader V: kvtc_gather vs kv_gather_q4 fp4",
               max_abs <= max_ref * 4e-3, "max |diff| %.3g (max |value| %.3g)", max_abs, max_ref);
    }

    // 3. keys: RoPE on at the scatter, off at the gather
    k::kvtc_scatter(pools(kB), 0, d_blocks, d_phys, NB, true, d_cos, d_sin, d_K, nullptr);
    k::kvtc_gather(pools(kB), d_blocks, d_phys, NB, true, d_cos, d_sin, nullptr, d_X, nullptr);
    k::kvtc_gather(pools(kA), d_blocks, d_phys, NB, false, d_cos, d_sin, nullptr, d_Kr, nullptr);   // the unrotated code
    ck(cudaDeviceSynchronize(), "keys");
    {
        const auto X = down(d_X, K.size()), Q = down(d_Kr, K.size());
        double err = 0, ref = 0, q_err = 0;
        for (size_t i = 0; i < K.size(); ++i) {
            err += (X[i] - K[i]) * (double) (X[i] - K[i]);
            q_err += (Q[i] - K[i]) * (double) (Q[i] - K[i]);
            ref += K[i] * (double) K[i];
        }
        // the rotated keys' code error is the plain keys' within a margin (RoPE turns the rows before the code)
        report("3. keys: RoPE on, code, RoPE off (rel. RMS)", std::sqrt(err / ref) < 1.25 * std::sqrt(q_err / ref) + 1e-3,
               "%.4f (plain code %.4f)", std::sqrt(err / ref), std::sqrt(q_err / ref));
    }

    // 4. round trip through an identity basis at 14 bits a component (fine enough to land on the same codes)
    {
        const int dims = NKV * HD;
        std::vector<uint16_t> basis((size_t) dims * dims, 0);
        for (int i = 0; i < dims; ++i) basis[(size_t) i * dims + i] = 0x3c00;   // 1.0
        constexpr int BITS = 14;
        std::vector<uint8_t> bits((size_t) dims, BITS);
        std::vector<float> lo((size_t) dims), step_q((size_t) dims), mean((size_t) dims, 0.0f);
        uint16_t* d_basis = dalloc<uint16_t>(basis.size());
        uint8_t* d_bits = dalloc<uint8_t>(bits.size());
        float *d_lo = dalloc<float>(lo.size()), *d_st = dalloc<float>(lo.size()), *d_mean = dalloc<float>(mean.size());
        up(d_basis, basis);
        up(d_bits, bits);
        up(d_mean, mean);
        float *Yk = dalloc<float>((size_t) T * dims), *Yv = dalloc<float>((size_t) T * dims);
        float *Xk = dalloc<float>((size_t) T * dims), *Xv = dalloc<float>((size_t) T * dims);
        const int64_t rec = (int64_t) dims * 2 * BITS * CELLS / 8;
        uint8_t* d_rec = dalloc<uint8_t>((size_t) NB * rec);
        // the ranges from the decoded rows themselves
        k::kvtc_gather(pools(kA), d_blocks, d_phys, NB, false, d_cos, d_sin, d_mean, Xk, nullptr);
        k::kvtc_gather(pools(vA), d_blocks, d_phys, NB, false, d_cos, d_sin, d_mean, Xv, nullptr);
        ck(cudaDeviceSynchronize(), "gather");
        const auto hk = down(Xk, (size_t) T * dims), hv = down(Xv, (size_t) T * dims);
        float amax = 0;
        for (float x : hk) amax = std::max(amax, std::fabs(x));
        for (float x : hv) amax = std::max(amax, std::fabs(x));
        for (int i = 0; i < dims; ++i) {
            lo[(size_t) i] = -amax;
            step_q[(size_t) i] = 2 * amax / (float) (1 << BITS);
        }
        up(d_lo, lo);
        up(d_st, step_q);
        k::KvtcQuant q;
        q.bits = d_bits;
        q.lo = d_lo;
        q.step = d_st;
        q.kept = dims;
        q.payload_bits = dims * BITS;
        // the reader's form (kvtc_unpack reads it): K's symbols first, then V's
        k::KvtcQuant qv = q;
        std::vector<uint2> gk, gv;
        std::vector<float2> lk, lv;
        k::kvtc_reading_groups(bits.data(), lo.data(), step_q.data(), dims, 0u, gk, lk);
        k::kvtc_reading_groups(bits.data(), lo.data(), step_q.data(), dims, (uint32_t) (dims * BITS), gv, lv);
        uint2 *d_gk = dalloc<uint2>(gk.size()), *d_gv = dalloc<uint2>(gv.size());
        float2 *d_lk = dalloc<float2>(lk.size()), *d_lv = dalloc<float2>(lv.size());
        up(d_gk, gk);
        up(d_gv, gv);
        up(d_lk, lk);
        up(d_lv, lv);
        q.grp = d_gk;
        q.ls = d_lk;
        qv.grp = d_gv;
        qv.ls = d_lv;
        k::kvtc_gemm_nt(Xk, d_basis, Yk, T, dims, dims, nullptr);
        k::kvtc_gemm_nt(Xv, d_basis, Yv, T, dims, dims, nullptr);
        k::kvtc_pack(Yk, Yv, q, qv, NB, rec, d_rec, nullptr);
        ck(cudaMemset(Yk, 0, (size_t) T * dims * 4), "z");
        ck(cudaMemset(Yv, 0, (size_t) T * dims * 4), "z");
        k::kvtc_unpack(d_rec, q, qv, NB, rec, Yk, Yv, nullptr);
        k::kvtc_gemm_nn(Yk, d_basis, dims, 0, d_mean, Xk, T, dims, dims, nullptr);
        k::kvtc_gemm_nn(Yv, d_basis, dims, 0, d_mean, Xv, T, dims, dims, nullptr);
        ck(cudaMemset(kB, 0, pool), "z");
        ck(cudaMemset(vB, 0, pool), "z");
        k::kvtc_scatter(pools(kB), 0, d_blocks, d_phys, NB, false, d_cos, d_sin, Xk, nullptr);
        k::kvtc_scatter(pools(vB), 0, d_blocks, d_phys, NB, false, d_cos, d_sin, Xv, nullptr);
        ck(cudaDeviceSynchronize(), "round trip");
        // NVFP4 written again from its own decoded values is not the same code (the scale follows the group's decoded
        // largest value, often below the first amax): the round trip adds a second rounding, measured here
        const auto a = down(kA, pool), b = down(kB, pool), c = down(vA, pool), d = down(vB, pool);
        int64_t same = 0, slots = 0;
        for (size_t i = 0; i < pool; i += 18) {
            same += std::memcmp(&a[i], &b[i], 18) == 0;
            same += std::memcmp(&c[i], &d[i], 18) == 0;
            slots += 2;
        }
        double err[2] = {0, 0}, once[2] = {0, 0}, ref[2] = {0, 0};
        for (int t = 0; t < 2; ++t) {
            const std::vector<float>& orig = t == 0 ? K : V;
            const std::vector<float>& first = t == 0 ? hk : hv;
            k::kvtc_gather(pools(t == 0 ? kB : vB), d_blocks, d_phys, NB, false, d_cos, d_sin, nullptr, d_X, nullptr);
            ck(cudaDeviceSynchronize(), "decode");
            const auto X = down(d_X, orig.size());
            for (size_t i = 0; i < orig.size(); ++i) {
                err[t] += (X[i] - orig[i]) * (double) (X[i] - orig[i]);
                once[t] += (first[i] - orig[i]) * (double) (first[i] - orig[i]);
                ref[t] += orig[i] * (double) orig[i];
            }
        }
        for (int t = 0; t < 2; ++t) {
            const double e = std::sqrt(err[t] / ref[t]), o = std::sqrt(once[t] / ref[t]);
            report(t == 0 ? "4. round trip K (14-bit identity basis)" : "4. round trip V (14-bit identity basis)",
                   e < 1.6 * o, "rel. RMS %.4f (one NVFP4 code %.4f)", e, o);
        }
        std::printf("   %.4f of %lld slots came back byte for byte\n", (double) same / (double) slots, (long long) slots);
    }
    std::printf("%s\n", g_fail == 0 ? "ALL OK" : "FAILURES");
    return g_fail == 0 ? 0 : 1;
}
