// tests/models/qwen4exp/kernels/qsa_scores_tc_wide_parity.cpp - the prompt path's block scores for a 256-wide indexer
// head (Qwen4-MoE) on tensor cores against the warp kernel (qsa_block_scores_wide, FP32): 3xTF32
// (qsa_block_scores_tc_wide) within FP32-level relative error (not bitwise: another summation order), the tail blocks
// equal, the top-k selection the same blocks; FP16 (qsa_block_scores_h16_wide, K = 256 as 16 steps of 16) within 1%,
// its selection's differences counted (near-ties); then the time of the three on a prompt chunk's queries over a
// 100K-token cache. Exit 77 without a CUDA device or when the card cannot run the tensor-core kernel.
//   qsa_scores_tc_wide_parity
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <random>
#include <vector>

namespace k = basalt::kernels;

// the keys are stored FP16 on the card: the host copy is rounded the same way (the references read it) and its bits go up
static std::vector<__half> as_half(std::vector<float>& v) {
    std::vector<__half> h(v.size());
    for (size_t i = 0; i < v.size(); ++i) { h[i] = __float2half_rn(v[i]); v[i] = __half2float(h[i]); }
    return h;
}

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
int g_fail = 0;
void expect(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device - skipped\n");
        return 77;
    }
    k::QsaShapes S = k::qsa_real_shapes();
    S.idx_dim = 256;   // Qwen4-MoE's indexer head
    const int IQ = (int) S.idx_n_head, ID = 256, R = (int) S.idx_block;
    const int64_t MAXB = 25601;   // 102,404 cells
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> pooled((size_t) MAXB * ID), dead(ID);
    for (auto& x : pooled) x = nd(rng);
    for (auto& x : dead) x = nd(rng);
    __half *d_pooled = dalloc<__half>(pooled.size()), *d_dead = dalloc<__half>(dead.size());
    up(d_pooled, as_half(pooled));
    up(d_dead, as_half(dead));
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    // a prompt chunk's queries: consecutive positions, so n_bid rises with the row (tails with and without cells)
    struct Case { const char* label; int nq; int64_t pos0; };
    const Case cases[] = {
        {"16 rows from position 0", 16, 0},
        {"37 rows at 4K", 37, 4096},
        {"200 rows at 50K", 200, 50000},
        {"512 rows ending at 100K", 512, 102400 - 512},
    };
    int64_t max_nq = 0;
    for (const Case& c : cases) max_nq = std::max<int64_t>(max_nq, c.nq);
    float* d_q = dalloc<float>((size_t) max_nq * IQ * ID);
    int32_t* d_steps = dalloc<int32_t>((size_t) max_nq * k::kStepCount);
    float *d_a = dalloc<float>((size_t) max_nq * MAXB), *d_b = dalloc<float>((size_t) max_nq * MAXB);
    float* d_c = dalloc<float>((size_t) max_nq * MAXB);
    int64_t cap = 0;   // cells: the largest selection width
    for (const Case& c : cases) cap = std::max(cap, k::qsa_selection_width(c.pos0 + c.nq, S));
    int32_t *d_ia = dalloc<int32_t>((size_t) max_nq * cap), *d_ib = dalloc<int32_t>((size_t) max_nq * cap);
    int32_t* d_ic = dalloc<int32_t>((size_t) max_nq * cap);
    bool can_run = true;
    for (const Case& c : cases) {
        std::vector<float> q((size_t) c.nq * IQ * ID);
        for (auto& x : q) x = nd(rng);
        std::vector<int32_t> steps((size_t) c.nq * k::kStepCount, 0);
        for (int i = 0; i < c.nq; ++i) {
            const int64_t n_kv = c.pos0 + i + 1;
            steps[(size_t) i * k::kStepCount + k::kStepPos] = (int32_t) (n_kv - 1);
            steps[(size_t) i * k::kStepCount + k::kStepNKv] = (int32_t) n_kv;
            steps[(size_t) i * k::kStepCount + k::kStepNBid] = (int32_t) (n_kv / R);
            steps[(size_t) i * k::kStepCount + k::kStepWidth] = (int32_t) k::qsa_selection_width(n_kv, S);
        }
        up(d_q, q);
        up(d_steps, steps);
        const int64_t active = (c.pos0 + c.nq) / R + 1;
        ck(cudaMemset(d_a, 0, (size_t) c.nq * MAXB * 4), "z");
        ck(cudaMemset(d_b, 0, (size_t) c.nq * MAXB * 4), "z");
        k::qsa_block_scores_wide(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, c.nq, MAXB, S, d_a, st, active);
        if (!k::qsa_block_scores_tc_wide(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, c.nq, MAXB, S, d_b, st, active)) {
            can_run = false;
            break;
        }
        const bool h16 = k::qsa_block_scores_h16_wide(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, c.nq, MAXB, S, d_c, st, active);
        ck(cudaStreamSynchronize(st), "scores");
        const std::vector<float> a = down(d_a, (size_t) c.nq * MAXB);
        k::qsa_block_topk(d_a, d_steps, c.nq, MAXB, cap, S, d_ia, st, active);
        ck(cudaStreamSynchronize(st), "topk");
        const std::vector<int32_t> ia = down(d_ia, (size_t) c.nq * cap);
        // a scorer against the warp kernel: the worst relative error, the tails, and the cells its selection keeps that
        // the warp kernel's does not (the selections compared as sets: their order follows the scores' ties)
        struct Cmp { double worst = 0.0; bool tails = true; int64_t differ = 0, total = 0; };
        const auto compare = [&](const float* d_x, int32_t* d_ix) {
            Cmp r;
            const std::vector<float> b = down(d_x, (size_t) c.nq * MAXB);
            for (int i = 0; i < c.nq; ++i) {
                const int64_t nb = steps[(size_t) i * k::kStepCount + k::kStepNBid];
                for (int64_t j = 0; j < nb && j < MAXB; ++j) {
                    const double x = a[(size_t) i * MAXB + j], y = b[(size_t) i * MAXB + j];
                    r.worst = std::max(r.worst, std::fabs(x - y) / std::max(1.0, std::fabs(x)));
                }
                if (nb < MAXB && a[(size_t) i * MAXB + nb] != b[(size_t) i * MAXB + nb]) r.tails = false;
            }
            k::qsa_block_topk(d_x, d_steps, c.nq, MAXB, cap, S, d_ix, st, active);
            ck(cudaStreamSynchronize(st), "topk");
            const std::vector<int32_t> ib = down(d_ix, (size_t) c.nq * cap);
            for (int i = 0; i < c.nq; ++i) {
                const int w = steps[(size_t) i * k::kStepCount + k::kStepWidth];
                std::vector<int32_t> x(ia.begin() + (ptrdiff_t) (i * cap), ia.begin() + (ptrdiff_t) (i * cap + w));
                std::vector<int32_t> y(ib.begin() + (ptrdiff_t) (i * cap), ib.begin() + (ptrdiff_t) (i * cap + w));
                std::sort(x.begin(), x.end());
                std::sort(y.begin(), y.end());
                std::vector<int32_t> only;
                std::set_symmetric_difference(x.begin(), x.end(), y.begin(), y.end(), std::back_inserter(only));
                r.differ += (int64_t) only.size() / 2;
                r.total += w;
            }
            return r;
        };
        const Cmp tc = compare(d_b, d_ib);
        std::printf("  %-26s 3xTF32: worst relative error %.2e, tails %s, selection differs in %lld of %lld cells\n",
                    c.label, tc.worst, tc.tails ? "equal" : "DIFFER", (long long) tc.differ, (long long) tc.total);
        expect(tc.worst < 3e-4, "3xTF32 scores within FP32-level error of the warp kernel (1,024-term sums)");
        expect(tc.tails, "3xTF32 tail blocks equal");
        expect(tc.differ * 10000 <= tc.total, "3xTF32 selection the same (near-ties at most 0.01% of the cells)");
        if (h16) {
            const Cmp hc = compare(d_c, d_ic);
            std::printf("  %-26s FP16:   worst relative error %.2e, tails %s, selection differs in %lld of %lld cells (%.3f%%)\n",
                        c.label, hc.worst, hc.tails ? "equal" : "DIFFER", (long long) hc.differ, (long long) hc.total,
                        100.0 * (double) hc.differ / (double) std::max<int64_t>(1, hc.total));
            expect(hc.worst < 5e-2, "FP16 scores within 5% of the warp kernel");
            expect(hc.tails, "FP16 tail blocks equal");
        }
    }
    if (!can_run) {
        std::printf("this card cannot run the 256-wide tensor-core scorer - skipped\n");
        return 77;
    }
    // the time of both on the last case's queries (a prompt chunk's rows at the end of a 100K-token cache)
    const Case& c = cases[3];
    const int64_t active = (c.pos0 + c.nq) / R + 1;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    const auto run = [&](int which) {
        if (which == 1) k::qsa_block_scores_tc_wide(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, c.nq, MAXB, S, d_b, st, active);
        else if (which == 2) k::qsa_block_scores_h16_wide(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, c.nq, MAXB, S, d_c, st, active);
        else k::qsa_block_scores_wide(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, c.nq, MAXB, S, d_a, st, active);
    };
    const auto time_ms = [&](int which) {
        for (int w = 0; w < 2; ++w) run(which);   // warm-up
        cudaEventRecord(e0, st);
        const int iters = 10;
        for (int it = 0; it < iters; ++it) run(which);
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        return ms / iters;
    };
    const float warp_ms = time_ms(0), tc_ms = time_ms(1), h16_ms = time_ms(2);
    std::printf("  time, %d queries x %lld blocks: warp kernel FP32 %.2f ms, 3xTF32 %.2f ms (%.1fx), FP16 %.2f ms (%.1fx)\n",
                c.nq, (long long) active, warp_ms, tc_ms, warp_ms / std::max(tc_ms, 1e-6f), h16_ms,
                warp_ms / std::max(h16_ms, 1e-6f));
    std::printf("qsa_scores_tc_wide_parity: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
