// tests/kernels/kvtc_gemm_parity.cpp - the KVTC decode's GEMM on tensor cores (kernels/kvtc.hpp kvtc_gemm_nn: the
// coefficients rounded to fp16, fp32 sums) against the fp32 GEMM (kvtc_gemm_nn_f32) and fp64 on the CPU, at the real
// shapes: a batch of 256 blocks (1,024 positions) of 2,620 coefficients onto one layer's 512 columns of a 5,120-wide
// basis, plus odd sizes for the edges. Bound: |C_tc - C_ref| <= 2^-11 * sum_k |A B| + 1e-6 for every output (the
// coefficients' fp16 rounding; the basis is fp16 in both). Timing of 2,048 blocks (a row group of the prompt path).
//   kvtc_gemm_parity
#include "basalt/kernels/kvtc.hpp"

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
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

float half_to_float(uint16_t h) {
    __half x;
    std::memcpy(&x, &h, 2);
    return __half2float(x);
}

// one shape: worst |tc - ref| / (sum |a b|) against the bound, tc against fp32 and fp32 against fp64
bool run(int64_t M, int64_t K, int64_t ldb, int64_t col0, int64_t N, uint32_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<float> A((size_t) (M * K)), mean((size_t) ldb);
    std::vector<uint16_t> B((size_t) (K * ldb));
    for (int64_t i = 0; i < M * K; ++i) A[(size_t) i] = g(rng) * (i % 7 == 0 ? 4.0f : 1.0f);   // levels of a few widths
    for (auto& b : B) {
        const __half h = __float2half_rn(g(rng) * 0.02f);
        std::memcpy(&b, &h, 2);
    }
    for (auto& m : mean) m = g(rng) * 0.1f;
    float *dA = nullptr, *dm = nullptr, *dC = nullptr, *dR = nullptr;
    uint16_t* dB = nullptr;
    ck(cudaMalloc(&dA, A.size() * 4), "malloc");
    ck(cudaMalloc(&dB, B.size() * 2), "malloc");
    ck(cudaMalloc(&dm, mean.size() * 4), "malloc");
    ck(cudaMalloc(&dC, (size_t) (M * N) * 4), "malloc");
    ck(cudaMalloc(&dR, (size_t) (M * N) * 4), "malloc");
    ck(cudaMemcpy(dA, A.data(), A.size() * 4, cudaMemcpyHostToDevice), "up");
    ck(cudaMemcpy(dB, B.data(), B.size() * 2, cudaMemcpyHostToDevice), "up");
    ck(cudaMemcpy(dm, mean.data(), mean.size() * 4, cudaMemcpyHostToDevice), "up");
    k::kvtc_gemm_nn(dA, dB, ldb, col0, dm, dC, M, N, K, nullptr);
    k::kvtc_gemm_nn_f32(dA, dB, ldb, col0, dm, dR, M, N, K, nullptr);
    ck(cudaDeviceSynchronize(), "gemm");
    std::vector<float> C((size_t) (M * N)), R((size_t) (M * N));
    ck(cudaMemcpy(C.data(), dC, C.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(R.data(), dR, R.size() * 4, cudaMemcpyDeviceToHost), "down");
    double worst_tc = 0, worst_f32 = 0;
    int64_t over = 0;
    // every output of up to 64 rows (all rows of a small shape), against fp64
    const int64_t step = M > 64 ? M / 64 : 1;
    for (int64_t m = 0; m < M; m += step)
        for (int64_t n = 0; n < N; ++n) {
            double ref = mean[(size_t) (col0 + n)], mag = 0;
            for (int64_t kk = 0; kk < K; ++kk) {
                const double p = (double) A[(size_t) (m * K + kk)] * half_to_float(B[(size_t) (kk * ldb + col0 + n)]);
                ref += p;
                mag += std::fabs(p);
            }
            const double bound = std::ldexp(mag, -11) + 1e-6;
            const double e_tc = std::fabs(C[(size_t) (m * N + n)] - ref), e_32 = std::fabs(R[(size_t) (m * N + n)] - ref);
            worst_tc = std::max(worst_tc, e_tc / bound);
            worst_f32 = std::max(worst_f32, e_32 / bound);
            over += e_tc > bound;
        }
    std::printf("M %5lld K %4lld N %3lld (columns from %lld of %lld): worst |tc - fp64| %.3f of the bound, fp32 %.3f; "
                "%lld over: %s\n",
                (long long) M, (long long) K, (long long) N, (long long) col0, (long long) ldb, worst_tc, worst_f32,
                (long long) over, over == 0 ? "ok" : "FAIL");
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dm);
    cudaFree(dC);
    cudaFree(dR);
    return over == 0;
}

void timing() {
    const int64_t M = 8192, K = 2620, ldb = 5120, N = 512;
    float *dA = nullptr, *dm = nullptr, *dC = nullptr;
    uint16_t* dB = nullptr;
    ck(cudaMalloc(&dA, (size_t) (M * K) * 4), "malloc");
    ck(cudaMalloc(&dB, (size_t) (K * ldb) * 2), "malloc");
    ck(cudaMalloc(&dm, (size_t) ldb * 4), "malloc");
    ck(cudaMalloc(&dC, (size_t) (M * N) * 4), "malloc");
    ck(cudaMemset(dA, 0, (size_t) (M * K) * 4), "z");
    ck(cudaMemset(dB, 0, (size_t) (K * ldb) * 2), "z");
    ck(cudaMemset(dm, 0, (size_t) ldb * 4), "z");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float ms[2] = {0, 0};
    for (int v = 0; v < 2; ++v) {
        auto call = [&]() {
            if (v == 0) k::kvtc_gemm_nn(dA, dB, ldb, 1536, dm, dC, M, N, K, nullptr);
            else k::kvtc_gemm_nn_f32(dA, dB, ldb, 1536, dm, dC, M, N, K, nullptr);
        };
        call();
        cudaEventRecord(e0);
        for (int i = 0; i < 10; ++i) call();
        cudaEventRecord(e1);
        ck(cudaEventSynchronize(e1), "timing");
        cudaEventElapsedTime(&ms[v], e0, e1);
        ms[v] /= 10;
    }
    const double flop = 2.0 * (double) M * (double) K * (double) N;
    std::printf("2,048 blocks (8,192 x 2,620 onto 512 columns): tensor cores %.2f ms (%.1f TFLOP/s), fp32 %.2f ms (%.1f "
                "TFLOP/s)\n",
                ms[0], flop / (ms[0] * 1e9), ms[1], flop / (ms[1] * 1e9));
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dm);
    cudaFree(dC);
}
}  // namespace

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) {
        std::printf("kvtc_gemm_parity: no GPU: skipped\n");
        return 77;
    }
    bool ok = run(1024, 2620, 5120, 1536, 512, 1);
    ok = run(1024, 2600, 5120, 4608, 512, 2) && ok;
    ok = run(37, 733, 5120, 0, 512, 3) && ok;     // the 0.25-bit K table, a few rows
    ok = run(5, 17, 128, 64, 64, 4) && ok;        // edges everywhere
    timing();
    std::printf(ok ? "kvtc_gemm_parity: ALL OK\n" : "kvtc_gemm_parity: FAILED\n");
    return ok ? 0 : 1;
}
