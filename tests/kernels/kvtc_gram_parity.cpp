// tests/kernels/kvtc_gram_parity.cpp - the KVTC calibration's sums on the card (kernels/kvtc.hpp kvtc_gram) against
// fp64 on the CPU: random rows at the real width (10 layers x 2 heads x 256) and a small one, two calls summed into the
// same tiles, every upper tile (a sample of each at the real width) and the column sums.
//   kvtc_gram_parity
#include "basalt/kernels/kvtc.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

bool run(int64_t dims, int64_t rows_a, int64_t rows_b, uint32_t seed) {
    const int64_t T = dims / 64, tiles = T * (T + 1) / 2;
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<float> X((size_t) ((rows_a + rows_b) * dims));
    for (int64_t r = 0; r < rows_a + rows_b; ++r)
        for (int64_t c = 0; c < dims; ++c) X[(size_t) (r * dims + c)] = g(rng) * (1.0f + 0.01f * (float) (c % 97));
    float *dX = nullptr, *dG = nullptr;
    double* ds = nullptr;
    ck(cudaMalloc(&dX, X.size() * 4), "malloc");
    ck(cudaMalloc(&dG, (size_t) (tiles * 4096) * 4), "malloc");
    ck(cudaMalloc(&ds, (size_t) dims * 8), "malloc");
    ck(cudaMemcpy(dX, X.data(), X.size() * 4, cudaMemcpyHostToDevice), "up");
    ck(cudaMemset(dG, 0, (size_t) (tiles * 4096) * 4), "memset");
    ck(cudaMemset(ds, 0, (size_t) dims * 8), "memset");
    const auto t0 = std::chrono::steady_clock::now();
    k::kvtc_gram(dX, rows_a, dims, dG, ds, nullptr);
    k::kvtc_gram(dX + rows_a * dims, rows_b, dims, dG, ds, nullptr);
    ck(cudaDeviceSynchronize(), "gram");
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::vector<float> G((size_t) (tiles * 4096));
    std::vector<double> s1((size_t) dims);
    ck(cudaMemcpy(G.data(), dG, G.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(s1.data(), ds, s1.size() * 8, cudaMemcpyDeviceToHost), "down");
    const int64_t rows = rows_a + rows_b;
    double worst = 0, worst_s = 0;
    for (int64_t ti = 0; ti < T; ++ti)
        for (int64_t tj = ti; tj < T; ++tj) {
            const float* tile = G.data() + (ti * T - ti * (ti - 1) / 2 + (tj - ti)) * 4096;
            for (int64_t i = 0; i < 64; ++i)
                for (int64_t j = 0; j < 64; ++j) {
                    const int64_t a = ti * 64 + i, b = tj * 64 + j;
                    if (dims > 512 && (a + 3 * b) % 29 != 0) continue;   // the wide case: a sample of every tile
                    double ref = 0, mag = 0;
                    for (int64_t r = 0; r < rows; ++r) {
                        const double p = (double) X[(size_t) (r * dims + a)] * X[(size_t) (r * dims + b)];
                        ref += p;
                        mag += std::fabs(p);
                    }
                    worst = std::max(worst, std::fabs(tile[i * 64 + j] - ref) / (mag + 1e-30));
                }
        }
    for (int64_t c = 0; c < dims; ++c) {
        double ref = 0, mag = 0;
        for (int64_t r = 0; r < rows; ++r) {
            ref += X[(size_t) (r * dims + c)];
            mag += std::fabs(X[(size_t) (r * dims + c)]);
        }
        worst_s = std::max(worst_s, std::fabs(s1[(size_t) c] - ref) / (mag + 1e-30));
    }
    const double flop = 2.0 * (double) rows * (double) (tiles * 4096);
    std::printf("dims %lld rows %lld: worst |G - ref| / sum|x x| %.2e, column sums %.2e; %.2f ms, %.2f TFLOP/s\n",
                (long long) dims, (long long) rows, worst, worst_s, ms, flop / (ms * 1e9));
    cudaFree(dX);
    cudaFree(dG);
    cudaFree(ds);
    // fp32 products summed in fp32: the error bound grows with the rows
    const bool ok = worst < 1e-5 * std::sqrt((double) rows) && worst_s < 1e-12;
    if (!ok) std::fprintf(stderr, "FAIL dims %lld\n", (long long) dims);
    return ok;
}

}  // namespace

int main() {
    bool ok = run(128, 37, 5, 1);
    ok = run(5120, 1024, 1000, 2) && ok;
    std::printf(ok ? "kvtc_gram_parity: ALL OK\n" : "kvtc_gram_parity: FAILED\n");
    return ok ? 0 : 1;
}
