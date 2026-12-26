// tests/kernels/router_bf16_test.cpp - router_logits_bf16 against router_logits over the same gate in FP32 (bitwise, whatever
// the rows of the call) and a double-precision product, at the width whose window kernel is its own (3072) and at one the
// kernel of any width takes (needs a GPU).
#include "basalt/kernels/router.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace bk = basalt::kernels;

namespace {

template <typename T>
T* on_card(const std::vector<T>& v) {
    T* d = nullptr;
    if (cudaMalloc(&d, v.size() * sizeof(T)) != cudaSuccess || cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess)
        std::abort();
    return d;
}

std::vector<float> on_host(const float* d, size_t n) {
    std::vector<float> v(n);
    if (cudaMemcpy(v.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) std::abort();
    return v;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("router_bf16_test: no GPU, skipped\n");
        return 77;
    }
    constexpr int NE = 512, T = 32;
    int bad = 0;
    std::mt19937 rng(305);
    std::uniform_real_distribution<float> unit(-1.f, 1.f);
    for (const int E : {3072, 2560}) {
        bk::RouterArgs a;
        a.n_embd = E, a.n_expert = NE, a.k = 10, a.gate = bk::RouterGate::Sigmoid;
        std::vector<float> gate((size_t) NE * E), x((size_t) T * E);
        std::vector<uint16_t> half(gate.size());
        for (size_t i = 0; i < gate.size(); ++i) {
            const float v = unit(rng) / 32.f;
            uint32_t u;
            std::memcpy(&u, &v, sizeof u);
            u &= 0xffff0000u;
            half[i] = (uint16_t) (u >> 16);
            std::memcpy(&gate[i], &u, sizeof u);
        }
        for (float& v : x) v = unit(rng);
        float *dx = on_card(x), *dg = on_card(gate), *dl = on_card(std::vector<float>((size_t) T * NE));
        uint16_t* dh = on_card(half);
        bk::router_logits(dx, dg, T, a, dl, nullptr);
        cudaDeviceSynchronize();
        const std::vector<float> want = on_host(dl, (size_t) T * NE);
        double most = 0.;
        for (int t = 0; t < T; ++t)
            for (int e = 0; e < NE; ++e) {
                double s = 0.;
                for (int i = 0; i < E; ++i) s += (double) x[(size_t) t * E + i] * gate[(size_t) e * E + i];
                most = std::max(most, std::fabs(s - want[(size_t) t * NE + e]));
            }
        if (!(most < 1e-5)) ++bad, std::printf("FAIL: %d wide: %.2e from the double-precision product\n", E, most);
        for (const int n : {1, 2, 3, 4, 8, 9, 31, T}) {   // the last n rows
            const size_t from = (size_t) (T - n);
            cudaMemset(dl, 0xff, (size_t) T * NE * sizeof(float));
            bk::router_logits_bf16(dx + from * E, dh, n, a, dl, nullptr);
            cudaDeviceSynchronize();
            const std::vector<float> got = on_host(dl, (size_t) n * NE);
            if (std::memcmp(got.data(), want.data() + from * NE, got.size() * sizeof(float)) != 0)
                ++bad, std::printf("FAIL: %d wide, %d rows: not the FP32 gate's bits\n", E, n);
        }
        for (const int n : {1, 4}) {
            constexpr int kReps = 200;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kReps; ++i) bk::router_logits_bf16(dx, dh, n, a, dl, nullptr);
            cudaDeviceSynchronize();
            std::printf("bench router_logits_bf16 %d x %d, %d rows: %.2f us\n", NE, E, n,
                        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kReps);
        }
        for (void* p : {(void*) dx, (void*) dg, (void*) dl, (void*) dh}) cudaFree(p);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) ++bad, std::printf("FAIL: CUDA: %s\n", cudaGetErrorString(e));
    std::printf("router_bf16_test: %s\n", bad ? "FAIL" : "ok");
    return bad ? 1 : 0;
}
