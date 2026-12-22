// tests/kernels/router_near_test.cpp - router_near against a rule on the host: an expert router_select chose is 0, the others
// what their logit lacks to be the last chosen, for every gate function, with and without a bias, several gates and tokens a
// launch (needs a GPU).
#include "basalt/kernels/router.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace bk = basalt::kernels;

namespace {

double score(double z, bk::RouterGate g) {
    if (g == bk::RouterGate::SqrtSoftplus) return std::sqrt(z > 20 ? z : std::log1p(std::exp(z)));
    return g == bk::RouterGate::Sigmoid ? 1.0 / (1.0 + std::exp(-z)) : z;
}

double needed(double want, double b, bk::RouterGate g) {
    const double s = want - b;
    if (g == bk::RouterGate::SqrtSoftplus) return s <= 0 ? -INFINITY : s * s > 20 ? s * s : std::log(std::expm1(s * s));
    if (g == bk::RouterGate::Sigmoid) {
        const double q = std::min(std::max(s, 1e-6), 1.0 - 1e-6);
        return std::log(q / (1.0 - q));
    }
    return s;
}

template<typename T>
T* on_card(const std::vector<T>& v) {
    T* d = nullptr;
    if (cudaMalloc(&d, v.size() * sizeof(T)) != cudaSuccess || cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess)
        std::abort();
    return d;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("router_near_test: no GPU, skipped\n");
        return 77;
    }
    constexpr int kGates = 5, kStride = 4, kTokens = 3;
    constexpr float kPer = 32.f;
    int bad = 0, seen = 0;
    std::mt19937 rng(11);
    for (const int E : {512, 128})
        for (const bk::RouterGate gate : {bk::RouterGate::Sigmoid, bk::RouterGate::Softmax, bk::RouterGate::SqrtSoftplus})
            for (const bool biased : {true, false}) {
                std::normal_distribution<float> nd(-2.f, 1.5f), nb(0.f, 0.02f);
                std::vector<float> z((size_t) kGates * kStride * E), b((size_t) kGates * E);
                for (float& v : z) v = nd(rng);
                for (float& v : b) v = nb(rng);
                float *dz = on_card(z), *db = on_card(b), *dw = nullptr;
                int32_t* di = nullptr;
                uint8_t* da = nullptr;
                bk::RouterArgs a;
                a.n_expert = E, a.n_embd = 3072, a.k = 10, a.gate = gate;
                cudaMalloc(&di, kTokens * a.k * sizeof(int32_t));
                cudaMalloc(&dw, kTokens * a.k * sizeof(float));
                cudaMalloc(&da, (size_t) kGates * kTokens * E);
                bk::router_near(dz, biased ? db : nullptr, kGates, kStride, kTokens, a, kPer, da, nullptr);
                std::vector<uint8_t> ages((size_t) kGates * kTokens * E);
                cudaMemcpy(ages.data(), da, ages.size(), cudaMemcpyDeviceToHost);
                for (int g = 0; g < kGates; ++g) {
                    const float* bias = biased ? db + (size_t) g * E : nullptr;
                    bk::router_select(dz + (size_t) g * kStride * E, bias, kTokens, a, di, dw, nullptr);
                    std::vector<int32_t> ids((size_t) kTokens * a.k);
                    cudaMemcpy(ids.data(), di, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
                    for (int t = 0; t < kTokens; ++t) {
                        const float* row = z.data() + ((size_t) g * kStride + t) * E;
                        const uint8_t* age = ages.data() + ((size_t) g * kTokens + t) * E;
                        const auto bias_of = [&](int e) { return biased ? (double) b[(size_t) g * E + e] : 0.0; };
                        double last = INFINITY;
                        std::vector<uint8_t> chosen((size_t) E, 0);
                        for (int j = 0; j < a.k; ++j) {
                            const int e = ids[(size_t) t * a.k + j];
                            chosen[(size_t) e] = 1;
                            last = std::min(last, score(row[e], gate) + bias_of(e));
                        }
                        for (int e = 0; e < E; ++e) {
                            const double lacks = (needed(last, bias_of(e), gate) - (double) row[e]) * kPer;
                            const double want = chosen[(size_t) e] ? 0.0 : std::min(255.0, std::max(1.0, std::ceil(lacks)));
                            // (single precision beside a whole number may round the other way)
                            const bool ok = chosen[(size_t) e] ? age[e] == 0 : age[e] != 0 && std::fabs((double) age[e] - want) <= 1.0;
                            ++seen;
                            if (!ok && ++bad <= 8)
                                std::printf("FAIL: %d experts, gate function %d, bias %d, gate %d token %d expert %d: %d, not %g\n", E, (int) gate, (int) biased,
                                            g, t, e, (int) age[e], want);
                        }
                    }
                }
                for (void* p : {(void*) dz, (void*) db, (void*) di, (void*) dw, (void*) da}) cudaFree(p);
            }
    std::printf("router_near_test: %d ages, %d wrong: %s\n", seen, bad, bad ? "FAIL" : "ok");
    return bad ? 1 : 0;
}
