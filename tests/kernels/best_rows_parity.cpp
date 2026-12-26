// tests/kernels/best_rows_parity.cpp - each row's best scores picked on the card (kernels/best_rows.hpp) against the pick on
// the CPU it stands for: the scores above a row's cut join what it holds, and what is over twice `keep` goes by
// nth_element over (score, number). After every piece a row holds the same entries, in the order of their numbers, with
// the same cut; at the end the same best. Random scores, scores of few values (ties everywhere), equal ones, rising and
// falling ones, zeros of both signs, minus infinity and NaN; pieces of one score to 32,768. Then a line with the time.
//   best_rows_parity [iters]
#include "basalt/kernels/best_rows.hpp"
#include "redzone.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <utility>
#include <vector>

namespace k = basalt::kernels;

namespace {
int failures = 0;

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}

using Picks = std::vector<std::pair<float, int32_t>>;

// the pick on the CPU, a row
struct Row {
    Picks held;
    float cut = -INFINITY;
    void take(const float* sc, int64_t n, int64_t first, int64_t keep) {
        const float f = cut;
        for (int64_t j = 0; j < n; ++j)
            if (sc[j] > f) held.emplace_back(sc[j], (int32_t) (first + j));
        if ((int64_t) held.size() > 2 * keep) {
            std::nth_element(held.begin(), held.begin() + keep, held.end(), std::greater<>());
            cut = held[(size_t) keep].first;
            held.resize((size_t) keep);
        }
    }
};

Picks best_of(Picks c, int64_t keep) {
    std::sort(c.begin(), c.end(), std::greater<>());
    if ((int64_t) c.size() > keep) c.resize((size_t) keep);
    return c;
}

enum Kind { kRandom, kFew, kEqual, kRising, kFalling, kOdd, kKinds };

float score_of(Kind kind, int64_t at, std::mt19937& rng) {
    const float u = (float) (rng() % 1000003) / 1000003.0f;
    switch (kind) {
        case kRandom: return (u - 0.3f) * 50.0f;
        case kFew: return (float) (rng() % 5) - 2.0f;
        case kEqual: return 1.5f;
        case kRising: return (float) at * 0.25f - 100.0f;
        case kFalling: return 100.0f - (float) (at / 3);
        default: {
            const uint32_t w = rng() % 16;
            return w == 0 ? NAN : w < 3 ? -INFINITY : w == 3 ? INFINITY : w < 7 ? 0.0f : w < 10 ? -0.0f : w == 10 ? -1e-42f : u - 0.9f;
        }
    }
}

void stream_case(int64_t rows, int64_t keep, const std::vector<int64_t>& pieces, int64_t gap, Kind kind, std::mt19937& rng,
                 cudaStream_t st) {
    const k::BestRows b{rows, keep};
    const int64_t most = *std::max_element(pieces.begin(), pieces.end()), stride = most + gap;
    float* d_scores = static_cast<float*>(redzone::exact_alloc((size_t) ((rows - 1) * stride + most) * 4));
    void* d_best = redzone::exact_poisoned((size_t) b.bytes());
    std::vector<uint8_t> h_best((size_t) b.bytes());
    std::vector<float> sc((size_t) ((rows - 1) * stride + most));
    std::vector<Row> want((size_t) rows);
    int64_t first = 0, bad = 0;
    for (const int64_t n : pieces) {
        for (float& v : sc) v = INFINITY;   // (what lies between the rows is not theirs)
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t j = 0; j < n; ++j) sc[(size_t) (r * stride + j)] = score_of(kind, first + j, rng);
        ck(cudaMemcpy(d_scores, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice), "up");
        ck(cudaDeviceSynchronize(), "up");
        k::best_rows_take(d_scores, stride, n, first, b, d_best, first == 0, st);
        ck(cudaMemcpyAsync(h_best.data(), d_best, h_best.size(), cudaMemcpyDeviceToHost, st), "down");
        ck(cudaStreamSynchronize(st), "best_rows_take");
        for (int64_t r = 0; r < rows; ++r) {
            Row& w = want[(size_t) r];
            w.take(sc.data() + r * stride, n, first, keep);
            Picks have;
            const int32_t count = b.count(h_best.data())[r];
            for (int32_t j = 0; j < std::min<int64_t>(count, b.room()); ++j)
                have.emplace_back(b.score(h_best.data())[r * b.room() + j], b.number(h_best.data())[r * b.room() + j]);
            Picks right = w.held;
            std::sort(right.begin(), right.end(), [](const auto& x, const auto& y) { return x.second < y.second; });
            const bool same = have.size() == right.size() && b.cut(h_best.data())[r] == w.cut &&
                              (have.empty() || std::memcmp(have.data(), right.data(), have.size() * sizeof have[0]) == 0) &&
                              best_of(have, keep) == best_of(w.held, keep);
            bad += same ? 0 : 1;
        }
        first += n;
    }
    if (bad > 0) {
        std::fprintf(stderr, "FAIL %lld rows, keep %lld, %zu pieces to %lld, kind %d: %lld rows differ\n", (long long) rows,
                     (long long) keep, pieces.size(), (long long) most, (int) kind, (long long) bad);
        ++failures;
    }
    cudaFree(d_scores);
    cudaFree(d_best);
}

void bench(int64_t rows, int64_t keep, int64_t n, int iters, std::mt19937& rng, cudaStream_t st) {
    const k::BestRows b{rows, keep};
    std::vector<float> sc((size_t) (rows * (n + 2)));
    for (float& v : sc) v = score_of(kRandom, 0, rng);
    float* d_scores = static_cast<float*>(redzone::exact_alloc(sc.size() * 4));
    void* d_best = redzone::exact_poisoned((size_t) b.bytes());
    ck(cudaMemcpy(d_scores, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice), "up");
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    for (const bool fresh : {true, false}) {
        double total = 0;
        for (int i = 0; i < iters; ++i) {
            k::best_rows_take(d_scores, n + 2, n, 0, b, d_best, true, st);
            ck(cudaEventRecord(e0, st), "record");
            k::best_rows_take(d_scores, n + 2, n, n, b, d_best, fresh, st);
            ck(cudaEventRecord(e1, st), "record");
            ck(cudaEventSynchronize(e1), "sync");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            total += ms;
        }
        const double us = total / iters * 1000.0;
        std::printf("best_rows_take %lld rows of %lld scores, keep %lld, %s piece: %.1f us, %.1f GB/s\n", (long long) rows,
                    (long long) n, (long long) keep, fresh ? "first" : "later", us, (double) (rows * n * 4) / us / 1000.0);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_scores);
    cudaFree(d_best);
}
}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("best_rows_parity: no CUDA device\n");
        return 77;
    }
    std::mt19937 rng(11);
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    const std::vector<std::vector<int64_t>> streams{
        {1}, {255, 1, 257}, {1024, 1024, 1, 1023, 4096}, {1025, 700, 300}, {5000, 5000, 5000, 5000, 5000, 3}, {32768, 32768, 17000}};
    int cases = 0;
    for (const auto& pieces : streams)
        for (int kind = 0; kind < kKinds; ++kind)
            for (const auto& [rows, keep] : std::vector<std::pair<int64_t, int64_t>>{{1, 512}, {7, 512}, {64, 512}, {5, 16}, {3, 1}, {2, 333}}) {
                if (rows == 64 && kind != kRandom && kind != kOdd) continue;
                stream_case(rows, keep, pieces, cases % 3, (Kind) kind, rng, st);
                ++cases;
            }
    bench(64, 512, 32768, argc > 1 ? std::atoi(argv[1]) : 50, rng, st);
    cudaStreamDestroy(st);
    std::printf("best_rows_parity: %d streams, %d failed: %s\n", cases, failures, failures ? "FAIL" : "ok");
    return failures == 0 ? 0 : 1;
}
