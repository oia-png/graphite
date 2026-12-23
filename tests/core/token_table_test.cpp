// tests/core/token_table_test.cpp - a token table read on demand: every window gathers its tokens' own rows by the
// numbers place() gave, with the windows still running while later calls take places, and a call that cannot be served
// says why and leaves the table whole (needs a GPU).
#include "basalt/core/token_table.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

using basalt::core::TokenTable;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {
constexpr int kRows = 3000, kWidth = 3072, kKeep = 96, kWindow = 40;
constexpr uint64_t kOff = 12345;   // the table starts on no page's edge

void CUDART_CB nap(void*) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); }

/// Windows of random tokens, each a slow host step and then the gather, as a window that runs while the next is staged.
void windows(TokenTable& t, const std::vector<uint16_t>& want, cudaStream_t st, int n, bool slow, uint32_t seed) {
    std::mt19937 rng(seed);
    std::string err;
    uint16_t* got = nullptr;
    CHECK(cudaMallocHost((void**) &got, (size_t) n * kWindow * kWidth * 2) == cudaSuccess);
    std::vector<std::vector<int32_t>> tokens((size_t) n);
    for (int w = 0; w < n; ++w) {
        std::vector<int32_t>& tk = tokens[(size_t) w];
        tk.resize(1 + rng() % kWindow);
        for (int32_t& x : tk) x = (int32_t) (rng() % 4 == 0 ? rng() % kRows : rng() % 150);   // some often, some rarely
        std::vector<int32_t> at(tk.size(), -1);
        if (!t.place(tk.data(), (int) tk.size(), at.data(), st, err)) {
            std::fprintf(stderr, "place: %s\n", err.c_str());
            ++g_fail;
            break;
        }
        if (slow) CHECK(cudaLaunchHostFunc(st, nap, nullptr) == cudaSuccess);
        for (size_t i = 0; i < tk.size(); ++i) {
            CHECK(at[i] >= 0 && at[i] < (t.partial() ? t.places() : kRows));
            CHECK(cudaMemcpyAsync(got + ((size_t) w * kWindow + i) * kWidth, t.dev() + (size_t) at[i] * kWidth, kWidth * 2,
                                  cudaMemcpyDefault, st) == cudaSuccess);
        }
    }
    CHECK(cudaStreamSynchronize(st) == cudaSuccess);
    int wrong = 0;
    for (int w = 0; w < n; ++w)
        for (size_t i = 0; i < tokens[(size_t) w].size(); ++i)
            wrong += std::memcmp(got + ((size_t) w * kWindow + i) * kWidth, &want[(size_t) tokens[(size_t) w][i] * kWidth], kWidth * 2) != 0;
    std::printf("  %d windows%s: %d rows wrong; %lld tokens named, %lld rows read\n", n, slow ? " still running" : "", wrong,
                (long long) t.named(), (long long) t.rows_read());
    CHECK(wrong == 0);
    if (t.partial()) {   // the card's map: every row it names holds its token's, the last window's among them
        std::vector<int32_t> map((size_t) kRows);
        std::vector<uint16_t> kept((size_t) t.places() * kWidth);
        CHECK(cudaMemcpy(map.data(), t.map(), map.size() * 4, cudaMemcpyDefault) == cudaSuccess);
        CHECK(cudaMemcpy(kept.data(), t.dev(), kept.size() * 2, cudaMemcpyDefault) == cudaSuccess);
        int held = 0, off = 0;
        for (int r = 0; r < kRows; ++r) {
            if (map[(size_t) r] < 0) continue;
            ++held;
            off += map[(size_t) r] >= t.places() ||
                   std::memcmp(&kept[(size_t) map[(size_t) r] * kWidth], &want[(size_t) r * kWidth], kWidth * 2) != 0;
        }
        for (const int32_t x : tokens.back()) CHECK(map[(size_t) x] >= 0);
        std::printf("    %d rows on the map, %d of them wrong\n", held, off);
        CHECK(off == 0 && held <= t.places());
    }
    cudaFreeHost(got);
}
}  // namespace

int main() {
    int devs = 0;
    if (cudaGetDeviceCount(&devs) != cudaSuccess || devs == 0) return std::printf("no GPU\n"), 77;
    std::vector<uint16_t> want((size_t) kRows * kWidth);
    std::mt19937_64 rng(5);
    for (uint16_t& v : want) v = (uint16_t) rng();
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/token_table_test.bin";
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        const std::vector<char> head(kOff, 1);
        f.write(head.data(), (std::streamsize) head.size());
        f.write((const char*) want.data(), (std::streamsize) (want.size() * 2));
    }
    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreate(&st) == cudaSuccess);
    std::string err;
    TokenTable t;
    CHECK(t.on_demand(path, kOff, kRows, kWidth, kKeep, err));
    CHECK(t.partial() && t.places() == kKeep && t.map() != nullptr);
    windows(t, want, st, 400, false, 1);
    windows(t, want, st, 150, true, 2);
    CHECK(t.rows_read() < t.named());   // the rows named often stay

    // a token outside the table, and more rows than are kept: refused, and what follows is served
    std::vector<int32_t> many(kKeep + 1), at(kKeep + 1);
    for (size_t i = 0; i < many.size(); ++i) many[i] = (int32_t) i + 500;
    CHECK(!t.place(many.data(), (int) many.size(), at.data(), st, err));
    std::printf("  %s\n", err.c_str());
    const int32_t out_of = kRows;
    CHECK(!t.place(&out_of, 1, at.data(), st, err));
    std::printf("  %s\n", err.c_str());
    windows(t, want, st, 100, true, 3);

    std::vector<uint16_t> one((size_t) kWidth);
    for (const int64_t id : {int64_t{0}, int64_t{77}, int64_t{kRows - 1}}) {
        CHECK(t.row(id, one.data(), err));
        CHECK(std::memcmp(one.data(), &want[(size_t) id * kWidth], kWidth * 2) == 0);
    }
    // its rows through the file cache, as beside a mapped pack
    {
        TokenTable c;
        CHECK(c.on_demand(path, kOff, kRows, kWidth, kKeep, err));
        c.beside_cached_reads(true);
        windows(c, want, st, 100, true, 5);
        CHECK(c.rows_read() > 0);
    }
    // the whole table in the caller's memory: the numbers are the tokens
    t.whole(want.data(), want.data(), kRows, kWidth);
    CHECK(!t.partial() && t.map() == nullptr);
    windows(t, want, st, 20, false, 4);
    CHECK(t.row(9, one.data(), err) && std::memcmp(one.data(), &want[9 * kWidth], kWidth * 2) == 0);
    t.close();
    CHECK(!t.on_demand(path + ".none", 0, kRows, kWidth, kKeep, err) || !t.place(many.data(), 3, at.data(), st, err));
    std::printf("  %s\n", err.c_str());
    t.close();
    cudaStreamDestroy(st);
    std::remove(path.c_str());
    std::printf(g_fail ? "token_table_test: %d FAILED\n" : "token_table_test: ok\n", g_fail);
    return g_fail ? 1 : 0;
}
