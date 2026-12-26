// tests/kernels/kv_pages_parity.cpp - the K/V tiers' page copies and table updates (kernels/kv_pages.hpp) against the
// same loops on the CPU: random pages in random order, some of them negative (skipped), over one to six arrays with and
// without holes between the pages, and the real geometry (two arrays of 1,152 bytes a page, a window's ring); a table of
// 245,152 blocks with none, one, a launch's worth and one more, and all of its entries changed. Whole buffers compare:
// what a call does not name keeps its bytes, holes and skipped records among them. Then a line per kernel with its time.
//   kv_pages_parity [iters]
#include "basalt/kernels/kv_blocks.cuh"
#include "basalt/kernels/kv_pages.hpp"
#include "redzone.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
constexpr uint8_t kUntouched = 0xa5;
int failures = 0;

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
template <class T>
T* up(const std::vector<T>& h) {   // (a tensor of its own, no byte to spare: redzone.hpp)
    T* d = static_cast<T*>(redzone::exact_alloc(h.size() * sizeof(T)));
    if (d != nullptr) {   // (the copy may return with its last piece on the way, and the tests launch on streams of their own)
        ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up");
        ck(cudaDeviceSynchronize(), "up");
    }
    return d;
}
template <class T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    if (n > 0) ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
std::vector<uint8_t> noise(size_t n, std::mt19937_64& rng) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; i += 8) {
        const uint64_t x = rng();
        std::memcpy(v.data() + i, &x, std::min<size_t>(8, n - i));
    }
    return v;
}
double best_us(cudaStream_t st, int iters, const std::function<void()>& call) {
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    float best = 1e30f;
    for (int i = 0; i < iters; ++i) {
        ck(cudaEventRecord(e0, st), "record");
        call();
        ck(cudaEventRecord(e1, st), "record");
        ck(cudaEventSynchronize(e1), "sync");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        best = std::min(best, ms);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return best * 1000.0;
}

struct Shape {
    const char* label;
    std::vector<uint64_t> page_bytes;   // of each array
    uint64_t mul;                       // an array's pages lie this many pages apart
    int64_t slots;
};

// n records of the pages `phys` names, both ways, against the CPU's copies
void pages_case(const Shape& s, const std::vector<int32_t>& phys, const char* what, std::mt19937_64& rng, cudaStream_t st, int iters) {
    const int64_t n = (int64_t) phys.size();
    k::KvPages a;
    a.n = (int) s.page_bytes.size();
    a.mul = s.mul;
    std::vector<std::vector<uint8_t>> pool;
    for (int i = 0; i < a.n; ++i) {
        a.pb[i] = s.page_bytes[(size_t) i];
        a.rec += a.pb[i];
        // the last slot's page ends the tensor: nothing behind it may be read
        pool.push_back(noise((size_t) (((uint64_t) (s.slots - 1) * s.mul + 1) * a.pb[i]), rng));
        a.base[i] = up(pool.back());
    }
    int32_t* d_phys = up(phys);
    const size_t flat_n = (size_t) ((uint64_t) n * a.rec);
    uint8_t* d_out = redzone::exact_poisoned(flat_n, kUntouched);
    const std::vector<uint8_t> in = noise(flat_n, rng);
    uint8_t* d_in = up(in);

    std::vector<uint8_t> want(flat_n, kUntouched);
    const auto each = [&](const std::function<void(int, uint64_t, uint64_t)>& page) {   // array, place in it, place in the records
        for (int64_t i = 0; i < n; ++i) {
            uint64_t off = (uint64_t) i * a.rec;
            for (int j = 0; j < a.n; off += a.pb[j++])
                if (phys[(size_t) i] >= 0) page(j, (uint64_t) phys[(size_t) i] * s.mul * a.pb[j], off);
        }
    };
    each([&](int j, uint64_t at, uint64_t off) { std::memcpy(want.data() + off, pool[(size_t) j].data() + at, a.pb[j]); });
    k::kv_pages_gather(a, d_phys, n, d_out, st);
    ck(cudaStreamSynchronize(st), "gather");
    const bool gathered = down(d_out, flat_n) == want;

    each([&](int j, uint64_t at, uint64_t off) { std::memcpy(pool[(size_t) j].data() + at, in.data() + off, a.pb[j]); });
    k::kv_pages_scatter(a, d_phys, n, d_in, st);
    ck(cudaStreamSynchronize(st), "scatter");
    bool scattered = true;
    for (int i = 0; i < a.n; ++i) scattered = scattered && down(a.base[i], pool[(size_t) i].size()) == pool[(size_t) i];

    const bool ok = gathered && scattered;
    failures += !ok;
    std::printf("%-34s %-22s %5lld pages: gather %s, scatter %s  %s\n", s.label, what, (long long) n,
                gathered ? "the same" : "DIFFERS", scattered ? "the same" : "DIFFERS", ok ? "ok" : "FAIL");
    if (iters > 0) {
        const double g = best_us(st, iters, [&] { k::kv_pages_gather(a, d_phys, n, d_out, st); });
        const double w = best_us(st, iters, [&] { k::kv_pages_scatter(a, d_phys, n, d_in, st); });
        std::printf("bench %lld pages of %llu bytes: gather %.2f us = %.1f GB/s, scatter %.2f us = %.1f GB/s\n", (long long) n,
                    (unsigned long long) a.rec, g, (double) flat_n / g / 1e3, w, (double) flat_n / w / 1e3);
    }
    for (int i = 0; i < a.n; ++i) cudaFree(a.base[i]);
    for (void* p : {(void*) d_phys, (void*) d_out, (void*) d_in})
        if (p != nullptr) cudaFree(p);
}

// n entries of a table changed, the others left
void table_case(int64_t blocks, int64_t n, std::mt19937_64& rng, cudaStream_t st, int iters) {
    std::vector<int32_t> table((size_t) blocks), order((size_t) blocks), pairs;
    for (int32_t& e : table) e = (int32_t) (rng() % 100000);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    int32_t* d_table = up(table);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t entry = rng() % 2 != 0 ? k::kKvBlockHidden : (int32_t) (rng() % 2 != 0 ? rng() % 100000 : 0x80000000u + rng() % 1000);
        pairs.push_back(order[(size_t) i]);
        pairs.push_back(entry);
        table[(size_t) order[(size_t) i]] = entry;
    }
    int32_t* d_pairs = up(pairs);
    k::kv_table_set(d_table, d_pairs, n, st);
    ck(cudaStreamSynchronize(st), "table");
    const bool ok = down(d_table, (size_t) blocks) == table;
    failures += !ok;
    std::printf("table of %lld blocks, %6lld entries changed: %s\n", (long long) blocks, (long long) n,
                ok ? "the same  ok" : "DIFFERS  FAIL");
    if (iters > 0)
        std::printf("bench table, %lld entries: %.2f us\n", (long long) n,
                    best_us(st, iters, [&] { k::kv_table_set(d_table, d_pairs, n, st); }));
    cudaFree(d_table);
    if (d_pairs != nullptr) cudaFree(d_pairs);
}
}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::max(1, std::atoi(argv[1])) : 50;
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) {
        std::printf("kv_pages_parity: no GPU: skipped\n");
        return 77;
    }
    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    std::mt19937_64 rng(23);

    const Shape shapes[] = {{"one array of 16 bytes", {16}, 1, 40},
                            {"two arrays, mul 1", {64, 32}, 1, 3328},
                            {"two arrays, mul 2", {64, 32}, 2, 3328},
                            {"six arrays of other sizes, mul 3", {16, 2064, 48, 1152, 32, 4096}, 3, 300},
                            {"K and V of a real block, mul 1", {1152, 1152}, 1, 5120},
                            {"K and V of a real block, mul 10", {1152, 1152}, 10, 2304}};
    for (const Shape& s : shapes) {
        std::vector<int32_t> slots((size_t) s.slots);
        std::iota(slots.begin(), slots.end(), 0);
        std::shuffle(slots.begin(), slots.end(), rng);   // no slot twice: a scatter's order is not defined
        const auto some = [&](int64_t n, int64_t skipped) {   // `skipped` of a hundred are negative
            std::vector<int32_t> p(slots.begin(), slots.begin() + (std::ptrdiff_t) std::min(n, s.slots));
            for (int32_t& e : p)
                if ((int64_t) (rng() % 100) < skipped) e = rng() % 2 != 0 ? -1 : k::kKvBlockHidden;
            return p;
        };
        std::vector<int32_t> last = {(int32_t) (s.slots - 1)};
        pages_case(s, {}, "none", rng, st, 0);
        pages_case(s, last, "the last slot", rng, st, 0);
        pages_case(s, some(33, 100), "all skipped", rng, st, 0);
        pages_case(s, some(33, 0), "random", rng, st, 0);
        pages_case(s, some(2048, 30), "random, some skipped", rng, st, 0);
    }
    for (int64_t n : {0, 1, 255, 256, 257, 4096, 245152}) table_case(245152, n, rng, st, 0);
    table_case(1, 1, rng, st, 0);

    {   // what a choice lands at most in one layer
        std::vector<int32_t> slots(5120);
        std::iota(slots.begin(), slots.end(), 0);
        std::shuffle(slots.begin(), slots.end(), rng);
        slots.resize(2048);
        pages_case(shapes[4], slots, "a full choice", rng, st, iters);
        table_case(245152, 4096, rng, st, iters);
    }
    ck(cudaGetLastError(), "a launch");
    cudaStreamDestroy(st);
    std::printf(failures == 0 ? "kv_pages_parity: ALL OK\n" : "kv_pages_parity: FAIL\n");
    return failures == 0 ? 0 : 1;
}
