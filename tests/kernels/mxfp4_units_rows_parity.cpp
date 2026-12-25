// tests/kernels/mxfp4_units_rows_parity.cpp - down matrices by hidden unit back to rows on the card (mxfp4_units_rows.hpp)
// against the processor's: every byte of the rows and not one beside them, with all, some and none of the tiles by unit, a
// short last tile, rows that are no whole words and more matrices than one launch takes.
//   mxfp4_units_rows_parity
#include "basalt/kernels/cpu/mxfp4_units.hpp"
#include "basalt/kernels/mxfp4_units_rows.hpp"

#include <cuda_runtime.h>

#include <chrono>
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

bool run(int n_ff, int n_out, int n, uint32_t seed) {
    constexpr size_t kPad = 64;
    const size_t bytes = (size_t) n_out * (size_t) (n_ff / 32) * 17, step = (bytes + 2 * kPad + 255) / 256 * 256;
    const int tiles = k::cpu::mxfp4_unit_tiles(n_out);
    const uint32_t full = tiles == 32 ? ~0u : (1u << tiles) - 1u;
    std::mt19937 rng(seed);
    std::vector<uint8_t> rows(step * (size_t) n), places(rows.size()), got(rows.size());
    for (uint8_t& b : rows) b = (uint8_t) rng();
    std::vector<k::UnitsTurn> turns((size_t) n);
    uint8_t *from = nullptr, *to = nullptr;
    ck(cudaMalloc(&from, places.size()), "malloc");
    ck(cudaMalloc(&to, got.size()), "malloc");
    ck(cudaMemset(to, 0xa5, got.size()), "memset");
    places = rows;
    for (int i = 0; i < n; ++i) {
        const uint32_t units = (i % 3 == 0 ? full : i % 3 == 1 ? (uint32_t) rng() & full : 0u);
        const size_t at = (size_t) i * step + kPad;
        for (int t = 0; t < tiles; ++t) {
            const size_t tile = at + (size_t) t * k::cpu::mxfp4_tile_bytes(n_ff);
            if (units >> t & 1u)
                k::cpu::mxfp4_rows_to_units(rows.data() + tile, places.data() + tile, n_ff, k::cpu::mxfp4_tile_outputs(n_out, t), 0, n_ff / 32);
        }
        turns[(size_t) i] = {from + at, to + at, units};
    }
    ck(cudaMemcpy(from, places.data(), places.size(), cudaMemcpyHostToDevice), "up");
    ck(k::mxfp4_units_to_rows(turns.data(), n, n_ff, n_out, nullptr), "warm");
    ck(cudaDeviceSynchronize(), "sync");
    const auto t0 = std::chrono::steady_clock::now();
    ck(k::mxfp4_units_to_rows(turns.data(), n, n_ff, n_out, nullptr), "turn");
    ck(cudaDeviceSynchronize(), "sync");
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    ck(cudaMemcpy(got.data(), to, got.size(), cudaMemcpyDeviceToHost), "down");
    bool ok = true;
    for (int i = 0; i < n && ok; ++i) {
        const size_t at = (size_t) i * step;
        ok = std::memcmp(got.data() + at + kPad, rows.data() + at + kPad, bytes) == 0;
        for (size_t p = 0; p < step && ok; ++p)
            if (p < kPad || p >= kPad + bytes) ok = got[at + p] == 0xa5;   // nothing beside the matrix is written
        if (!ok) std::printf("  matrix %d differs\n", i);
    }
    std::printf("n_ff %d, %d outputs, %d matrices: %s, %.0f us, %.1f GB/s\n", n_ff, n_out, n, ok ? "the same bytes" : "WRONG", us,
                (double) bytes * n / us / 1e3);
    cudaFree(from);
    cudaFree(to);
    return ok;
}
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::printf("mxfp4_units_rows_parity: no GPU, skipped\n");
        return 77;
    }
    bool ok = run(3072, 1024, 16, 1);   // whole words
    ok = run(2048, 1536, 16, 2) && ok;
    ok = run(64, 128, 5, 3) && ok;      // two blocks a row, one short tile
    ok = run(192, 320, 70, 4) && ok;    // a short last tile, a short last part, two launches
    ok = run(320, 8192, 3, 5) && ok;    // 32 tiles
    std::printf("mxfp4_units_rows_parity: %s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}
