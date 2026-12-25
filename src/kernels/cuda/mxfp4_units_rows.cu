// src/kernels/cuda/mxfp4_units_rows.cu - see include/basalt/kernels/mxfp4_units_rows.hpp.
#include "basalt/kernels/mxfp4_units_rows.hpp"

#include "basalt/kernels/cpu/mxfp4_units.hpp"

#include <algorithm>

namespace basalt::kernels {
namespace {

constexpr int kMost = 64;                      // matrices one launch takes (its arguments by value)
constexpr int kTile = cpu::kMxfp4UnitTile;     // a tile's outputs: a thread each
constexpr int kBlock = 17;                     // 32 values of a row: the scale's byte and 16 bytes of codes
constexpr int kBlocks = 4;                     // blocks a thread writes: whole words where the row allows

struct Batch {
    UnitsTurn t[kMost];
};

// Block (x, y): kBlocks blocks of hidden values of one tile of matrix y. Thread r writes them for output r. Its codes lie one
// unit after the other, next to the other outputs' (code_at in mxfp4_units.cpp), so a warp reads whole sectors.
__global__ void __launch_bounds__(kTile) units_to_rows_kernel(Batch b, int blocks, int n_out) {
    const int parts = (blocks + kBlocks - 1) / kBlocks;
    const int tile = blockIdx.x / parts, b0 = (blockIdx.x % parts) * kBlocks;
    const int outs = min(kTile, n_out - tile * kTile), r = threadIdx.x;
    if (r >= outs) return;
    const UnitsTurn u = b.t[blockIdx.y];
    const size_t row = (size_t) blocks * kBlock, at = (size_t) tile * kTile * row;
    const uint8_t* from = u.from + at;
    uint8_t* to = u.to + at + (size_t) r * row + (size_t) b0 * kBlock;
    uint32_t w[(kBlocks * kBlock + 3) / 4] = {};
    const auto put = [&w](int i, uint32_t v) { w[i >> 2] |= v << (8 * (i & 3)); };
    const int bytes = min(kBlocks, blocks - b0) * kBlock;
    if (u.units >> tile & 1u) {
        const int code = outs + r / 64 * 32 + r % 32, high = r % 64 < 32 ? 0 : 4, unit = outs / 2;
#pragma unroll
        for (int k = 0; k < kBlocks; ++k) {
            if (b0 + k >= blocks) break;
            const uint8_t* g = from + (size_t) (b0 + k) * outs * kBlock;
            put(k * kBlock, g[r]);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint32_t lo = g[code + j * unit] >> high & 15u, hi = g[code + (j + 16) * unit] >> high & 15u;
                put(k * kBlock + 1 + j, lo | hi << 4);
            }
        }
    } else {
        from += (size_t) r * row + (size_t) b0 * kBlock;
        for (int i = 0; i < bytes; ++i) put(i, from[i]);
    }
    if ((((uintptr_t) to | (uintptr_t) bytes) & 3) == 0) {
        for (int i = 0; i < bytes / 4; ++i) reinterpret_cast<uint32_t*>(to)[i] = w[i];
    } else {
        for (int i = 0; i < bytes; ++i) to[i] = (uint8_t) (w[i >> 2] >> (8 * (i & 3)));
    }
}

}  // namespace

cudaError_t mxfp4_units_to_rows(const UnitsTurn* turns, int n, int n_ff, int n_out, cudaStream_t stream) {
    if (n_ff < 64 || n_ff % 64 != 0 || n_out < 64 || n_out % 64 != 0 || cpu::mxfp4_unit_tiles(n_out) > 32) return cudaErrorInvalidValue;
    const int blocks = n_ff / 32;
    const unsigned gx = (unsigned) (cpu::mxfp4_unit_tiles(n_out) * ((blocks + kBlocks - 1) / kBlocks));
    for (int i = 0; i < n; i += kMost) {
        Batch b;
        const int k = std::min(n - i, kMost);
        std::copy(turns + i, turns + i + k, b.t);
        units_to_rows_kernel<<<dim3(gx, (unsigned) k), kTile, 0, stream>>>(b, blocks, n_out);
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

}  // namespace basalt::kernels
