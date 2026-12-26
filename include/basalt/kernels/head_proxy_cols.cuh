// include/basalt/kernels/head_proxy_cols.cuh - the scoring stage of a 2-bit head copy (head_proxy.cuh) for several q8_1
// columns at one read of the copy.  Device code only: a kernel gives the stage its shared memory and takes each score.
#pragma once

#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/head_proxy.cuh"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels::px {
namespace {

// The stage's shared state for 8 * GROUPS columns: the blocks' scales and scaled sums, the warps' partial scores.
// BOUND: also the blocks' squared lengths and the warps' partial sums of (scale * length)^2.
template <int N_IN, int GROUPS, bool BOUND>
struct alignas(16) ColsShared {
    static constexpr int kCols = 8 * GROUPS;
    float xs[N_IN / 32][kCols], xdd[N_IN / 32][kCols];
    float red[4][kCols][32];
};
template <int N_IN, int GROUPS>
struct alignas(16) ColsShared<N_IN, GROUPS, true> {
    static constexpr int kCols = 8 * GROUPS;
    float xs[N_IN / 32][kCols], xdd[N_IN / 32][kCols], xx[N_IN / 32][kCols];
    float red[4][kCols][32], red2[4][kCols][32];
};

// Tiles blockIdx.x, + gridDim.x, ... (32 rows each) against columns 0..nc-1 of x, a block of 128 threads: four warps
// split the row length, one read of the copy for every column.  A group's integer P (the 2-bit codes against the
// column's int8 values) is an int8 MMA, exact; the float chain per (row, column) takes the groups in order, as
// score_tile's DP4A form does, so a score depends neither on the column's place nor on the columns beside it.
// A fragments: row = lane / 4 (+8, +16, +24 for the tile's four row groups), k = 4 * (lane % 4) + 0..3 and + 16 of the
// group: plane (lane % 4) of the row's two words.  B: column lane / 4.  D: rows as A, columns 2 * (lane % 4) + 0..1.
// `take(c, tile, v, b)` gets column c's scores of one tile, on one warp, lane = row of the tile: v the approximate score
// (-inf past n_rows), b (BOUND; else 0) the sum over the row's groups of (stored scale * |x's block|)^2.
template <int N_IN, int GROUPS, bool BOUND, class Take>
__device__ __forceinline__ void score_cols(ColsShared<N_IN, GROUPS, BOUND>& sh, const uint4* __restrict__ wq,
                                           const uint32_t* __restrict__ sc, const X81* __restrict__ x, int nc, int n_rows,
                                           int64_t n_tiles, Take take) {
    constexpr int kNw4 = nw4(N_IN), NW = kNw4 / 4, NB = N_IN / 32, kCols = 8 * GROUPS;
    static_assert(N_IN % 256 == 0 && NB <= 128, "rows of whole uint4 quarters");
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // the block walks its tiles: the columns' staging below is done once for all of them, and the next tile's weights are
    // read while this one is scored
    int tile = (int) blockIdx.x;
    uint4 w[NW];
    uint32_t s[NW];
    if (tile < n_tiles) {
        const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
#pragma unroll
        for (int j = 0; j < NW; ++j) {   // constant data: read before the wait
            w[j] = __ldcs(wq + base + (size_t) j * 32);
            s[j] = __ldcs(sc + base + (size_t) j * 32);
        }
    }
    pdl_wait();
    for (int i = tid; i < kCols * NB; i += 128) {
        const int c = i / NB, b = i % NB;
        float d8 = 0.0f, ds = 0.0f, dl = 0.0f;   // (the columns past nc: zero, never read by a column that is kept)
        if (c < nc) {
            const X81& blk = x[c * NB + b];
            const int* q = reinterpret_cast<const int*>(blk.qs);
            int sum = 0, sq = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                sum = DP4A(0x01010101, q[k], sum);
                if constexpr (BOUND) sq = DP4A(q[k], q[k], sq);
            }
            d8 = __low2float(blk.ds);
            ds = d8 * (float) sum;
            dl = d8 * d8 * (float) sq;
        }
        sh.xdd[b][c] = d8;
        sh.xs[b][c] = ds;
        if constexpr (BOUND) sh.xx[b][c] = dl;
    }
    __syncthreads();
    const int r = lane >> 2, t = lane & 3;
    for (; tile < n_tiles; tile += (int) gridDim.x) {
        uint4 wn[NW];
        uint32_t sn[NW];
        const bool more = tile + (int) gridDim.x < n_tiles;
        if (more) {
            const size_t base = ((size_t) (tile + (int) gridDim.x) * kNw4 + warp * NW) * 32 + lane;
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                wn[j] = __ldcs(wq + base + (size_t) j * 32);
                sn[j] = __ldcs(sc + base + (size_t) j * 32);
            }
        }
        float acc[GROUPS][4][2], bnd[GROUPS][4][2];   // column group, row 8 * i + r, column 2t / 2t + 1
#pragma unroll
        for (int cg = 0; cg < GROUPS; ++cg)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[cg][i][0] = acc[cg][i][1] = 0.0f;
                if constexpr (BOUND) bnd[cg][i][0] = bnd[cg][i][1] = 0.0f;
            }
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            const int w4 = warp * NW + j;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int g = 2 * w4 + h;
                const uint32_t wa = h ? w[j].z : w[j].x, wb = h ? w[j].w : w[j].y;
                uint32_t a[2][4];
                float sg[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int src = 8 * i + r;
                    const uint32_t v0 = __shfl_sync(0xffffffffu, wa, src), v1 = __shfl_sync(0xffffffffu, wb, src);
                    a[i >> 1][i & 1] = (v0 >> (2 * t)) & 0x03030303u;
                    a[i >> 1][2 + (i & 1)] = (v1 >> (2 * t)) & 0x03030303u;
                    const uint32_t sw = __shfl_sync(0xffffffffu, s[j], src);
                    sg[i] = __half2float(__ushort_as_half((unsigned short) (h ? (sw >> 16) : (sw & 0xffff))));
                }
#pragma unroll
                for (int cg = 0; cg < GROUPS; ++cg) {
                    const int col = cg * 8 + r;
                    int bw0 = 0, bw1 = 0;
                    if (col < nc) {
                        const int* q = reinterpret_cast<const int*>(x[col * NB + g].qs);
                        bw0 = __ldg(q + t);
                        bw1 = __ldg(q + 4 + t);
                    }
                    const float2 dd = *reinterpret_cast<const float2*>(&sh.xdd[g][cg * 8 + 2 * t]);
                    const float2 xx = *reinterpret_cast<const float2*>(&sh.xs[g][cg * 8 + 2 * t]);
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                     : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                                     : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(bw0), "r"(bw1));
                        acc[cg][mi * 2][0] += sg[mi * 2] * (dd.x * (float) d0 - 1.5f * xx.x);
                        acc[cg][mi * 2][1] += sg[mi * 2] * (dd.y * (float) d1 - 1.5f * xx.y);
                        acc[cg][mi * 2 + 1][0] += sg[mi * 2 + 1] * (dd.x * (float) d2 - 1.5f * xx.x);
                        acc[cg][mi * 2 + 1][1] += sg[mi * 2 + 1] * (dd.y * (float) d3 - 1.5f * xx.y);
                    }
                    if constexpr (BOUND) {
                        const float2 ll = *reinterpret_cast<const float2*>(&sh.xx[g][cg * 8 + 2 * t]);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            bnd[cg][i][0] += sg[i] * sg[i] * ll.x;
                            bnd[cg][i][1] += sg[i] * sg[i] * ll.y;
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int cc = 0; cc < 2; ++cc)
#pragma unroll
                for (int cg = 0; cg < GROUPS; ++cg) {
                    sh.red[warp][cg * 8 + 2 * t + cc][8 * i + r] = acc[cg][i][cc];
                    if constexpr (BOUND) sh.red2[warp][cg * 8 + 2 * t + cc][8 * i + r] = bnd[cg][i][cc];
                }
        __syncthreads();
        for (int c = warp; c < nc; c += 4) {
            float v = sh.red[0][c][lane] + sh.red[1][c][lane] + sh.red[2][c][lane] + sh.red[3][c][lane], b = 0.0f;
            if constexpr (BOUND) b = sh.red2[0][c][lane] + sh.red2[1][c][lane] + sh.red2[2][c][lane] + sh.red2[3][c][lane];
            if (tile * 32 + lane >= n_rows) v = __int_as_float(0xff800000);
            take(c, tile, v, b);
        }
        __syncthreads();   // the next tile's red[] writes follow this tile's reads
#pragma unroll
        for (int j = 0; j < NW; ++j) { w[j] = more ? wn[j] : w[j]; s[j] = more ? sn[j] : s[j]; }
    }
}

// One warp, lane = row of tile `tile` with score v: the tile's PER best (value, row) into out[0 .. PER), the lower row
// first on a tie.  A lane's rank is the number of rows before it in that order; the entries past the finite scores read
// (-inf, the tile's first row).
template <int PER>
__device__ __forceinline__ void tile_best(float v, int tile, float2* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const float ninf = __int_as_float(0xff800000);
    int rank = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float vj = __shfl_sync(0xffffffffu, v, j);
        rank += (vj > v) || (vj == v && j < lane);
    }
    const int nf = __popc(__ballot_sync(0xffffffffu, v > ninf));
    if (v > ninf && rank < PER) out[rank] = make_float2(v, __int_as_float(tile * 32 + lane));
    if (lane < PER && lane >= nf) out[lane] = make_float2(ninf, __int_as_float(tile * 32));
}

}  // namespace
}  // namespace basalt::kernels::px
