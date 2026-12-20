// src/kernels/cuda/tile_gemm.cu - see include/basalt/kernels/tile_gemm.hpp and docs/design/tile-format.md.
//
// The matrix is cut into the tensor cores' smallest blocks (16 rows x 32 values of Q4_K, one m16n8k32 each; 16 rows x
// 16 values of Q6_K, one m16n8k16 each: one Q6_K scale group), the blocks grouped along the row (a group is a lane's 16
// bytes, or 16 + 8 for Q6_K: its A fragments of 2 or 4 blocks), multiplied asynchronously and the answers assembled into
// the output. Both formats take 4 groups a super-block and run through the same kernels; a format (Q4KFmt, Q6KFmt) only
// says how a lane's bytes become A registers, which Q8_1 bytes are B, which mma, and the scales:
//
//   - a block of 4 warps takes 4 row tiles (64 rows) over one run of super-blocks; grid.y splits K across blocks when
//     the matrix has too few row tiles to keep every multiprocessor busy;
//   - everything a super-block needs streams through one ring of kStages stages in shared memory with cp.async: each
//     warp's weights (2048 bytes of Q4_K, 3072 of Q6_K) and scales (320, 288), and the window's activations (each
//     token's 8 Q8_1 blocks, 288 bytes), which the 4 warps share; the weights and scales of the first stages go before
//     pdl_wait (they do not depend on the kernel before), the activations after it;
//   - while the tensor cores multiply one stage, the next ones are on their way;
//   - Q4_K's minimum term takes each block's sum of its values from the Q8_1 blocks (their ds, as MMQ reads it); Q6_K's
//     weights are q - 32 as signed bytes, exact, so it has none;
//   - each warp's sums are its rows' whole answers for its run of K; with K split, every block writes its run's sums
//     and the last to finish (a ticket) adds them in block order.
//
// A token's arithmetic never depends on the others in the window, and the split depends on the matrix and the card
// only: a token's output is the same bits alone and in any window of the same kernel.
#include "basalt/kernels/tile_gemm.hpp"
#include "basalt/kernels/tile_format.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace basalt::kernels::tiles {
namespace {

constexpr int kWarps = 4;                          // row tiles a block
constexpr int kGroups = 4;                         // groups a super-block (both formats)
constexpr int kQ81Bytes = 36;                      // a Q8_1 block: half2 ds, 32 int8
constexpr int kActToken = 8 * kQ81Bytes;           // a token's activations of one super-block: 288

__device__ __forceinline__ void cp16(void* smem, const void* gmem) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// D = A (16 x 32, u8, row) * B (32 x 8, s8, col), int32, C = 0
__device__ __forceinline__ void mma_u8s8(const uint32_t (&a)[4], int b0, int b1, int (&d)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
// D = A (16 x 16, s8, row) * B (16 x 8, s8, col), int32, C = 0
__device__ __forceinline__ void mma_s8s8_k16(const uint32_t (&a)[2], int b, int (&d)[4]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b), "r"(0));
}

// ---- the formats. A group is a lane's share of 64 values of a row tile; unit u of group c is one mma.

// Q4_K: a group is a pair (2 blocks of 32, the lane's 16 bytes: the first block's A in the low nibbles, the second's in the
// high ones); unit u reads Q8_1 block 2c + u whole (B: two registers); the row's d, dmin and 8 scales and minimums
struct Q4KFmt {
    static constexpr int kGroup = kPairBytes;
    static constexpr int kUnits = 2;
    static constexpr int kScales = kScaleTileBytes;
    static constexpr int kScaleRow = kScaleRowBytes;
    static constexpr int kA = 4, kB = 2;
    static constexpr bool kMins = true;
    struct Regs {
        uint32_t w[4];
    };
    struct Row {
        float d, dmin;
        const uint8_t* p;
    };
    __device__ static Regs load(const uint8_t* group, int lane) {
        const uint4 v = *reinterpret_cast<const uint4*>(group + lane * 16);
        return {{v.x, v.y, v.z, v.w}};
    }
    __device__ static void a_of(const Regs& r, int u, uint32_t (&a)[kA]) {
#pragma unroll
        for (int k = 0; k < 4; ++k) a[k] = u ? (r.w[k] >> 4) & 0x0F0F0F0Fu : r.w[k] & 0x0F0F0F0Fu;
    }
    __device__ static int block_of(int c, int u) { return 2 * c + u; }
    __device__ static void b_of(const uint8_t* blk, int u, int q, int (&b)[kB]) {
        (void) u;
        b[0] = *reinterpret_cast<const int*>(blk + 4 + 4 * q);
        b[1] = *reinterpret_cast<const int*>(blk + 4 + 16 + 4 * q);
    }
    __device__ static void mma(const uint32_t (&a)[kA], const int (&b)[kB], int (&d)[4]) { mma_u8s8(a, b[0], b[1], d); }
    __device__ static Row row(const uint8_t* p) {
        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(p));
        return {dm.x, dm.y, p};
    }
    // unit u of group c: its scale d * sc and its minimum dmin * m
    __device__ static float2 scale(const Row& r, int c, int u) {
        const int j = 2 * c + u;
        return make_float2(r.d * (float) r.p[4 + j], r.dmin * (float) r.p[12 + j]);
    }
};

// Q6_K: a group is a segment (4 blocks of 16, tile_format.hpp: the lane's 16 low bytes hold its 8 registers' low
// nibbles, its 8 high bytes their top 2 bits); unit u is registers 2u, 2u + 1 (rows g, g + 8), q - 32 per byte, and reads
// half u % 2 of Q8_1 block 2c + u / 2 (B: one register); the row's d and 16 int8 scales
struct Q6KFmt {
    static constexpr int kGroup = kQ6SegBytes;
    static constexpr int kUnits = 4;
    static constexpr int kScales = kQ6ScaleTileBytes;
    static constexpr int kScaleRow = kQ6ScaleRowBytes;
    static constexpr int kA = 2, kB = 1;
    static constexpr bool kMins = false;
    struct Regs {
        uint32_t lo[4], hi[2];
    };
    struct Row {
        float d;
        const int8_t* sc;
    };
    __device__ static Regs load(const uint8_t* group, int lane) {
        const uint4 v = *reinterpret_cast<const uint4*>(group + lane * 16);
        const uint2 h = *reinterpret_cast<const uint2*>(group + 512 + lane * 8);
        return {{v.x, v.y, v.z, v.w}, {h.x, h.y}};
    }
    __device__ static void a_of(const Regs& r, int u, uint32_t (&a)[kA]) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int i = 2 * u + k;
            const uint32_t nib = (i < 4 ? r.lo[i] : r.lo[i - 4] >> 4) & 0x0F0F0F0Fu;
            const uint32_t top = ((r.hi[i / 4] >> (2 * (i % 4))) & 0x03030303u) << 4;
            a[k] = ((nib | top) + 0x60606060u) ^ 0x80808080u;   // 0..63 to q - 32 in each byte, no carries
        }
    }
    __device__ static int block_of(int c, int u) { return 2 * c + u / 2; }
    __device__ static void b_of(const uint8_t* blk, int u, int q, int (&b)[kB]) {
        b[0] = *reinterpret_cast<const int*>(blk + 4 + 16 * (u % 2) + 4 * q);
    }
    __device__ static void mma(const uint32_t (&a)[kA], const int (&b)[kB], int (&d)[4]) { mma_s8s8_k16(a, b[0], d); }
    __device__ static Row row(const uint8_t* p) {
        return {__half2float(*reinterpret_cast<const __half*>(p)), reinterpret_cast<const int8_t*>(p + 2)};
    }
    __device__ static float2 scale(const Row& r, int c, int u) { return make_float2(r.d * (float) r.sc[4 * c + u], 0.0f); }
};

// one unit's D into the sums: D's columns are tokens 2q and 2q + 1 (ds0, ds1: their Q8_1 block's scale d8 and sum),
// its rows g and g + 8 (s0, s1: their scale and minimum)
template <class F>
__device__ __forceinline__ void accumulate(float (&acc)[4], float2 ds0, float2 ds1, float2 s0, float2 s1, const int (&d)[4]) {
    if constexpr (F::kMins) {
        acc[0] += ds0.x * s0.x * (float) d[0] - s0.y * ds0.y;
        acc[1] += ds1.x * s0.x * (float) d[1] - s0.y * ds1.y;
        acc[2] += ds0.x * s1.x * (float) d[2] - s1.y * ds0.y;
        acc[3] += ds1.x * s1.x * (float) d[3] - s1.y * ds1.y;
    } else {
        acc[0] += ds0.x * s0.x * (float) d[0];
        acc[1] += ds1.x * s0.x * (float) d[1];
        acc[2] += ds0.x * s1.x * (float) d[2];
        acc[3] += ds1.x * s1.x * (float) d[3];
    }
}

// ---- windows of up to 16 tokens: a warp on a row tile, a super-block a stage

template <class F, int NT> struct StageLayout {
    static constexpr int tile_w = kGroups * F::kGroup;                   // a row tile's weights of one super-block
    static constexpr int weights = 0;
    static constexpr int scales = kWarps * tile_w;
    static constexpr int acts = scales + kWarps * F::kScales;
    static constexpr int bytes = acts + 8 * NT * kActToken;              // + 2304 a column tile
    static constexpr int stages = NT <= 4 ? 3 : 2;
    static constexpr int smem = stages * bytes;
    static_assert(tile_w % 512 == 0 && acts % 16 == 0 && bytes % 16 == 0 && F::kScales % 16 == 0, "16-byte copies");
    static_assert(F::kScales / 16 <= 32, "a lane's scale copy");
    static_assert(smem <= 99 * 1024, "an sm_120 block's shared memory");
};

// a warp's weights and scales of super-block sb into a stage
template <class F, int NT>
__device__ __forceinline__ void load_weights(uint8_t* stage, const uint8_t* w, const uint8_t* sc, int64_t supers, int64_t tile,
                                             int64_t sb, int warp, int lane) {
    using L = StageLayout<F, NT>;
    const uint8_t* wp = w + ((size_t) tile * (size_t) supers + (size_t) sb) * L::tile_w;
    uint8_t* dst = stage + L::weights + warp * L::tile_w;
#pragma unroll
    for (int p = 0; p < L::tile_w / 512; ++p) cp16(dst + (p * 32 + lane) * 16, wp + (size_t) (p * 32 + lane) * 16);
    if (lane < F::kScales / 16)
        cp16(stage + L::scales + warp * F::kScales + lane * 16,
             sc + ((size_t) tile * (size_t) supers + (size_t) sb) * F::kScales + (size_t) lane * 16);
}

// the window's activations of super-block sb into a stage: each token's 8 Q8_1 blocks (288 bytes), all 128 threads
template <class F, int NT>
__device__ __forceinline__ void load_acts(uint8_t* stage, const uint8_t* x, int64_t xblocks, int tokens, int64_t sb) {
    using L = StageLayout<F, NT>;
    constexpr int kParts = kActToken / 16;   // 18
    for (int i = threadIdx.x; i < tokens * kParts; i += kWarps * 32) {
        const int t = i / kParts, part = i % kParts;
        cp16(stage + L::acts + t * kActToken + part * 16,
             x + ((size_t) t * (size_t) xblocks + (size_t) sb * 8) * kQ81Bytes + (size_t) part * 16);
    }
}

template <class F, int NT>
__global__ void __launch_bounds__(kWarps * 32) tile_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ sc,
                                                           int64_t rows, int64_t cols, const uint8_t* __restrict__ x,
                                                           int tokens, float* __restrict__ y, float* __restrict__ ws,
                                                           int* __restrict__ tickets) {
    using L = StageLayout<F, NT>;
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int TOK = 8 * NT;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, q = lane % 4;
    const int64_t row_tiles = (rows + kTileRows - 1) / kTileRows;
    const int64_t tile = (int64_t) blockIdx.x * kWarps + warp;
    const bool mine = tile < row_tiles;   // a warp past the last tile only helps with the copies and the barriers
    const int64_t ksplit = gridDim.y, ky = blockIdx.y;
    const int64_t supers = cols / kSuper, xblocks = cols / 32;
    const int64_t s0 = supers * ky / ksplit, s1 = supers * (ky + 1) / ksplit;   // this block's super-blocks
    constexpr int kStages = L::stages;
    const auto stage_at = [&](int64_t s) { return smem + ((s - s0) % kStages) * L::bytes; };

    // the first stages: weights and scales before the wait (constant), activations after it; one group a stage
#pragma unroll
    for (int i = 0; i < kStages - 1; ++i)
        if (mine && s0 + i < s1) load_weights<F, NT>(stage_at(s0 + i), w, sc, supers, tile, s0 + i, warp, lane);
    pdl_wait();
#pragma unroll
    for (int i = 0; i < kStages - 1; ++i) {
        if (s0 + i < s1) load_acts<F, NT>(stage_at(s0 + i), x, xblocks, tokens, s0 + i);
        cp_commit();
    }

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;

    for (int64_t s = s0; s < s1; ++s) {
        // the stage kStages - 1 ahead goes on its way, then this one's copies are waited for (groups finish in order)
        const int64_t ahead = s + kStages - 1;
        if (ahead < s1) {
            if (mine) load_weights<F, NT>(stage_at(ahead), w, sc, supers, tile, ahead, warp, lane);
            load_acts<F, NT>(stage_at(ahead), x, xblocks, tokens, ahead);
        }
        cp_commit();
        cp_wait<kStages - 1>();
        __syncthreads();   // the activations came through every warp's copies
        const uint8_t* st = stage_at(s);
        if (mine) {
            const uint8_t* sbase = st + L::scales + warp * F::kScales;
            const typename F::Row R0 = F::row(sbase + g * F::kScaleRow), R1 = F::row(sbase + (g + 8) * F::kScaleRow);
#pragma unroll
            for (int c = 0; c < kGroups; ++c) {
                const typename F::Regs regs = F::load(st + L::weights + warp * L::tile_w + c * F::kGroup, lane);
#pragma unroll
                for (int u = 0; u < F::kUnits; ++u) {
                    const int j = F::block_of(c, u);
                    uint32_t a[F::kA];
                    F::a_of(regs, u, a);
                    const float2 sr0 = F::scale(R0, c, u), sr1 = F::scale(R1, c, u);
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        // B: token 8 nt + g's values of the unit
                        const int tg = 8 * nt + g;
                        int b[F::kB] = {};
                        if (tg < tokens) F::b_of(st + L::acts + tg * kActToken + j * kQ81Bytes, u, q, b);
                        int d[4];
                        F::mma(a, b, d);
                        // D's columns are tokens 8 nt + 2q and + 1: each one's Q8_1 block (d8, sum), as MMQ reads it
                        const int t0 = 8 * nt + 2 * q, t1 = t0 + 1;
                        const float2 ds0 = t0 < tokens ? __half22float2(*reinterpret_cast<const half2*>(st + L::acts + t0 * kActToken + j * kQ81Bytes)) : make_float2(0.0f, 0.0f);
                        const float2 ds1 = t1 < tokens ? __half22float2(*reinterpret_cast<const half2*>(st + L::acts + t1 * kActToken + j * kQ81Bytes)) : make_float2(0.0f, 0.0f);
                        accumulate<F>(acc[nt], ds0, ds1, sr0, sr1, d);
                    }
                }
            }
        }
        __syncthreads();   // the stage is read: the next copies may overwrite it
    }
    cp_wait<0>();

    // the answers: rows g and g + 8 of the warp's tile, tokens 8 nt + 2q and + 1
    const auto put = [&](float* dst, int64_t ld_tok, bool bounds) {
        if (!mine) return;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = g + (i >= 2 ? 8 : 0), t = 8 * nt + 2 * q + (i & 1);
                const int64_t row = tile * kTileRows + r;
                if (bounds && (row >= rows || t >= tokens)) continue;
                dst[(size_t) t * (size_t) ld_tok + (size_t) (bounds ? row : r)] = acc[nt][i];
            }
    };
    if (ksplit == 1) {
        put(y, rows, true);
        return;
    }
    // K split: this block's sums to the workspace ([ky][tile][token][16 rows]); the last block of the row tiles adds
    // them in block order
    put(ws + ((size_t) ky * (size_t) row_tiles + (size_t) (mine ? tile : 0)) * 16 * TOK, 16, false);
    __threadfence();
    __syncthreads();
    __shared__ int last;
    if (threadIdx.x == 0) last = atomicAdd(&tickets[blockIdx.x], 1) == (int) ksplit - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (mine) {
        for (int i = lane; i < 16 * TOK; i += 32) {
            const int t = i / 16, r = i % 16;
            const int64_t row = tile * kTileRows + r;
            if (row >= rows || t >= tokens) continue;
            float v = 0.0f;
            for (int64_t k = 0; k < ksplit; ++k) v += ws[((size_t) k * (size_t) row_tiles + (size_t) tile) * 16 * TOK + (size_t) i];
            y[(size_t) t * (size_t) rows + (size_t) row] = v;
        }
    }
    if (threadIdx.x == 0) tickets[blockIdx.x] = 0;
}

// ---- windows of more than 16 tokens (prompt chunks): each warp on kWideRows row tiles, half a super-block a stage
//
// A block is 4 warps on 4 x kWideRows row tiles; each B fragment, each token's scale and sum read from shared memory
// serve kWideRows products. A stage is half a super-block (2 groups: 128 values), so the 64 tokens of a call fit with
// kWideStages stages: 8 row tiles' weights (1 KiB each of Q4_K, 1.5 of Q6_K) and scales (the super-block's, again every
// half) and 64 tokens' 4 Q8_1 blocks (144 bytes each). A wider window runs in calls of 64 tokens, each token's
// arithmetic the same in any of them; the split of K depends on the matrix and the card only.
constexpr int kWideRows = 2;
constexpr int kWideTokens = 64;
constexpr int kWideStages = 2;
constexpr int kWideTiles = kWarps * kWideRows;                        // row tiles a block
constexpr int kHalfAct = 4 * kQ81Bytes;                               // a token's half super-block: 144
template <class F> struct WideLayout {
    static constexpr int half_w = 2 * F::kGroup;                      // a row tile's half super-block
    static constexpr int weights = 0;
    static constexpr int scales = kWideTiles * half_w;
    static constexpr int acts = scales + kWideTiles * F::kScales;
    static constexpr int bytes = acts + kWideTokens * kHalfAct;
    static constexpr int smem = kWideStages * bytes;
    static_assert(half_w % 512 == 0 && acts % 16 == 0 && bytes % 16 == 0, "16-byte copies");
    static_assert(smem <= 99 * 1024, "an sm_120 block's shared memory");
};

int wide_ksplit(int64_t rows, int64_t cols, int sms) {
    const int64_t row_tiles = (rows + kTileRows - 1) / kTileRows, supers = cols / kSuper;
    const int64_t blocks = (row_tiles + kWideTiles - 1) / kWideTiles;
    const int64_t want = (2 * (int64_t) std::max(1, sms) + blocks - 1) / blocks;   // about 2 blocks a multiprocessor
    return (int) std::max<int64_t>(1, std::min<int64_t>(want, supers));
}

template <class F>
__global__ void __launch_bounds__(kWarps * 32) wide_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ sc,
                                                           int64_t rows, int64_t cols, const uint8_t* __restrict__ x,
                                                           int tokens, float* __restrict__ y, float* __restrict__ ws,
                                                           int* __restrict__ tickets) {
    using L = WideLayout<F>;
    extern __shared__ __align__(16) uint8_t wsm[];
    constexpr int NT = kWideTokens / 8, MT = kWideRows, TOK = kWideTokens;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, q = lane % 4;
    const int64_t row_tiles = (rows + kTileRows - 1) / kTileRows;
    const int64_t tile0 = (int64_t) blockIdx.x * kWideTiles;        // the block's first row tile
    const int64_t ksplit = gridDim.y, ky = blockIdx.y;
    const int64_t supers = cols / kSuper, xblocks = cols / 32;
    const int64_t h0 = 2 * (supers * ky / ksplit), h1 = 2 * (supers * (ky + 1) / ksplit);   // this block's half super-blocks
    const auto stage_at = [&](int64_t h) { return wsm + ((h - h0) % kWideStages) * L::bytes; };

    // a warp's kWideRows row tiles' weights of half h and their scales
    const auto load_weights = [&](int64_t h) {
        uint8_t* st = stage_at(h);
        const int64_t sb = h / 2;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int lt = warp * MT + m;
            const int64_t t = tile0 + lt;
            if (t >= row_tiles) continue;
            const uint8_t* src = w + ((size_t) t * (size_t) supers + (size_t) sb) * (kGroups * F::kGroup) + (size_t) (h % 2) * L::half_w;
#pragma unroll
            for (int p = 0; p < L::half_w / 512; ++p)
                cp16(st + L::weights + lt * L::half_w + (p * 32 + lane) * 16, src + (size_t) (p * 32 + lane) * 16);
        }
        for (int i = lane; i < MT * (F::kScales / 16); i += 32) {
            const int m = i / (F::kScales / 16), part = i % (F::kScales / 16);
            const int lt = warp * MT + m;
            const int64_t t = tile0 + lt;
            if (t < row_tiles)
                cp16(st + L::scales + lt * F::kScales + part * 16,
                     sc + ((size_t) t * (size_t) supers + (size_t) sb) * F::kScales + (size_t) part * 16);
        }
    };
    // the call's tokens' 4 Q8_1 blocks of half h (144 bytes each), all 128 threads
    const auto load_acts = [&](int64_t h) {
        uint8_t* st = stage_at(h);
        const int64_t b0 = 8 * (h / 2) + 4 * (h % 2);
        for (int i = threadIdx.x; i < tokens * (kHalfAct / 16); i += kWarps * 32) {
            const int t = i / (kHalfAct / 16), part = i % (kHalfAct / 16);
            cp16(st + L::acts + t * kHalfAct + part * 16, x + ((size_t) t * (size_t) xblocks + (size_t) b0) * kQ81Bytes + (size_t) part * 16);
        }
    };

#pragma unroll
    for (int i = 0; i < kWideStages - 1; ++i)
        if (h0 + i < h1) load_weights(h0 + i);
    pdl_wait();
#pragma unroll
    for (int i = 0; i < kWideStages - 1; ++i) {
        if (h0 + i < h1) load_acts(h0 + i);
        cp_commit();
    }

    float acc[MT][NT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][nt][i] = 0.0f;

    for (int64_t h = h0; h < h1; ++h) {
        const int64_t ahead = h + kWideStages - 1;
        if (ahead < h1) {
            load_weights(ahead);
            load_acts(ahead);
        }
        cp_commit();
        cp_wait<kWideStages - 1>();
        __syncthreads();
        const uint8_t* st = stage_at(h);
        const int half = (int) (h % 2);
#pragma unroll
        for (int pp = 0; pp < 2; ++pp) {   // the half's two groups
            const int c = 2 * half + pp;   // the group within the super-block
            typename F::Regs regs[MT];
            typename F::Row R[MT][2];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int lt = warp * MT + m;
                regs[m] = F::load(st + L::weights + lt * L::half_w + pp * F::kGroup, lane);
                const uint8_t* sbase = st + L::scales + lt * F::kScales;
                R[m][0] = F::row(sbase + g * F::kScaleRow);
                R[m][1] = F::row(sbase + (g + 8) * F::kScaleRow);
            }
#pragma unroll
            for (int u = 0; u < F::kUnits; ++u) {
                const int jj = F::block_of(pp, u);   // the Q8_1 block within the half
                uint32_t a[MT][F::kA];
                float2 sr[MT][2];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    F::a_of(regs[m], u, a[m]);
                    sr[m][0] = F::scale(R[m][0], c, u);
                    sr[m][1] = F::scale(R[m][1], c, u);
                }
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const int tg = 8 * nt + g;
                    int b[F::kB] = {};
                    if (tg < tokens) F::b_of(st + L::acts + tg * kHalfAct + jj * kQ81Bytes, u, q, b);
                    const int t0 = 8 * nt + 2 * q, t1 = t0 + 1;   // Q8_1's (d8, sum) of the two tokens' block
                    const float2 ds0 = t0 < tokens ? __half22float2(*reinterpret_cast<const half2*>(st + L::acts + t0 * kHalfAct + jj * kQ81Bytes)) : make_float2(0.0f, 0.0f);
                    const float2 ds1 = t1 < tokens ? __half22float2(*reinterpret_cast<const half2*>(st + L::acts + t1 * kHalfAct + jj * kQ81Bytes)) : make_float2(0.0f, 0.0f);
#pragma unroll
                    for (int m = 0; m < MT; ++m) {   // one B fragment, kWideRows products
                        int d[4];
                        F::mma(a[m], b, d);
                        accumulate<F>(acc[m][nt], ds0, ds1, sr[m][0], sr[m][1], d);
                    }
                }
            }
        }
        __syncthreads();
    }
    cp_wait<0>();

    const auto put = [&](int m, float* dst, int64_t ld_tok, bool bounds) {
        const int64_t tile = tile0 + warp * MT + m;
        if (tile >= row_tiles) return;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = g + (i >= 2 ? 8 : 0), t = 8 * nt + 2 * q + (i & 1);
                const int64_t row = tile * kTileRows + r;
                if (bounds && (row >= rows || t >= tokens)) continue;
                dst[(size_t) t * (size_t) ld_tok + (size_t) (bounds ? row : r)] = acc[m][nt][i];
            }
    };
    if (ksplit == 1) {
#pragma unroll
        for (int m = 0; m < MT; ++m) put(m, y, rows, true);
        return;
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int64_t tile = tile0 + warp * MT + m;
        if (tile < row_tiles) put(m, ws + ((size_t) ky * (size_t) row_tiles + (size_t) tile) * 16 * TOK, 16, false);
    }
    __threadfence();
    __syncthreads();
    __shared__ int last;
    if (threadIdx.x == 0) last = atomicAdd(&tickets[blockIdx.x], 1) == (int) ksplit - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int m = 0; m < MT; ++m) {
        const int64_t tile = tile0 + warp * MT + m;
        if (tile >= row_tiles) continue;
        for (int i = lane; i < 16 * TOK; i += 32) {
            const int t = i / 16, rr = i % 16;
            const int64_t row = tile * kTileRows + rr;
            if (row >= rows || t >= tokens) continue;
            float v = 0.0f;
            for (int64_t k = 0; k < ksplit; ++k) v += ws[((size_t) k * (size_t) row_tiles + (size_t) tile) * 16 * TOK + (size_t) i];
            y[(size_t) t * (size_t) rows + (size_t) row] = v;
        }
    }
    if (threadIdx.x == 0) tickets[blockIdx.x] = 0;
}

template <class F, int NT>
void launch(dim3 grid, cudaStream_t s, const uint8_t* w, const uint8_t* sc, int64_t rows, int64_t cols, const uint8_t* x,
            int tokens, float* y, float* ws, int* tickets) {
    const size_t smem = (size_t) StageLayout<F, NT>::smem;
    // asked for every width: a kernel's own shared int is past the 48 KiB a launch gets unasked
    static const bool opted =
        cudaFuncSetAttribute(tile_kernel<F, NT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem) == cudaSuccess;
    (void) opted;
    launch_pdl(tile_kernel<F, NT>, grid, dim3(kWarps * 32), smem, s, w, sc, rows, cols, x, tokens, y, ws, tickets);
}

template <class F>
bool run(const void* weights, const void* scales, int64_t rows, int64_t cols, const void* x_q8_1, int tokens, float* y,
         float* workspace, int* tickets, int sms, cudaStream_t s) {
    const int64_t row_tiles = (rows + kTileRows - 1) / kTileRows;
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* sc = static_cast<const uint8_t*>(scales);
    const auto* x = static_cast<const uint8_t*>(x_q8_1);
    if (tokens <= 16) {
        const int ksplit = tile_ksplit(rows, cols, sms);
        if (ksplit > 1 && (workspace == nullptr || tickets == nullptr)) return false;
        const dim3 grid((unsigned) ((row_tiles + kWarps - 1) / kWarps), (unsigned) ksplit);
        if (tokens <= 8) launch<F, 1>(grid, s, w, sc, rows, cols, x, tokens, y, workspace, tickets);
        else launch<F, 2>(grid, s, w, sc, rows, cols, x, tokens, y, workspace, tickets);
    } else {   // a prompt chunk's slice or a wide window: calls of 64 tokens on the wide kernel
        const int kw = wide_ksplit(rows, cols, sms);
        if (kw > 1 && (workspace == nullptr || tickets == nullptr)) return false;
        static const bool opted = cudaFuncSetAttribute(wide_kernel<F>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       WideLayout<F>::smem) == cudaSuccess;
        (void) opted;
        const dim3 gw((unsigned) ((row_tiles + kWideTiles - 1) / kWideTiles), (unsigned) kw);
        const size_t row_q = (size_t) (cols / 32) * kQ81Bytes;
        for (int t0 = 0; t0 < tokens; t0 += kWideTokens)
            launch_pdl(wide_kernel<F>, gw, dim3(kWarps * 32), (size_t) WideLayout<F>::smem, s, w, sc, rows, cols,
                       x + (size_t) t0 * row_q, std::min(kWideTokens, tokens - t0), y + (size_t) t0 * (size_t) rows, workspace,
                       tickets);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

// q4k_to_tiles on the card (tile_format.cpp, byte for byte): each output byte of the weights is one Q4_K byte, each
// row's 20 scale bytes its d and dmin as stored and its 8 scales and minimums unpacked
__global__ void q4k_repack_kernel(const uint8_t* __restrict__ raw, int64_t rows, int64_t cols, uint8_t* __restrict__ w,
                                  uint8_t* __restrict__ sc) {
    const int64_t pairs = cols / kPair, supers = cols / kSuper, row_bytes = supers * kQ4KBytes;
    const int64_t row_tiles = (rows + kTileRows - 1) / kTileRows;
    const int64_t nw = row_tiles * pairs * kPairBytes, ns = row_tiles * supers * kTileRows;
    const int64_t step = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < nw; i += step) {
        const int64_t tp = i / kPairBytes, t = tp / pairs, p = tp % pairs;
        const int within = (int) (i % kPairBytes), l = within / 16, j = within % 16;
        const int64_t row = t * kTileRows + l / 4 + (((j / 4) & 1) ? 8 : 0);
        const int col = 4 * (l % 4) + (j % 4) + (j >= 8 ? 16 : 0);
        w[i] = row < rows ? raw[row * row_bytes + (p / 4) * kQ4KBytes + 16 + 32 * (p % 4) + col] : 0;
    }
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < ns; i += step) {
        const int64_t ts = i / kTileRows, t = ts / supers, sb = ts % supers;
        const int r = (int) (i % kTileRows);
        const int64_t row = t * kTileRows + r;
        uint8_t* o = sc + ts * kScaleTileBytes + r * kScaleRowBytes;
        if (row >= rows) {
            for (int k = 0; k < kScaleRowBytes; ++k) o[k] = 0;
            continue;
        }
        const uint8_t* b = raw + row * row_bytes + sb * kQ4KBytes;
        for (int k = 0; k < 4; ++k) o[k] = b[k];
        const uint8_t* q = b + 4;
        for (int jj = 0; jj < 8; ++jj) {
            uint8_t s_, m_;
            if (jj < 4) {
                s_ = q[jj] & 63;
                m_ = q[jj + 4] & 63;
            } else {
                s_ = (uint8_t) ((q[jj + 4] & 0xF) | ((q[jj - 4] >> 6) << 4));
                m_ = (uint8_t) ((q[jj + 4] >> 4) | ((q[jj] >> 6) << 4));
            }
            o[4 + jj] = s_;
            o[12 + jj] = m_;
        }
    }
}

// value k (0..255) of a Q6_K block: its 6 bits
__device__ __forceinline__ int q6_value(const uint8_t* b, int k) {
    const int n = k / 128, kk = k % 128, part = kk / 32, l = kk % 32;
    const uint8_t ql = b[64 * n + l + (part & 1) * 32], qh = b[128 + 32 * n + l];
    return ((part < 2 ? ql : ql >> 4) & 0xF) | (((qh >> (2 * part)) & 3) << 4);
}

// q6k_to_tiles on the card (tile_format.cpp, byte for byte): a low byte of lane l holds registers r and r + 4's low
// nibbles of one value, a high byte the top bits of one value of registers 4h .. 4h + 3; each row's 18 scale bytes its
// d and 16 scales as stored
__global__ void q6k_repack_kernel(const uint8_t* __restrict__ raw, int64_t rows, int64_t cols, uint8_t* __restrict__ w,
                                  uint8_t* __restrict__ sc) {
    const int64_t supers = cols / kSuper, row_bytes = supers * kQ6KBytes;
    const int64_t row_tiles = (rows + kTileRows - 1) / kTileRows;
    const int64_t nw = row_tiles * supers * kQ6SuperBytes, ns = row_tiles * supers * kTileRows;
    const int64_t step = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < nw; i += step) {
        const int64_t ts = i / kQ6SuperBytes, t = ts / supers, sb = ts % supers;
        const int within = (int) (i % kQ6SuperBytes), s = within / kQ6SegBytes, o = within % kQ6SegBytes;
        // register r's value b of lane l: row g (+ 8 for odd r), column 64 s + 16 (r / 2) + 4 q + b of the super-block
        const auto value = [&](int l, int r, int b) {
            const int64_t row = t * kTileRows + l / 4 + ((r & 1) ? 8 : 0);
            if (row >= rows) return 0;
            return q6_value(raw + row * row_bytes + sb * kQ6KBytes, 64 * s + 16 * (r / 2) + 4 * (l % 4) + b);
        };
        uint8_t out = 0;
        if (o < 512) {
            const int l = o / 16, j = o % 16, r = j / 4, b = j % 4;
            out = (uint8_t) ((value(l, r, b) & 0xF) | ((value(l, r + 4, b) & 0xF) << 4));
        } else {
            const int l = (o - 512) / 8, j = (o - 512) % 8, h = j / 4, b = j % 4;
            for (int r = 0; r < 4; ++r) out = (uint8_t) (out | (((value(l, 4 * h + r, b) >> 4) & 3) << (2 * r)));
        }
        w[i] = out;
    }
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < ns; i += step) {
        const int64_t ts = i / kTileRows, t = ts / supers, sb = ts % supers;
        const int r = (int) (i % kTileRows);
        const int64_t row = t * kTileRows + r;
        uint8_t* o = sc + ts * kQ6ScaleTileBytes + r * kQ6ScaleRowBytes;
        if (row >= rows) {
            for (int k = 0; k < kQ6ScaleRowBytes; ++k) o[k] = 0;
            continue;
        }
        const uint8_t* b = raw + row * row_bytes + sb * kQ6KBytes;
        o[0] = b[208];
        o[1] = b[209];
        for (int k = 0; k < 16; ++k) o[2 + k] = b[192 + k];
    }
}

// The unpackers: one warp per (row tile, super-block). Its tile bytes (weights and scales, contiguous in the tile
// arrays) are read whole into shared memory in 4-byte words, then the 16 rows' GGUF blocks are written from there.
constexpr int kUnpackWarps = 4;

// q4k_from_tiles: a weight byte of column x of blocks 2c and 2c + 1 (row rt of its tile) is lane 4 (rt % 8) + (x % 16) / 4's
// byte (x >= 16 ? 8 : 0) + (rt >= 8 ? 4 : 0) + x % 4 of pair 4 sb + c, so four columns are one aligned word of a lane and
// a row block's 144 bytes go out as 9 16-byte words (the block starts 16-byte aligned: 144 = 9 x 16); the 12 scale
// bytes are the 6-bit scales and minimums packed back as Q4_K stores them
__global__ void __launch_bounds__(32 * kUnpackWarps) q4k_unpack_kernel(const uint32_t* __restrict__ w, const uint32_t* __restrict__ sc,
                                                                       int64_t rows, int supers, int64_t units,
                                                                       uint8_t* __restrict__ raw) {
    constexpr int kWords = 4 * kPairBytes / 4, kScaleWords = kScaleTileBytes / 4;
    __shared__ uint32_t sw[kUnpackWarps][kWords];
    __shared__ uint32_t ss[kUnpackWarps][kScaleWords];
    const int wi = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int64_t u = (int64_t) blockIdx.x * kUnpackWarps + wi;   // t * supers + sb: pairs 4u .. 4u + 3, scale tile u
    if (u >= units) return;
    for (int i = lane; i < kWords; i += 32) sw[wi][i] = __ldg(w + u * kWords + i);
    for (int i = lane; i < kScaleWords; i += 32) ss[wi][i] = __ldg(sc + u * kScaleWords + i);
    __syncwarp();
    const int64_t t = u / supers, sb = u % supers, row_bytes = (int64_t) supers * kQ4KBytes;
    const uint8_t* sbytes = reinterpret_cast<const uint8_t*>(ss[wi]);
    for (int i = lane; i < kTileRows * 9; i += 32) {
        const int rt = i / 9, q = i % 9;
        const int64_t row = t * kTileRows + rt;
        if (row >= rows) continue;
        uint32_t o[4];
        if (q == 0) {   // d, dmin, then the scales: from the row's d, dmin, 8 scales, 8 minimums
            const uint8_t* sr = sbytes + rt * kScaleRowBytes;
            uint8_t hb[16];
            for (int k = 0; k < 4; ++k) {
                hb[k] = sr[k];
                hb[4 + k] = (uint8_t) (sr[4 + k] | ((sr[8 + k] >> 4) << 6));
                hb[8 + k] = (uint8_t) (sr[12 + k] | ((sr[16 + k] >> 4) << 6));
                hb[12 + k] = (uint8_t) ((sr[8 + k] & 0xF) | ((sr[16 + k] & 0xF) << 4));
            }
            for (int k = 0; k < 4; ++k)
                o[k] = (uint32_t) hb[4 * k] | ((uint32_t) hb[4 * k + 1] << 8) | ((uint32_t) hb[4 * k + 2] << 16) | ((uint32_t) hb[4 * k + 3] << 24);
        } else {   // weight bytes 16 (q - 1) .. + 15: pair c, columns x0 .. x0 + 15
            const int c = (q - 1) / 2, x0 = ((q - 1) % 2) * 16;
            const int base = c * kPairBytes + 4 * (rt % 8) * 16 + (x0 >= 16 ? 8 : 0) + (rt >= 8 ? 4 : 0);
            for (int k = 0; k < 4; ++k) o[k] = sw[wi][(base + 16 * k) / 4];
        }
        *reinterpret_cast<uint4*>(raw + row * row_bytes + sb * kQ4KBytes + 16 * q) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

// values v0 .. v0 + 3 (v0 % 4 == 0, 6 bits each, one a byte) of row rt of a row tile's Q6_K super-block, from its 3072
// tile bytes as words (q6k_tile_value): one word of low nibbles and one of top bits, as the product builds its registers
__device__ __forceinline__ uint32_t q6_tile_values4(const uint32_t* super, int rt, int v0) {
    const int s = v0 / 64, kb = (v0 % 64) / 16, q = (v0 % 16) / 4;
    const int r = 2 * kb + (rt >= 8 ? 1 : 0), l = 4 * (rt % 8) + q;
    const uint32_t* seg = super + s * (kQ6SegBytes / 4);
    const uint32_t lo = seg[l * 4 + r % 4], hi = seg[128 + l * 2 + r / 4];
    return ((r < 4 ? lo : lo >> 4) & 0x0F0F0F0Fu) | (((hi >> (2 * (r % 4))) & 0x03030303u) << 4);
}

// q6k_from_tiles: a row block's 210 bytes are 32 words of ql (two values' low nibbles a byte), 16 of qh (four values'
// top bits a byte), 4 of int8 scales and d; each word goes out as two 2-byte words (the block starts 2-byte aligned)
__global__ void __launch_bounds__(32 * kUnpackWarps) q6k_unpack_kernel(const uint32_t* __restrict__ w, const uint32_t* __restrict__ sc,
                                                                       int64_t rows, int supers, int64_t units,
                                                                       uint8_t* __restrict__ raw) {
    constexpr int kWords = kQ6SuperBytes / 4, kScaleWords = kQ6ScaleTileBytes / 4, kItems = 32 + 16 + 4 + 1;
    __shared__ uint32_t sw[kUnpackWarps][kWords];
    __shared__ uint32_t ss[kUnpackWarps][kScaleWords];
    const int wi = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int64_t u = (int64_t) blockIdx.x * kUnpackWarps + wi;   // t * supers + sb: super-block u, scale tile u
    if (u >= units) return;
    for (int i = lane; i < kWords; i += 32) sw[wi][i] = __ldg(w + u * kWords + i);
    for (int i = lane; i < kScaleWords; i += 32) ss[wi][i] = __ldg(sc + u * kScaleWords + i);
    __syncwarp();
    const int64_t t = u / supers, sb = u % supers, row_bytes = (int64_t) supers * kQ6KBytes;
    const uint8_t* sbytes = reinterpret_cast<const uint8_t*>(ss[wi]);
    for (int i = lane; i < kTileRows * kItems; i += 32) {
        const int rt = i / kItems, j = i % kItems;
        const int64_t row = t * kTileRows + rt;
        if (row >= rows) continue;
        const uint8_t* sr = sbytes + rt * kQ6ScaleRowBytes;   // d, then 16 int8 scales
        uint16_t* dst = reinterpret_cast<uint16_t*>(raw + row * row_bytes + sb * kQ6KBytes);
        if (j == 52) {   // d, the block's last 2 bytes
            dst[104] = (uint16_t) (sr[0] | (sr[1] << 8));
            continue;
        }
        uint32_t word;
        if (j < 32) {   // ql bytes 4j..: values 128 n + 32 h + l (low nibble) and 128 n + 32 (h + 2) + l (high)
            const int nn = j / 16, h = (j % 16) / 8, l = 4 * (j % 8);
            word = (q6_tile_values4(sw[wi], rt, 128 * nn + 32 * h + l) & 0x0F0F0F0Fu) |
                   ((q6_tile_values4(sw[wi], rt, 128 * nn + 32 * (h + 2) + l) & 0x0F0F0F0Fu) << 4);
        } else if (j < 48) {   // qh bytes 128 + 4 (j - 32)..: the top bits of parts 0..3 at l
            const int nn = (j - 32) / 8, l = 4 * ((j - 32) % 8);
            word = 0;
            for (int part = 0; part < 4; ++part)
                word |= ((q6_tile_values4(sw[wi], rt, 128 * nn + 32 * part + l) >> 4) & 0x03030303u) << (2 * part);
        } else {   // scale bytes 4 (j - 48)..
            const uint8_t* q = sr + 2 + 4 * (j - 48);
            word = (uint32_t) q[0] | ((uint32_t) q[1] << 8) | ((uint32_t) q[2] << 16) | ((uint32_t) q[3] << 24);
        }
        dst[2 * j] = (uint16_t) word;
        dst[2 * j + 1] = (uint16_t) (word >> 16);
    }
}

}  // namespace

int tile_ksplit(int64_t rows, int64_t cols, int sms) {
    const int64_t row_tiles = (rows + kTileRows - 1) / kTileRows, supers = cols / kSuper;
    const int64_t blocks = (row_tiles + kWarps - 1) / kWarps;
    // about 4 blocks a multiprocessor in all, each block keeping at least one super-block
    const int64_t want = (4 * (int64_t) std::max(1, sms) + blocks - 1) / blocks;
    return (int) std::max<int64_t>(1, std::min<int64_t>(want, supers));
}

size_t tile_workspace_bytes(int64_t rows, int64_t cols, int sms) {
    const int k = std::max(tile_ksplit(rows, cols, sms), wide_ksplit(rows, cols, sms));   // either kernel's
    if (k <= 1) return 0;
    const int64_t row_tiles = (rows + kTileRows - 1) / kTileRows;
    return (size_t) k * (size_t) row_tiles * 16 * kMaxTokens * sizeof(float);
}

size_t tile_ticket_bytes(int64_t rows) { return (size_t) ((rows + kTileRows - 1) / kTileRows) * sizeof(int); }

bool tiles_on_device(Format f, const void* raw, int64_t rows, int64_t cols, void* weights, void* scales, void* stream) {
    if (rows < 1 || cols < kSuper || cols % kSuper != 0) return false;
    const auto* r = static_cast<const uint8_t*>(raw);
    auto* w = static_cast<uint8_t*>(weights);
    auto* sc = static_cast<uint8_t*>(scales);
    auto s = static_cast<cudaStream_t>(stream);
    if (f == Format::Q4K) q4k_repack_kernel<<<1024, 256, 0, s>>>(r, rows, cols, w, sc);
    else q6k_repack_kernel<<<1024, 256, 0, s>>>(r, rows, cols, w, sc);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool tiles_to_raw(Format f, const void* weights, const void* scales, int64_t rows, int64_t cols, void* raw, void* stream) {
    if (rows < 1 || cols < kSuper || cols % kSuper != 0) return false;
    // 4-byte words read, 16-byte (Q4_K) or 2-byte (Q6_K) words written
    if (reinterpret_cast<uintptr_t>(weights) % 4 || reinterpret_cast<uintptr_t>(scales) % 4 ||
        reinterpret_cast<uintptr_t>(raw) % (f == Format::Q4K ? 16 : 2))
        return false;
    const auto* w = static_cast<const uint32_t*>(weights);
    const auto* sc = static_cast<const uint32_t*>(scales);
    auto* r = static_cast<uint8_t*>(raw);
    auto s = static_cast<cudaStream_t>(stream);
    const int supers = (int) (cols / kSuper);
    const int64_t units = (rows + kTileRows - 1) / kTileRows * supers, blocks = (units + kUnpackWarps - 1) / kUnpackWarps;
    if (f == Format::Q4K) q4k_unpack_kernel<<<(unsigned) blocks, 32 * kUnpackWarps, 0, s>>>(w, sc, rows, supers, units, r);
    else q6k_unpack_kernel<<<(unsigned) blocks, 32 * kUnpackWarps, 0, s>>>(w, sc, rows, supers, units, r);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool tile_gemm(Format f, const void* weights, const void* scales, int64_t rows, int64_t cols, const void* x_q8_1, int tokens,
               float* y, float* workspace, int* tickets, int sms, void* stream) {
    if (tokens < 1 || tokens > kMaxTokens || rows < 1 || cols < kSuper || cols % kSuper != 0) return false;
    auto s = static_cast<cudaStream_t>(stream);
    if (f == Format::Q4K) return run<Q4KFmt>(weights, scales, rows, cols, x_q8_1, tokens, y, workspace, tickets, sms, s);
    return run<Q6KFmt>(weights, scales, rows, cols, x_q8_1, tokens, y, workspace, tickets, sms, s);
}

}  // namespace basalt::kernels::tiles
