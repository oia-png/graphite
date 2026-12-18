// src/kernels/cuda/tile_gemm.cu - see include/basalt/kernels/tile_gemm.hpp and docs/design/tile-format.md.
//
// The matrix is cut into the tensor cores' smallest blocks (16 rows x 32 values, one 8-bit integer mma each), the blocks
// grouped in pairs along the row (512 bytes, 16 for each lane: its A fragments of both blocks in the low and high
// nibbles), multiplied asynchronously and the answers assembled into the output:
//
//   - a block of 4 warps takes 4 row tiles (64 rows) over one run of super-blocks; grid.y splits K across blocks when
//     the matrix has too few row tiles to keep every multiprocessor busy;
//   - everything a super-block needs streams through one ring of kStages stages in shared memory with cp.async: each
//     warp's 2048 bytes of weights (4 pairs) and 320 of scales, and the window's activations (each token's 8 Q8_1
//     blocks, 288 bytes), which the 4 warps share; the weights and scales of the first stages go before pdl_wait (they
//     do not depend on the kernel before), the activations after it;
//   - while the tensor cores multiply one stage, the next ones are on their way (3 stages up to 32 tokens, 2 above);
//   - each token's exact sum of a block's 32 activation integers is counted once a stage, in shared memory;
//   - each warp's sums are its rows' whole answers for its run of K; with K split, every block writes its run's sums
//     and the last to finish (a ticket) adds them in block order.
//
// A token's arithmetic never depends on the others in the window, and the split depends on the matrix and the card
// only: a token's output is the same bits alone and in any window.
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
constexpr int kQ81Bytes = 36;                      // a Q8_1 block: half2 ds, 32 int8
constexpr int kTileWeights = 4 * kPairBytes;       // a row tile's weights of one super-block: 2048
constexpr int kActToken = 8 * kQ81Bytes;           // a token's activations of one super-block: 288

template <int NT> struct StageLayout {
    static constexpr int weights = 0;
    static constexpr int scales = kWarps * kTileWeights;                 // 8192
    static constexpr int acts = scales + kWarps * kScaleTileBytes;       // 9472
    static constexpr int bytes = acts + 8 * NT * kActToken;              // + 2304 a column tile
    static constexpr int stages = NT <= 4 ? 3 : 2;                       // 128 tokens: 2 stages of 45 KiB
    static constexpr int sums = stages * bytes;                          // the stage's exact sums, [token][block] int32
    static constexpr int smem = sums + 8 * NT * 8 * 4;
    static_assert(acts % 16 == 0 && bytes % 16 == 0, "16-byte copies");
    static_assert(smem <= 99 * 1024, "an sm_120 block's shared memory");
};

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

// a warp's weights and scales of super-block sb into a stage (its own 2048 + 320 bytes)
template <int NT>
__device__ __forceinline__ void load_weights(uint8_t* stage, const uint8_t* w, const uint8_t* sc, int64_t pairs,
                                             int64_t supers, int64_t tile, int64_t sb, int warp, int lane) {
    using L = StageLayout<NT>;
    const uint8_t* wp = w + ((size_t) tile * (size_t) pairs + (size_t) sb * 4) * kPairBytes + (size_t) lane * 16;
    uint8_t* dst = stage + L::weights + warp * kTileWeights + lane * 16;
#pragma unroll
    for (int p = 0; p < 4; ++p) cp16(dst + p * kPairBytes, wp + (size_t) p * kPairBytes);
    if (lane < kScaleTileBytes / 16)
        cp16(stage + L::scales + warp * kScaleTileBytes + lane * 16,
             sc + ((size_t) tile * (size_t) supers + (size_t) sb) * kScaleTileBytes + (size_t) lane * 16);
}

// the window's activations of super-block sb into a stage: each token's 8 Q8_1 blocks (288 bytes), all 128 threads
template <int NT>
__device__ __forceinline__ void load_acts(uint8_t* stage, const uint8_t* x, int64_t xblocks, int tokens, int64_t sb) {
    using L = StageLayout<NT>;
    constexpr int kParts = kActToken / 16;   // 18
    for (int i = threadIdx.x; i < tokens * kParts; i += kWarps * 32) {
        const int t = i / kParts, part = i % kParts;
        cp16(stage + L::acts + t * kActToken + part * 16,
             x + ((size_t) t * (size_t) xblocks + (size_t) sb * 8) * kQ81Bytes + (size_t) part * 16);
    }
}

template <int NT>
__global__ void __launch_bounds__(kWarps * 32) q4k_tile_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ sc,
                                                               int64_t rows, int64_t cols, const uint8_t* __restrict__ x,
                                                               int tokens, float* __restrict__ y,
                                                               float* __restrict__ ws, int* __restrict__ tickets) {
    using L = StageLayout<NT>;
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int TOK = 8 * NT;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, q = lane % 4;
    const int64_t row_tiles = (rows + kTileRows - 1) / kTileRows;
    const int64_t tile = (int64_t) blockIdx.x * kWarps + warp;
    const bool mine = tile < row_tiles;   // a warp past the last tile only helps with the copies and the barriers
    const int64_t ksplit = gridDim.y, ky = blockIdx.y;
    const int64_t pairs = cols / kPair, supers = cols / kSuper, xblocks = cols / 32;
    const int64_t s0 = supers * ky / ksplit, s1 = supers * (ky + 1) / ksplit;   // this block's super-blocks
    constexpr int kStages = L::stages;
    const auto stage_at = [&](int64_t s) { return smem + ((s - s0) % kStages) * L::bytes; };
    int* sums = reinterpret_cast<int*>(smem + L::sums);

    // the first stages: weights and scales before the wait (constant), activations after it; one group a stage
#pragma unroll
    for (int i = 0; i < kStages - 1; ++i)
        if (mine && s0 + i < s1) load_weights<NT>(stage_at(s0 + i), w, sc, pairs, supers, tile, s0 + i, warp, lane);
    pdl_wait();
#pragma unroll
    for (int i = 0; i < kStages - 1; ++i) {
        if (s0 + i < s1) load_acts<NT>(stage_at(s0 + i), x, xblocks, tokens, s0 + i);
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
            if (mine) load_weights<NT>(stage_at(ahead), w, sc, pairs, supers, tile, ahead, warp, lane);
            load_acts<NT>(stage_at(ahead), x, xblocks, tokens, ahead);
        }
        cp_commit();
        cp_wait<kStages - 1>();
        __syncthreads();   // the activations came through every warp's copies
        const uint8_t* st = stage_at(s);
        // every token's exact sum of each block's 32 integers, once for the 4 warps
        for (int i = threadIdx.x; i < tokens * 8; i += kWarps * 32) {
            const int* v = reinterpret_cast<const int*>(st + L::acts + (i / 8) * kActToken + (i % 8) * kQ81Bytes + 4);
            int a = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) a = __dp4a(v[k], 0x01010101, a);
            sums[i] = a;
        }
        __syncthreads();
        if (mine) {
            const uint8_t* r0 = st + L::scales + warp * kScaleTileBytes + g * kScaleRowBytes;
            const uint8_t* r1 = r0 + 8 * kScaleRowBytes;
            const float2 dm0 = __half22float2(*reinterpret_cast<const half2*>(r0));
            const float2 dm1 = __half22float2(*reinterpret_cast<const half2*>(r1));
#pragma unroll
            for (int c = 0; c < 4; ++c) {   // the super-block's 4 pairs
                const uint4 wv = *reinterpret_cast<const uint4*>(st + L::weights + warp * kTileWeights + c * kPairBytes + lane * 16);
                const uint32_t wr[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int half = 0; half < 2; ++half) {   // the pair's two blocks
                    const int j = 2 * c + half;
                    uint32_t a[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) a[r] = half ? (wr[r] >> 4) & 0x0F0F0F0Fu : wr[r] & 0x0F0F0F0Fu;
                    const float dsc0 = dm0.x * (float) r0[4 + j], dmn0 = dm0.y * (float) r0[12 + j];
                    const float dsc1 = dm1.x * (float) r1[4 + j], dmn1 = dm1.y * (float) r1[12 + j];
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        // B: token 8 nt + g, values 4q .. 4q + 3 and 16 + 4q .. 16 + 4q + 3 of block j
                        const int tg = 8 * nt + g;
                        int bv0 = 0, bv1 = 0;
                        if (tg < tokens) {
                            const uint8_t* blk = st + L::acts + tg * kActToken + j * kQ81Bytes;
                            bv0 = *reinterpret_cast<const int*>(blk + 4 + 4 * q);
                            bv1 = *reinterpret_cast<const int*>(blk + 4 + 16 + 4 * q);
                        }
                        int d[4];
                        mma_u8s8(a, bv0, bv1, d);
                        // D's columns are tokens 8 nt + 2q and + 1: their scales and exact sums
                        const int t0 = 8 * nt + 2 * q, t1 = t0 + 1;
                        const float d80 = t0 < tokens ? __low2float(*reinterpret_cast<const half2*>(st + L::acts + t0 * kActToken + j * kQ81Bytes)) : 0.0f;
                        const float d81 = t1 < tokens ? __low2float(*reinterpret_cast<const half2*>(st + L::acts + t1 * kActToken + j * kQ81Bytes)) : 0.0f;
                        const int at0 = t0 < tokens ? sums[t0 * 8 + j] : 0, at1 = t1 < tokens ? sums[t1 * 8 + j] : 0;
                        acc[nt][0] += d80 * (dsc0 * (float) d[0] - dmn0 * (float) at0);
                        acc[nt][1] += d81 * (dsc0 * (float) d[1] - dmn0 * (float) at1);
                        acc[nt][2] += d80 * (dsc1 * (float) d[2] - dmn1 * (float) at0);
                        acc[nt][3] += d81 * (dsc1 * (float) d[3] - dmn1 * (float) at1);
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

template <int NT>
void launch(dim3 grid, cudaStream_t s, const uint8_t* w, const uint8_t* sc, int64_t rows, int64_t cols, const uint8_t* x,
            int tokens, float* y, float* ws, int* tickets) {
    const size_t smem = (size_t) StageLayout<NT>::smem;
    // asked for every width: 3 stages of 24 tokens take exactly the 48 KiB a launch gets unasked, and the kernel's own
    // shared int is past it; of 32 tokens, 55 KiB
    static const bool opted =
        cudaFuncSetAttribute(q4k_tile_kernel<NT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem) == cudaSuccess;
    (void) opted;
    launch_pdl(q4k_tile_kernel<NT>, grid, dim3(kWarps * 32), smem, s, w, sc, rows, cols, x, tokens, y, ws, tickets);
}

}  // namespace

int q4k_tile_ksplit(int64_t rows, int64_t cols, int sms) {
    const int64_t row_tiles = (rows + kTileRows - 1) / kTileRows, supers = cols / kSuper;
    const int64_t blocks = (row_tiles + kWarps - 1) / kWarps;
    // about 4 blocks a multiprocessor in all, each block keeping at least one super-block
    const int64_t want = (4 * (int64_t) std::max(1, sms) + blocks - 1) / blocks;
    return (int) std::max<int64_t>(1, std::min<int64_t>(want, supers));
}

size_t q4k_tile_workspace_bytes(int64_t rows, int64_t cols, int sms) {
    const int k = q4k_tile_ksplit(rows, cols, sms);
    if (k <= 1) return 0;
    const int64_t row_tiles = (rows + kTileRows - 1) / kTileRows;
    return (size_t) k * (size_t) row_tiles * 16 * kMaxTokens * sizeof(float);
}

namespace {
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
}  // namespace

bool q4k_tiles_on_device(const void* q4k, int64_t rows, int64_t cols, void* weights, void* scales, void* stream) {
    if (rows < 1 || cols < kSuper || cols % kSuper != 0) return false;
    q4k_repack_kernel<<<1024, 256, 0, static_cast<cudaStream_t>(stream)>>>(static_cast<const uint8_t*>(q4k), rows, cols,
                                                                          static_cast<uint8_t*>(weights),
                                                                          static_cast<uint8_t*>(scales));
    return cudaPeekAtLastError() == cudaSuccess;
}

size_t q4k_tile_ticket_bytes(int64_t rows) { return (size_t) ((rows + kTileRows - 1) / kTileRows) * sizeof(int); }

bool q4k_tile_gemm(const void* weights, const void* scales, int64_t rows, int64_t cols, const void* x_q8_1, int tokens,
                   float* y, float* workspace, int* tickets, int sms, void* stream) {
    if (tokens < 1 || tokens > kMaxTokens || rows < 1 || cols < kSuper || cols % kSuper != 0) return false;
    const int64_t row_tiles = (rows + kTileRows - 1) / kTileRows;
    const int ksplit = q4k_tile_ksplit(rows, cols, sms);
    if (ksplit > 1 && (workspace == nullptr || tickets == nullptr)) return false;
    const dim3 grid((unsigned) ((row_tiles + kWarps - 1) / kWarps), (unsigned) ksplit);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* sc = static_cast<const uint8_t*>(scales);
    const auto* x = static_cast<const uint8_t*>(x_q8_1);
    auto s = static_cast<cudaStream_t>(stream);
    const int nt = (tokens + 7) / 8;
    if (nt == 1) launch<1>(grid, s, w, sc, rows, cols, x, tokens, y, workspace, tickets);
    else if (nt == 2) launch<2>(grid, s, w, sc, rows, cols, x, tokens, y, workspace, tickets);
    else if (nt == 3) launch<3>(grid, s, w, sc, rows, cols, x, tokens, y, workspace, tickets);
    else if (nt == 4) launch<4>(grid, s, w, sc, rows, cols, x, tokens, y, workspace, tickets);
    else if (nt <= 8) launch<8>(grid, s, w, sc, rows, cols, x, tokens, y, workspace, tickets);
    else launch<16>(grid, s, w, sc, rows, cols, x, tokens, y, workspace, tickets);
    return cudaPeekAtLastError() == cudaSuccess;
}

}  // namespace basalt::kernels::tiles
