// src/models/mistral5/kernels/sdsa_select.cuh - idx_scores and idx_topk of a prompt chunk over a long past in one (idx_select,
// basalt/models/mistral5/kernels.hpp). Scoring a key costs the tensor cores little; writing the score of every (row, key) and
// reading it again to choose is what a long past pays for. So the scores stay in registers: a sample of the keys gives each row
// a floor that its top_k-th score very likely reaches, the scores at or above it become the row's candidates, and the top_k are
// chosen among those. At least top_k candidates, all of them kept, hold the top_k whatever the floor was; a row with fewer, or
// with more than fit, is the caller's to do the long way. Included by sdsa.cu after the score kernels, whose tiles it reads.
#pragma once

namespace basalt::models::mistral5 {
namespace {

constexpr int kPickRows = 16 / kIdxHeads;   // the rows whose head queries fill a tensor core's 16-row operand
constexpr int kPickWarps = 8, kPickKeys = 128, kPickSub = 64;
constexpr int kPickMost = 8 * kTopThreads;  // candidates the choosing block holds in registers
constexpr int kPickTop = 2048;              // picks its sort takes

// The chunk's queries as E4M3 codes in the order the operand's threads hold them: 16 words a thread, [group][thread][word].
__global__ void pick_pack_kernel(const float* __restrict__ qf, int rows, uint4* __restrict__ packed) {
    bk::pdl_wait();
    const int q = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    if (q * kPickRows >= rows) return;
#pragma unroll
    for (int ks = 0; ks < kIdxDim / 32; ++ks) {
        uint32_t w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int ar = g + 8 * (i & 1), c = ks * 32 + 16 * (i >> 1) + 4 * t;
            w[i] = 0;
            if (q * kPickRows + ar / kIdxHeads < rows) {
                const float4 v = *reinterpret_cast<const float4*>(qf + ((size_t) q * 16 + ar) * kIdxDim + c);
                w[i] = (uint32_t) to_e4m3(v.x) | (uint32_t) to_e4m3(v.y) << 8 | (uint32_t) to_e4m3(v.z) << 16 |
                       (uint32_t) to_e4m3(v.w) << 24;
            }
        }
        packed[((size_t) q * 32 + lane) * (kIdxDim / 32) + ks] = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

// The key a sample stands for: one of every `stride`, where in it by the golden ratio's multiples, so that strong keys at any
// distance from each other (a table's columns, a list's marks) are met as often as they are there.
__device__ __forceinline__ int64_t pick_sample(int64_t i, int64_t stride) {
    return i * stride + (int64_t) ((uint64_t) ((uint32_t) i * 0x9E3779B9u) * (uint64_t) stride >> 32);
}

// A block per tile of keys, which it scores for every row (the rows' queries come from the L2 cache, the keys once from the
// card's memory). kSample: the scores of samples 0..n (a key of every `stride`) into samples [rows][ld]; else those of keys
// 0..pos[r] that reach the row's floor into its candidates, counting all of them.
template <bool kSample>
__global__ void __launch_bounds__(kPickWarps * 32) pick_scan_kernel(
    const uint4* __restrict__ packed, const float* __restrict__ qw, const int32_t* __restrict__ pos, int rows,
    const uint8_t* __restrict__ idx, int64_t cs, int64_t stride, int64_t n, float* __restrict__ samples, int64_t ld,
    const float* __restrict__ least, int* __restrict__ count, uint64_t* __restrict__ cand, int cap) {
    bk::pdl_wait();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, h = g & 3, h0 = h & 1, h1 = h >> 1;
    const int64_t key0 = (int64_t) blockIdx.x * kPickKeys;
    __shared__ __align__(16) uint8_t sb[kPickKeys][kScoreLd];
    __shared__ float sks[kPickKeys];
    {
        uint32_t kw[kKeyTileLoads<kPickKeys, kPickWarps * 32>];
        key_tile_load<kPickKeys, kPickWarps * 32>(kw, idx, cs, key0, n, [&](int64_t key) { return kSample ? pick_sample(key, stride) : key; });
        key_tile_store<kPickKeys, kPickWarps * 32>(kw, sb, sks);
    }
    __syncthreads();
    for (int q = warp; q * kPickRows < rows; q += kPickWarps) {
        uint32_t a[kIdxDim / 32][4];
#pragma unroll
        for (int ks = 0; ks < kIdxDim / 32; ++ks) {
            const uint4 v = packed[((size_t) q * 32 + lane) * (kIdxDim / 32) + ks];
            a[ks][0] = v.x, a[ks][1] = v.y, a[ks][2] = v.z, a[ks][3] = v.w;
        }
        int row[2], keys[2];   // of this tile
        float w[2], floor_[2];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = q * kPickRows + (g >> 2) + 2 * half;
            const bool live = r < rows;
            row[half] = r;
            w[half] = live ? qw[(size_t) r * kIdxHeads + h] : 0.0f;
            floor_[half] = live && !kSample ? least[r] : 0.0f;
            const int64_t left = (live ? (kSample ? n : min(n, (int64_t) pos[r] + 1)) : 0) - key0;
            keys[half] = (int) max((int64_t) 0, min(left, (int64_t) kPickKeys));
        }
        for (int sub = 0; sub < kPickKeys; sub += kPickSub) {
            float acc[kPickSub / 8][4] = {};
#pragma unroll
            for (int ks = 0; ks < kIdxDim / 32; ++ks)
#pragma unroll
                for (int j = 0; j < kPickSub / 8; ++j) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sb[sub + j * 8 + g][ks * 32 + 4 * t]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sb[sub + j * 8 + g][ks * 32 + 16 + 4 * t]);
                    mma_e4m3(acc[j], a[ks], b0, b1);
                }
            // The heads' sum in idx_scores' order, (0 + 1) + (2 + 3), no product fused into a sum: its bits. A thread sends the
            // half of its values another finishes, so a shuffle carries two keys and every thread ends with a quarter of them.
#pragma unroll
            for (int half = 0; half < 2; ++half)
#pragma unroll
                for (int j = 0; j < kPickSub / 8; j += 2) {
                    float z[2];
#pragma unroll
                    for (int jj = 0; jj < 2; ++jj) {
                        const float v0 = __fmul_rn(w[half], fmaxf(acc[j + jj][2 * half], 0.0f));
                        const float v1 = __fmul_rn(w[half], fmaxf(acc[j + jj][2 * half + 1], 0.0f));
                        z[jj] = __fadd_rn(h0 ? v1 : v0, __shfl_xor_sync(0xffffffffu, h0 ? v0 : v1, 4));
                    }
                    const float v = __fadd_rn(z[h1], __shfl_xor_sync(0xffffffffu, z[1 - h1], 8));
                    const int kk = sub + (j + h1) * 8 + 2 * t + h0;
                    const float s = __fmul_rn(v, sks[kk]);
                    if (kk >= keys[half]) continue;
                    if constexpr (kSample) {
                        samples[(size_t) row[half] * ld + key0 + kk] = s;
                    } else if (s >= floor_[half]) {
                        const int at = atomicAdd(&count[row[half]], 1);
                        if (at < cap) cand[(size_t) row[half] * cap + at] = (uint64_t) order_key(s) << 32 | (uint64_t) (key0 + kk);
                    }
                }
        }
    }
}

// A row's floor: the `rank`-th of its samples, down to the bin of 22 leading bits it lies in. Its candidates' count starts at 0.
__global__ void __launch_bounds__(kTopThreads) pick_floor_kernel(const float* __restrict__ samples, int64_t ld, int n, int rank,
                                                                 float* __restrict__ least, int* __restrict__ count) {
    bk::pdl_wait();
    const int tid = threadIdx.x, lane = tid & 31;
    const float* s = samples + (size_t) blockIdx.x * ld;
    __shared__ TopRadixShared sm;
    uint32_t pre = 0, want = (uint32_t) rank;
    for (int pass = 0; pass < 2; ++pass) {
        sm.hist[tid] = 0u;
        sm.hist[tid + kTopThreads] = 0u;
        __syncthreads();
        for (int from = 0; from < n; from += kTopThreads) {   // (every thread takes every turn: a warp counts together)
            const int i = from + tid;
            const uint32_t k = i < n ? order_key(s[i]) : 0u;
            const bool in = i < n && (pass == 0 || (k & 0xFFE00000u) == pre);
            hist_add_warp(sm.hist, in, (k >> (pass == 0 ? 21 : 10)) & 0x7FFu, lane);
        }
        __syncthreads();
        find_thr_bin_2048(sm, want);
        pre |= sm.thr_bin << (pass == 0 ? 21 : 10);
        want = sm.need;
    }
    if (tid == 0) {
        least[blockIdx.x] = __uint_as_float((pre & 0x80000000u) ? pre ^ 0x80000000u : ~pre);
        count[blockIdx.x] = 0;
    }
}

// A row's top_k of its candidates in position order: the larger score first, then the lower position, as one 64-bit order (the
// candidates come in any order). A row whose candidates are fewer than top_k or more than fit is left alone.
__global__ void __launch_bounds__(kTopThreads) pick_choose_kernel(const int* __restrict__ count, const uint64_t* __restrict__ cand,
                                                                  int cap, int top_k, int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    const int n = count[r];
    if (n < top_k || n > cap) return;
    __shared__ TopRadixShared sm;
    __shared__ int32_t at[kPickTop];
    uint32_t score[8], place[8];
    uint32_t open = 0, kept = 0;   // candidates still tied with the last one taken; those taken
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int j = tid + i * kTopThreads;
        const uint64_t c = j < n ? cand[(size_t) r * cap + j] : 0ull;
        score[i] = (uint32_t) (c >> 32), place[i] = ~(uint32_t) c;
        open |= (uint32_t) (j < n) << i;
    }
    uint32_t want = (uint32_t) top_k;
    for (int digit = 0; digit < 6; ++digit) {
        const int shift = digit % 3 == 0 ? 21 : digit % 3 == 1 ? 10 : 0;
        const uint32_t mask = digit % 3 == 2 ? 0x3FFu : 0x7FFu;
        sm.hist[tid] = 0u;
        sm.hist[tid + kTopThreads] = 0u;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) hist_add_warp(sm.hist, (open >> i) & 1u, ((digit < 3 ? score[i] : place[i]) >> shift) & mask, lane);
        __syncthreads();
        find_thr_bin_2048(sm, want);
        const uint32_t thr = sm.thr_bin;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t d = ((digit < 3 ? score[i] : place[i]) >> shift) & mask, bit = open & (1u << i);
            if (d > thr) kept |= bit;
            if (d != thr) open &= ~bit;
        }
        want = sm.need;
        if (want == sm.eq_total) break;
    }
    kept |= open;
    int total = 0, to = block_excl_scan(sm.wsum, __popc(kept), total);
#pragma unroll
    for (int i = 0; i < 8; ++i)
        if ((kept >> i) & 1u) at[to++] = (int32_t) ~place[i];
    int size = 2;
    while (size < top_k) size *= 2;
#pragma unroll
    for (int i = 0; i < kPickTop / kTopThreads; ++i)
        if (const int j = tid + i * kTopThreads; j >= top_k && j < size) at[j] = 0x7FFFFFFF;
    __syncthreads();
    // a bitonic sort whose comparators all point one way: each merge's first step pairs a run with the next one reversed
    for (int run = 2; run <= size; run *= 2)
        for (int step = run / 2; step > 0; step /= 2) {
            if (tid < size / 2) {
                const int lo = (tid & ~(step - 1)) << 1 | (tid & (step - 1)), hi = step == run / 2 ? lo ^ (run - 1) : lo | step;
                const int32_t x = at[lo], y = at[hi];
                if (x > y) at[lo] = y, at[hi] = x;
            }
            __syncthreads();
        }
#pragma unroll
    for (int i = 0; i < kPickTop / kTopThreads; ++i)
        if (const int j = tid + i * kTopThreads; j < top_k) sel[(size_t) r * top_k + j] = at[j];
}

}  // namespace
}  // namespace basalt::models::mistral5
