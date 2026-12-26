// src/kernels/cuda/best_rows.cu - see include/basalt/kernels/best_rows.hpp.
#include "basalt/kernels/best_rows.hpp"

#include <cuda_runtime.h>

#include <cmath>

namespace basalt::kernels {
namespace {

constexpr int kThreads = 256, kWarps = kThreads / 32;

struct RowShared {
    float score[2 * BestRows::kKeepMax];   // what the row held before this piece
    int32_t number[2 * BestRows::kKeepMax];
    uint32_t hist[256];
    uint32_t sum[kWarps];
    float top[kWarps];
    uint32_t digit, above;
};

// ascending with the score; both zeros alike
__device__ __forceinline__ uint32_t order_key(float s) {
    const uint32_t b = __float_as_uint(s + 0.0f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// `mine` summed over the threads before this one; `all`: over every thread
__device__ __forceinline__ uint32_t sum_before(uint32_t mine, uint32_t& all, uint32_t* sum) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    uint32_t upto = mine;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_up_sync(0xffffffffu, upto, o);
        if (lane >= o) upto += y;
    }
    __syncthreads();   // the last call's sums are read
    if (lane == 31) sum[warp] = upto;
    __syncthreads();
    uint32_t before = 0;
    all = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        if (w < warp) before += sum[w];
        all += sum[w];
    }
    return before + upto - mine;
}

// one CUDA block per row
__global__ void __launch_bounds__(kThreads) best_rows_kernel(const float* __restrict__ scores, int64_t stride, int n,
                                                             int first, int keep, bool fresh, float* __restrict__ best,
                                                             int32_t* __restrict__ number, int32_t* __restrict__ count,
                                                             float* __restrict__ cut) {
    __shared__ RowShared s;
    const int r = blockIdx.x, t = threadIdx.x, room = 2 * keep;
    const float* sc = scores + r * stride;
    best += (int64_t) r * room;
    number += (int64_t) r * room;
    const int held = fresh ? 0 : count[r];
    const float low = fresh ? -INFINITY : cut[r];
    for (int i = t; i < held; i += kThreads) {
        s.score[i] = best[i];
        s.number[i] = number[i];
    }
    __syncthreads();
    // the row's entries in the order of their numbers: what it holds, then the piece's scores above the cut; a thread
    // takes a run of them
    const int per = (held + n + kThreads - 1) / kThreads;
    const int i0 = t * per, i1 = min(i0 + per, held + n);
    const auto each = [&](auto f) {
        for (int i = i0; i < i1; ++i) {
            const float v = i < held ? s.score[i] : sc[i - held];
            if (i < held || v > low) f(i, v);
        }
    };
    uint32_t mine = 0, all = 0;
    each([&](int, float) { ++mine; });
    uint32_t at = sum_before(mine, all, s.sum);
    if (all <= (uint32_t) room) {
        each([&](int i, float v) {
            if (i >= held) {
                best[at] = v;
                number[at] = first + i - held;
            }
            ++at;
        });
        if (t == 0) {
            count[r] = (int32_t) all;
            cut[r] = low;
        }
        return;
    }
    // the key of the row's keep-th best score, a byte at a time from the top
    uint32_t key = 0, above = 0;   // `above`: entries with a higher key than the bytes found so far allow
    for (int shift = 24; shift >= 0; shift -= 8) {
        s.hist[t] = 0;
        __syncthreads();
        each([&](int, float v) {
            const uint32_t k = order_key(v);
            if (((k ^ key) >> shift) < 256u) atomicAdd(&s.hist[(k >> shift) & 255u], 1u);
        });
        __syncthreads();
        if (t == 0) {
            int d = 255;
            for (; d > 0 && above + s.hist[d] < (uint32_t) keep; --d) above += s.hist[d];
            s.digit = (uint32_t) d;
            s.above = above;
        }
        __syncthreads();
        key |= s.digit << shift;
        above = s.above;
        __syncthreads();
    }
    // the entries above it stay, and of its equals the last ones
    uint32_t same = 0, sames = 0;
    each([&](int, float v) { same += order_key(v) == key ? 1u : 0u; });
    const uint32_t same_at = sum_before(same, sames, s.sum);
    const uint32_t skip = sames - ((uint32_t) keep - above);
    const auto stays = [&](float v, uint32_t& e) {
        const uint32_t k = order_key(v);
        return k > key || (k == key && e++ >= skip);
    };
    mine = 0;
    float gone = -INFINITY;
    uint32_t e = same_at;
    each([&](int, float v) {
        if (stays(v, e)) ++mine;
        else gone = fmaxf(gone, v);
    });
    at = sum_before(mine, all, s.sum);
    e = same_at;
    each([&](int i, float v) {
        if (!stays(v, e)) return;
        best[at] = v;
        number[at] = i < held ? s.number[i] : first + i - held;
        ++at;
    });
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) gone = fmaxf(gone, __shfl_xor_sync(0xffffffffu, gone, o));
    if ((t & 31) == 0) s.top[t >> 5] = gone;
    __syncthreads();
    if (t == 0) {
#pragma unroll
        for (int w = 1; w < kWarps; ++w) gone = fmaxf(gone, s.top[w]);
        count[r] = keep;
        cut[r] = gone;
    }
}

}  // namespace

void best_rows_take(const float* scores, int64_t stride, int64_t n, int64_t first, const BestRows& b, void* best,
                    bool fresh, void* stream) {
    if (b.rows <= 0 || n <= 0) return;
    best_rows_kernel<<<(unsigned) b.rows, kThreads, 0, (cudaStream_t) stream>>>(
        scores, stride, (int) n, (int) first, (int) b.keep, fresh, b.score(best), b.number(best), b.count(best), b.cut(best));
}

}  // namespace basalt::kernels
