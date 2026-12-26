// src/kernels/cuda/q80_screen.cu - see include/basalt/kernels/q80_screen.hpp.
//
// Built with --use_fast_math like native_mmvq.cu, whose one-column Q8_0 arithmetic the exact rows repeat.
#include "basalt/kernels/q80_screen.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/head_proxy.cuh"
#include "basalt/kernels/head_proxy_cols.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q80p.cuh"
#include "basalt/kernels/q80p_dot.cuh"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <algorithm>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int WARP = 32;

struct Q80B {
    __half d;
    int8_t qs[32];
};
struct Q81B {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q80B) == 34 && sizeof(Q81B) == 36);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    return x;
}

// A Q8_0 word of a block's codes (the blocks are 2-byte aligned).
__device__ __forceinline__ int q80_word(const int8_t* qs, int i32) {
    const auto* x = reinterpret_cast<const uint16_t*>(qs);
    return (int) x[2 * i32] | ((int) x[2 * i32 + 1] << 16);
}

// One thread per 32-weight group: the group's Q8_0 values fitted into the copy.  PL: the head's rows are in bit planes
// (q80p.cuh), read back to the same codes.
template <int N_IN, bool PL>
__global__ void q80_screen_pack_kernel(const Q80B* __restrict__ head, int64_t n_rows, uint4* __restrict__ wq,
                                       uint16_t* __restrict__ sc) {
    constexpr int NB = N_IN / 32;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows * NB) return;
    const int64_t row = i / NB;
    const int g = (int) (i % NB);
    float w[32];
    if constexpr (PL) {
        int8_t q[32];
        float d;
        q80p::block_codes<NB>(reinterpret_cast<const uint8_t*>(head + (size_t) row * NB), g, q, d);
        for (int l = 0; l < 32; ++l) w[l] = d * (float) q[l];
    } else {
        const Q80B* b = head + (size_t) row * NB + g;
        const float d = __half2float(b->d);
        for (int l = 0; l < 32; ++l) w[l] = d * (float) b->qs[l];
    }
    px::pack_group<N_IN, true>(w, row, g, wq, sc);
}

template <int N_IN>
__global__ void __launch_bounds__(128) q80_screen_score_kernel(const uint4* __restrict__ wq,
                                                               const uint32_t* __restrict__ sc,
                                                               const px::X81* __restrict__ x, int n_rows,
                                                               float2* __restrict__ cand, float2* __restrict__ part) {
    __shared__ px::ScoreShared<N_IN> sh;
    px::score_tile<N_IN, false>(sh, (int) blockIdx.x, wq, sc, x, n_rows, nullptr, cand, part);
}

// ---- one row by one warp, in native_mmvq's order
//
// native_mmvq's one-column Q8_0 kernel for rows of 32 blocks or more runs a row on four warps: thread t takes blocks
// t / 4 + 32 p (p = 0, 1, ...) at words 2 (t % 4), +1, summing in p order; warp 0 adds the other warps' sums in warp
// order before the xor tree.  Lane L stands for its threads L + 32 v (v = 0..3).
template <int NB>
struct Q80Row {
    static constexpr int NP = (NB + 31) / 32;
    int v0[4][NP], v1[4][NP];
    float d[4][NP];
};

template <int NB, bool PL>
__device__ __forceinline__ void q80_row_load(const Q80B* __restrict__ w, int lane, Q80Row<NB>& r) {
    const int kqs = 2 * (lane % 4);
#pragma unroll
    for (int v = 0; v < 4; ++v)
#pragma unroll
        for (int p = 0; p < Q80Row<NB>::NP; ++p) {
            const int kbx = 8 * v + lane / 4 + 32 * p;
            if (kbx < NB) {
                if constexpr (PL) {   // words kqs, kqs + 1 of the block: quarter lane % 4 of the planes
                    const q80p::Quarter q =
                        q80p::load_quarter<false, NB>(reinterpret_cast<const uint8_t*>(w), kbx, lane % 4);
                    q80p::codes(q.nib, q.top, q.low, lane % 4, r.v0[v][p], r.v1[v][p]);
                    r.d[v][p] = q.d;
                } else {
                    r.v0[v][p] = q80_word(w[kbx].qs, kqs);
                    r.v1[v][p] = q80_word(w[kbx].qs, kqs + 1);
                    r.d[v][p] = __half2float(w[kbx].d);
                }
            }
        }
}

// xe: per q8_1 block b and word pair p (0..3), {q[2p], q[2p + 1], the block's scale as float}
template <int NB>
__device__ __forceinline__ float q80_row_dot(const Q80Row<NB>& r, const int4* __restrict__ xe, int lane) {
    float s[4];
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        s[v] = 0.0f;
#pragma unroll
        for (int p = 0; p < Q80Row<NB>::NP; ++p) {
            const int kbx = 8 * v + lane / 4 + 32 * p;
            if (kbx < NB) {
                const int4 e = xe[kbx * 4 + lane % 4];
                int sumi = 0;
                sumi = DP4A(r.v0[v][p], e.x, sumi);
                sumi = DP4A(r.v1[v][p], e.y, sumi);
                s[v] += r.d[v][p] * __int_as_float(e.z) * float(sumi);
            }
        }
    }
    float t = s[0];
#pragma unroll
    for (int v = 1; v < 4; ++v) t += s[v];
    return warp_sum(t);
}


// The rescoring of one row: a plane head's logit is q80p_dot.cuh's block chain (the head's own exact pass); a Q8_0 head's
// is native_mmvq's order.
template <int NB, bool PL>
struct RescoreRow {
    using Row = Q80Row<NB>;
    static __device__ __forceinline__ void load(const Q80B* head, int row, int lane, Row& r) {
        q80_row_load<NB, false>(head + (size_t) row * NB, lane, r);
    }
    static __device__ __forceinline__ float dot(const Row& r, const int4* xe, int lane) { return q80_row_dot<NB>(r, xe, lane); }
};
template <int NB>
struct RescoreRow<NB, true> {
    using Row = q80p::BlockRow<NB>;
    static __device__ __forceinline__ void load(const Q80B* head, int row, int lane, Row& r) {
        q80p::row_load<false, NB>(reinterpret_cast<const uint8_t*>(head) + (size_t) row * q80p::row_bytes(NB), lane, r);
    }
    static __device__ __forceinline__ float dot(const Row& r, const int4* xe, int lane) {
        float o[1];
        q80p::row_dot<NB, 1>(r, xe, lane, o);
        return o[0];
    }
};

// One block: the rows near the best approximate score are scored exactly (a warp per row, two rows in flight), the
// exact best is the pick.
template <int N_IN, bool PROB, bool PL>
__global__ void __launch_bounds__(512) q80_screen_final_kernel(const Q80B* __restrict__ head,
                                                               const Q81B* __restrict__ x, int n_tiles,
                                                               const float2* __restrict__ cand,
                                                               const float2* __restrict__ part,
                                                               int32_t* __restrict__ out_id, float* __restrict__ out_logit,
                                                               float* __restrict__ out_prob) {
    constexpr int NB = N_IN / 32;
    static_assert(NB >= 32, "the one-column layout of rows of 32 blocks or more");
    __shared__ __align__(16) int4 xe[NB * 4];
    __shared__ px::Final f;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    pdl_wait();
    if (tid == 0) f.cnt = 0;
    for (int i = tid; i < NB * 4; i += blockDim.x) {
        const Q81B* blk = x + i / 4;
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * (i % 4);
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        xe[i] = make_int4(__ldg(q8), __ldg(q8 + 1), __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))), 0);
    }
    const int n = px::collect<false, PROB>(f, n_tiles, nullptr, cand, out_id, out_prob);
    if (n == 0) {
        if (out_logit && tid == 0) *out_logit = __int_as_float(0xff800000);
        return;
    }
    typename RescoreRow<NB, PL>::Row cur, nxt;
    if (warp < n) RescoreRow<NB, PL>::load(head, f.list[warp], lane, cur);
    for (int c = warp; c < n; c += 16) {
        if (c + 16 < n) RescoreRow<NB, PL>::load(head, f.list[c + 16], lane, nxt);
        const float y = RescoreRow<NB, PL>::dot(cur, xe, lane);
        if (lane == 0) f.ex[c] = y;
        cur = nxt;
    }
    __syncthreads();
    if (warp != 0) return;
    px::pick<false, PROB>(f, n, n_tiles, nullptr, part, out_id, out_prob);
    if (out_logit && lane == 0) {
        float best = __int_as_float(0xff800000);
        const int32_t picked = *out_id;
        for (int c = 0; c < n; ++c)
            if (f.list[c] == picked) { best = f.ex[c]; break; }
        *out_logit = best;
    }
}

// ---- the k likeliest rows of several columns

constexpr int kTopGroups = 4;      // groups of 8 columns one score launch takes (a weight fragment serves them all)
constexpr int kTopCols = 8 * kTopGroups;   // columns one score launch takes
constexpr int kTopPer = 8;         // candidates kept per tile of 32 rows and column
constexpr int kTopCand = 128;      // rows rescored exactly per column
constexpr float kTopWide = 12.0f;  // a row is a candidate when its approximate score is within this of the column's best

// Per tile and column, the tile's best kTopPer approximate scores.
template <int N_IN>
__global__ void __launch_bounds__(128) q80_screen_score_cols_kernel(const uint4* __restrict__ wq,
                                                                    const uint32_t* __restrict__ sc,
                                                                    const px::X81* __restrict__ x, int nc, int n_rows,
                                                                    int64_t n_tiles, float2* __restrict__ cand) {
    __shared__ px::ColsShared<N_IN, kTopGroups, false> sh;
    px::score_cols<N_IN, kTopGroups, false>(sh, wq, sc, x, nc, n_rows, n_tiles, [&](int c, int tile, float v, float) {
        px::tile_best<kTopPer>(v, tile, cand + ((size_t) c * n_tiles + tile) * kTopPer);
    });
}

struct TopShared {
    float wmax[16];
    int list[kTopCand];
    float ex[kTopCand];
    int cnt;
    int hist[256];
    unsigned long long want;
    int need;
};

// Column blockIdx.x: the candidates within kTopWide of its best approximate score (the kTopCand best of them when more
// qualify, by px::cand_key), each scored exactly with native_mmvq's one-column arithmetic, then the k best exact rows
// (the lower row on a tie) at out + c * stride in row_logprobs' layout, their raw logits as the scores.
template <int N_IN, bool PL>
__global__ void __launch_bounds__(512) q80_screen_topk_kernel(const Q80B* __restrict__ head, const Q81B* __restrict__ x,
                                                              int64_t n_tiles, const float2* __restrict__ cand_all,
                                                              int k, float* __restrict__ out_all, int stride) {
    constexpr int NB = N_IN / 32;
    __shared__ __align__(16) int4 xe[NB * 4];
    __shared__ TopShared f;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, col = (int) blockIdx.x;
    const float2* cand = cand_all + (size_t) col * n_tiles * kTopPer;
    float* out = out_all + (size_t) col * stride;
    const Q81B* xc = x + (size_t) col * NB;
    const float ninf = __int_as_float(0xff800000);
    pdl_wait();
    if (tid == 0) f.cnt = 0;
    for (int i = tid; i < NB * 4; i += blockDim.x) {
        const Q81B* blk = xc + i / 4;
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * (i % 4);
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        xe[i] = make_int4(__ldg(q8), __ldg(q8 + 1), __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))), 0);
    }
    const int nc = (int) (n_tiles * kTopPer);
    float m = ninf;
    for (int i = tid; i < nc; i += 512) m = fmaxf(m, __ldcg(&cand[i].x));
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) f.wmax[warp] = m;
    __syncthreads();
    m = f.wmax[0];
    for (int i = 1; i < 16; ++i) m = fmaxf(m, f.wmax[i]);
    const float lo = m - kTopWide;
    int total = 0;
    if (m > ninf) {
        for (int i = tid; i < nc; i += 512) {
            const float2 c = __ldcg(&cand[i]);
            if (c.x > ninf && c.x >= lo) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < kTopCand) f.list[p] = __float_as_int(c.y);
            }
        }
        __syncthreads();
        total = f.cnt;
    }
    if (total > kTopCand) {   // the kTopCand best keys: a radix select over the key's bytes, most significant first
        const unsigned long long kth = px::kth_key(f, nc, cand, lo, kTopCand);
        if (tid == 0) f.cnt = 0;
        __syncthreads();
        for (int i = tid; i < nc; i += 512) {
            const float2 c = __ldcg(&cand[i]);
            if (c.x > ninf && c.x >= lo && px::cand_key(c) >= kth) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < kTopCand) f.list[p] = __float_as_int(c.y);
            }
        }
        __syncthreads();
    }
    const int n = total < kTopCand ? total : kTopCand;
    if (n > 0) {
        typename RescoreRow<NB, PL>::Row cur, nxt;
        if (warp < n) RescoreRow<NB, PL>::load(head, f.list[warp], lane, cur);
        for (int c = warp; c < n; c += 16) {
            if (c + 16 < n) RescoreRow<NB, PL>::load(head, f.list[c + 16], lane, nxt);
            const float y = RescoreRow<NB, PL>::dot(cur, xe, lane);
            if (lane == 0) f.ex[c] = y;
            cur = nxt;
        }
    }
    __syncthreads();
    if (tid < 2) out[tid] = 0.0f;
    if (tid < n) {
        const float v = f.ex[tid];
        const int r = f.list[tid];
        int rank = 0;
        for (int j = 0; j < n; ++j) rank += f.ex[j] > v || (f.ex[j] == v && f.list[j] < r);
        if (rank < k) {
            reinterpret_cast<int*>(out)[2 + 2 * rank] = r;
            out[3 + 2 * rank] = v;
        }
    }
    for (int j = n + tid; j < k; j += 512) {
        reinterpret_cast<int*>(out)[2 + 2 * j] = -1;
        out[3 + 2 * j] = ninf;
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void check_planes(int n_in, bool planes, const char* what) {
    if (planes && n_in != 2048) {
        basalt::log::error("basalt", "%s: no planes for rows of %d values", what, n_in);
        std::exit(1);
    }
}

void check_width(int n_in, const char* what) {
    if (!q80_screen_supported(n_in)) {
        basalt::log::error("basalt", "%s: no screen for rows of %d values", what, n_in);
        std::exit(1);
    }
}

}  // namespace

bool q80_screen_supported(int n_in) noexcept { return n_in == 3072 || n_in == 2048; }

size_t q80_screen_bytes(int n_in, int64_t n_rows) { return px::bytes(n_rows, n_in); }

size_t q80_screen_scratch_bytes(int64_t n_rows) { return px::scratch_bytes(n_rows); }

void q80_screen_pack(const void* head_q8_0, int n_in, int64_t n_rows, void* screen, void* stream, bool planes) {
    check_width(n_in, "q80_screen_pack");
    check_planes(n_in, planes, "q80_screen_pack");
    const cudaStream_t s = (cudaStream_t) stream;
    cudaMemsetAsync(screen, 0, px::bytes(n_rows, n_in), s);   // the last tile's rows past n_rows score as zeros
    const int64_t total = n_rows * (n_in / 32);
    const unsigned blocks = (unsigned) ((total + 127) / 128);
    const Q80B* h = (const Q80B*) head_q8_0;
    uint16_t* sc = px::scales(screen, n_rows, n_in);
    if (n_in == 2048 && planes)
        q80_screen_pack_kernel<2048, true><<<blocks, 128, 0, s>>>(h, n_rows, (uint4*) screen, sc);
    else if (n_in == 2048)
        q80_screen_pack_kernel<2048, false><<<blocks, 128, 0, s>>>(h, n_rows, (uint4*) screen, sc);
    else
        q80_screen_pack_kernel<3072, false><<<blocks, 128, 0, s>>>(h, n_rows, (uint4*) screen, sc);
    check("q80_screen_pack");
}

namespace {
template <int N_IN, bool PL>
void launch_top1(const void* screen, const void* head_q8_0, const void* x_q8_1, int64_t n_rows, void* scratch,
                 int32_t* out_id, cudaStream_t s, float* out_logit, float* out_prob) {
    const int tiles = (int) px::tiles(n_rows);
    float2* cand = (float2*) scratch;
    float2* part = cand + (size_t) tiles * px::kPer;
    launch_pdl(q80_screen_score_kernel<N_IN>, dim3((unsigned) tiles), dim3(128), 0, s, (const uint4*) screen,
               (const uint32_t*) px::scales(const_cast<void*>(screen), n_rows, N_IN), (const px::X81*) x_q8_1,
               (int) n_rows, cand, part);
    if (out_prob != nullptr)
        launch_pdl(q80_screen_final_kernel<N_IN, true, PL>, dim3(1), dim3(512), 0, s, (const Q80B*) head_q8_0,
                   (const Q81B*) x_q8_1, tiles, (const float2*) cand, (const float2*) part, out_id, out_logit, out_prob);
    else
        launch_pdl(q80_screen_final_kernel<N_IN, false, PL>, dim3(1), dim3(512), 0, s, (const Q80B*) head_q8_0,
                   (const Q81B*) x_q8_1, tiles, (const float2*) cand, (const float2*) part, out_id, out_logit, out_prob);
}

}  // namespace

void q80_screen_top1(const void* screen, const void* head_q8_0, const void* x_q8_1, int n_in, int64_t n_rows,
                     void* scratch, int32_t* out_id, void* stream, float* out_logit, float* out_prob, bool planes) {
    check_width(n_in, "q80_screen_top1");
    check_planes(n_in, planes, "q80_screen_top1");
    const cudaStream_t s = (cudaStream_t) stream;
    if (n_in == 2048 && planes)
        launch_top1<2048, true>(screen, head_q8_0, x_q8_1, n_rows, scratch, out_id, s, out_logit, out_prob);
    else if (n_in == 2048)
        launch_top1<2048, false>(screen, head_q8_0, x_q8_1, n_rows, scratch, out_id, s, out_logit, out_prob);
    else
        launch_top1<3072, false>(screen, head_q8_0, x_q8_1, n_rows, scratch, out_id, s, out_logit, out_prob);
    check("q80_screen_top1");
}

size_t q80_screen_topk_scratch_bytes(int64_t n_rows, int ncols) {
    return (size_t) px::tiles(n_rows) * kTopPer * (size_t) ncols * sizeof(float2);
}

// The grid of a score launch: as many blocks as the card holds at once (each walks tiles), or one a tile when fewer.
template <class K>
dim3 score_grid(K kernel, int64_t tiles) {
    int dev = 0, sms = 0, occ = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, 128, 0);
    const int64_t fit = (int64_t) std::max(1, sms) * std::max(1, occ);
    return dim3((unsigned) std::min<int64_t>(tiles, fit));
}

void q80_screen_topk(const void* screen, const void* head_q8_0, const void* x_q8_1, int n_in, int64_t n_rows, int ncols,
                     int k, void* scratch, float* out, int stride, void* stream, bool planes) {
    check_width(n_in, "q80_screen_topk");
    check_planes(n_in, planes, "q80_screen_topk");
    if (ncols <= 0) return;
    if (k < 1 || k > kTopCand || stride < 2 + 2 * k) {
        basalt::log::error("basalt", "q80_screen_topk: %d candidates in rows of %d floats", k, stride);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const int64_t tiles = px::tiles(n_rows);
    const uint4* wq = (const uint4*) screen;
    const uint32_t* sc = (const uint32_t*) px::scales(const_cast<void*>(screen), n_rows, n_in);
    float2* cand = (float2*) scratch;
    const size_t xb = (size_t) (n_in / 32) * sizeof(Q81B);
    for (int c0 = 0; c0 < ncols; c0 += kTopCols) {
        const int nc = std::min(kTopCols, ncols - c0);
        const px::X81* xc = (const px::X81*) ((const char*) x_q8_1 + (size_t) c0 * xb);
        float2* cc = cand + (size_t) c0 * tiles * kTopPer;
        if (n_in == 2048)
            launch_pdl(q80_screen_score_cols_kernel<2048>, score_grid(q80_screen_score_cols_kernel<2048>, tiles), dim3(128), 0, s,
                       wq, sc, xc, nc, (int) n_rows, tiles, cc);
        else
            launch_pdl(q80_screen_score_cols_kernel<3072>, score_grid(q80_screen_score_cols_kernel<3072>, tiles), dim3(128), 0, s,
                       wq, sc, xc, nc, (int) n_rows, tiles, cc);
    }
    if (n_in == 2048 && planes)
        launch_pdl(q80_screen_topk_kernel<2048, true>, dim3((unsigned) ncols), dim3(512), 0, s, (const Q80B*) head_q8_0,
                   (const Q81B*) x_q8_1, tiles, (const float2*) cand, k, out, stride);
    else if (n_in == 2048)
        launch_pdl(q80_screen_topk_kernel<2048, false>, dim3((unsigned) ncols), dim3(512), 0, s, (const Q80B*) head_q8_0,
                   (const Q81B*) x_q8_1, tiles, (const float2*) cand, k, out, stride);
    else
        launch_pdl(q80_screen_topk_kernel<3072, false>, dim3((unsigned) ncols), dim3(512), 0, s, (const Q80B*) head_q8_0,
                   (const Q81B*) x_q8_1, tiles, (const float2*) cand, k, out, stride);
    check("q80_screen_topk");
}

}  // namespace basalt::kernels
