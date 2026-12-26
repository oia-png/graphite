// src/kernels/cuda/head_screen.cu - see include/basalt/kernels/head_screen.hpp.
#include "basalt/kernels/head_screen.hpp"
#include "basalt/kernels/head_proxy.cuh"
#include "basalt/kernels/head_proxy_cols.cuh"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kSeeds = kHeadScreenSeeds;   // a multiple of 16
constexpr int kTilePer = 4;                // seed candidates kept per tile of 32 rows and column
constexpr int kSelectRows = 4096;          // rows of one block of the selection
constexpr int kSelectThreads = 256, kScatterThreads = 256;

// The approximate pass: every row's score plus its guard into y, each tile's best approximate scores into cand.
template <int N_IN, int GROUPS>
__global__ void __launch_bounds__(128) head_screen_score_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                                                                const px::X81* __restrict__ x, int nc, int n_rows,
                                                                int64_t n_tiles, float2* __restrict__ cand,
                                                                float* __restrict__ y) {
    __shared__ px::ColsShared<N_IN, GROUPS, true> sh;
    px::score_cols<N_IN, GROUPS, true>(sh, wq, sc, x, nc, n_rows, n_tiles, [&](int c, int tile, float v, float b) {
        const int row = tile * 32 + (int) (threadIdx.x & 31);
        if (row < n_rows) y[(size_t) c * n_rows + row] = v + kHeadScreenGuard * sqrtf(b);
        px::tile_best<kTilePer>(v, tile, cand + ((size_t) c * n_tiles + tile) * kTilePer);
    });
}

struct SeedShared {
    int list[kSeeds];
    int cnt;
    int hist[256];
    unsigned long long want;
    int need;
};

// Column blockIdx.x: its kSeeds best candidates into seeds, padded with a valid row; its counts cleared and its list filled
// with valid rows for the stages behind.
__global__ void __launch_bounds__(512) head_screen_seeds_kernel(int64_t n_tiles, const float2* __restrict__ cand_all, int cap,
                                                                int* __restrict__ seeds, int* __restrict__ n_seeds,
                                                                int* __restrict__ list, int* __restrict__ counts) {
    __shared__ SeedShared f;
    pdl_launch_dependents();
    pdl_wait();
    const int tid = threadIdx.x, c = (int) blockIdx.x;
    const float2* cand = cand_all + (size_t) c * n_tiles * kTilePer;
    const int nc = (int) (n_tiles * kTilePer);
    const float ninf = __int_as_float(0xff800000);
    if (tid == 0) f.cnt = 0;
    __syncthreads();
    const auto collect = [&](unsigned long long least) {
        for (int i = tid; i < nc; i += 512) {
            const float2 v = __ldcg(&cand[i]);
            if (v.x > ninf && px::cand_key(v) >= least) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < kSeeds) f.list[p] = __float_as_int(v.y);
            }
        }
        __syncthreads();
    };
    collect(0ull);
    const int total = f.cnt;
    if (total > kSeeds) {
        const unsigned long long kth = px::kth_key(f, nc, cand, ninf, kSeeds);
        if (tid == 0) f.cnt = 0;
        __syncthreads();
        collect(kth);
    }
    const int n = min(total, kSeeds);
    if (tid < kSeeds) seeds[(size_t) c * kSeeds + tid] = n == 0 ? 0 : f.list[tid < n ? tid : 0];
    if (tid == 0) {
        n_seeds[c] = n;
        counts[c] = 0;
    }
    for (int i = tid; i < cap; i += 512) list[(size_t) c * cap + i] = 0;
}

// Rows blockIdx.x * kSelectRows .. of column blockIdx.y: the floor from the seeds' exact scores, the rows whose guarded
// score (a seed's: at least its exact one) reaches it onto the column's list (in any order), -infinity for all.
__global__ void __launch_bounds__(kSelectThreads) head_screen_select_kernel(int64_t n_rows, const HeadScreenRule* __restrict__ rule,
                                                                            const int* __restrict__ seeds,
                                                                            const float* __restrict__ seed_y,
                                                                            const int* __restrict__ n_seeds, int cap,
                                                                            float* __restrict__ y, int* __restrict__ list,
                                                                            int* __restrict__ counts) {
    __shared__ float best, ranked;
    pdl_launch_dependents();
    pdl_wait();
    const int tid = threadIdx.x, lane = tid & 31, c = (int) blockIdx.y;
    const float ninf = __int_as_float(0xff800000);
    const float* e = seed_y + (size_t) c * kSeeds;
    const int n = n_seeds[c], rank = rule->rank;
    if (tid == 0) best = ranked = ninf;
    __syncthreads();
    float* yc = y + (size_t) c * n_rows;
    int* lc = list + (size_t) c * cap;
    const int64_t r0 = (int64_t) blockIdx.x * kSelectRows;
    if (tid < n) {   // this seed's place among the exact scores
        const float v = e[tid];
        const int64_t r = seeds[(size_t) c * kSeeds + tid];
        if (r >= r0 && r < r0 + kSelectRows) yc[r] = fmaxf(yc[r], v);
        int before = 0;
        for (int j = 0; j < n; ++j) before += e[j] > v || (e[j] == v && j < tid);
        if (before == 0) best = v;
        if (before == rank - 1) ranked = v;
    }
    __syncthreads();
    float floor = rank > 0 ? ranked : ninf;
    if (rule->below >= 0.0f) floor = fmaxf(floor, best - rule->below);
    for (int i = tid; i < kSelectRows; i += kSelectThreads) {
        const int64_t r = r0 + i;
        bool in = false;
        if (r < n_rows) {
            const float u = yc[r];
            in = u > ninf && u >= floor;
            yc[r] = ninf;
        }
        const unsigned mask = __ballot_sync(0xffffffffu, in);
        if (mask == 0u) continue;
        int at = 0;
        if (lane == 0) at = atomicAdd(&counts[c], __popc(mask));
        at = __shfl_sync(0xffffffffu, at, 0) + __popc(mask & ((1u << lane) - 1u));
        if (in && at < cap) lc[at] = (int) r;
    }
}

// Block (blockIdx.x, column blockIdx.y): the listed rows' exact scores to their places.
__global__ void __launch_bounds__(kScatterThreads) head_screen_scatter_kernel(int64_t n_rows, const int* __restrict__ list,
                                                                              const float* __restrict__ exact,
                                                                              const int* __restrict__ counts, int cap,
                                                                              float* __restrict__ y) {
    pdl_launch_dependents();
    pdl_wait();
    const int c = (int) blockIdx.y, i = (int) (blockIdx.x * kScatterThreads + threadIdx.x);
    if (i >= min(counts[c], cap)) return;
    y[(size_t) c * n_rows + list[(size_t) c * cap + i]] = exact[(size_t) c * cap + i];
}

// What a format brings: the exact scores of listed rows, with the bits of the head's own product.
void exact_rows(HeadFormat format, const void* head, const void* x_q8_1, int n_in, const int* list, const int* count, int cap,
                int ncols, float* y, void* stream) {
    switch (format) {
        case HeadFormat::Mxfp8: native_mxfp8_mmvq_rows(head, x_q8_1, n_in, list, count, cap, ncols, y, stream); return;
    }
}

struct Scratch {   // a call's stages, one behind the other
    float2* cand;      // [ncols][tiles][kTilePer]
    int *seeds, *n_seeds;
    float* seed_y;
    int* list;         // [ncols][cap]
    float* exact;
    size_t bytes;
};
Scratch lay(void* base, int64_t n_rows, int ncols, int cap) {
    Scratch s{};
    char* at = (char*) base;
    const auto take = [&](size_t n) {
        char* p = at + s.bytes;
        s.bytes += (n + 255) / 256 * 256;
        return p;
    };
    s.cand = (float2*) take((size_t) ncols * px::tiles(n_rows) * kTilePer * sizeof(float2));
    s.seeds = (int*) take((size_t) ncols * kSeeds * 4);
    s.n_seeds = (int*) take((size_t) ncols * 4);
    s.seed_y = (float*) take((size_t) ncols * kSeeds * 4);
    s.list = (int*) take((size_t) ncols * cap * 4);
    s.exact = (float*) take((size_t) ncols * cap * 4);
    return s;
}

[[noreturn]] void refuse(const char* what, const char* why) {
    basalt::log::error("basalt", "%s: %s", what, why);
    std::exit(1);
}

// The grid of a scoring launch: as many blocks as the card holds at once (each walks tiles), or one a tile when fewer.
template <class K>
dim3 score_grid(K kernel, int64_t tiles) {
    int dev = 0, sms = 0, occ = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, 128, 0);
    return dim3((unsigned) std::min<int64_t>(tiles, (int64_t) std::max(1, sms) * std::max(1, occ)));
}

constexpr int kColsMost = 16;   // columns one scoring launch takes

template <int N_IN>
void launch_score(const void* screen, const void* x_q8_1, int64_t n_rows, int ncols, float2* cand, float* y, cudaStream_t s) {
    const int64_t tiles = px::tiles(n_rows);
    const uint4* wq = (const uint4*) screen;
    const uint32_t* sc = (const uint32_t*) px::scales(const_cast<void*>(screen), n_rows, N_IN);
    for (int c0 = 0; c0 < ncols; c0 += kColsMost) {
        const int nc = std::min(kColsMost, ncols - c0);
        const px::X81* x = (const px::X81*) x_q8_1 + (size_t) c0 * (N_IN / 32);
        float2* cc = cand + (size_t) c0 * tiles * kTilePer;
        float* yc = y + (size_t) c0 * n_rows;
        const auto go = [&](auto kernel) { launch_pdl(kernel, score_grid(kernel, tiles), dim3(128), 0, s, wq, sc, x, nc, (int) n_rows, tiles, cc, yc); };
        if (nc <= 8) go(head_screen_score_kernel<N_IN, 1>);
        else go(head_screen_score_kernel<N_IN, 2>);
    }
}

}  // namespace

bool head_screen_supported(HeadFormat format, int n_in) noexcept { return format == HeadFormat::Mxfp8 && mx_screen_supported(n_in); }

size_t head_screen_bytes(int n_in, int64_t n_rows) { return px::bytes(n_rows, n_in); }

size_t head_screen_scratch_bytes(int64_t n_rows, int ncols, int cap) { return lay(nullptr, n_rows, ncols, cap).bytes; }

void head_screen_pack(HeadFormat format, const void* head, int n_in, int64_t n_rows, void* screen, void* stream) {
    if (!head_screen_supported(format, n_in)) refuse("head_screen_pack", "no screen for this head");
    switch (format) {
        case HeadFormat::Mxfp8: mx_screen_pack(head, n_in, n_rows, screen, stream); return;
    }
}

void head_screen_logits(HeadFormat format, const void* screen, const void* head, const void* x_q8_1, int n_in, int64_t n_rows,
                        int ncols, const HeadScreenRule* rule, int cap, void* scratch, float* logits, int32_t* counts,
                        void* stream) {
    if (!head_screen_supported(format, n_in)) refuse("head_screen_logits", "no screen for this head");
    if (ncols <= 0 || cap <= 0 || cap % 16 != 0) refuse("head_screen_logits", "columns, and a capacity of whole blocks of 16 rows");
    const cudaStream_t s = (cudaStream_t) stream;
    const Scratch t = lay(scratch, n_rows, ncols, cap);
    const int64_t tiles = px::tiles(n_rows);
    const unsigned nc = (unsigned) ncols;
    if (n_in == 2048) launch_score<2048>(screen, x_q8_1, n_rows, ncols, t.cand, logits, s);
    else if (n_in == 3072) launch_score<3072>(screen, x_q8_1, n_rows, ncols, t.cand, logits, s);
    else launch_score<4096>(screen, x_q8_1, n_rows, ncols, t.cand, logits, s);
    launch_pdl(head_screen_seeds_kernel, dim3(nc), dim3(512), 0, s, tiles, (const float2*) t.cand, cap, t.seeds, t.n_seeds, t.list,
               counts);
    exact_rows(format, head, x_q8_1, n_in, t.seeds, t.n_seeds, kSeeds, ncols, t.seed_y, stream);
    launch_pdl(head_screen_select_kernel, dim3((unsigned) ((n_rows + kSelectRows - 1) / kSelectRows), nc), dim3(kSelectThreads), 0, s,
               n_rows, rule, (const int*) t.seeds, (const float*) t.seed_y, (const int*) t.n_seeds, cap, logits, t.list, counts);
    exact_rows(format, head, x_q8_1, n_in, t.list, counts, cap, ncols, t.exact, stream);
    launch_pdl(head_screen_scatter_kernel, dim3((unsigned) ((cap + kScatterThreads - 1) / kScatterThreads), nc), dim3(kScatterThreads), 0,
               s, n_rows, (const int*) t.list, (const float*) t.exact, (const int*) counts, cap, logits);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) refuse("head_screen_logits", cudaGetErrorString(e));
}

}  // namespace basalt::kernels
