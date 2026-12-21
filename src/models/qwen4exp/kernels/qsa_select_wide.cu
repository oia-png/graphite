// src/models/qwen4exp/kernels/qsa_select_wide.cu - the QSA indexer's block scores for a 256-wide indexer head (Qwen4-MoE).
//
// The scores of qsa_select.cu's warp kernels (one warp per (query, block): relu of the head's dot product, summed over the
// four heads, +1e9 for a tail block that has cells), with a lane holding eight dimensions (two float4) where the 128-wide
// kernels hold four.  The two-pass scorer and the register kernels are built for 128 and decline this geometry; the
// prompt path's many queries take the tensor-core scorer below (qsa_select.cu's block_scores_tc_kernel at width 256),
// decode's few the warp kernel.
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "idx_key.cuh"
#include "basalt/kernels/kv_blocks.cuh"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "smem_opt_in.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>
#include <mutex>

namespace basalt::kernels {
namespace {

constexpr int W = 256, HEADS = 4, R = 4, WARPS = 8;

// the four heads' relu-summed dot products of a lane's eight dimensions of the key with the query rows `q` (head stride W)
__device__ __forceinline__ float score_block(const __half* key, const float* q, int lane) {
    const float4 k0 = ldk4(key + lane * 4);
    const float4 k1 = ldk4(key + 128 + lane * 4);
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < HEADS; ++h) {
        const float4 q0 = *reinterpret_cast<const float4*>(q + h * W + lane * 4);
        const float4 q1 = *reinterpret_cast<const float4*>(q + h * W + 128 + lane * 4);
        float d = k0.x * q0.x + k0.y * q0.y + k0.z * q0.z + k0.w * q0.w;
        d += k1.x * q1.x + k1.y * q1.y + k1.z * q1.z + k1.w * q1.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    return score;
}

__global__ void __launch_bounds__(WARPS * 32) block_scores_wide_kernel(const __half* __restrict__ pooled, int64_t ps,
                                                                       const __half* __restrict__ dead,
                                                                       const float* __restrict__ q_idx,
                                                                       const int32_t* __restrict__ steps,
                                                                       int64_t max_blocks, float* __restrict__ out,
                                                                       const int32_t* __restrict__ blocks) {
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int64_t b = (int64_t) blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (b > n_bid || b >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    float score = score_block(b == n_bid ? dead : pooled + b * ps, q_idx + qi * HEADS * W, lane);
    if (lane == 0) {
        if (b == n_bid && n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + b] = b < n_bid ? kv_block_score(blocks, b, score) : score;
    }
}

// rows of different sequences: row qi reads its slot's pooled and dead keys
__global__ void __launch_bounds__(WARPS * 32) block_scores_seg_wide_kernel(QsaSegTable tab,
                                                                           const float* __restrict__ q_idx,
                                                                           const int32_t* __restrict__ steps, int nq,
                                                                           int64_t max_blocks, float* __restrict__ out) {
    const int qi = blockIdx.y;
    if (qi >= nq) return;
    const int slot = tab.rows[qi].slot;
    if (slot < 0) return;
    const QsaSegSlot& sl = tab.slots[slot];
    const int32_t* st = steps + (size_t) qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int lane = threadIdx.x & 31;
    const int64_t stride = (int64_t) gridDim.x * WARPS;
    for (int64_t b = (int64_t) blockIdx.x * WARPS + (threadIdx.x >> 5); b <= n_bid && b < max_blocks; b += stride) {
        float score = score_block(b == n_bid ? sl.dead : sl.pooled + b * sl.pooled_stride, q_idx + (size_t) qi * HEADS * W, lane);
        if (lane == 0) {
            if (b == n_bid && n_kv % R != 0) score += 1e9f;
            out[(size_t) qi * max_blocks + b] = b < n_bid ? kv_block_score(sl.tier_blocks, b, score) : score;
        }
    }
}

// ---- qsa_select.cu's block_scores_tc_kernel at width 256: the block scores of many queries as one GEMM, rows (query,
// head) x columns (blocks), K = 256, relu per head summed; 3xTF32 (each operand split into a TF32 hi and lo part,
// hi*hi + hi*lo + lo*hi) keeps FP32-level accuracy, the summation order differs from the warp kernel (not bitwise).
// Blocks < n_bid only; the tail block n_bid is the warp kernel's code (block_scores_wide_tail_kernel).
constexpr int TCW_QT = 16;                 // queries per CTA (one m16 tile per indexer head)
constexpr int TCW_NB = 32;                 // blocks per tile (4 warps x n8)
constexpr int TCW_ITER = 4;                // tiles per CTA (the query tile is loaded once)
constexpr int TCW_QS = HEADS * W + 4;      // query row stride in floats
constexpr int TCW_KS = W + 4;              // key row stride
constexpr int TCW_BYTES = (TCW_QT * TCW_QS + TCW_NB * TCW_KS) * (int) sizeof(float);   // 99,072: one CTA an SM

__device__ __forceinline__ uint32_t tf32_hi_w(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void mma_tf32_w(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__global__ void __launch_bounds__(128) block_scores_tc_wide_kernel(const __half* __restrict__ pooled, int64_t ps,
                                                                   const float* __restrict__ q_idx,
                                                                   const int32_t* __restrict__ steps, int64_t nq,
                                                                   int64_t max_blocks, int64_t reach,
                                                                   float* __restrict__ out,
                                                                   const int32_t* __restrict__ blocks) {
    extern __shared__ __align__(16) float sm[];
    float* sQ = sm;                                   // [TCW_QT][TCW_QS]
    float* sK = sm + TCW_QT * TCW_QS;                 // [TCW_NB][TCW_KS]
    __shared__ int s_nbid[TCW_QT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.y * TCW_QT;
    for (int i = t; i < TCW_QT * HEADS * W / 4; i += 128) {
        const int r = i / (HEADS * W / 4), c = i % (HEADS * W / 4);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + r < nq) v = reinterpret_cast<const float4*>(q_idx + (q0 + r) * HEADS * W)[c];
        *reinterpret_cast<float4*>(sQ + r * TCW_QS + c * 4) = v;
    }
    if (t < TCW_QT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    int hi_nbid = 0;
    __syncthreads();
    for (int i = 0; i < TCW_QT; ++i) {
        if (q0 + i >= nq) break;
        hi_nbid = max(hi_nbid, s_nbid[i]);
    }
    for (int it = 0; it < TCW_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.x * TCW_ITER + it) * TCW_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;      // blocks >= every query's n_bid: nothing to score
        __syncthreads();                              // the previous tile's reads are done
        for (int i = t; i < TCW_NB * W / 4; i += 128) {
            const int r = i / (W / 4), c = i % (W / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < hi_nbid) v = ldk4(pooled + (b0 + r) * ps + c * 4);
            *reinterpret_cast<float4*>(sK + r * TCW_KS + c * 4) = v;
        }
        __syncthreads();
        float acc[HEADS][4];
#pragma unroll
        for (int h = 0; h < HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
        const float* kr = sK + (warp * 8 + gid) * TCW_KS;
#pragma unroll 4
        for (int k0 = 0; k0 < W; k0 += 8) {
            const float kx0 = kr[k0 + tig], kx1 = kr[k0 + tig + 4];
            uint32_t bh[2], bl[2];
            bh[0] = tf32_hi_w(kx0);
            bh[1] = tf32_hi_w(kx1);
            bl[0] = tf32_hi_w(kx0 - __uint_as_float(bh[0]));
            bl[1] = tf32_hi_w(kx1 - __uint_as_float(bh[1]));
#pragma unroll
            for (int h = 0; h < HEADS; ++h) {
                const float* qa = sQ + h * W + k0 + tig;
                const float x0 = qa[gid * TCW_QS], x1 = qa[(gid + 8) * TCW_QS];
                const float x2 = qa[gid * TCW_QS + 4], x3 = qa[(gid + 8) * TCW_QS + 4];
                uint32_t ah[4], al[4];
                ah[0] = tf32_hi_w(x0); ah[1] = tf32_hi_w(x1); ah[2] = tf32_hi_w(x2); ah[3] = tf32_hi_w(x3);
                al[0] = tf32_hi_w(x0 - __uint_as_float(ah[0]));
                al[1] = tf32_hi_w(x1 - __uint_as_float(ah[1]));
                al[2] = tf32_hi_w(x2 - __uint_as_float(ah[2]));
                al[3] = tf32_hi_w(x3 - __uint_as_float(ah[3]));
                mma_tf32_w(acc[h], al, bh);
                mma_tf32_w(acc[h], ah, bl);
                mma_tf32_w(acc[h], ah, bh);
            }
        }
        // relu per head, heads added in order (as the warp kernel), written where the block completed for the query
        const int64_t bc = b0 + warp * 8 + 2 * tig;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int qr = gid + half * 8;
            const int64_t qi = q0 + qr;
            if (qi >= nq) continue;
            const int nb = s_nbid[qr];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int64_t b = bc + j;
                if (b >= nb || b >= max_blocks) continue;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < HEADS; ++h) {
                    const float d = acc[h][half * 2 + j];
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = kv_block_score(blocks, b, score);
            }
        }
    }
}

// the tail block n_bid of each query (the `dead` key, +1e9 when it has cells), as the warp kernel scores it
__global__ void __launch_bounds__(32) block_scores_wide_tail_kernel(const __half* __restrict__ dead,
                                                                    const float* __restrict__ q_idx,
                                                                    const int32_t* __restrict__ steps,
                                                                    int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    if (n_bid >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    float score = score_block(dead, q_idx + qi * HEADS * W, lane);
    if (lane == 0) {
        if (n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + n_bid] = score;
    }
}

// ---- the same GEMM in FP16: K = 256 as 16 steps of 16 (mma m16n8k16, one MMA a step where 3xTF32 takes six), the
// queries and keys rounded to f16 in shared memory, products summed in FP32. About 3 significant digits a value: a
// near-tie can select another block (qsa_scores_tc_wide_parity counts them). 48 KiB of shared memory: two CTAs an SM.
constexpr int H16_QS = HEADS * W + 8;      // query row stride in halves (conflict-free fragment reads)
constexpr int H16_KS = W + 8;              // key row stride in halves
constexpr int H16_BYTES = (TCW_QT * H16_QS + TCW_NB * H16_KS) * (int) sizeof(__half);

__device__ __forceinline__ void mma_f16_w(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(128, 2) block_scores_h16_wide_kernel(const __half* __restrict__ pooled, int64_t ps,
                                                                       const float* __restrict__ q_idx,
                                                                       const int32_t* __restrict__ steps, int64_t nq,
                                                                       int64_t max_blocks, int64_t reach,
                                                                       float* __restrict__ out,
                                                                       const int32_t* __restrict__ blocks) {
    extern __shared__ __align__(16) __half smh[];
    __half* sQ = smh;                                  // [TCW_QT][H16_QS]
    __half* sK = smh + TCW_QT * H16_QS;                // [TCW_NB][H16_KS]
    __shared__ int s_nbid[TCW_QT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.y * TCW_QT;
    for (int i = t; i < TCW_QT * HEADS * W / 4; i += 128) {
        const int r = i / (HEADS * W / 4), c = i % (HEADS * W / 4);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + r < nq) v = reinterpret_cast<const float4*>(q_idx + (q0 + r) * HEADS * W)[c];
        __half2* d = reinterpret_cast<__half2*>(sQ + r * H16_QS + c * 4);
        d[0] = __floats2half2_rn(v.x, v.y);
        d[1] = __floats2half2_rn(v.z, v.w);
    }
    if (t < TCW_QT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    int hi_nbid = 0;
    __syncthreads();
    for (int i = 0; i < TCW_QT; ++i) {
        if (q0 + i >= nq) break;
        hi_nbid = max(hi_nbid, s_nbid[i]);
    }
    for (int it = 0; it < TCW_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.x * TCW_ITER + it) * TCW_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        __syncthreads();
        for (int i = t; i < TCW_NB * W / 4; i += 128) {
            const int r = i / (W / 4), c = i % (W / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < hi_nbid) v = ldk4(pooled + (b0 + r) * ps + c * 4);
            __half2* d = reinterpret_cast<__half2*>(sK + r * H16_KS + c * 4);
            d[0] = __floats2half2_rn(v.x, v.y);
            d[1] = __floats2half2_rn(v.z, v.w);
        }
        __syncthreads();
        float acc[HEADS][4];
#pragma unroll
        for (int h = 0; h < HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
        const __half* kr = sK + (warp * 8 + gid) * H16_KS + 2 * tig;   // this lane's block (B column) and k pair
#pragma unroll 4
        for (int k0 = 0; k0 < W; k0 += 16) {
            const uint32_t b0r = *reinterpret_cast<const uint32_t*>(kr + k0);
            const uint32_t b1r = *reinterpret_cast<const uint32_t*>(kr + k0 + 8);
#pragma unroll
            for (int h = 0; h < HEADS; ++h) {
                const __half* qa = sQ + h * W + k0 + 2 * tig;
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(qa + gid * H16_QS);
                a[1] = *reinterpret_cast<const uint32_t*>(qa + (gid + 8) * H16_QS);
                a[2] = *reinterpret_cast<const uint32_t*>(qa + gid * H16_QS + 8);
                a[3] = *reinterpret_cast<const uint32_t*>(qa + (gid + 8) * H16_QS + 8);
                mma_f16_w(acc[h], a, b0r, b1r);
            }
        }
        const int64_t bc = b0 + warp * 8 + 2 * tig;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int qr = gid + half * 8;
            const int64_t qi = q0 + qr;
            if (qi >= nq) continue;
            const int nb = s_nbid[qr];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int64_t b = bc + j;
                if (b >= nb || b >= max_blocks) continue;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < HEADS; ++h) {
                    const float d = acc[h][half * 2 + j];
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = kv_block_score(blocks, b, score);
            }
        }
    }
}

// this card runs block_scores_tc_wide_kernel: TF32 MMA (compute capability 8 and up) and its 99,072 bytes of shared
// memory, opted in per device
bool tc_wide_device_ok() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    static std::atomic<int> state[64];   // 0 unknown, 1 yes, 2 no
    const int known = state[dev].load(std::memory_order_acquire);
    if (known != 0) return known == 1;
    std::lock_guard<std::mutex> lk(opt_in_mutex());
    int major = 0, optin = 0;
    bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8 &&
              cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
              optin >= TCW_BYTES + 64 &&
              cudaFuncSetAttribute(block_scores_tc_wide_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, TCW_BYTES) ==
                  cudaSuccess;
    if (!ok) cudaGetLastError();
    state[dev].store(ok ? 1 : 2, std::memory_order_release);
    return ok;
}

bool h16_wide_device_ok() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    static std::atomic<int> state[64];   // 0 unknown, 1 yes, 2 no
    const int known = state[dev].load(std::memory_order_acquire);
    if (known != 0) return known == 1;
    std::lock_guard<std::mutex> lk(opt_in_mutex());
    int major = 0;
    bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8 &&
              cudaFuncSetAttribute(block_scores_h16_wide_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, H16_BYTES) ==
                  cudaSuccess;
    if (!ok) cudaGetLastError();
    state[dev].store(ok ? 1 : 2, std::memory_order_release);
    return ok;
}

}  // namespace

bool qsa_block_scores_h16_wide(const __half* pooled, int64_t pooled_stride, const __half* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                               int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                               const int32_t* blocks) {
    if (nq <= 0) return true;
    if (s.idx_dim != W || s.idx_n_head != HEADS || s.idx_block != R || nq > 65535 * TCW_QT || pooled_stride < W) return false;
    if (!h16_wide_device_ok()) return false;
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t per = (int64_t) TCW_NB * TCW_ITER;
    const dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + TCW_QT - 1) / TCW_QT));
    block_scores_h16_wide_kernel<<<grid, 128, H16_BYTES, (cudaStream_t) stream>>>(pooled, pooled_stride, q_idx, steps, nq,
                                                                                  max_blocks, reach, scores, blocks);
    block_scores_wide_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores_h16_wide: %s", cudaGetErrorString(e)); core::end_engine(1); }
    return true;
}

bool qsa_block_scores_tc_wide(const __half* pooled, int64_t pooled_stride, const __half* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                              int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                              const int32_t* blocks) {
    if (nq <= 0) return true;
    if (s.idx_dim != W || s.idx_n_head != HEADS || s.idx_block != R || nq > 65535 * TCW_QT || pooled_stride < W) return false;
    if (!tc_wide_device_ok()) return false;
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t per = (int64_t) TCW_NB * TCW_ITER;
    const dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + TCW_QT - 1) / TCW_QT));
    block_scores_tc_wide_kernel<<<grid, 128, TCW_BYTES, (cudaStream_t) stream>>>(pooled, pooled_stride, q_idx, steps, nq,
                                                                                 max_blocks, reach, scores, blocks);
    block_scores_wide_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores_tc_wide: %s", cudaGetErrorString(e)); core::end_engine(1); }
    return true;
}

void qsa_block_scores_wide(const __half* pooled, int64_t pooled_stride, const __half* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                           const int32_t* blocks) {
    if (nq <= 0) return;
    if (s.idx_dim != W || s.idx_n_head != HEADS || s.idx_block != R || nq > 65535) {
        basalt::log::error("basalt", "qsa_block_scores_wide: unsupported indexer geometry");
        core::end_engine(1);
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const dim3 grid((unsigned) ((reach + WARPS - 1) / WARPS), (unsigned) nq);
    block_scores_wide_kernel<<<grid, WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, pooled_stride, dead, q_idx, steps, max_blocks, scores, blocks);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores_wide: %s", cudaGetErrorString(e)); core::end_engine(1); }
}

void qsa_block_scores_seg_wide(const QsaSegTable& t, const float* q_idx, const int32_t* steps, int64_t nq,
                               int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0) return;
    if (s.idx_dim != W || s.idx_n_head != HEADS || s.idx_block != R || nq > 65535 || t.n_rows < nq) {
        basalt::log::error("basalt", "qsa_block_scores_seg_wide: unsupported indexer geometry or row count");
        core::end_engine(1);
    }
    // 256 CTAs wide like the 128-wide kernel: each strides over the query's blocks
    block_scores_seg_wide_kernel<<<dim3(256, (unsigned) nq), WARPS * 32, 0, (cudaStream_t) stream>>>(t, q_idx, steps, (int) nq,
                                                                                                    max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores_seg_wide: %s", cudaGetErrorString(e)); core::end_engine(1); }
}

}  // namespace basalt::kernels
