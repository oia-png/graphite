// src/models/qwen4exp/kernels/kvtc.cu - see include/basalt/models/qwen4exp/kernels/kvtc.hpp.
#include "basalt/models/qwen4exp/kernels/kvtc.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

constexpr int HD = 256, NKV = 2, CELLS = 4, ROW = 144, HALF_ROT = 32;

// one 256-value row in one warp, 8 values a lane (element i * 32 + lane): the orthonormal Hadamard (its own inverse)
__device__ __forceinline__ void fwht_regs(float (&reg)[8], int lane) {
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = reg[j], v2 = __shfl_xor_sync(0xffffffffu, v, h);
            reg[j] = (lane & h) == 0 ? v + v2 : v2 - v;
        }
    }
#pragma unroll
    for (int h = 32; h < HD; h *= 2) {
        const int st = h / 32;
#pragma unroll
        for (int j = 0; j < 8; j += 2 * st) {
#pragma unroll
            for (int k = 0; k < st; ++k) {
                const float x = reg[j + k], y = reg[j + k + st];
                reg[j + k] = x + y;
                reg[j + k + st] = x - y;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) reg[j] *= 0.0625f;
}

// NEOX RoPE over the first 64 dimensions: pairs (i, i + 32), i < 32 = element i of register 0 and of register 1
// (lane i). sign +1 rotates forward, -1 back.
__device__ __forceinline__ void rope_regs(float (&reg)[8], int lane, long long pos, const float* cos_tab,
                                          const float* sin_tab, float sign) {
    const float c = cos_tab[pos * HALF_ROT + lane], s = sign * sin_tab[pos * HALF_ROT + lane];
    const float a = reg[0], b = reg[1];
    reg[0] = a * c - b * s;
    reg[1] = a * s + b * c;
}

// grid (4 * n_blocks, layers * 2), block 32: one row
__global__ void gather_kernel(KvtcPools pools, const int32_t* __restrict__ blocks, const int32_t* __restrict__ phys,
                              bool keys, const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
                              const float* __restrict__ mean, float* __restrict__ X) {
    const int64_t row = blockIdx.x;
    const int lh = blockIdx.y, l = lh / NKV, h = lh % NKV, lane = threadIdx.x;
    const int64_t i = row / CELLS;
    const int cell = (int) (row % CELLS);
    const long long page = (long long) phys[i * pools.layers + l] * (long long) pools.mul[l];
    const uint8_t* src = pools.base[l] + ((page * NKV + h) * CELLS + cell) * (long long) ROW;
    const block_q4_0* q = reinterpret_cast<const block_q4_0*>(src);
    float reg[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const float d = f32_from_f16(q[g].d);
        const uint8_t byte = q[g].qs[lane & 15];
        const int code = lane < 16 ? (byte & 15) : (byte >> 4);
        reg[g] = (float) (code - 8) * d;
    }
    fwht_regs(reg, lane);
    if (keys) rope_regs(reg, lane, (long long) blocks[i] * CELLS + cell, cos_tab, sin_tab, -1.0f);
    const int64_t width = (int64_t) pools.layers * NKV * HD, off = (int64_t) lh * HD;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int64_t c = off + g * 32 + lane;
        X[row * width + c] = reg[g] - mean[c];
    }
}

// one 32-value group of `reg` (register g) as q4_0, in the lane layout of q4_group (kv_q4.cu)
__device__ __forceinline__ void store_q4(float x, int lane, block_q4_0* blk) {
    float amax = fabsf(x), mval = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float a = __shfl_xor_sync(0xffffffffu, amax, o);
        const float v = __shfl_xor_sync(0xffffffffu, mval, o);
        if (a > amax || (a == amax && v > mval)) { amax = a; mval = v; }
    }
    const float d = mval / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    const int q = __float2int_rz(x * id + 8.5f);
    const uint8_t qc = (uint8_t) (q < 0 ? 0 : (q > 15 ? 15 : q));
    const uint8_t qhi = __shfl_down_sync(0xffffffffu, qc, 16);
    if (lane == 0) blk->d = f16_from_f32(d);
    if (lane < 16) blk->qs[lane] = (uint8_t) (qc | (qhi << 4));
}

__global__ void scatter_kernel(KvtcPools pools, int layer, const int32_t* __restrict__ blocks,
                               const int32_t* __restrict__ phys, bool keys, const float* __restrict__ cos_tab,
                               const float* __restrict__ sin_tab, const float* __restrict__ Xl) {
    const int64_t row = blockIdx.x;
    const int h = blockIdx.y, lane = threadIdx.x;
    const int64_t i = row / CELLS;
    const int cell = (int) (row % CELLS);
    float reg[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) reg[g] = Xl[row * (NKV * HD) + h * HD + g * 32 + lane];
    if (keys) rope_regs(reg, lane, (long long) blocks[i] * CELLS + cell, cos_tab, sin_tab, 1.0f);
    fwht_regs(reg, lane);
    const long long page = (long long) phys[i] * (long long) pools.mul[layer];
    block_q4_0* dst = reinterpret_cast<block_q4_0*>(pools.base[layer] + ((page * NKV + h) * CELLS + cell) * (long long) ROW);
#pragma unroll
    for (int g = 0; g < 8; ++g) store_q4(reg[g], lane, dst + g);
}

// 64 x 64 tiles, 256 threads of 4 x 4 outputs, k-steps of 16
template <bool kTransB>
__global__ void gemm_kernel(const float* __restrict__ A, const uint16_t* __restrict__ B, int64_t ldb, int64_t col0,
                            const float* __restrict__ add, float* __restrict__ C, int64_t M, int64_t N, int64_t K) {
    __shared__ float As[16][64 + 1];
    __shared__ float Bs[16][64 + 1];
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    const int64_t m0 = (int64_t) blockIdx.y * 64, n0 = (int64_t) blockIdx.x * 64;
    float acc[4][4] = {};
    for (int64_t k0 = 0; k0 < K; k0 += 16) {
        for (int e = threadIdx.x; e < 16 * 64; e += 256) {
            const int kk = e % 16, mm = e / 16;
            const int64_t m = m0 + mm, k = k0 + kk;
            As[kk][mm] = (m < M && k < K) ? A[m * K + k] : 0.0f;
            const int64_t n = n0 + mm;
            float b = 0.0f;
            if (n < N && k < K) {
                const uint16_t bits = kTransB ? B[n * ldb + k] : B[k * ldb + col0 + n];
                b = __half2float(__ushort_as_half(bits));
            }
            Bs[kk][mm] = b;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) a[r] = As[kk][ty * 4 + r];
#pragma unroll
            for (int c = 0; c < 4; ++c) b[c] = Bs[kk][tx * 4 + c];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[r][c] += a[r] * b[c];
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int64_t m = m0 + ty * 4 + r;
        if (m >= M) continue;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int64_t n = n0 + tx * 4 + c;
            if (n < N) C[m * N + n] = acc[r][c] + (add ? add[col0 + n] : 0.0f);
        }
    }
}

// one thread per block: 4 positions, K's components then V's, LSB first
__global__ void pack_kernel(const float* __restrict__ Yk, const float* __restrict__ Yv, KvtcQuant qk, KvtcQuant qv,
                            int64_t n_blocks, int64_t rec_bytes, uint8_t* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;
    uint8_t* rec = out + i * rec_bytes;
    unsigned long long acc = 0;
    int have = 0;
    int64_t at = 0;
    for (int cell = 0; cell < CELLS; ++cell) {
        for (int t = 0; t < 2; ++t) {
            const KvtcQuant& q = t == 0 ? qk : qv;
            const float* y = (t == 0 ? Yk : Yv) + (i * CELLS + cell) * (int64_t) q.kept;
            for (int c = 0; c < q.kept; ++c) {
                const int b = q.bits[c];
                const float levels = (float) (1u << b);
                float s = floorf((y[c] - q.lo[c]) / q.step[c]);
                s = fminf(fmaxf(s, 0.0f), levels - 1.0f);
                acc |= (unsigned long long) (unsigned) s << have;
                have += b;
                while (have >= 8) {
                    rec[at++] = (uint8_t) (acc & 0xFF);
                    acc >>= 8;
                    have -= 8;
                }
            }
        }
    }
    if (have > 0) rec[at++] = (uint8_t) (acc & 0xFF);
    while (at < rec_bytes) rec[at++] = 0;
}

__global__ void unpack_kernel(const uint8_t* __restrict__ in, KvtcQuant qk, KvtcQuant qv, int64_t n_blocks,
                              int64_t rec_bytes, float* __restrict__ Yk, float* __restrict__ Yv) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;
    const uint8_t* rec = in + i * rec_bytes;
    unsigned long long acc = 0;
    int have = 0;
    int64_t at = 0;
    for (int cell = 0; cell < CELLS; ++cell) {
        for (int t = 0; t < 2; ++t) {
            const KvtcQuant& q = t == 0 ? qk : qv;
            float* y = (t == 0 ? Yk : Yv) + (i * CELLS + cell) * (int64_t) q.kept;
            for (int c = 0; c < q.kept; ++c) {
                const int b = q.bits[c];
                while (have < b) {
                    acc |= (unsigned long long) rec[at++] << have;
                    have += 8;
                }
                const unsigned s = (unsigned) (acc & ((1ull << b) - 1));
                acc >>= b;
                have -= b;
                y[c] = q.lo[c] + ((float) s + 0.5f) * q.step[c];
            }
        }
    }
}

// one row a block of 128 threads: element d; pairs (i, i + n_rot / 2) for i < n_rot / 2 rotated
__global__ void pooled_rope_kernel(const uint16_t* __restrict__ in, int dim, int n_rot, const float* __restrict__ cos_tab,
                                   const float* __restrict__ sin_tab, int64_t pos0, int64_t pos_step,
                                   __half* __restrict__ out) {
    const int64_t r = blockIdx.x;
    const int64_t pos = pos0 + r * pos_step;
    const int half = n_rot / 2;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float x = __half2float(__ushort_as_half(in[r * dim + d]));
        float y = x;
        if (d < n_rot) {
            const int i = d < half ? d : d - half;
            const float c = cos_tab[pos * half + i], s = sin_tab[pos * half + i];
            const float other = __half2float(__ushort_as_half(in[r * dim + (d < half ? d + half : d - half)]));
            y = d < half ? x * c - other * s : other * s + x * c;
        }
        out[r * dim + d] = __float2half_rn(y);
    }
}

}  // namespace

void kvtc_pooled_rope(const uint16_t* in, int64_t n, int dim, int n_rot, const float* cos_tab, const float* sin_tab,
                      int64_t pos0, int64_t pos_step, __half* out, void* stream) {
    if (n <= 0) return;
    pooled_rope_kernel<<<(unsigned) n, 128, 0, (cudaStream_t) stream>>>(in, dim, n_rot, cos_tab, sin_tab, pos0, pos_step,
                                                                         out);
}

void kvtc_gather(const KvtcPools& pools, const int32_t* blocks, const int32_t* phys, int64_t n_blocks, bool keys,
                 const float* cos_tab, const float* sin_tab, const float* mean, float* X, void* stream) {
    if (n_blocks <= 0) return;
    gather_kernel<<<dim3((unsigned) (n_blocks * CELLS), (unsigned) (pools.layers * NKV)), 32, 0, (cudaStream_t) stream>>>(
        pools, blocks, phys, keys, cos_tab, sin_tab, mean, X);
}

void kvtc_gemm_nt(const float* A, const uint16_t* B, float* C, int64_t M, int64_t N, int64_t K, void* stream) {
    const dim3 g((unsigned) ((N + 63) / 64), (unsigned) ((M + 63) / 64));
    gemm_kernel<true><<<g, 256, 0, (cudaStream_t) stream>>>(A, B, K, 0, nullptr, C, M, N, K);
}

void kvtc_gemm_nn(const float* A, const uint16_t* B, int64_t ldb, int64_t col0, const float* mean, float* C, int64_t M,
                  int64_t N, int64_t K, void* stream) {
    const dim3 g((unsigned) ((N + 63) / 64), (unsigned) ((M + 63) / 64));
    gemm_kernel<false><<<g, 256, 0, (cudaStream_t) stream>>>(A, B, ldb, col0, mean, C, M, N, K);
}

void kvtc_pack(const float* Yk, const float* Yv, const KvtcQuant& qk, const KvtcQuant& qv, int64_t n_blocks,
               int64_t rec_bytes, uint8_t* out, void* stream) {
    if (n_blocks <= 0) return;
    pack_kernel<<<(unsigned) ((n_blocks + 63) / 64), 64, 0, (cudaStream_t) stream>>>(Yk, Yv, qk, qv, n_blocks, rec_bytes,
                                                                                    out);
}

void kvtc_unpack(const uint8_t* in, const KvtcQuant& qk, const KvtcQuant& qv, int64_t n_blocks, int64_t rec_bytes,
                 float* Yk, float* Yv, void* stream) {
    if (n_blocks <= 0) return;
    unpack_kernel<<<(unsigned) ((n_blocks + 63) / 64), 64, 0, (cudaStream_t) stream>>>(in, qk, qv, n_blocks, rec_bytes,
                                                                                      Yk, Yv);
}

void kvtc_scatter(const KvtcPools& pools, int layer, const int32_t* blocks, const int32_t* phys, int64_t n_blocks,
                  bool keys, const float* cos_tab, const float* sin_tab, const float* Xl, void* stream) {
    if (n_blocks <= 0) return;
    scatter_kernel<<<dim3((unsigned) (n_blocks * CELLS), (unsigned) NKV), 32, 0, (cudaStream_t) stream>>>(
        pools, layer, blocks, phys, keys, cos_tab, sin_tab, Xl);
}

}  // namespace basalt::kernels
