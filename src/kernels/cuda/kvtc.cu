// src/kernels/cuda/kvtc.cu - see include/basalt/kernels/kvtc.hpp.
#include "basalt/kernels/kvtc.hpp"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/kvtc_dev.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

namespace basalt::kernels {
namespace {

constexpr int HD = 256, NKV = 2, CELLS = 4, ROW = 144, HALF_ROT = 32;
constexpr int SLOT = 18;   // a row's 32-value slot: two E4M3 scale bytes (values 0..15, 16..31), then 16 code bytes

// Value `lane` of an NVFP4 slot in fp32: E2M1 code x E4M3 scale, exact (value j is byte j's low nibble, j + 16 its high).
__device__ __forceinline__ float load_fp4(const uint8_t* slot, int lane) {
    const uint32_t scale = slot[lane < 16 ? 0 : 1];
    const uint32_t byte = slot[2 + (lane & 15)];
    const uint32_t code = lane < 16 ? (byte & 15u) : (byte >> 4);
    return kv4_e2m1_value14(code) * (kv4_e4m3_value(scale) * 16384.0f);
}

// The slot of the 32 values x the lanes hold, as the NVFP4 writer packs it (kv_q4.cu's fp4_group, q4_store).
__device__ __forceinline__ void store_fp4(float x, int lane, uint8_t* slot) {
    const uint32_t sc = kv4_group_scale(kv4_amax16(x));
    const uint32_t qc = kv4_group_code(x, kv4_e4m3_value(sc));
    const uint32_t qhi = __shfl_down_sync(0xffffffffu, qc, 16);
    const uint32_t sc_hi = __shfl_down_sync(0xffffffffu, sc, 16);
    if (lane == 0) {
        slot[0] = (uint8_t) sc;
        slot[1] = (uint8_t) sc_hi;
    }
    if (lane < 16) slot[2 + lane] = (uint8_t) (qc | (qhi << 4));
}

using kvtc_dev::fwht_regs;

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
    float reg[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) reg[g] = load_fp4(src + g * SLOT, lane);
    fwht_regs(reg, lane);
    if (keys) rope_regs(reg, lane, (long long) blocks[i] * CELLS + cell, cos_tab, sin_tab, -1.0f);
    const int64_t width = (int64_t) pools.layers * NKV * HD, off = (int64_t) lh * HD;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int64_t c = off + g * 32 + lane;
        X[row * width + c] = reg[g] - (mean != nullptr ? mean[c] : 0.0f);
    }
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
    uint8_t* dst = pools.base[layer] + ((page * NKV + h) * CELLS + cell) * (long long) ROW;
#pragma unroll
    for (int g = 0; g < 8; ++g) store_fp4(reg[g], lane, dst + g * SLOT);
}

// C [M][N] = A [M][K] (fp32, rounded to fp16 as loaded) * B [K][col0 ..) (fp16) + add[col0 + n] on tensor cores: 64 x 64
// tiles, four warps of 32 x 32 (2 x 2 fragments of 16 x 16 x 16), k-steps of 32, fp32 sums; the tile goes out through
// shared memory (bounds and the mean)
__global__ void __launch_bounds__(128) gemm_nn_tc_kernel(const float* __restrict__ A, const uint16_t* __restrict__ B,
                                                         int64_t ldb, int64_t col0, const float* __restrict__ add,
                                                         float* __restrict__ C, int64_t M, int64_t N, int64_t K) {
    namespace w = nvcuda::wmma;
    constexpr int TA = 32 + 8, TB = 64 + 8, TC = 64 + 4;
    __shared__ __align__(32) unsigned char raw[64 * TC * 4];   // A and B tiles, then the output tile
    __half* As = reinterpret_cast<__half*>(raw);                 // [64][TA]
    __half* Bs = As + 64 * TA;                                    // [32][TB]
    float* Cs = reinterpret_cast<float*>(raw);                    // [64][TC]
    const int t = threadIdx.x, warp = t >> 5, wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    const int64_t m0 = (int64_t) blockIdx.y * 64, n0 = (int64_t) blockIdx.x * 64;
    w::fragment<w::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) w::fill_fragment(acc[i][j], 0.0f);
    for (int64_t k0 = 0; k0 < K; k0 += 32) {
        for (int e = t; e < 64 * 32; e += 128) {
            const int r = e / 32, c = e % 32;
            const int64_t m = m0 + r, k = k0 + c;
            As[r * TA + c] = (m < M && k < K) ? __float2half_rn(A[m * K + k]) : __float2half_rn(0.0f);
        }
        for (int e = t; e < 32 * 64; e += 128) {
            const int r = e / 64, c = e % 64;
            const int64_t k = k0 + r, n = n0 + c;
            Bs[r * TB + c] = (k < K && n < N) ? __ushort_as_half(B[k * ldb + col0 + n]) : __float2half_rn(0.0f);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            w::fragment<w::matrix_a, 16, 16, 16, __half, w::row_major> a[2];
            w::fragment<w::matrix_b, 16, 16, 16, __half, w::row_major> b[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) w::load_matrix_sync(a[i], As + (wm + 16 * i) * TA + kk, TA);
#pragma unroll
            for (int j = 0; j < 2; ++j) w::load_matrix_sync(b[j], Bs + kk * TB + wn + 16 * j, TB);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) w::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            w::store_matrix_sync(Cs + (wm + 16 * i) * TC + wn + 16 * j, acc[i][j], TC, w::mem_row_major);
    __syncthreads();
    for (int e = t; e < 64 * 64; e += 128) {
        const int r = e / 64, c = e % 64;
        const int64_t m = m0 + r, n = n0 + c;
        if (m < M && n < N) C[m * N + n] = Cs[r * TC + c] + (add ? add[col0 + n] : 0.0f);
    }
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

// grid (n_blocks * 4, 2): one position's components of K (y 0) or V (y 1), a thread a component; a symbol of at most
// 15 bits (the widths are 4-bit fields) spans at most three bytes
__global__ void __launch_bounds__(256) unpack_kernel(const uint8_t* __restrict__ in, KvtcQuant qk, KvtcQuant qv,
                                                     int64_t rec_bytes, float* __restrict__ Yk, float* __restrict__ Yv) {
    const int64_t pc = blockIdx.x, i = pc / CELLS;
    const int cell = (int) (pc % CELLS);
    const KvtcQuant q = blockIdx.y == 0 ? qk : qv;
    float* y = (blockIdx.y == 0 ? Yk : Yv) + pc * (int64_t) q.kept;
    const uint8_t* rec = in + i * rec_bytes;
    const int64_t base = (int64_t) cell * (qk.payload_bits + qv.payload_bits);
    for (int c = threadIdx.x; c < q.kept; c += blockDim.x) {
        const uint2 g = __ldg(q.grp + (c >> 3));
        const int j = c & 7;
        uint32_t off = g.x;
        for (int k = 0; k < j; ++k) off += (g.y >> (4 * k)) & 15u;
        const uint32_t b = (g.y >> (4 * j)) & 15u;
        const int64_t bit = base + off;
        const int sh = (int) (bit & 7);
        uint32_t w = rec[bit >> 3];
        if (sh + (int) b > 8) w |= (uint32_t) rec[(bit >> 3) + 1] << 8;
        if (sh + (int) b > 16) w |= (uint32_t) rec[(bit >> 3) + 2] << 16;
        const uint32_t sym = (w >> sh) & ((1u << b) - 1u);
        const float2 l = __ldg(q.ls + c);
        y[c] = fmaf((float) sym, l.y, l.x);
    }
}

// grid (T, T), 256 threads of 4 x 4 outputs, rows in steps of 16: tile (blockIdx.y, blockIdx.x) of X^T X, upper only
__global__ void gram_kernel(const float* __restrict__ X, int64_t rows, int64_t dims, float* __restrict__ G) {
    const int64_t ti = blockIdx.y, tj = blockIdx.x, T = dims / 64;
    if (ti > tj) return;
    __shared__ float As[16][64 + 1];
    __shared__ float Bs[16][64 + 1];
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    float acc[4][4] = {};
    for (int64_t r0 = 0; r0 < rows; r0 += 16) {
        for (int e = threadIdx.x; e < 16 * 64; e += 256) {
            const int kk = e / 64, c = e % 64;
            const int64_t r = r0 + kk;
            As[kk][c] = r < rows ? X[r * dims + ti * 64 + c] : 0.0f;
            Bs[kk][c] = r < rows ? X[r * dims + tj * 64 + c] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = As[kk][ty * 4 + i];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = Bs[kk][tx * 4 + j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    float* g = G + (ti * T - ti * (ti - 1) / 2 + (tj - ti)) * 4096;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) g[(ty * 4 + i) * 64 + tx * 4 + j] += acc[i][j];
}

// one column a thread
__global__ void colsum_kernel(const float* __restrict__ X, int64_t rows, int64_t dims, double* __restrict__ s1) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dims) return;
    double s = 0;
    for (int64_t r = 0; r < rows; ++r) s += (double) X[r * dims + c];
    s1[c] += s;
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

void kvtc_gram(const float* X, int64_t rows, int64_t dims, float* G, double* s1, void* stream) {
    if (rows <= 0 || dims <= 0 || dims % 64 != 0) return;
    const unsigned T = (unsigned) (dims / 64);
    gram_kernel<<<dim3(T, T), 256, 0, (cudaStream_t) stream>>>(X, rows, dims, G);
    colsum_kernel<<<(unsigned) ((dims + 255) / 256), 256, 0, (cudaStream_t) stream>>>(X, rows, dims, s1);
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
    gemm_nn_tc_kernel<<<g, 128, 0, (cudaStream_t) stream>>>(A, B, ldb, col0, mean, C, M, N, K);
}

void kvtc_gemm_nn_f32(const float* A, const uint16_t* B, int64_t ldb, int64_t col0, const float* mean, float* C,
                      int64_t M, int64_t N, int64_t K, void* stream) {
    const dim3 g((unsigned) ((N + 63) / 64), (unsigned) ((M + 63) / 64));
    gemm_kernel<false><<<g, 256, 0, (cudaStream_t) stream>>>(A, B, ldb, col0, mean, C, M, N, K);
}

void kvtc_pack(const float* Yk, const float* Yv, const KvtcQuant& qk, const KvtcQuant& qv, int64_t n_blocks,
               int64_t rec_bytes, uint8_t* out, void* stream) {
    if (n_blocks <= 0) return;
    pack_kernel<<<(unsigned) ((n_blocks + 63) / 64), 64, 0, (cudaStream_t) stream>>>(Yk, Yv, qk, qv, n_blocks, rec_bytes,
                                                                                    out);
}

void kvtc_reading_groups(const uint8_t* bits, const float* lo, const float* step, int kept, uint32_t first_bit,
                         std::vector<uint2>& grp, std::vector<float2>& ls) {
    const int pad = (kept + 31) / 32 * 32;
    grp.assign((size_t) pad / 8, uint2{0u, 0u});
    ls.assign((size_t) pad, float2{0.0f, 0.0f});
    uint32_t at = first_bit;
    for (int g = 0; g < pad / 8; ++g) {
        grp[(size_t) g].x = at;
        for (int j = 0; j < 8; ++j) {
            const int c = 8 * g + j;
            if (c >= kept) continue;
            grp[(size_t) g].y |= (uint32_t) bits[c] << (4 * j);
            at += bits[c];
            ls[(size_t) c] = float2{lo[c] + 0.5f * step[c], step[c]};
        }
    }
}

void kvtc_unpack(const uint8_t* in, const KvtcQuant& qk, const KvtcQuant& qv, int64_t n_blocks, int64_t rec_bytes,
                 float* Yk, float* Yv, void* stream) {
    if (n_blocks <= 0) return;
    unpack_kernel<<<dim3((unsigned) (n_blocks * CELLS), 2), 256, 0, (cudaStream_t) stream>>>(in, qk, qv, rec_bytes, Yk, Yv);
}

void kvtc_scatter(const KvtcPools& pools, int layer, const int32_t* blocks, const int32_t* phys, int64_t n_blocks,
                  bool keys, const float* cos_tab, const float* sin_tab, const float* Xl, void* stream) {
    if (n_blocks <= 0) return;
    scatter_kernel<<<dim3((unsigned) (n_blocks * CELLS), (unsigned) NKV), 32, 0, (cudaStream_t) stream>>>(
        pools, layer, blocks, phys, keys, cos_tab, sin_tab, Xl);
}

}  // namespace basalt::kernels
