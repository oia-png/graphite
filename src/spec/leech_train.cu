// src/spec/leech_train.cu - trains the "leech" drafter: the GRU drafter (gru_format.hpp) that also reads what the model
// has. Besides the final hidden row it reads the residual rows of a few layers (RMS-normalised) and attends over the
// model's own K/V cache of one attention layer: each step's query (from the step's input and the state) is rotated as
// the model rotates its queries and scores the cached keys of the positions already verified. Trained a conversation
// at a time; checked by simulating the drafting loop on held-out answers.
//
//   leech_train --dump hidden.bin --index hidden_index.bin --gguf MODEL.gguf [--taps 1] [--attn LAYER|-1]
//               [--vocab 8192] [--rank 512] [--steps 8] [--epochs 14] [--lr 2e-3] [--dropout 0.3] [--wd 0.1] [--out F]
//
// hidden.bin: an engine run with BASALT_DUMP_HIDDEN, BASALT_DUMP_TAPS and BASALT_DUMP_KV ("HDR2" records); the index
// as gru_train's.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/kernels/dequant_bf16.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

#define CK(x)                                                                                                       \
    do {                                                                                                            \
        const cudaError_t e_ = (x);                                                                                 \
        if (e_ != cudaSuccess) {                                                                                    \
            std::fprintf(stderr, "CUDA: %s (%s:%d)\n", cudaGetErrorString(e_), __FILE__, __LINE__);                 \
            std::exit(1);                                                                                           \
        }                                                                                                           \
    } while (0)
#define CB(x)                                                                                                       \
    do {                                                                                                            \
        const cublasStatus_t s_ = (x);                                                                              \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                                                          \
            std::fprintf(stderr, "cuBLAS: status %d (%s:%d)\n", (int) s_, __FILE__, __LINE__);                      \
            std::exit(1);                                                                                           \
        }                                                                                                           \
    } while (0)

constexpr double kPi = 3.14159265358979323846;

[[noreturn]] void die(const std::string& m) {
    std::fprintf(stderr, "leech_train: %s\n", m.c_str());
    std::exit(1);
}
int seek(std::FILE* f, uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, (int64_t) off, SEEK_SET);
#else
    return fseeko(f, (off_t) off, SEEK_SET);
#endif
}

// ---------------------------------------------------------------- kernels

constexpr uint32_t kSaltX = 1, kSaltPh = 2, kSaltE = 3, kSaltO = 4, kSaltA = 5;

__device__ __forceinline__ uint32_t mix(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t x = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u ^ c * 0xC2B2AE3Du;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}
__device__ __forceinline__ float keep(uint32_t seed, uint32_t salt, uint64_t i, float p) {
    if (p <= 0.0f) return 1.0f;
    const float u = (float) (mix(seed, salt, (uint32_t) i ^ (uint32_t) (i >> 32) * 0x2545F491u) >> 8) * (1.0f / 16777216.0f);
    return u < p ? 0.0f : 1.0f / (1.0f - p);
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
#define LOOP(i, n) for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < (n); i += (int64_t) gridDim.x * blockDim.x)

// features [n][F]: part 0 the final row as it is, parts 1.. the taps RMS-normalised; dropout. Block (row, part).
__global__ void k_feats(const __nv_bfloat16* __restrict__ raw, int H, int parts, float p, uint32_t seed, float* __restrict__ X) {
    const int r = blockIdx.x, part = blockIdx.y, F = H * parts;
    const __nv_bfloat16* x = raw + (int64_t) r * F + (int64_t) part * H;
    float* y = X + (int64_t) r * F + (int64_t) part * H;
    float inv = 1.0f;
    if (part > 0) {
        __shared__ float red[32];
        float s = 0.0f;
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            const float v = __bfloat162float(x[i]);
            s += v * v;
        }
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
        __syncthreads();
        float t = 0.0f;
        for (int k = 0; k < (int) (blockDim.x >> 5); ++k) t += red[k];
        inv = rsqrtf(t / (float) H + 1e-6f);
    }
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        y[i] = __bfloat162float(x[i]) * inv * keep(seed, kSaltX, (uint64_t) r * F + (uint64_t) part * H + i, p);
}
__global__ void k_h2f(const __half* __restrict__ a, int64_t n, float* __restrict__ b) { LOOP(i, n) b[i] = __half2float(a[i]); }
__global__ void k_start(const float* __restrict__ Y, const float* __restrict__ b_in, int B, int R, float p, uint32_t seed,
                        float* __restrict__ PH, float* __restrict__ G0) {
    LOOP(i, (int64_t) B * 2 * R) {
        const int b = (int) (i / (2 * R)), j = (int) (i % (2 * R));
        const float v = Y[i] + b_in[j];
        if (j < R) PH[(int64_t) b * R + j] = v * keep(seed, kSaltPh, (uint64_t) b * R + j, p);
        else G0[(int64_t) b * R + j - R] = tanhf(v);
    }
}
__global__ void k_gather(const float* __restrict__ E, const int* __restrict__ tok, int rows, int W, float* __restrict__ out) {
    LOOP(i, (int64_t) rows * W) out[i] = E[(int64_t) tok[i / W] * W + i % W];
}
__global__ void k_bias_drop(float* __restrict__ Y, const float* __restrict__ b, int64_t rows, int cols, float p, uint32_t seed,
                            uint32_t salt, int64_t base) {
    LOOP(i, rows * cols) Y[i] = (Y[i] + b[i % cols]) * keep(seed, salt, (uint64_t) (base + i), p);
}
// out [n][sum of widths] = [a | b | c] (c may be null)
__global__ void k_cat3(const float* __restrict__ a, int wa, const float* __restrict__ b, int wb, const float* __restrict__ c, int wc,
                       int n, float* __restrict__ out) {
    const int w = wa + wb + wc;
    LOOP(i, (int64_t) n * w) {
        const int64_t r = i / w;
        const int j = (int) (i % w);
        out[i] = j < wa ? a[r * wa + j] : j < wa + wb ? b[r * wb + j - wa] : c[r * wc + j - wa - wb];
    }
}
// rotate (NEOX pairs i, i + rot/2 of each head) q [n][heads][hd] at positions pos[r] + off; inverse: by minus the angle
__global__ void k_rope(float* __restrict__ q, const int* __restrict__ pos, int off, int n, int heads, int hd, int rot,
                       const float* __restrict__ inv_freq, bool inverse) {
    const int half = rot / 2;
    LOOP(i, (int64_t) n * heads * half) {
        const int64_t r = i / ((int64_t) heads * half);
        const int h = (int) ((i / half) % heads), d = (int) (i % half);
        const float ang = (float) (pos[r] + off) * inv_freq[d] * (inverse ? -1.0f : 1.0f);
        float* x = q + (r * heads + h) * hd;
        const float a = x[d], b = x[d + half], c = cosf(ang), s = sinf(ang);
        x[d] = a * c - b * s;
        x[d + half] = b * c + a * s;
    }
}
// S [heads][n][L]: row (h, r) keeps cells c with c0 + c <= last[r], softmax over them (in place)
__global__ void k_mask_softmax(float* __restrict__ S, int n, int L, const int* __restrict__ last, int c0) {
    const int row = blockIdx.x, r = row % n;
    float* s = S + (int64_t) row * L;
    const int lim = min(L, last[r] - c0 + 1);
    __shared__ float red[32];
    float mx = -3.0e38f;
    for (int c = threadIdx.x; c < lim; c += blockDim.x) mx = fmaxf(mx, s[c]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    mx = -3.0e38f;
    for (int k = 0; k < (int) (blockDim.x >> 5); ++k) mx = fmaxf(mx, red[k]);
    __syncthreads();
    float t = 0.0f;
    for (int c = threadIdx.x; c < lim; c += blockDim.x) t += expf(s[c] - mx);
    for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = t;
    __syncthreads();
    t = 0.0f;
    for (int k = 0; k < (int) (blockDim.x >> 5); ++k) t += red[k];
    const float inv = lim > 0 ? 1.0f / t : 0.0f;
    for (int c = threadIdx.x; c < L; c += blockDim.x) s[c] = c < lim ? expf(s[c] - mx) * inv : 0.0f;
}
// dS = P (dP - sum(dP P)) per row, into dP
__global__ void k_softmax_bwd(const float* __restrict__ P, float* __restrict__ dP, int L) {
    const int row = blockIdx.x;
    const float* p = P + (int64_t) row * L;
    float* d = dP + (int64_t) row * L;
    __shared__ float red[32];
    float t = 0.0f;
    for (int c = threadIdx.x; c < L; c += blockDim.x) t += p[c] * d[c];
    for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = t;
    __syncthreads();
    t = 0.0f;
    for (int k = 0; k < (int) (blockDim.x >> 5); ++k) t += red[k];
    for (int c = threadIdx.x; c < L; c += blockDim.x) d[c] = p[c] * (d[c] - t);
}
__global__ void k_gru_fwd(const float* __restrict__ GI, const float* __restrict__ GH, const float* __restrict__ Gp, int B, int R,
                          float* __restrict__ G, float* __restrict__ Rs, float* __restrict__ Zs, float* __restrict__ Ns,
                          float* __restrict__ GHn) {
    LOOP(i, (int64_t) B * R) {
        const int64_t b = i / R;
        const int j = (int) (i % R);
        const float* gi = GI + b * 3 * R;
        const float* gh = GH + b * 3 * R;
        const float r = sigm(gi[j] + gh[j]), z = sigm(gi[R + j] + gh[R + j]), hn = gh[2 * R + j];
        const float nn = tanhf(gi[2 * R + j] + r * hn);
        G[i] = (1.0f - z) * nn + z * Gp[i];
        if (Rs) {
            Rs[i] = r;
            Zs[i] = z;
            Ns[i] = nn;
            GHn[i] = hn;
        }
    }
}
__global__ void k_gru_bwd(const float* __restrict__ dg, const float* __restrict__ Rs, const float* __restrict__ Zs,
                          const float* __restrict__ Ns, const float* __restrict__ GHn, const float* __restrict__ Gp, int B, int R,
                          float* __restrict__ dGI, float* __restrict__ dGH, float* __restrict__ dgp) {
    LOOP(i, (int64_t) B * R) {
        const int64_t b = i / R;
        const int j = (int) (i % R);
        const float r = Rs[i], z = Zs[i], nn = Ns[i], hn = GHn[i], d = dg[i];
        const float dn = d * (1.0f - z), dz = d * (Gp[i] - nn);
        const float dan = dn * (1.0f - nn * nn), dr = dan * hn;
        const float dar = dr * r * (1.0f - r), daz = dz * z * (1.0f - z);
        float* gi = dGI + b * 3 * R;
        float* gh = dGH + b * 3 * R;
        gi[j] = dar;
        gi[R + j] = daz;
        gi[2 * R + j] = dan;
        gh[j] = dar;
        gh[R + j] = daz;
        gh[2 * R + j] = dan * r;
        dgp[i] = d * z;
    }
}
__global__ void k_add(float* __restrict__ y, const float* __restrict__ x, int64_t n) { LOOP(i, n) y[i] += x[i]; }
__global__ void k_scale_mask(float* __restrict__ y, int64_t n, float p, uint32_t seed, uint32_t salt, int64_t base) {
    LOOP(i, n) y[i] *= keep(seed, salt, (uint64_t) (base + i), p);
}
// dX [n][w] split into three column ranges: part a added to da, part b summed over the K row blocks into db, c to dc
__global__ void k_split3_add(const float* __restrict__ dX, int n, int wa, int wb, int wc, float* __restrict__ da,
                             float* __restrict__ db, float* __restrict__ dc) {
    const int w = wa + wb + wc;
    LOOP(i, (int64_t) n * w) {
        const int64_t r = i / w;
        const int j = (int) (i % w);
        if (j < wa) da[r * wa + j] += dX[i];
        else if (j < wa + wb) atomicAdd(&db[r * wb + j - wa], dX[i]);
        else dc[r * wc + j - wa - wb] += dX[i];
    }
}
// dOin [K n][3 parts]: through its dropout, G part to dG, PH part summed over the steps into dPH (set), A part to dA
__global__ void k_split_oin(const float* __restrict__ dOin, int n, int K, int R, int RA, float p, uint32_t seed, float* __restrict__ dG,
                            float* __restrict__ dPH, float* __restrict__ dA) {
    const int w = 2 * R + RA;
    LOOP(i, (int64_t) K * n * w) {
        const int64_t r = i / w;
        const int j = (int) (i % w);
        const float v = dOin[i] * keep(seed, kSaltO, (uint64_t) i, p);
        if (j < R) dG[r * R + j] = v;
        else if (j < 2 * R) atomicAdd(&dPH[(r % n) * R + j - R], v);
        else dA[r * RA + j - 2 * R] = v;
    }
}
__global__ void k_dstart(const float* __restrict__ dPH, const float* __restrict__ dG0, const float* __restrict__ G0, int B, int R,
                         float p, uint32_t seed, float* __restrict__ D) {
    LOOP(i, (int64_t) B * 2 * R) {
        const int64_t b = i / (2 * R);
        const int j = (int) (i % (2 * R));
        if (j < R) D[i] = dPH[b * R + j] * keep(seed, kSaltPh, (uint64_t) b * R + j, p);
        else {
            const float g = G0[b * R + j - R];
            D[i] = dG0[b * R + j - R] * (1.0f - g * g);
        }
    }
}
__global__ void k_ce(float* __restrict__ L, const float* __restrict__ bias, const int* __restrict__ tgt, int V1, int n, float scale,
                     float* __restrict__ acc) {
    const int r = blockIdx.x;
    float* row = L + (int64_t) r * V1;
    const int t = tgt[r];
    __shared__ float sm[32];
    __shared__ int si[32];
    if (t < 0) {
        for (int c = threadIdx.x; c < V1; c += blockDim.x) row[c] = 0.0f;
        return;
    }
    float mx = -3.0e38f;
    int am = 0;
    for (int c = threadIdx.x; c < V1; c += blockDim.x) {
        const float v = row[c] + bias[c];
        row[c] = v;
        if (v > mx) {
            mx = v;
            am = c;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, mx, o);
        const int a2 = __shfl_xor_sync(0xffffffffu, am, o);
        if (m2 > mx || (m2 == mx && a2 < am)) {
            mx = m2;
            am = a2;
        }
    }
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    if (lane == 0) {
        sm[w] = mx;
        si[w] = am;
    }
    __syncthreads();
    if (threadIdx.x == 0)
        for (int k = 1; k < nw; ++k)
            if (sm[k] > sm[0] || (sm[k] == sm[0] && si[k] < si[0])) {
                sm[0] = sm[k];
                si[0] = si[k];
            }
    __syncthreads();
    mx = sm[0];
    am = si[0];
    __syncthreads();
    float s = 0.0f;
    for (int c = threadIdx.x; c < V1; c += blockDim.x) s += expf(row[c] - mx);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) sm[w] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < nw; ++k) tot += sm[k];
        sm[0] = tot;
    }
    __syncthreads();
    const float lse = mx + logf(sm[0]), lt = row[t];
    __syncthreads();
    for (int c = threadIdx.x; c < V1; c += blockDim.x) row[c] = (expf(row[c] - lse) - (c == t ? 1.0f : 0.0f)) * scale;
    if (threadIdx.x == 0) {
        const int k = r / n;
        atomicAdd(&acc[0], lse - lt);
        atomicAdd(&acc[1 + 2 * k], am == t ? 1.0f : 0.0f);
        atomicAdd(&acc[2 + 2 * k], 1.0f);
    }
}
__global__ void k_unk_grad(const float* __restrict__ dL, const float* __restrict__ O, int rows, int V1, int H, float* __restrict__ g) {
    for (int h = blockIdx.x * blockDim.x + threadIdx.x; h < H; h += gridDim.x * blockDim.x) {
        float s = 0.0f;
        for (int r = 0; r < rows; ++r) s += dL[(int64_t) r * V1 + V1 - 1] * O[(int64_t) r * H + h];
        g[h] += s;
    }
}
__global__ void k_sumsq(const float* __restrict__ g, int64_t n, float* __restrict__ acc) {
    float s = 0.0f;
    LOOP(i, n) s += g[i] * g[i];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(acc, s);
}
__global__ void k_adamw(float* __restrict__ w, const float* __restrict__ g, float* __restrict__ m, float* __restrict__ v, int64_t n,
                        float lr, float wd, float gscale, float bc1, float bc2) {
    LOOP(i, n) {
        const float gi = g[i] * gscale;
        const float mi = 0.9f * m[i] + 0.1f * gi, vi = 0.999f * v[i] + 0.001f * gi * gi;
        m[i] = mi;
        v[i] = vi;
        w[i] = w[i] * (1.0f - lr * wd) - lr * (mi / bc1) / (sqrtf(vi / bc2) + 1e-8f);
    }
}
__global__ void k_argmax(const float* __restrict__ L, const float* __restrict__ bias, int V1, int* __restrict__ tok, float* __restrict__ prob) {
    const int r = blockIdx.x;
    const float* row = L + (int64_t) r * V1;
    __shared__ float sm[32];
    __shared__ int si[32];
    float mx = -3.0e38f;
    int am = 0;
    for (int c = threadIdx.x; c < V1; c += blockDim.x) {
        const float v = row[c] + bias[c];
        if (v > mx) {
            mx = v;
            am = c;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, mx, o);
        const int a2 = __shfl_xor_sync(0xffffffffu, am, o);
        if (m2 > mx || (m2 == mx && a2 < am)) {
            mx = m2;
            am = a2;
        }
    }
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    if (lane == 0) {
        sm[w] = mx;
        si[w] = am;
    }
    __syncthreads();
    if (threadIdx.x == 0)
        for (int k = 1; k < nw; ++k)
            if (sm[k] > sm[0] || (sm[k] == sm[0] && si[k] < si[0])) {
                sm[0] = sm[k];
                si[0] = si[k];
            }
    __syncthreads();
    mx = sm[0];
    am = si[0];
    __syncthreads();
    float s = 0.0f;
    for (int c = threadIdx.x; c < V1; c += blockDim.x) s += expf(row[c] + bias[c] - mx);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) sm[w] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < nw; ++k) tot += sm[k];
        tok[r] = am;
        prob[r] = 1.0f / tot;
    }
}

dim3 grid_for(int64_t n) { return dim3((unsigned) std::max<int64_t>(1, std::min<int64_t>((n + 255) / 256, 4096))); }

// ---------------------------------------------------------------- host

cublasHandle_t g_blas;
// C [M][N] = alpha op(A) op(B) + beta C, row-major with leading dimensions; batched with strides when batch > 1
void mm(bool ta, bool tb, int M, int N, int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc, float beta = 0.0f,
        float alpha = 1.0f, int batch = 1, int64_t sA = 0, int64_t sB = 0, int64_t sC = 0) {
    if (batch == 1)
        CB(cublasGemmEx(g_blas, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_32F, ldb, A,
                        CUDA_R_32F, lda, &beta, C, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT));
    else
        CB(cublasGemmStridedBatchedEx(g_blas, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &alpha, B,
                                      CUDA_R_32F, ldb, sB, A, CUDA_R_32F, lda, sA, &beta, C, CUDA_R_32F, ldc, sC, batch,
                                      CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT));
}
// the usual dense shapes: lda/ldb/ldc from the shapes
void mmd(bool ta, bool tb, int M, int N, int K, const float* A, const float* B, float* C, float beta = 0.0f) {
    mm(ta, tb, M, N, K, A, ta ? M : K, B, tb ? K : N, C, N, beta);
}

template <class T>
T* dalloc(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)));
    return p;
}

struct Param {
    float *w, *g, *m, *v;
    int64_t n;
};

// one answer and the rows the dump has for it
struct Seq {
    int set = 0, start = 0;
    std::vector<int32_t> ids;
    int64_t p0 = 0;   // the first dumped position
    int L = 0;        // dumped positions p0 .. p0 + L - 1
    std::vector<uint16_t> feat;   // [L][parts][H] bf16
    std::vector<uint16_t> k, v;   // [L][A] fp16 (the attention layer's cells)
};

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // each epoch line as it ends, into a pipe or log too (MSVC has no line buffering)
    std::string dump, index, gguf, out;
    int vocab_n = 8192, R = 512, K = 8, epochs = 14, use_taps = 1, attn_layer = -1, accum = 4;
    float lr = 2e-3f, dropout = 0.3f, wd = 0.1f;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) die(k + " needs a value");
            return argv[++i];
        };
        if (k == "--dump") dump = val();
        else if (k == "--index") index = val();
        else if (k == "--gguf") gguf = val();
        else if (k == "--out") out = val();
        else if (k == "--vocab") vocab_n = std::stoi(val());
        else if (k == "--rank") R = std::stoi(val());
        else if (k == "--steps") K = std::stoi(val());
        else if (k == "--epochs") epochs = std::stoi(val());
        else if (k == "--taps") use_taps = std::stoi(val());
        else if (k == "--attn") attn_layer = std::stoi(val());
        else if (k == "--lr") lr = std::stof(val());
        else if (k == "--accum") accum = std::max(1, std::stoi(val()));
        else if (k == "--dropout") dropout = std::stof(val());
        else if (k == "--wd") wd = std::stof(val());
        else die("unknown argument " + k);
    }
    if (dump.empty() || index.empty() || gguf.empty()) die("give --dump, --index and --gguf");
    const auto t0 = std::chrono::steady_clock::now();
    const auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };

    // ---- the answers and their rows
    std::vector<Seq> seqs;
    int H = 0, n_taps_dump = 0, A = 0, kv_pick = -1;
    {
        std::FILE* f = std::fopen(index.c_str(), "rb");
        if (!f) die("cannot open " + index);
        char magic[4];
        uint32_t ver = 0, n = 0;
        if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "HIDX", 4) || std::fread(&ver, 4, 1, f) != 1 || ver != 1 ||
            std::fread(&n, 4, 1, f) != 1)
            die(index + ": not a HIDX v1 file");
        seqs.resize(n);
        std::vector<std::pair<uint64_t, uint64_t>> range(n);
        for (uint32_t s = 0; s < n; ++s) {
            uint32_t h[4];
            uint64_t r[2];
            if (std::fread(h, 4, 4, f) != 4 || std::fread(r, 8, 2, f) != 2) die(index + ": truncated");
            seqs[s].set = (int) h[0];
            seqs[s].start = (int) h[1];
            seqs[s].ids.resize(h[2]);
            range[s] = {r[0], r[1]};
            if (std::fread(seqs[s].ids.data(), 4, seqs[s].ids.size(), f) != seqs[s].ids.size()) die(index + ": truncated");
        }
        std::fclose(f);
        std::FILE* d = std::fopen(dump.c_str(), "rb");
        if (!d) die("cannot open " + dump);
        for (uint32_t s = 0; s < n; ++s) {
            Seq& q = seqs[s];
            uint64_t off = range[s].first;
            bool first = true;
            while (off < range[s].second) {
                uint32_t mg;
                int32_t T;
                int64_t pos;
                int32_t a[4];
                if (seek(d, off) || std::fread(&mg, 4, 1, d) != 1 || mg != 0x32524448u || std::fread(&T, 4, 1, d) != 1 ||
                    std::fread(&pos, 8, 1, d) != 1 || std::fread(a, 4, 4, d) != 4)
                    die(dump + ": not an HDR2 record (dump with BASALT_DUMP_TAPS / BASALT_DUMP_KV)");
                std::vector<int32_t> taps((size_t) a[1]), kvl((size_t) a[2]);
                if (std::fread(taps.data(), 4, taps.size(), d) != taps.size() || std::fread(kvl.data(), 4, kvl.size(), d) != kvl.size())
                    die(dump + ": truncated");
                if (H == 0) {
                    H = a[0];
                    n_taps_dump = a[1];
                    A = a[3];
                    for (size_t i = 0; i < kvl.size(); ++i)
                        if (kvl[i] == attn_layer) kv_pick = (int) i;
                    if (attn_layer >= 0 && kv_pick < 0) die("--attn " + std::to_string(attn_layer) + ": the dump has no K/V of that layer");
                    std::printf("dump: width %d, taps", H);
                    for (int t : taps) std::printf(" %d", t);
                    std::printf(", K/V layers");
                    for (int t : kvl) std::printf(" %d", t);
                    std::printf(" (cells of %d values)\n", A);
                }
                const int parts = 1 + a[1];
                if (first) {
                    q.p0 = pos;
                    first = false;
                } else if (pos != q.p0 + q.L) die(dump + ": an answer's rows are not contiguous");
                std::vector<uint16_t> buf((size_t) T * H * parts + (size_t) a[2] * 2 * T * A);
                if (std::fread(buf.data(), 2, buf.size(), d) != buf.size()) die(dump + ": truncated");
                const int keep_parts = use_taps ? parts : 1;
                for (int t = 0; t < T; ++t)
                    for (int pt = 0; pt < keep_parts; ++pt) {
                        const uint16_t* src = buf.data() + (size_t) pt * T * H + (size_t) t * H;
                        q.feat.insert(q.feat.end(), src, src + H);
                    }
                if (kv_pick >= 0) {
                    const uint16_t* kv = buf.data() + (size_t) T * H * parts + (size_t) kv_pick * 2 * T * A;
                    q.k.insert(q.k.end(), kv, kv + (size_t) T * A);
                    q.v.insert(q.v.end(), kv + (size_t) T * A, kv + (size_t) 2 * T * A);
                }
                q.L += T;
                off += 32 + 4 * (uint64_t) (a[1] + a[2]) + 2 * (uint64_t) buf.size();
            }
        }
        std::fclose(d);
    }
    const int parts = use_taps ? 1 + n_taps_dump : 1, F = parts * H;
    const bool attn = kv_pick >= 0;
    const int RA = attn ? R : 0;   // the attention's share of the cell input and of the output

    // ---- the model: head and embedding rows, rope
    std::unordered_map<int32_t, int64_t> freq;
    for (const Seq& q : seqs)
        if (q.set == 1)
            for (size_t j = (size_t) q.start; j < q.ids.size(); ++j) ++freq[q.ids[j]];
    std::vector<std::pair<int64_t, int32_t>> order;
    for (auto& [t, c] : freq) order.push_back({-c, t});
    std::sort(order.begin(), order.end());
    const int V = std::min<int>(vocab_n, (int) order.size()), V1 = V + 1;
    std::vector<int32_t> vocab((size_t) V);
    std::unordered_map<int32_t, int> to_v;
    for (int i = 0; i < V; ++i) {
        vocab[(size_t) i] = order[(size_t) i].second;
        to_v[vocab[(size_t) i]] = i;
    }
    const auto vid = [&](int32_t t) { const auto it = to_v.find(t); return it == to_v.end() ? V : it->second; };
    float* head = dalloc<float>((size_t) V1 * H);
    float* embd = dalloc<float>((size_t) V1 * H);
    CK(cudaMemset(head, 0, (size_t) V1 * H * 4));
    CK(cudaMemset(embd, 0, (size_t) V1 * H * 4));
    int n_kv = 0, hd = 0, rot = 0;
    std::vector<float> inv_freq;
    {
        basalt::GgufFile g(gguf);
        const auto& md = g.metadata();
        const auto num = [&](const std::string& k, double def) { const auto it = md.find(k); return it == md.end() ? def : it->second.num(); };
        const std::string arch = md.count("general.architecture") ? md.at("general.architecture").s : "";
        const int n_head = (int) num(arch + ".attention.head_count", 0);
        n_kv = (int) num(arch + ".attention.head_count_kv", n_head);
        hd = (int) num(arch + ".attention.key_length", n_head ? H / n_head : 0);
        rot = (int) num(arch + ".rope.dimension_count", hd);
        const double theta = num(arch + ".rope.freq_base", 10000.0);
        if (attn && n_kv * hd != A) die("the cached cells are " + std::to_string(A) + " values, the model's K/V heads " + std::to_string(n_kv * hd));
        inv_freq.resize((size_t) std::max(1, rot / 2));
        for (int i = 0; i < rot / 2; ++i) inv_freq[(size_t) i] = (float) std::pow(theta, -2.0 * i / rot);
        const basalt::TensorInfo *te = nullptr, *to = nullptr, *tf = nullptr;
        for (const auto& t : g.tensors()) {
            if (t.name == "token_embd.weight") te = &t;
            if (t.name == "output.weight") to = &t;
            if (t.name == "rope_freqs.weight") tf = &t;
        }
        if (tf && tf->type == 0 && (int) tf->elements() == rot / 2) {   // Llama 3: per-pair factors divide the frequencies
            const float* ff = reinterpret_cast<const float*>(g.tensor_data(*tf));
            for (int i = 0; i < rot / 2; ++i) inv_freq[(size_t) i] /= ff[i];
        }
        if (!te) die(gguf + ": no token_embd.weight");
        if (!to) to = te;
        for (const auto* t : {te, to}) {
            if (t->shape.size() != 2 || (int) t->shape[0] != H) die(gguf + ": " + t->name + " does not match the dump's width");
            const uint64_t bytes = basalt::tensor_payload_bytes(*t);
            void* qd = dalloc<uint8_t>(bytes);
            CK(cudaMemcpy(qd, g.tensor_data(*t), bytes, cudaMemcpyHostToDevice));
            float* dst = t == te ? embd : head;
            for (int i = 0; i < V; ++i) basalt::kernels::dequant_f32((int) t->type, qd, vocab[(size_t) i], 1, H, dst + (size_t) i * H, nullptr);
            CK(cudaDeviceSynchronize());
            CK(cudaFree(qd));
            if (to == te) {
                CK(cudaMemcpy(head, embd, (size_t) V * H * 4, cudaMemcpyDeviceToDevice));
                break;
            }
        }
    }
    float* d_inv = dalloc<float>(inv_freq.size());
    CK(cudaMemcpy(d_inv, inv_freq.data(), inv_freq.size() * 4, cudaMemcpyHostToDevice));
    const float att_scale = attn ? 1.0f / std::sqrt((float) hd) : 0.0f;

    // ---- splits: training (95% of the training answers), validation (5%), test (the held-out answers)
    std::vector<int> train, val, test;
    for (int i = 0; i < (int) seqs.size(); ++i) (seqs[(size_t) i].set == 1 ? train : test).push_back(i);
    std::mt19937 rng(0);
    std::shuffle(train.begin(), train.end(), rng);
    val.assign(train.begin(), train.begin() + (long) (train.size() / 20));
    train.erase(train.begin(), train.begin() + (long) (train.size() / 20));
    int nmax = 0, Lmax = 0;
    for (const Seq& q : seqs) {
        nmax = std::max(nmax, q.L);
        Lmax = std::max(Lmax, q.L);
    }
    std::printf("parts %d (feature width %d), attention %s, vocabulary %d, rank %d, steps %d; %zu training answers, %zu val, %zu test; "
                "loaded in %.0f s\n", parts, F, attn ? ("over layer " + std::to_string(attn_layer) + "'s cache").c_str() : "off", V, R, K,
                train.size(), val.size(), test.size(), secs());

    // ---- parameters
    std::vector<Param> P;
    std::mt19937 prng(1234);
    const auto param = [&](int64_t n, float bound) {
        Param p{dalloc<float>((size_t) n), dalloc<float>((size_t) n), dalloc<float>((size_t) n), dalloc<float>((size_t) n), n};
        std::vector<float> h((size_t) n);
        std::uniform_real_distribution<float> u(-bound, bound);
        for (float& x : h) x = bound > 0 ? u(prng) : 0.0f;
        CK(cudaMemcpy(p.w, h.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(p.m, 0, (size_t) n * 4));
        CK(cudaMemset(p.v, 0, (size_t) n * 4));
        P.push_back(p);
        return P.size() - 1;
    };
    const int UW = 2 * R + RA, OW = 2 * R + RA;   // the cell's input [e, ph, a] and the output's [g, ph, a]
    const float bF = 1.0f / std::sqrt((float) F), bH = 1.0f / std::sqrt((float) H), bR = 1.0f / std::sqrt((float) R);
    const size_t iWin = param(2LL * R * F, bF), ibin = param(2LL * R, bF);
    const size_t iWpe = param((int64_t) R * H, bH), ibpe = param(R, bH);
    const size_t iWih = param(3LL * R * UW, bR), ibih = param(3LL * R, bR);
    const size_t iWhh = param(3LL * R * R, bR), ibhh = param(3LL * R, bR);
    const size_t iWout = param((int64_t) H * OW, 1.0f / std::sqrt((float) OW)), ibout = param(H, 1.0f / std::sqrt((float) OW));
    const size_t iUnk = param(H, 0.0f), ibias = param(V1, 0.0f);
    size_t iWq = 0, ibq = 0, iWa = 0, iba = 0;
    if (attn) {
        iWq = param((int64_t) A * 2 * R, 1.0f / std::sqrt(2.0f * R));
        ibq = param(A, 1.0f / std::sqrt(2.0f * R));
        iWa = param((int64_t) R * A, 1.0f / std::sqrt((float) A));
        iba = param(R, 1.0f / std::sqrt((float) A));
    }
    CK(cudaFree(P[iUnk].w));
    P[iUnk].w = head + (size_t) V * H;
    const auto W = [&](size_t i) { return P[i].w; };
    const auto G = [&](size_t i) { return P[i].g; };

    // ---- buffers (n rows of examples, nK step rows, L cache rows)
    const int64_t n_ = nmax, nK = (int64_t) nmax * K, L_ = Lmax;
    __nv_bfloat16* d_raw = dalloc<__nv_bfloat16>((size_t) n_ * F);
    float* Xd = dalloc<float>((size_t) n_ * F);
    float* Y = dalloc<float>((size_t) n_ * 2 * R);
    float* PH = dalloc<float>((size_t) n_ * R);
    float* G0 = dalloc<float>((size_t) n_ * R);
    float* Eall = dalloc<float>((size_t) nK * H);
    float* Ep = dalloc<float>((size_t) nK * R);
    float* Qin = dalloc<float>((size_t) nK * 2 * R);
    float* Q = dalloc<float>((size_t) n_ * std::max(A, 1));
    float* S = dalloc<float>(attn ? (size_t) K * n_kv * n_ * L_ : 1);
    float* Att = dalloc<float>(attn ? (size_t) nK * A : 1);
    float* AP = dalloc<float>(attn ? (size_t) nK * R : 1);
    float* U = dalloc<float>((size_t) nK * UW);
    float* GI = dalloc<float>((size_t) n_ * 3 * R);
    float* GH = dalloc<float>((size_t) n_ * 3 * R);
    float* Gall = dalloc<float>((size_t) nK * R);
    float *Rs = dalloc<float>((size_t) nK * R), *Zs = dalloc<float>((size_t) nK * R), *Ns = dalloc<float>((size_t) nK * R),
          *GHn = dalloc<float>((size_t) nK * R);
    float* Oin = dalloc<float>((size_t) nK * OW);
    float* O = dalloc<float>((size_t) nK * H);
    float* Lg = dalloc<float>((size_t) nK * V1);
    float* dO = dalloc<float>((size_t) nK * H);
    float* dOin = dalloc<float>((size_t) nK * OW);
    float* dG = dalloc<float>((size_t) nK * R);
    float* dPH = dalloc<float>((size_t) n_ * R);
    float* dAPo = dalloc<float>(attn ? (size_t) nK * R : 1);
    float* dg = dalloc<float>((size_t) n_ * R);
    float* dgp = dalloc<float>((size_t) n_ * R);
    float* dGI = dalloc<float>((size_t) n_ * 3 * R);
    float* dGH = dalloc<float>((size_t) n_ * 3 * R);
    float* dU = dalloc<float>((size_t) n_ * UW);
    float* dEp = dalloc<float>((size_t) nK * R);
    float* dAP = dalloc<float>(attn ? (size_t) n_ * R : 1);
    float* dAtt = dalloc<float>(attn ? (size_t) n_ * A : 1);
    float* dSP = dalloc<float>(attn ? (size_t) n_kv * n_ * L_ : 1);
    float* dQ = dalloc<float>((size_t) n_ * std::max(A, 1));
    float* dQin = dalloc<float>((size_t) n_ * 2 * R);
    float* D = dalloc<float>((size_t) n_ * 2 * R);
    float* ones = dalloc<float>((size_t) nK);
    float* acc = dalloc<float>(2 + 2 * (size_t) K);
    __half* d_kv16 = dalloc<__half>((size_t) 2 * L_ * std::max(A, 1));
    float* K32 = dalloc<float>((size_t) L_ * std::max(A, 1));
    float* V32 = dalloc<float>((size_t) L_ * std::max(A, 1));
    int* d_tok = dalloc<int>((size_t) nK);
    int* d_tgt = dalloc<int>((size_t) nK);
    int* d_pos = dalloc<int>((size_t) n_);   // each example's position j (its row; the cache holds cells up to it)
    {
        std::vector<float> h((size_t) nK, 1.0f);
        CK(cudaMemcpy(ones, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    }
    CB(cublasCreate(&g_blas));

    // the examples of one answer: positions j of the answer (rows j), their bonus tokens and targets
    struct Ex {
        std::vector<int> row;   // index into the answer's dumped rows
        std::vector<int> pos, prev, tgt;
    };
    const auto examples = [&](const Seq& q, bool for_test) {
        Ex e;
        const int first = for_test ? q.start : q.start;   // test: rows j = q - 1 for q from start + 1
        for (int j = first; j + 2 < (int) q.ids.size(); ++j) {
            const int64_t r = (int64_t) j - q.p0;
            if (r < 0 || r >= q.L) continue;
            e.row.push_back((int) r);
            e.pos.push_back(j);
            e.prev.push_back(vid(q.ids[(size_t) j + 1]));
            for (int k = 0; k < K; ++k) {
                const int at = j + 2 + k;
                e.tgt.push_back(at < (int) q.ids.size() ? vid(q.ids[(size_t) at]) : -1);
            }
        }
        return e;
    };
    // uploads an answer's rows and cache; returns the example count
    std::vector<uint16_t> h_raw;
    const auto upload = [&](const Seq& q, const Ex& e) {
        const int n = (int) e.row.size();
        h_raw.resize((size_t) n * F);
        for (int i = 0; i < n; ++i)
            std::memcpy(h_raw.data() + (size_t) i * F, q.feat.data() + (size_t) e.row[(size_t) i] * F, (size_t) F * 2);
        CK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pos, e.pos.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
        if (attn) {
            CK(cudaMemcpy(d_kv16, q.k.data(), (size_t) q.L * A * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_kv16 + (size_t) L_ * A, q.v.data(), (size_t) q.L * A * 2, cudaMemcpyHostToDevice));
            k_h2f<<<grid_for((int64_t) q.L * A), 256>>>(d_kv16, (int64_t) q.L * A, K32);
            k_h2f<<<grid_for((int64_t) q.L * A), 256>>>(d_kv16 + (size_t) L_ * A, (int64_t) q.L * A, V32);
        }
        return n;
    };
    // attention of n query rows (Q [n][A], rotated) over the answer's cache: probabilities into Sk, output into out [n][A]
    const auto attend = [&](int n, int L, int64_t c0, float* Sk, float* outA) {
        mm(false, true, n, L, hd, Q, A, K32, A, Sk, L, 0.0f, att_scale, n_kv, hd, hd, (int64_t) n * L);
        k_mask_softmax<<<n_kv * n, 256>>>(Sk, n, L, d_pos, (int) c0);
        mm(false, false, n, hd, L, Sk, L, V32, A, outA, A, 0.0f, 1.0f, n_kv, (int64_t) n * L, hd, hd);
    };

    // one answer's forward pass (teacher-forced) and, when training, its backward pass into the grads
    std::vector<int> h_tok, h_tgt;
    const auto pass = [&](const Seq& q, const Ex& e, bool train, uint32_t seed) {
        const int n = upload(q, e), nk = n * K;
        const float p = train ? dropout : 0.0f;
        h_tok.resize((size_t) nk);
        h_tgt.resize((size_t) nk);
        int counted = 0;
        for (int k = 0; k < K; ++k)
            for (int i = 0; i < n; ++i) {
                const int prev = k == 0 ? e.prev[(size_t) i] : e.tgt[(size_t) i * K + k - 1];
                h_tok[(size_t) k * n + i] = prev < 0 ? V : prev;
                h_tgt[(size_t) k * n + i] = e.tgt[(size_t) i * K + k];
                counted += e.tgt[(size_t) i * K + k] >= 0;
            }
        CK(cudaMemcpy(d_tok, h_tok.data(), (size_t) nk * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tgt, h_tgt.data(), (size_t) nk * 4, cudaMemcpyHostToDevice));
        // forward
        k_feats<<<dim3((unsigned) n, (unsigned) parts), 256>>>(d_raw, H, parts, p, seed, Xd);
        mmd(false, true, n, 2 * R, F, Xd, W(iWin), Y);
        k_start<<<grid_for((int64_t) n * 2 * R), 256>>>(Y, W(ibin), n, R, p, seed, PH, G0);
        k_gather<<<grid_for((int64_t) nk * H), 256>>>(embd, d_tok, nk, H, Eall);
        mmd(false, true, nk, R, H, Eall, W(iWpe), Ep);
        k_bias_drop<<<grid_for((int64_t) nk * R), 256>>>(Ep, W(ibpe), nk, R, p, seed, kSaltE, 0);
        for (int k = 0; k < K; ++k) {
            const size_t o = (size_t) k * n;
            const float* gp = k == 0 ? G0 : Gall + (o - n) * R;
            float* apk = AP + o * R;
            if (attn) {
                k_cat3<<<grid_for((int64_t) n * 2 * R), 256>>>(Ep + o * R, R, gp, R, nullptr, 0, n, Qin + o * 2 * R);
                mmd(false, true, n, A, 2 * R, Qin + o * 2 * R, W(iWq), Q);
                k_bias_drop<<<grid_for((int64_t) n * A), 256>>>(Q, W(ibq), n, A, 0.0f, 0, 0, 0);
                k_rope<<<grid_for((int64_t) n * n_kv * (rot / 2)), 256>>>(Q, d_pos, 1 + k, n, n_kv, hd, rot, d_inv, false);
                attend(n, q.L, q.p0, S + (size_t) k * n_kv * n * L_, Att + o * A);
                mmd(false, true, n, R, A, Att + o * A, W(iWa), apk);
                k_bias_drop<<<grid_for((int64_t) n * R), 256>>>(apk, W(iba), n, R, p, seed, kSaltA, (int64_t) o * R);
            }
            k_cat3<<<grid_for((int64_t) n * UW), 256>>>(Ep + o * R, R, PH, R, attn ? apk : nullptr, RA, n, U + o * UW);
            mmd(false, true, n, 3 * R, UW, U + o * UW, W(iWih), GI);
            k_bias_drop<<<grid_for((int64_t) n * 3 * R), 256>>>(GI, W(ibih), n, 3 * R, 0.0f, 0, 0, 0);
            mmd(false, true, n, 3 * R, R, gp, W(iWhh), GH);
            k_bias_drop<<<grid_for((int64_t) n * 3 * R), 256>>>(GH, W(ibhh), n, 3 * R, 0.0f, 0, 0, 0);
            k_gru_fwd<<<grid_for((int64_t) n * R), 256>>>(GI, GH, gp, n, R, Gall + o * R, Rs + o * R, Zs + o * R, Ns + o * R, GHn + o * R);
        }
        // Oin rows k n + i = [G, PH[i], AP]: PH repeats per step block
        for (int k = 0; k < K; ++k) {
            const size_t o = (size_t) k * n;
            k_cat3<<<grid_for((int64_t) n * OW), 256>>>(Gall + o * R, R, PH, R, attn ? AP + o * R : nullptr, RA, n, Oin + o * OW);
        }
        k_scale_mask<<<grid_for((int64_t) nk * OW), 256>>>(Oin, (int64_t) nk * OW, p, seed, kSaltO, 0);
        mmd(false, true, nk, H, OW, Oin, W(iWout), O);
        k_bias_drop<<<grid_for((int64_t) nk * H), 256>>>(O, W(ibout), nk, H, 0.0f, 0, 0, 0);
        mmd(false, true, nk, V1, H, O, head, Lg);
        CK(cudaMemset(acc, 0, (2 + 2 * (size_t) K) * 4));
        k_ce<<<nk, 256>>>(Lg, W(ibias), d_tgt, V1, n, 1.0f / std::max(1, counted), acc);
        if (!train) return counted;
        // backward
        mmd(false, false, 1, V1, nk, ones, Lg, G(ibias), 1.0f);
        k_unk_grad<<<grid_for(H), 256>>>(Lg, O, nk, V1, H, G(iUnk));
        mmd(false, false, nk, H, V1, Lg, head, dO);
        mmd(true, false, H, OW, nk, dO, Oin, G(iWout), 1.0f);
        mmd(false, false, 1, H, nk, ones, dO, G(ibout), 1.0f);
        mmd(false, false, nk, OW, H, dO, W(iWout), dOin);
        CK(cudaMemset(dPH, 0, (size_t) n * R * 4));
        k_split_oin<<<grid_for((int64_t) nk * OW), 256>>>(dOin, n, K, R, RA, p, seed, dG, dPH, dAPo);
        CK(cudaMemset(dEp, 0, (size_t) nk * R * 4));
        CK(cudaMemset(dg, 0, (size_t) n * R * 4));
        for (int k = K - 1; k >= 0; --k) {
            const size_t o = (size_t) k * n;
            const float* gp = k == 0 ? G0 : Gall + (o - n) * R;
            k_add<<<grid_for((int64_t) n * R), 256>>>(dg, dG + o * R, (int64_t) n * R);
            k_gru_bwd<<<grid_for((int64_t) n * R), 256>>>(dg, Rs + o * R, Zs + o * R, Ns + o * R, GHn + o * R, gp, n, R, dGI, dGH, dgp);
            mmd(true, false, 3 * R, R, n, dGH, gp, G(iWhh), 1.0f);
            mmd(false, false, 1, 3 * R, n, ones, dGH, G(ibhh), 1.0f);
            mmd(false, false, n, R, 3 * R, dGH, W(iWhh), dgp, 1.0f);
            mmd(true, false, 3 * R, UW, n, dGI, U + o * UW, G(iWih), 1.0f);
            mmd(false, false, 1, 3 * R, n, ones, dGI, G(ibih), 1.0f);
            mmd(false, false, n, UW, 3 * R, dGI, W(iWih), dU);
            if (attn) {
                CK(cudaMemcpy(dAP, dAPo + o * R, (size_t) n * R * 4, cudaMemcpyDeviceToDevice));
                k_split3_add<<<grid_for((int64_t) n * UW), 256>>>(dU, n, R, R, R, dEp + o * R, dPH, dAP);
                k_scale_mask<<<grid_for((int64_t) n * R), 256>>>(dAP, (int64_t) n * R, p, seed, kSaltA, (int64_t) o * R);
                mmd(true, false, R, A, n, dAP, Att + o * A, G(iWa), 1.0f);
                mmd(false, false, 1, R, n, ones, dAP, G(iba), 1.0f);
                mmd(false, false, n, A, R, dAP, W(iWa), dAtt);
                float* Sk = S + (size_t) k * n_kv * n * L_;
                const int L = q.L;
                mm(false, true, n, L, hd, dAtt, A, V32, A, dSP, L, 0.0f, 1.0f, n_kv, hd, hd, (int64_t) n * L);
                k_softmax_bwd<<<n_kv * n, 256>>>(Sk, dSP, L);
                mm(false, false, n, hd, L, dSP, L, K32, A, dQ, A, 0.0f, att_scale, n_kv, (int64_t) n * L, hd, hd);
                k_rope<<<grid_for((int64_t) n * n_kv * (rot / 2)), 256>>>(dQ, d_pos, 1 + k, n, n_kv, hd, rot, d_inv, true);
                mmd(true, false, A, 2 * R, n, dQ, Qin + o * 2 * R, G(iWq), 1.0f);
                mmd(false, false, 1, A, n, ones, dQ, G(ibq), 1.0f);
                mmd(false, false, n, 2 * R, A, dQ, W(iWq), dQin);
                k_split3_add<<<grid_for((int64_t) n * 2 * R), 256>>>(dQin, n, R, 0, R, dEp + o * R, nullptr, dgp);
            } else {
                k_split3_add<<<grid_for((int64_t) n * UW), 256>>>(dU, n, R, R, 0, dEp + o * R, dPH, nullptr);
            }
            std::swap(dg, dgp);
        }
        k_scale_mask<<<grid_for((int64_t) nk * R), 256>>>(dEp, (int64_t) nk * R, p, seed, kSaltE, 0);
        mmd(true, false, R, H, nk, dEp, Eall, G(iWpe), 1.0f);
        mmd(false, false, 1, R, nk, ones, dEp, G(ibpe), 1.0f);
        k_dstart<<<grid_for((int64_t) n * 2 * R), 256>>>(dPH, dg, G0, n, R, p, seed, D);
        mmd(true, false, 2 * R, F, n, D, Xd, G(iWin), 1.0f);
        mmd(false, false, 1, 2 * R, n, ones, D, G(ibin), 1.0f);
        return counted;
    };

    // ---- training
    std::vector<Ex> tr_ex, va_ex;
    int64_t total_ex = 0;
    for (int s : train) {
        tr_ex.push_back(examples(seqs[(size_t) s], false));
        total_ex += (int64_t) tr_ex.back().row.size();
    }
    for (int s : val) va_ex.push_back(examples(seqs[(size_t) s], false));
    std::printf("training positions %lld\n", (long long) total_ex);
    const int64_t total_steps = ((int64_t) train.size() + accum - 1) / accum * epochs;
    int64_t step = 0;
    std::vector<int> perm(train.size());
    std::iota(perm.begin(), perm.end(), 0);
    float* d_norm = acc + 1 + 2 * K;
    for (int ep = 0; ep < epochs; ++ep) {
        std::shuffle(perm.begin(), perm.end(), rng);
        double tl = 0.0;
        int nb = 0, in_step = 0;
        for (size_t at = 0; at < perm.size(); ++at) {
            const int pi = perm[at];
            const Ex& e = tr_ex[(size_t) pi];
            if (e.row.empty()) continue;
            // a step's gradient: the sum over accum answers (several topics in one step, not one answer's)
            if (in_step == 0)
                for (const Param& pr : P) CK(cudaMemset(pr.g, 0, (size_t) pr.n * 4));
            const int counted = pass(seqs[(size_t) train[(size_t) pi]], e, true, (uint32_t) ((step * 64 + in_step) * 2654435761u + 17));
            float h_acc = 0.0f;
            CK(cudaMemcpy(&h_acc, acc, 4, cudaMemcpyDeviceToHost));
            tl += h_acc / std::max(1, counted);
            ++nb;
            if (++in_step < accum && at + 1 < perm.size()) continue;
            in_step = 0;
            CK(cudaMemset(d_norm, 0, 4));
            for (const Param& pr : P) k_sumsq<<<grid_for(pr.n), 256>>>(pr.g, pr.n, d_norm);
            float sq = 0.0f;
            CK(cudaMemcpy(&sq, d_norm, 4, cudaMemcpyDeviceToHost));
            const float norm = std::sqrt(sq), gscale = norm > 1.0f ? 1.0f / norm : 1.0f;
            const double t = (double) step / (double) std::max<int64_t>(1, total_steps - 1), warm = 0.05;
            const double lo = lr / 25.0, end = lo / 1e4;
            const double rate = t < warm ? lo + (lr - lo) * 0.5 * (1.0 - std::cos(kPi * t / warm))
                                         : end + (lr - end) * 0.5 * (1.0 + std::cos(kPi * (t - warm) / (1.0 - warm)));
            ++step;
            const float bc1 = 1.0f - std::pow(0.9f, (float) step), bc2 = 1.0f - std::pow(0.999f, (float) step);
            for (const Param& pr : P) k_adamw<<<grid_for(pr.n), 256>>>(pr.w, pr.g, pr.m, pr.v, pr.n, (float) rate, wd, gscale, bc1, bc2);
        }
        double vl = 0.0, vc = 0.0;
        std::vector<double> right((size_t) K, 0.0), cnt((size_t) K, 0.0);
        for (size_t vi = 0; vi < val.size(); ++vi) {
            if (va_ex[vi].row.empty()) continue;
            pass(seqs[(size_t) val[vi]], va_ex[vi], false, 0);
            std::vector<float> h(1 + 2 * (size_t) K);
            CK(cudaMemcpy(h.data(), acc, h.size() * 4, cudaMemcpyDeviceToHost));
            vl += h[0];
            for (int k = 0; k < K; ++k) {
                right[(size_t) k] += h[1 + 2 * (size_t) k];
                cnt[(size_t) k] += h[2 + 2 * (size_t) k];
                vc += h[2 + 2 * (size_t) k];
            }
        }
        std::printf("epoch %d: train loss %.3f, val loss %.3f, val top-1 by step", ep + 1, tl / std::max(1, nb), vl / std::max(1.0, vc));
        for (int k = 0; k < K; ++k) std::printf(" %.2f", right[(size_t) k] / std::max(1.0, cnt[(size_t) k]));
        std::printf("  [%.0f s]\n", secs());
    }

    // ---- the held-out answers: greedy drafts after every position (from row q-1 and F[q]), then the drafting loop
    float* EP = dalloc<float>((size_t) V1 * R);
    mmd(false, true, V1, R, H, embd, W(iWpe), EP);
    k_bias_drop<<<grid_for((int64_t) V1 * R), 256>>>(EP, W(ibpe), V1, R, 0.0f, 0, 0, 0);
    int* d_cur = dalloc<int>((size_t) n_);
    float* d_p = dalloc<float>((size_t) n_);
    std::vector<std::vector<int>> dtok(test.size());
    std::vector<std::vector<float>> dprob(test.size());
    std::vector<std::vector<int>> tpos(test.size());
    for (size_t ti = 0; ti < test.size(); ++ti) {
        const Seq& q = seqs[(size_t) test[ti]];
        Ex e;   // rows j = q - 1 for q from start + 1; prev = F[q]
        for (int j = q.start; j + 2 < (int) q.ids.size(); ++j) {
            const int64_t r = (int64_t) j - q.p0;
            if (r < 0 || r >= q.L) continue;
            e.row.push_back((int) r);
            e.pos.push_back(j);
            e.prev.push_back(vid(q.ids[(size_t) j + 1]));
        }
        const int n = (int) e.row.size();
        if (n == 0) continue;
        upload(q, e);
        tpos[ti] = e.pos;
        CK(cudaMemcpy(d_cur, e.prev.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
        k_feats<<<dim3((unsigned) n, (unsigned) parts), 256>>>(d_raw, H, parts, 0.0f, 0, Xd);
        mmd(false, true, n, 2 * R, F, Xd, W(iWin), Y);
        k_start<<<grid_for((int64_t) n * 2 * R), 256>>>(Y, W(ibin), n, R, 0.0f, 0, PH, G0);
        float* g = G0;
        dtok[ti].assign((size_t) n * K, V);
        dprob[ti].assign((size_t) n * K, 0.0f);
        for (int k = 0; k < K; ++k) {
            k_gather<<<grid_for((int64_t) n * R), 256>>>(EP, d_cur, n, R, Ep);
            float* apk = AP;
            if (attn) {
                k_cat3<<<grid_for((int64_t) n * 2 * R), 256>>>(Ep, R, g, R, nullptr, 0, n, Qin);
                mmd(false, true, n, A, 2 * R, Qin, W(iWq), Q);
                k_bias_drop<<<grid_for((int64_t) n * A), 256>>>(Q, W(ibq), n, A, 0.0f, 0, 0, 0);
                k_rope<<<grid_for((int64_t) n * n_kv * (rot / 2)), 256>>>(Q, d_pos, 1 + k, n, n_kv, hd, rot, d_inv, false);
                attend(n, q.L, q.p0, S, Att);
                mmd(false, true, n, R, A, Att, W(iWa), apk);
                k_bias_drop<<<grid_for((int64_t) n * R), 256>>>(apk, W(iba), n, R, 0.0f, 0, 0, 0);
            }
            k_cat3<<<grid_for((int64_t) n * UW), 256>>>(Ep, R, PH, R, attn ? apk : nullptr, RA, n, U);
            mmd(false, true, n, 3 * R, UW, U, W(iWih), GI);
            k_bias_drop<<<grid_for((int64_t) n * 3 * R), 256>>>(GI, W(ibih), n, 3 * R, 0.0f, 0, 0, 0);
            mmd(false, true, n, 3 * R, R, g, W(iWhh), GH);
            k_bias_drop<<<grid_for((int64_t) n * 3 * R), 256>>>(GH, W(ibhh), n, 3 * R, 0.0f, 0, 0, 0);
            float* gn = Gall + (size_t) (k & 1) * n * R;
            k_gru_fwd<<<grid_for((int64_t) n * R), 256>>>(GI, GH, g, n, R, gn, nullptr, nullptr, nullptr, nullptr);
            g = gn;
            k_cat3<<<grid_for((int64_t) n * OW), 256>>>(g, R, PH, R, attn ? apk : nullptr, RA, n, Oin);
            mmd(false, true, n, H, OW, Oin, W(iWout), O);
            k_bias_drop<<<grid_for((int64_t) n * H), 256>>>(O, W(ibout), n, H, 0.0f, 0, 0, 0);
            mmd(false, true, n, V1, H, O, head, Lg);
            k_argmax<<<n, 256>>>(Lg, W(ibias), V1, d_cur, d_p);
            std::vector<int> ht((size_t) n);
            std::vector<float> hp((size_t) n);
            CK(cudaMemcpy(ht.data(), d_cur, (size_t) n * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hp.data(), d_p, (size_t) n * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < n; ++i) {
                dtok[ti][(size_t) i * K + k] = ht[(size_t) i];
                dprob[ti][(size_t) i * K + k] = hp[(size_t) i];
            }
        }
    }
    for (float tau : {0.0f, 0.2f, 0.3f, 0.4f}) {
        int64_t steps_n = 0, kept = 0, drafted = 0;
        for (size_t ti = 0; ti < test.size(); ++ti) {
            const Seq& q = seqs[(size_t) test[ti]];
            std::unordered_map<int, int> at;   // q -> example
            for (int i = 0; i < (int) tpos[ti].size(); ++i) at[tpos[ti][(size_t) i] + 1] = i;
            int qq = q.start + 1;
            while (qq + 1 < (int) q.ids.size()) {
                const auto f = at.find(qq);
                if (f == at.end()) break;
                const int i = f->second;
                int Ld = 0;
                while (Ld < K && dprob[ti][(size_t) i * K + Ld] >= tau && dtok[ti][(size_t) i * K + Ld] < V) ++Ld;
                int k = 0;
                while (k < Ld && qq + 1 + k < (int) q.ids.size() && vocab[(size_t) dtok[ti][(size_t) i * K + k]] == q.ids[(size_t) qq + 1 + k]) ++k;
                ++steps_n;
                kept += k;
                drafted += Ld;
                qq += k + 1;
            }
        }
        std::printf("held out, tau %.1f: kept per step %.3f, drafted per step %.2f (%lld steps)\n", tau,
                    (double) kept / std::max<int64_t>(1, steps_n), (double) drafted / std::max<int64_t>(1, steps_n), (long long) steps_n);
    }
    std::printf("done [%.0f s]\n", secs());
    (void) out;
    return 0;
}
