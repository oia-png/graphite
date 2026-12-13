// src/spec/mtp_train.cu - a multi-token-prediction drafter layer for a dense model, the shape the engine's MTP drafter
// runs (src/dense/forward.cpp mtp_body), taught on the model's own rows (BASALT_DUMP_GEN -> chat_index.mjs):
//
//   x   = fc([norm_e(embed(next token)) | norm_h(row)])          fc: H x 2H
//   x  += attn(attn_norm(x))   the model's attention: per-head q/k norms, RoPE (NeoX), GQA, causal over the answer
//   x  += ffn(ffn_norm(x))     SwiGLU
//   out = norm(x)              logits = head(out) (the model's own head, frozen)
//
// The row at position p (the model's state after token p, after its output norm, as a drafter reads it) with the token
// after it predicts the token after that; out is also pulled toward the model's own row at p + 1 (SmoothL1), because the
// next draft step reads out as its row. The attention runs over chunks of an answer's positions (the history the engine
// keeps in the drafter's own cache). The layer starts from one of the model's layers (--init-layer, default its last).
//
//   mtp_train --dump hidden.bin --index hidden_index.bin --gguf MODEL.gguf --out MTP.gguf
//             [--epochs 2] [--chunk 256] [--chunks 4] [--lr 2e-4] [--wd 0.01] [--reg 0.5] [--noise 0.05]
//             [--init-layer N] [--freeze-ffn] [--max-steps N] [--eval-chunks 400] [--top top.bin]
//   mtp_train --eval MTP.gguf --dump ... --index ... --gguf ... [--steps 3] [--drafts-out FILE]
//
// --top: the model's likeliest tokens at every row (chat_index.mjs top.bin): each position learns the model's own
// distribution of the next token (its top K, made to sum to 1: distillation) instead of the token that was sampled, and
// "agrees" counts drafts that are the model's likeliest token.
// hidden.bin / hidden_index.bin: as gru_train reads them (BASALT_DUMP_HIDDEN records; "HIDX" v1, set 1 training, 0 held
// out). The check drafts S steps in a chain on the held-out answers: step s at position p reads step s-1's out at p - 1,
// and its attention sees the true rows up to p - s + 1 and the chain's own steps after them (what the engine's chain
// sees), every step's token the true one (a chain is only worth going on while it is right). --drafts-out writes a
// line a position: answer, q (the row's position + 1), then each step's token:chance (tree_rl.mjs reads it as a GRU's).
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/kernels/dequant_bf16.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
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
    std::fprintf(stderr, "mtp_train: %s\n", m.c_str());
    std::exit(1);
}
int seek(std::FILE* f, uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, (int64_t) off, SEEK_SET);
#else
    return fseeko(f, (off_t) off, SEEK_SET);
#endif
}
dim3 grid_for(int64_t n) { return dim3((unsigned) std::min<int64_t>((n + 255) / 256, 8192)); }
template <class T>
T* dalloc(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)));
    return p;
}
uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return (uint16_t) (u >> 16);
}
// IEEE half from float (round to nearest even; no subnormal care beyond flushing to zero)
uint16_t f2h(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) return (uint16_t) sign;
    if (e >= 31) return (uint16_t) (sign | 0x7C00u);
    uint32_t h = sign | ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rest = m & 0x1FFFu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) h;
}
float h2f(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const int32_t e = (h >> 10) & 0x1F;
    const uint32_t m = h & 0x3FFu;
    uint32_t x;
    if (e == 0) x = sign;   // (subnormals flushed)
    else if (e == 31) x = sign | 0x7F800000u | (m << 13);
    else x = sign | ((uint32_t) (e - 15 + 127) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}
float bf2f(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---------------------------------------------------------------- kernels

__device__ __forceinline__ uint32_t mix(uint32_t a, uint32_t b) {
    uint32_t x = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}
__device__ __forceinline__ float warp_sum(float s) {
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    return s;
}

// a warp a row: y = x * inv * w, inv = 1 / rms(x) (rows of `cols` at strides ldx / ldy)
__global__ void k_rms_fwd(const float* __restrict__ x, int ldx, const float* __restrict__ w, float* __restrict__ y, int ldy,
                          float* __restrict__ inv, int rows, int cols, float eps) {
    const int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r >= rows) return;
    const float* xr = x + (int64_t) r * ldx;
    float s = 0.0f;
    for (int c = lane; c < cols; c += 32) s += xr[c] * xr[c];
    s = warp_sum(s);
    const float iv = rsqrtf(s / cols + eps);
    if (lane == 0) inv[r] = iv;
    float* yr = y + (int64_t) r * ldy;
    for (int c = lane; c < cols; c += 32) yr[c] = xr[c] * iv * w[c];
}
// the backward: dx = inv (g - xhat mean(g xhat)), g = dy w, xhat = x inv; dw += dy xhat (dx may be null; accum adds)
__global__ void k_rms_bwd(const float* __restrict__ x, int ldx, const float* __restrict__ w, const float* __restrict__ inv,
                          const float* __restrict__ dy, int lddy, float* __restrict__ dx, int lddx, float* __restrict__ dw, int rows,
                          int cols, int accum) {
    const int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r >= rows) return;
    const float* xr = x + (int64_t) r * ldx;
    const float* gr = dy + (int64_t) r * lddy;
    const float iv = inv[r];
    float dot = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        const float xh = xr[c] * iv, g = gr[c];
        dot += g * w[c] * xh;
        if (dw) atomicAdd(dw + c, g * xh);
    }
    dot = warp_sum(dot) / cols;
    if (!dx) return;
    float* dr = dx + (int64_t) r * lddx;
    for (int c = lane; c < cols; c += 32) {
        const float v = iv * (gr[c] * w[c] - xr[c] * iv * dot);
        dr[c] = accum ? dr[c] + v : v;
    }
}
// RoPE (NeoX: pairs i, i + hd/2) in place over rows x heads x hd; inverse rotates back (the backward of a rotation)
__global__ void k_rope(float* __restrict__ x, int rows, int heads, int hd, const int* __restrict__ pos, float theta, int inverse) {
    const int half = hd / 2;
    const int64_t n = (int64_t) rows * heads * half;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int k = (int) (i % half);
        const int64_t rh = i / half;
        const int r = (int) (rh / heads);
        float* v = x + rh * hd;
        const float ang = (float) pos[r] * powf(theta, -2.0f * k / hd);
        float s, c;
        sincosf(ang, &s, &c);
        if (inverse) s = -s;
        const float a = v[k], b = v[k + half];
        v[k] = a * c - b * s;
        v[k + half] = b * c + a * s;
    }
}
// causal softmax in place, rows of L (row i of each L x L block keeps j <= i); scale applied to the scores
__global__ void k_softmax_causal(float* __restrict__ S, int L, float scale) {
    const int64_t row = blockIdx.x;
    const int i = (int) (row % L);
    float* s = S + row * L;
    __shared__ float red[32];
    float mx = -1e30f;
    for (int j = threadIdx.x; j <= i; j += blockDim.x) mx = fmaxf(mx, s[j] * scale);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = mx;
    __syncthreads();
    if (threadIdx.x < 32) {
        float m = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : -1e30f;
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (threadIdx.x == 0) red[0] = m;
    }
    __syncthreads();
    mx = red[0];
    __syncthreads();
    float sum = 0.0f;
    for (int j = threadIdx.x; j < L; j += blockDim.x) {
        const float e = j <= i ? expf(s[j] * scale - mx) : 0.0f;
        s[j] = e;
        sum += e;
    }
    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.0f;
        t = warp_sum(t);
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    const float is = 1.0f / red[0];
    for (int j = threadIdx.x; j <= i; j += blockDim.x) s[j] *= is;
}
// dS = P (dP - sum(P dP)) in place in dP (rows of L, causal)
__global__ void k_softmax_bwd(const float* __restrict__ P, float* __restrict__ dP, int L) {
    const int64_t row = blockIdx.x;
    const int i = (int) (row % L);
    const float* p = P + row * L;
    float* d = dP + row * L;
    __shared__ float red[32];
    float s = 0.0f;
    for (int j = threadIdx.x; j <= i; j += blockDim.x) s += p[j] * d[j];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.0f;
        t = warp_sum(t);
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    const float dot = red[0];
    for (int j = threadIdx.x; j < L; j += blockDim.x) d[j] = j <= i ? p[j] * (d[j] - dot) : 0.0f;
}
// a chain step's scores: row i (of each L x L block) keeps the true keys j <= i - s + 1, then E extra logits (the chain's
// own earlier steps' keys) from `ex` [rows][E]; P over both, the extras' share into pe [rows][E]
__global__ void k_softmax_chain(float* __restrict__ S, const float* __restrict__ ex, float* __restrict__ pe, int L, int s, int E,
                                float scale) {
    const int64_t row = blockIdx.x;
    const int i = (int) (row % L), last = i - s + 1;
    float* r = S + row * L;
    const float* e = ex + row * E;
    __shared__ float red[2];
    if (threadIdx.x == 0) {
        float mx = -1e30f;
        for (int j = 0; j <= last; ++j) mx = fmaxf(mx, r[j] * scale);
        for (int k = 0; k < E; ++k) mx = fmaxf(mx, e[k] * scale);
        red[0] = mx;
    }
    __syncthreads();
    const float mx = red[0];
    float sum = 0.0f;
    for (int j = threadIdx.x; j < L; j += blockDim.x) {
        const float v = j <= last ? expf(r[j] * scale - mx) : 0.0f;
        r[j] = v;
        sum += v;
    }
    sum = warp_sum(sum);
    __shared__ float part[32];
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int w = 0; w < (int) blockDim.x / 32; ++w) t += part[w];
        for (int k = 0; k < E; ++k) t += expf(e[k] * scale - mx);
        red[1] = t;
    }
    __syncthreads();
    const float is = 1.0f / red[1];
    for (int j = threadIdx.x; j <= last; j += blockDim.x) r[j] *= is;
    if (threadIdx.x < E) pe[row * E + threadIdx.x] = expf(e[threadIdx.x] * scale - mx) * is;
}
// the extras' logits: ex[(c, h, i)][r - 2] = q_s[c L + i, h] . K_r[c L + i - s + r, h / G] (0 where i - s + r < 0)
__global__ void k_chain_dots(const float* __restrict__ q, const float* const* __restrict__ Ks, int s, int chunks, int L, int NH, int NKV,
                             int HD, float* __restrict__ ex) {
    const int E = s - 1, G = NH / NKV;
    const int64_t n = (int64_t) chunks * NH * L * E;
    for (int64_t t = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; t < n; t += (int64_t) gridDim.x * blockDim.x) {
        const int k = (int) (t % E);
        const int64_t rest = t / E;
        const int i = (int) (rest % L), h = (int) ((rest / L) % NH), c = (int) (rest / L / NH);
        const int r = k + 2, j = i - s + r;
        float d = -1e30f;
        if (j >= 0) {
            const float* qa = q + ((int64_t) (c * L + i) * NH + h) * HD;
            const float* ka = Ks[r] + ((int64_t) (c * L + j) * NKV + h / G) * HD;
            d = 0.0f;
            for (int x = 0; x < HD; ++x) d += qa[x] * ka[x];
        }
        ex[((int64_t) (c * NH + h) * L + i) * E + k] = d;
    }
}
// o[c L + i, h] += sum_r pe[(c,h,i)][r - 2] V_r[c L + i - s + r, h / G]
__global__ void k_chain_vals(float* __restrict__ o, const float* __restrict__ pe, const float* const* __restrict__ Vs, int s, int chunks,
                             int L, int NH, int NKV, int HD) {
    const int E = s - 1, G = NH / NKV;
    const int64_t n = (int64_t) chunks * L * NH * HD;
    for (int64_t t = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; t < n; t += (int64_t) gridDim.x * blockDim.x) {
        const int x = (int) (t % HD);
        const int h = (int) ((t / HD) % NH);
        const int64_t ci = t / HD / NH;
        const int i = (int) (ci % L), c = (int) (ci / L);
        float acc = 0.0f;
        for (int k = 0; k < E; ++k) {
            const int r = k + 2, j = i - s + r;
            if (j < 0) continue;
            acc += pe[((int64_t) (c * NH + h) * L + i) * E + k] * Vs[r][((int64_t) (c * L + j) * NKV + h / G) * HD + x];
        }
        o[t] += acc;
    }
}
__global__ void k_swiglu_fwd(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ h, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float s = 1.0f / (1.0f + expf(-g[i]));
        h[i] = g[i] * s * u[i];
    }
}
__global__ void k_swiglu_bwd(const float* __restrict__ g, const float* __restrict__ u, const float* __restrict__ dh, float* __restrict__ dg,
                             float* __restrict__ du, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float s = 1.0f / (1.0f + expf(-g[i])), si = g[i] * s;
        du[i] = dh[i] * si;
        dg[i] = dh[i] * u[i] * (s * (1.0f + g[i] * (1.0f - s)));
    }
}
__global__ void k_to_bf16(const float* __restrict__ x, __nv_bfloat16* __restrict__ y, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) y[i] = __float2bfloat16(x[i]);
}
// the chunk rows [B][L + 1][H] (BF16) -> inputs [B L][H] (rows 0..L-1, plus noise) and targets [B L][H] (rows 1..L)
__global__ void k_prep(const __nv_bfloat16* __restrict__ F, int B, int L, int H, float noise, uint32_t seed, float* __restrict__ in,
                       float* __restrict__ tgt) {
    const int64_t n = (int64_t) B * L * H;
    for (int64_t t = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; t < n; t += (int64_t) gridDim.x * blockDim.x) {
        const int h = (int) (t % H);
        const int64_t ci = t / H;
        const int i = (int) (ci % L), c = (int) (ci / L);
        const int64_t src = ((int64_t) c * (L + 1) + i) * H + h;
        float x = __bfloat162float(F[src]);
        if (noise > 0.0f) x += noise * ((float) (mix(seed, (uint32_t) t) >> 8) * (2.0f / 16777216.0f) - 1.0f);
        in[t] = x;
        tgt[t] = __bfloat162float(F[src + H]);
    }
}
__global__ void k_bf16_rows(const __nv_bfloat16* __restrict__ x, float* __restrict__ y, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) y[i] = __bfloat162float(x[i]);
}
// row i of a chain step: the step before's out at row i - 1 of the same chunk (row 0: zeros, never scored)
__global__ void k_shift_rows(const float* __restrict__ x, float* __restrict__ y, int B, int L, int H) {
    const int64_t n = (int64_t) B * L * H;
    for (int64_t t = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; t < n; t += (int64_t) gridDim.x * blockDim.x) {
        const int i = (int) ((t / H) % L);
        y[t] = i == 0 ? 0.0f : x[t - H];
    }
}
// cross-entropy over the whole vocabulary, a block a row: loss and argmax; the gradient (softmax - one hot) * gscale as
// BF16 into dlog (rows without a target get zeros). pick/prob: the argmax and its probability (may be null)
// soft targets (sid / sp, SK a row; null for the hard target): loss lse - sum q l, gradient softmax - q, agree counts
// argmax == the first soft id
__global__ void k_ce(const float* __restrict__ lg, int V, const int* __restrict__ tgt, float gscale, __nv_bfloat16* __restrict__ dlog,
                     float* __restrict__ loss, int* __restrict__ right, int* __restrict__ pick, float* __restrict__ prob,
                     const int* __restrict__ sid, const float* __restrict__ sp, int SK, int* __restrict__ agree) {
    const int r = blockIdx.x;
    const float* l = lg + (int64_t) r * V;
    const int t = tgt[r];
    const bool soft = sid != nullptr && sid[(int64_t) r * SK] >= 0;
    __shared__ float smx[32];
    __shared__ int sarg[32];
    __shared__ float ssum[32];
    float mx = -1e30f;
    int arg = 0;
    for (int j = threadIdx.x; j < V; j += blockDim.x)
        if (l[j] > mx) { mx = l[j]; arg = j; }
    for (int o = 16; o > 0; o >>= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, mx, o);
        const int a2 = __shfl_xor_sync(0xffffffffu, arg, o);
        if (m2 > mx || (m2 == mx && a2 < arg)) { mx = m2; arg = a2; }
    }
    if ((threadIdx.x & 31) == 0) { smx[threadIdx.x / 32] = mx; sarg[threadIdx.x / 32] = arg; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int) blockDim.x / 32; ++w)
            if (smx[w] > smx[0] || (smx[w] == smx[0] && sarg[w] < sarg[0])) { smx[0] = smx[w]; sarg[0] = sarg[w]; }
    }
    __syncthreads();
    mx = smx[0];
    arg = sarg[0];
    float s = 0.0f;
    for (int j = threadIdx.x; j < V; j += blockDim.x) s += expf(l[j] - mx);
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) ssum[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (int) blockDim.x / 32; ++w) tot += ssum[w];
        ssum[0] = tot;
    }
    __syncthreads();
    const float sum = ssum[0], lse = mx + logf(sum);
    if (threadIdx.x == 0) {
        if (pick) pick[r] = arg;
        if (prob) prob[r] = 1.0f / sum;
        if (t >= 0) {
            if (soft) {
                float ql = 0.0f;
                for (int k = 0; k < SK; ++k)
                    if (sid[(int64_t) r * SK + k] >= 0) ql += sp[(int64_t) r * SK + k] * l[sid[(int64_t) r * SK + k]];
                atomicAdd(loss, lse - ql);
                if (agree && arg == sid[(int64_t) r * SK]) atomicAdd(agree, 1);
            } else {
                atomicAdd(loss, lse - l[t]);
            }
            if (arg == t) atomicAdd(right, 1);
        }
    }
    if (dlog) {
        __nv_bfloat16* d = dlog + (int64_t) r * V;
        for (int j = threadIdx.x; j < V; j += blockDim.x) {
            const float g = t >= 0 ? (expf(l[j] - lse) - (!soft && j == t ? 1.0f : 0.0f)) * gscale : 0.0f;
            d[j] = __float2bfloat16(g);
        }
        __syncthreads();
        if (soft && t >= 0 && threadIdx.x == 0)
            for (int k = 0; k < SK; ++k) {
                const int id = sid[(int64_t) r * SK + k];
                if (id >= 0) d[id] = __float2bfloat16(__bfloat162float(d[id]) - sp[(int64_t) r * SK + k] * gscale);
            }
    }
}
// SmoothL1 (beta 1) of out against the target rows where ok: loss, and dout += reg * grad / H * gscale
__global__ void k_feat(const float* __restrict__ out, const float* __restrict__ tgt, const uint8_t* __restrict__ ok, int rows, int H, float reg,
                       float gscale, float* __restrict__ dout, float* __restrict__ loss) {
    const int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r >= rows || !ok[r]) return;
    float s = 0.0f;
    for (int c = lane; c < H; c += 32) {
        const int64_t i = (int64_t) r * H + c;
        const float d = out[i] - tgt[i], a = fabsf(d);
        s += a < 1.0f ? 0.5f * d * d : a - 0.5f;
        if (dout) dout[i] += reg * fminf(fmaxf(d, -1.0f), 1.0f) / H * gscale;
    }
    s = warp_sum(s);
    if (lane == 0) atomicAdd(loss, s / H);
}
__global__ void k_sumsq(const float* __restrict__ g, int64_t n, float* __restrict__ acc) {
    float s = 0.0f;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) s += g[i] * g[i];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) atomicAdd(acc, s);
}
__global__ void k_adamw(float* __restrict__ w, const float* __restrict__ g, float* __restrict__ m, float* __restrict__ v, int64_t n, float lr,
                        float wd, float gscale, float bc1, float bc2) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float gi = g[i] * gscale;
        const float mi = 0.9f * m[i] + 0.1f * gi, vi = 0.999f * v[i] + 0.001f * gi * gi;
        m[i] = mi;
        v[i] = vi;
        w[i] = w[i] * (1.0f - lr * wd) - lr * (mi / bc1) / (sqrtf(vi / bc2) + 1e-8f);
    }
}

// ---------------------------------------------------------------- host

cublasHandle_t g_blas;
// C [M][N] = alpha op(A) op(B) + beta C, all row-major, fp32 with TF32 products; lda/ldb/ldc the stored row lengths
void mm(bool ta, bool tb, int M, int N, int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc, float beta = 0.0f,
        float alpha = 1.0f) {
    CB(cublasGemmEx(g_blas, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_32F, ldb, A,
                    CUDA_R_32F, lda, &beta, C, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT));
}
// the same with BF16 inputs (the head products)
void mm16(bool ta, bool tb, int M, int N, int K, const __nv_bfloat16* A, int lda, const __nv_bfloat16* B, int ldb, float* C, int ldc,
          float beta = 0.0f) {
    const float alpha = 1.0f;
    CB(cublasGemmEx(g_blas, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16BF, ldb, A,
                    CUDA_R_16BF, lda, &beta, C, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
// batched row-major products over pointer arrays (device arrays of `count` pointers each)
void mmb(bool ta, bool tb, int M, int N, int K, const float* const* A, int lda, const float* const* B, int ldb, float* const* C, int ldc,
         int count, float beta, float alpha) {
    CB(cublasGemmBatchedEx(g_blas, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &alpha, (const void* const*) B,
                           CUDA_R_32F, ldb, (const void* const*) A, CUDA_R_32F, lda, &beta, (void* const*) C, CUDA_R_32F, ldc, count,
                           CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT));
}

struct Args {
    std::string dump, index, gguf, out, eval, drafts_out, top;
    int epochs = 2, chunk = 256, chunks = 4, init_layer = -1, steps = 3, eval_chunks = 400;
    int64_t max_steps = 0;
    float lr = 2e-4f, wd = 0.01f, reg = 0.5f, noise = 0.05f;
    bool freeze_ffn = false;
};

struct Item {
    int set = 0, start = 0;
    std::vector<int32_t> ids;
    uint64_t from = 0, to = 0;
    std::unordered_map<int64_t, uint64_t> rows;   // position -> byte offset of its row in the dump
};
struct Chunk {
    int item, p0, len;   // positions p0 .. p0 + len - 1 (all with rows)
};

struct Param {
    std::string name;
    float* w = nullptr;
    float* g = nullptr;
    float* m = nullptr;
    float* v = nullptr;
    int64_t rows = 0, cols = 0;   // a matrix [rows][cols]; a vector: rows 1
    bool train = true, decay = true;
    int64_t n() const { return rows * cols; }
};

// a GGUF v3 file of F32 vectors and Q8_0 matrices (the drafter's layer, named as the engine's MTP loader reads them; the
// engine's products read Q8_0 in every path)
void write_gguf(const std::string& path, const std::vector<Param>& P, const std::vector<std::pair<std::string, std::string>>& kv_s,
                const std::vector<std::pair<std::string, uint32_t>>& kv_u, const std::vector<std::pair<std::string, float>>& kv_f) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) die("cannot write " + path);
    const auto u32 = [&](uint32_t x) { std::fwrite(&x, 4, 1, f); };
    const auto u64 = [&](uint64_t x) { std::fwrite(&x, 8, 1, f); };
    const auto str = [&](const std::string& s) { u64(s.size()); std::fwrite(s.data(), 1, s.size(), f); };
    std::fwrite("GGUF", 1, 4, f);
    u32(3);
    u64(P.size());
    u64(kv_s.size() + kv_u.size() + kv_f.size());
    for (const auto& [k, v] : kv_s) { str(k); u32(8); str(v); }
    for (const auto& [k, v] : kv_u) { str(k); u32(4); u32(v); }
    for (const auto& [k, v] : kv_f) { str(k); u32(6); std::fwrite(&v, 4, 1, f); }
    uint64_t off = 0;
    std::vector<uint64_t> offs;
    for (const Param& p : P) {
        str(p.name);
        const bool mat = p.rows > 1;
        u32(mat ? 2 : 1);
        u64((uint64_t) p.cols);
        if (mat) u64((uint64_t) p.rows);
        u32(mat ? 8u : 0u);   // Q8_0 : F32
        offs.push_back(off);
        u64(off);
        off += mat ? (uint64_t) p.n() / 32 * 34 : (uint64_t) p.n() * 4;
        off = (off + 31) & ~(uint64_t) 31;
    }
    long long at = std::ftell(f);
    while (at % 32) { std::fputc(0, f); ++at; }
    const uint64_t base = (uint64_t) at;
    for (size_t i = 0; i < P.size(); ++i) {
        const Param& p = P[i];
        std::vector<float> h((size_t) p.n());
        CK(cudaMemcpy(h.data(), p.w, h.size() * 4, cudaMemcpyDeviceToHost));
        seek(f, base + offs[i]);
        if (p.rows > 1) {
            if (p.cols % 32) die(p.name + ": rows not whole Q8_0 blocks");
            std::vector<uint8_t> b(h.size() / 32 * 34);
            for (size_t blk = 0; blk < h.size() / 32; ++blk) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(h[blk * 32 + j]));
                const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
                const uint16_t dh = f2h(d);
                std::memcpy(&b[blk * 34], &dh, 2);
                for (int j = 0; j < 32; ++j) b[blk * 34 + 2 + j] = (uint8_t) (int8_t) std::lrintf(h[blk * 32 + j] * id);
            }
            std::fwrite(b.data(), 1, b.size(), f);
        } else {
            std::fwrite(h.data(), 4, h.size(), f);
        }
    }
    // pad the file to the last tensor's aligned end
    seek(f, base + off);
    std::fclose(f);
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        const auto val = [&]() -> std::string {
            if (i + 1 >= argc) die("missing value for " + k);
            return argv[++i];
        };
        if (k == "--dump") a.dump = val();
        else if (k == "--index") a.index = val();
        else if (k == "--gguf") a.gguf = val();
        else if (k == "--out") a.out = val();
        else if (k == "--eval") a.eval = val();
        else if (k == "--drafts-out") a.drafts_out = val();
        else if (k == "--top") a.top = val();
        else if (k == "--epochs") a.epochs = std::stoi(val());
        else if (k == "--chunk") a.chunk = std::stoi(val());
        else if (k == "--chunks") a.chunks = std::stoi(val());
        else if (k == "--init-layer") a.init_layer = std::stoi(val());
        else if (k == "--steps") a.steps = std::stoi(val());
        else if (k == "--eval-chunks") a.eval_chunks = std::stoi(val());
        else if (k == "--max-steps") a.max_steps = std::stoll(val());
        else if (k == "--lr") a.lr = std::stof(val());
        else if (k == "--wd") a.wd = std::stof(val());
        else if (k == "--reg") a.reg = std::stof(val());
        else if (k == "--noise") a.noise = std::stof(val());
        else if (k == "--freeze-ffn") a.freeze_ffn = true;
        else die("unknown option " + k);
    }
    if (a.dump.empty() || a.index.empty() || a.gguf.empty() || (a.out.empty() && a.eval.empty()))
        die("give --dump, --index, --gguf and --out (or --eval)");
    if (a.steps < 1 || a.steps > 4) die("--steps is 1 to 4");
    const auto t0 = std::chrono::steady_clock::now();
    const auto secs = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };

    // ---- the model's geometry, embedding (host, BF16) and head (device, BF16)
    basalt::GgufFile g(a.gguf);
    const std::string arch = g.get("general.architecture") ? g.get("general.architecture")->s : "";
    const auto num = [&](const std::string& key, double def) {
        const basalt::MetaValue* v = g.get(arch + "." + key);
        return v ? v->num() : def;
    };
    const int H = (int) num("embedding_length", 0), NH = (int) num("attention.head_count", 0), NKV = (int) num("attention.head_count_kv", 0);
    const int NFF = (int) num("feed_forward_length", 0), NL = (int) num("block_count", 0);
    const int HD = (int) num("attention.key_length", H / std::max(1, NH));
    const float eps = (float) num("attention.layer_norm_rms_epsilon", 1e-6), theta = (float) num("rope.freq_base", 1e6);
    if (!H || !NH || !NKV || !NFF || !NL) die(a.gguf + ": no dense geometry for architecture " + arch);
    const int AQ = NH * HD, KV = NKV * HD, G = NH / NKV;
    std::printf("%s: width %d, heads %d/%d x %d, ffn %d, %d layers, rope %.0f\n", arch.c_str(), H, NH, NKV, HD, NFF, NL, theta);
    const auto tensor = [&](const std::string& name) -> const basalt::TensorInfo* {
        for (const auto& t : g.tensors())
            if (t.name == name) return &t;
        return nullptr;
    };
    // a tensor of the model dequantized to fp32 on the device ([rows][cols] = GGUF [cols, rows])
    const auto dequant_dev = [&](const basalt::TensorInfo* t, float* dst) {
        const int64_t cols = (int64_t) t->shape[0], rows = t->shape.size() > 1 ? (int64_t) t->shape[1] : 1;
        if (t->type == 0) {   // F32
            CK(cudaMemcpy(dst, g.tensor_data(*t), (size_t) rows * cols * 4, cudaMemcpyHostToDevice));
            return;
        }
        if (!basalt::kernels::dequant_bf16_supported((int) t->type)) die(t->name + ": a type the dequantizer lacks");
        const uint64_t bytes = basalt::tensor_payload_bytes(*t);
        void* q = dalloc<uint8_t>(bytes);
        CK(cudaMemcpy(q, g.tensor_data(*t), bytes, cudaMemcpyHostToDevice));
        basalt::kernels::dequant_f32((int) t->type, q, 0, rows, cols, dst, nullptr);
        CK(cudaDeviceSynchronize());
        CK(cudaFree(q));
    };
    const basalt::TensorInfo* te = tensor("token_embd.weight");
    const basalt::TensorInfo* to = tensor("output.weight");
    if (!te) die(a.gguf + ": no token_embd.weight");
    if (!to) to = te;
    const int64_t V = (int64_t) te->shape[1];
    std::vector<uint16_t> embd_h((size_t) V * H);   // the embedding, BF16 on the host (rows gathered per batch)
    __nv_bfloat16* head = dalloc<__nv_bfloat16>((size_t) V * H);
    {
        for (const auto* t : {te, to}) {
            const uint64_t bytes = basalt::tensor_payload_bytes(*t);
            void* q = dalloc<uint8_t>(bytes);
            CK(cudaMemcpy(q, g.tensor_data(*t), bytes, cudaMemcpyHostToDevice));
            if (t->type == 30) CK(cudaMemcpy(head, q, (size_t) V * H * 2, cudaMemcpyDeviceToDevice));
            else basalt::kernels::dequant_bf16((int) t->type, q, 0, V, H, (uint16_t*) head, nullptr);
            CK(cudaDeviceSynchronize());
            CK(cudaFree(q));
            if (t == te) CK(cudaMemcpy(embd_h.data(), head, (size_t) V * H * 2, cudaMemcpyDeviceToHost));
            if (to == te) break;
        }
    }
    std::printf("vocabulary %lld; embedding and head loaded [%.0f s]\n", (long long) V, secs());

    // ---- parameters: the layer (from the model's layer --init-layer), fc, the norms
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    CB(cublasCreate(&g_blas));
    CB(cublasSetStream(g_blas, st));
    std::vector<Param> P;
    std::mt19937 prng(1234);
    const auto param = [&](const std::string& name, int64_t rows, int64_t cols, bool train, bool decay) {
        Param p;
        p.name = name;
        p.rows = rows;
        p.cols = cols;
        p.train = train;
        p.decay = decay;
        p.w = dalloc<float>((size_t) p.n());
        if (train) {
            p.g = dalloc<float>((size_t) p.n());
            p.m = dalloc<float>((size_t) p.n());
            p.v = dalloc<float>((size_t) p.n());
            CK(cudaMemset(p.g, 0, (size_t) p.n() * 4));
            CK(cudaMemset(p.m, 0, (size_t) p.n() * 4));
            CK(cudaMemset(p.v, 0, (size_t) p.n() * 4));
        }
        P.push_back(p);
        return P.size() - 1;
    };
    const bool train_ffn = !a.freeze_ffn;
    const size_t iFc = param("mtp.fc.weight", H, 2LL * H, true, true);
    const size_t iNe = param("mtp.pre_fc_norm_embedding.weight", 1, H, true, false);
    const size_t iNh = param("mtp.pre_fc_norm_hidden.weight", 1, H, true, false);
    const size_t iAn = param("mtp.attn_norm.weight", 1, H, true, false);
    const size_t iWq = param("mtp.attn_q.weight", AQ, H, true, true);
    const size_t iWk = param("mtp.attn_k.weight", KV, H, true, true);
    const size_t iWv = param("mtp.attn_v.weight", KV, H, true, true);
    const size_t iWo = param("mtp.attn_output.weight", H, AQ, true, true);
    const size_t iQn = param("mtp.attn_q_norm.weight", 1, HD, true, false);
    const size_t iKn = param("mtp.attn_k_norm.weight", 1, HD, true, false);
    const size_t iFn = param("mtp.post_attention_norm.weight", 1, H, true, false);
    const size_t iWg = param("mtp.ffn_gate.weight", NFF, H, train_ffn, true);
    const size_t iWu = param("mtp.ffn_up.weight", NFF, H, train_ffn, true);
    const size_t iWd = param("mtp.ffn_down.weight", H, NFF, train_ffn, true);
    const size_t iNo = param("mtp.norm.weight", 1, H, true, false);
    const auto W = [&](size_t i) { return P[i].w; };
    const auto Gd = [&](size_t i) { return P[i].g; };
    {
        const auto fill = [&](size_t i, float v) {
            std::vector<float> h((size_t) P[i].n(), v);
            CK(cudaMemcpy(P[i].w, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        };
        if (!a.eval.empty()) {   // a drafter written before
            basalt::GgufFile e(a.eval);
            for (Param& p : P) {
                const basalt::TensorInfo* t = nullptr;
                for (const auto& x : e.tensors())
                    if (x.name == p.name) t = &x;
                if (!t || (int64_t) t->elements() != p.n()) die(a.eval + ": no " + p.name + " of the right size");
                std::vector<float> h((size_t) p.n());
                const uint8_t* d = e.tensor_data(*t);
                if (t->type == 0) std::memcpy(h.data(), d, h.size() * 4);
                else if (t->type == 30)
                    for (size_t j = 0; j < h.size(); ++j) h[j] = bf2f(((const uint16_t*) d)[j]);
                else if (t->type == 8)
                    for (size_t blk = 0; blk < h.size() / 32; ++blk) {
                        uint16_t dh;
                        std::memcpy(&dh, d + blk * 34, 2);
                        const float sc = h2f(dh);
                        for (int j = 0; j < 32; ++j) h[blk * 32 + j] = sc * (float) (int8_t) d[blk * 34 + 2 + j];
                    }
                else die(a.eval + ": " + p.name + " is not F32, BF16 or Q8_0");
                CK(cudaMemcpy(p.w, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
            }
            std::printf("drafter %s loaded\n", a.eval.c_str());
        } else {
            const int L0 = a.init_layer < 0 ? NL - 1 : a.init_layer;
            const std::string b = "blk." + std::to_string(L0) + ".";
            const std::pair<size_t, const char*> from[] = {{iAn, "attn_norm"}, {iWq, "attn_q"}, {iWk, "attn_k"}, {iWv, "attn_v"},
                                                           {iWo, "attn_output"}, {iQn, "attn_q_norm"}, {iKn, "attn_k_norm"},
                                                           {iFn, "ffn_norm"}, {iWg, "ffn_gate"}, {iWu, "ffn_up"}, {iWd, "ffn_down"}};
            for (const auto& [i, nm] : from) {
                const basalt::TensorInfo* t = tensor(b + nm + ".weight");
                if (!t || (int64_t) t->elements() != P[i].n()) die(a.gguf + ": no " + b + nm + ".weight of the layer's shape");
                dequant_dev(t, P[i].w);
            }
            const basalt::TensorInfo* on = tensor("output_norm.weight");
            if (!on) die(a.gguf + ": no output_norm.weight");
            dequant_dev(on, P[iNo].w);
            fill(iNe, 1.0f);
            fill(iNh, 1.0f);
            // fc: the row half the identity, the embedding half small
            std::vector<float> h((size_t) H * 2 * H, 0.0f);
            std::uniform_real_distribution<float> u(-0.5f / std::sqrt((float) H), 0.5f / std::sqrt((float) H));
            for (int r = 0; r < H; ++r) {
                for (int c = 0; c < H; ++c) h[(size_t) r * 2 * H + c] = u(prng);
                h[(size_t) r * 2 * H + H + r] = 1.0f;
            }
            CK(cudaMemcpy(P[iFc].w, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
            std::printf("layer from blk.%d; fc: the row's identity and a small embedding half\n", L0);
        }
    }
    int64_t n_train = 0;
    for (const Param& p : P)
        if (p.train) n_train += p.n();
    std::printf("%.1fM parameters (%.1fM trained) [%.0f s]\n", std::accumulate(P.begin(), P.end(), 0.0, [](double s, const Param& p) { return s + p.n(); }) / 1e6,
                n_train / 1e6, secs());

    // ---- the answers and their rows
    std::vector<Item> items;
    {
        std::FILE* f = std::fopen(a.index.c_str(), "rb");
        if (!f) die("cannot open " + a.index);
        char magic[4];
        uint32_t ver = 0, n = 0;
        if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "HIDX", 4) || std::fread(&ver, 4, 1, f) != 1 || ver != 1 ||
            std::fread(&n, 4, 1, f) != 1)
            die(a.index + ": not a HIDX v1 file");
        items.resize(n);
        for (Item& it : items) {
            uint32_t h[4];
            uint64_t r[2];
            if (std::fread(h, 4, 4, f) != 4 || std::fread(r, 8, 2, f) != 2) die(a.index + ": truncated");
            it.set = (int) h[0];
            it.start = (int) h[1];
            it.ids.resize(h[2]);
            it.from = r[0];
            it.to = r[1];
            if (std::fread(it.ids.data(), 4, it.ids.size(), f) != it.ids.size()) die(a.index + ": truncated");
        }
        std::fclose(f);
    }
    // the model's likeliest tokens per row (an item's rows from its first position on)
    int SK = 0;
    std::vector<int32_t> top_ids;
    std::vector<float> top_lp;
    std::vector<int64_t> top_at(items.size(), -1), top_p0(items.size(), 0), top_n(items.size(), 0);
    if (!a.top.empty()) {
        std::FILE* f = std::fopen(a.top.c_str(), "rb");
        if (!f) die("cannot open " + a.top);
        char magic[4];
        uint32_t ver = 0, k = 0, n = 0;
        if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "TOPK", 4) || std::fread(&ver, 4, 1, f) != 1 || std::fread(&k, 4, 1, f) != 1 ||
            std::fread(&n, 4, 1, f) != 1 || n != items.size())
            die(a.top + ": not a TOPK file of the index's answers");
        SK = (int) k;
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t h[2];
            if (std::fread(h, 4, 2, f) != 2) die(a.top + ": truncated");
            const size_t at = top_ids.size();
            top_ids.resize(at + (size_t) h[0] * k);
            top_lp.resize(at + (size_t) h[0] * k);
            if (std::fread(&top_ids[at], 4, (size_t) h[0] * k, f) != (size_t) h[0] * k ||
                std::fread(&top_lp[at], 4, (size_t) h[0] * k, f) != (size_t) h[0] * k)
                die(a.top + ": truncated");
            top_at[i] = (int64_t) at / k;
            top_p0[i] = h[1];
            top_n[i] = h[0];
        }
        std::fclose(f);
        std::printf("the model's top %d at %zu rows\n", SK, top_ids.size() / std::max(1, SK));
    }
    std::FILE* dump = std::fopen(a.dump.c_str(), "rb");
    if (!dump) die("cannot open " + a.dump);
    std::vector<Chunk> train_chunks, test_chunks;
    const int L = a.chunk;
    for (int ii = 0; ii < (int) items.size(); ++ii) {
        Item& it = items[(size_t) ii];
        uint64_t off = it.from;
        while (off < it.to) {
            int64_t pos;
            int32_t th[2];
            if (seek(dump, off) || std::fread(&pos, 8, 1, dump) != 1 || std::fread(th, 4, 2, dump) != 2) die(a.dump + ": truncated record");
            if (th[1] != H) die(a.dump + ": rows of another width");
            for (int t = 0; t < th[0]; ++t) it.rows[pos + t] = off + 16 + (uint64_t) t * H * 2;
            off += 16 + (uint64_t) th[0] * H * 2;
        }
        std::vector<int64_t> ps;
        for (const auto& [p, o] : it.rows) ps.push_back(p);
        std::sort(ps.begin(), ps.end());
        // runs of consecutive rows, cut into chunks
        for (size_t i = 0; i < ps.size();) {
            size_t j = i;
            while (j + 1 < ps.size() && ps[j + 1] == ps[j] + 1) ++j;
            for (int64_t p0 = ps[i]; p0 <= ps[j]; p0 += L) {
                const int len = (int) std::min<int64_t>(L, ps[j] - p0 + 1);
                if (p0 + 1 < (int64_t) it.ids.size()) (it.set == 1 ? train_chunks : test_chunks).push_back({ii, (int) p0, len});
            }
            i = j + 1;
        }
    }
    int64_t train_pos = 0;
    for (const Chunk& c : train_chunks) train_pos += c.len;
    std::printf("%zu answers; %zu training chunks (%lld positions), %zu held-out chunks [%.0f s]\n", items.size(), train_chunks.size(),
                (long long) train_pos, test_chunks.size(), secs());

    // ---- buffers for B chunks of L positions
    const int B = a.chunks, N = B * L;
    const int SMAX = std::max(1, a.steps);
    struct Host {
        std::vector<uint16_t> F, E;   // [B][L + 1][H] rows, [B L][H] embeddings of the next tokens
        std::vector<int32_t> tgt, pos, ntok, sid;
        std::vector<float> sp;
        std::vector<uint8_t> fok;
        std::vector<Chunk> ch;
    };
    const auto fill_host = [&](Host& h, const std::vector<Chunk>& list, size_t at, int count) {
        h.F.assign((size_t) B * (L + 1) * H, 0);
        h.E.assign((size_t) N * H, 0);
        h.tgt.assign((size_t) N, -1);
        h.pos.assign((size_t) N, 0);
        h.ntok.assign((size_t) N, -1);
        h.fok.assign((size_t) N, 0);
        h.sid.assign((size_t) N * std::max(1, SK), -1);
        h.sp.assign((size_t) N * std::max(1, SK), 0.0f);
        h.ch.clear();
        std::vector<uint16_t> span;
        for (int c = 0; c < count && at + c < list.size(); ++c) {
            const Chunk& k = list[at + c];
            h.ch.push_back(k);
            const Item& it = items[(size_t) k.item];
            const bool next_row = it.rows.count(k.p0 + k.len) > 0;
            const int nrows = k.len + (next_row ? 1 : 0);
            const uint64_t b0 = it.rows.at(k.p0), b1 = it.rows.at(k.p0 + nrows - 1) + (uint64_t) H * 2;
            span.resize((size_t) ((b1 - b0) / 2));
            if (seek(dump, b0) || std::fread(span.data(), 1, (size_t) (b1 - b0), dump) != (size_t) (b1 - b0)) die(a.dump + ": truncated rows");
            for (int i = 0; i < nrows; ++i) {
                const uint64_t o = (it.rows.at(k.p0 + i) - b0) / 2;
                std::memcpy(&h.F[((size_t) c * (L + 1) + i) * H], &span[(size_t) o], (size_t) H * 2);
            }
            for (int i = 0; i < k.len; ++i) {
                const int64_t p = k.p0 + i;
                const size_t r = (size_t) c * L + i;
                h.pos[r] = (int32_t) p;
                if (p + 1 < (int64_t) it.ids.size()) {
                    const int32_t t = it.ids[(size_t) p + 1];
                    h.ntok[r] = t;
                    if (t >= 0 && t < V) std::memcpy(&h.E[r * H], &embd_h[(size_t) t * H], (size_t) H * 2);
                }
                if (p + 2 < (int64_t) it.ids.size()) h.tgt[r] = it.ids[(size_t) p + 2];
                // the model's own distribution of that token: its row at p + 1
                const int64_t tr = p + 1 - top_p0[(size_t) k.item];
                if (SK > 0 && top_at[(size_t) k.item] >= 0 && tr >= 0 && tr < top_n[(size_t) k.item]) {
                    const size_t o = (size_t) (top_at[(size_t) k.item] + tr) * SK;
                    float z = 0.0f;
                    for (int j = 0; j < SK; ++j) z += std::exp(top_lp[o + j]);
                    for (int j = 0; j < SK; ++j) {
                        h.sid[r * SK + j] = top_ids[o + j];
                        h.sp[r * SK + j] = std::exp(top_lp[o + j]) / z;
                    }
                }
                h.fok[r] = (i + 1 < nrows) ? 1 : 0;
            }
        }
    };
    __nv_bfloat16* dF = dalloc<__nv_bfloat16>((size_t) B * (L + 1) * H);
    __nv_bfloat16* dE16 = dalloc<__nv_bfloat16>((size_t) N * H);
    int* dTgt = dalloc<int>((size_t) N);
    int* dPos = dalloc<int>((size_t) N);
    uint8_t* dFok = dalloc<uint8_t>((size_t) N);
    int* dSid = SK > 0 ? dalloc<int>((size_t) N * SK) : nullptr;
    float* dSp = SK > 0 ? dalloc<float>((size_t) N * SK) : nullptr;
    int* d_agree = dalloc<int>(1);
    float* Fin = dalloc<float>((size_t) N * H);    // the rows (inputs)
    float* Tf = dalloc<float>((size_t) N * H);     // the next rows (targets)
    float* Ein = dalloc<float>((size_t) N * H);
    // per step s: the activations the backward reads
    struct Acts {
        float *cat, *inv_e, *inv_h, *x0, *a, *inv_a, *q, *k, *v, *inv_q, *inv_k, *qr, *kr, *S, *o, *x1, *b, *inv_b, *gg, *uu, *hh, *x2,
            *out, *inv_o, *ex, *pe;
    };
    std::vector<Acts> A((size_t) SMAX);
    for (int s = 0; s < SMAX; ++s) {
        Acts& x = A[(size_t) s];
        x.cat = dalloc<float>((size_t) N * 2 * H);
        x.inv_e = dalloc<float>((size_t) N);
        x.inv_h = dalloc<float>((size_t) N);
        x.x0 = dalloc<float>((size_t) N * H);
        x.a = dalloc<float>((size_t) N * H);
        x.inv_a = dalloc<float>((size_t) N);
        x.q = dalloc<float>((size_t) N * AQ);
        x.k = dalloc<float>((size_t) N * KV);
        x.v = dalloc<float>((size_t) N * KV);
        x.inv_q = dalloc<float>((size_t) N * NH);
        x.inv_k = dalloc<float>((size_t) N * NKV);
        x.qr = dalloc<float>((size_t) N * AQ);
        x.kr = dalloc<float>((size_t) N * KV);
        x.S = dalloc<float>((size_t) B * NH * L * L);
        x.o = dalloc<float>((size_t) N * AQ);
        x.x1 = dalloc<float>((size_t) N * H);
        x.b = dalloc<float>((size_t) N * H);
        x.inv_b = dalloc<float>((size_t) N);
        x.gg = dalloc<float>((size_t) N * NFF);
        x.uu = dalloc<float>((size_t) N * NFF);
        x.hh = dalloc<float>((size_t) N * NFF);
        x.x2 = dalloc<float>((size_t) N * H);
        x.out = dalloc<float>((size_t) N * H);
        x.inv_o = dalloc<float>((size_t) N);
        x.ex = s > 0 ? dalloc<float>((size_t) B * NH * L * s) : nullptr;
        x.pe = s > 0 ? dalloc<float>((size_t) B * NH * L * s) : nullptr;
        if (a.eval.empty()) break;   // training runs the first step alone
    }
    // gradients (one step's)
    float* dOut = dalloc<float>((size_t) N * H);
    float* dX2 = dalloc<float>((size_t) N * H);
    float* dH = dalloc<float>((size_t) N * NFF);
    float* dGg = dalloc<float>((size_t) N * NFF);
    float* dUu = dalloc<float>((size_t) N * NFF);
    float* dB = dalloc<float>((size_t) N * H);
    float* dO = dalloc<float>((size_t) N * AQ);
    float* dQr = dalloc<float>((size_t) N * AQ);
    float* dKr = dalloc<float>((size_t) N * KV);
    float* dV = dalloc<float>((size_t) N * KV);
    float* dQ = dalloc<float>((size_t) N * AQ);
    float* dK = dalloc<float>((size_t) N * KV);
    float* dA = dalloc<float>((size_t) N * H);
    float* dX0 = dalloc<float>((size_t) N * H);
    float* dS = dalloc<float>((size_t) B * NH * L * L);
    const int RS = 256;   // rows of logits at a time
    float* logits = dalloc<float>((size_t) RS * V);
    __nv_bfloat16* dlog = dalloc<__nv_bfloat16>((size_t) RS * V);
    __nv_bfloat16* out16 = dalloc<__nv_bfloat16>((size_t) N * H);
    float* dOut_part = dalloc<float>((size_t) RS * H);
    float* d_loss = dalloc<float>(2);
    int* d_right = dalloc<int>(1);
    int* d_pick = dalloc<int>((size_t) N);
    float* d_prob = dalloc<float>((size_t) N);
    float* d_norm = dalloc<float>(1);
    // the attention's pointer arrays: (chunk, head) -> its Q / S / O rows, (chunk, kv head) blocks per head offset r
    std::vector<const float*> hq, hk, hv;
    std::vector<float*> hs;
    std::vector<float*> hso, hdq, hdk, hdv, hds, hdo;
    const auto ptrs = [&](const Acts& x, int r_off, std::vector<const float*>& Q, std::vector<const float*>& K, std::vector<const float*>& Vv,
                          std::vector<float*>& S_, std::vector<float*>& O, bool per_group) {
        Q.clear(); K.clear(); Vv.clear(); S_.clear(); O.clear();
        for (int c = 0; c < B; ++c)
            for (int h = 0; h < NH; ++h) {
                if (per_group && h % G != r_off) continue;
                const int gk = h / G;
                Q.push_back(x.qr + (size_t) c * L * AQ + (size_t) h * HD);
                K.push_back(x.kr + (size_t) c * L * KV + (size_t) gk * HD);
                Vv.push_back(x.v + (size_t) c * L * KV + (size_t) gk * HD);
                S_.push_back(x.S + ((size_t) c * NH + h) * L * L);
                O.push_back(x.o + (size_t) c * L * AQ + (size_t) h * HD);
            }
    };
    const auto upload = [&](const void* h, size_t bytes) {
        void* d = nullptr;
        CK(cudaMalloc(&d, bytes));
        CK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice));
        return d;
    };
    // all heads (forward) for each step; per head offset (backward, so the GQA blocks' sums do not race)
    struct PtrSet {
        const float** q;
        const float** k;
        const float** v;
        float** s;
        float** o;
        int n;
    };
    std::vector<PtrSet> fwd_ptr((size_t) SMAX);
    for (int s = 0; s < SMAX && A[(size_t) s].x0; ++s) {
        ptrs(A[(size_t) s], 0, hq, hk, hv, hs, hso, false);
        fwd_ptr[(size_t) s] = {(const float**) upload(hq.data(), hq.size() * 8), (const float**) upload(hk.data(), hk.size() * 8),
                               (const float**) upload(hv.data(), hv.size() * 8), (float**) upload(hs.data(), hs.size() * 8),
                               (float**) upload(hso.data(), hso.size() * 8), (int) hq.size()};
    }
    struct BwdSet {
        const float** q;
        const float** k;
        const float** v;
        const float** p;
        float** ds;
        float** dq;
        float** dk;
        float** dv;
        const float** dO;
        float** dP;
        int n;
    };
    std::vector<BwdSet> bwd_ptr((size_t) G);
    for (int r = 0; r < G; ++r) {
        std::vector<const float*> Q, K, Vv, Pp, DOo;
        std::vector<float*> DS, DQ, DK, DV;
        for (int c = 0; c < B; ++c)
            for (int h = r; h < NH; h += G) {
                const int gk = h / G;
                Q.push_back(A[0].qr + (size_t) c * L * AQ + (size_t) h * HD);
                K.push_back(A[0].kr + (size_t) c * L * KV + (size_t) gk * HD);
                Vv.push_back(A[0].v + (size_t) c * L * KV + (size_t) gk * HD);
                Pp.push_back(A[0].S + ((size_t) c * NH + h) * L * L);
                DS.push_back(dS + ((size_t) c * NH + h) * L * L);
                DQ.push_back(dQr + (size_t) c * L * AQ + (size_t) h * HD);
                DK.push_back(dKr + (size_t) c * L * KV + (size_t) gk * HD);
                DV.push_back(dV + (size_t) c * L * KV + (size_t) gk * HD);
                DOo.push_back(dO + (size_t) c * L * AQ + (size_t) h * HD);
            }
        bwd_ptr[(size_t) r] = {(const float**) upload(Q.data(), Q.size() * 8), (const float**) upload(K.data(), K.size() * 8),
                               (const float**) upload(Vv.data(), Vv.size() * 8), (const float**) upload(Pp.data(), Pp.size() * 8),
                               (float**) upload(DS.data(), DS.size() * 8), (float**) upload(DQ.data(), DQ.size() * 8),
                               (float**) upload(DK.data(), DK.size() * 8), (float**) upload(DV.data(), DV.size() * 8),
                               (const float**) upload(DOo.data(), DOo.size() * 8), (float**) upload(DS.data(), DS.size() * 8),
                               (int) Q.size()};
    }
    const float scale = 1.0f / std::sqrt((float) HD);
    const auto warps = [](int rows) { return dim3((unsigned) ((rows + 7) / 8)); };

    // ---- one step's forward: hid rows (for step 0 the model's rows; later steps the step before's out, shifted)
    const auto forward = [&](int s, const float* hid) {
        Acts& x = A[(size_t) s];
        k_rms_fwd<<<warps(N), 256, 0, st>>>(Ein, H, W(iNe), x.cat, 2 * H, x.inv_e, N, H, eps);
        k_rms_fwd<<<warps(N), 256, 0, st>>>(hid, H, W(iNh), x.cat + H, 2 * H, x.inv_h, N, H, eps);
        mm(false, true, N, H, 2 * H, x.cat, 2 * H, W(iFc), 2 * H, x.x0, H);
        k_rms_fwd<<<warps(N), 256, 0, st>>>(x.x0, H, W(iAn), x.a, H, x.inv_a, N, H, eps);
        mm(false, true, N, AQ, H, x.a, H, W(iWq), H, x.q, AQ);
        mm(false, true, N, KV, H, x.a, H, W(iWk), H, x.k, KV);
        mm(false, true, N, KV, H, x.a, H, W(iWv), H, x.v, KV);
        k_rms_fwd<<<warps(N * NH), 256, 0, st>>>(x.q, HD, W(iQn), x.qr, HD, x.inv_q, N * NH, HD, eps);
        k_rms_fwd<<<warps(N * NKV), 256, 0, st>>>(x.k, HD, W(iKn), x.kr, HD, x.inv_k, N * NKV, HD, eps);
        k_rope<<<grid_for((int64_t) N * NH * HD / 2), 256, 0, st>>>(x.qr, N, NH, HD, dPos, theta, 0);
        k_rope<<<grid_for((int64_t) N * NKV * HD / 2), 256, 0, st>>>(x.kr, N, NKV, HD, dPos, theta, 0);
        if (s == 0) {
            const PtrSet& p = fwd_ptr[0];
            mmb(false, true, L, L, HD, p.q, AQ, p.k, KV, p.s, L, p.n, 0.0f, 1.0f);
            k_softmax_causal<<<(unsigned) ((int64_t) B * NH * L), 256, 0, st>>>(x.S, L, scale);
            mmb(false, false, L, HD, L, (const float* const*) p.s, L, p.v, KV, p.o, AQ, p.n, 0.0f, 1.0f);
        } else {
            // the true keys of step 0 (up to i - s), the chain's own keys of steps 1..s at i - s + r
            const PtrSet& p = fwd_ptr[(size_t) s];
            std::vector<const float*> kq, kk, kv;
            for (int c = 0; c < B; ++c)
                for (int h = 0; h < NH; ++h) {
                    kq.push_back(x.qr + (size_t) c * L * AQ + (size_t) h * HD);
                    kk.push_back(A[0].kr + (size_t) c * L * KV + (size_t) (h / G) * HD);
                    kv.push_back(A[0].v + (size_t) c * L * KV + (size_t) (h / G) * HD);
                }
            static std::vector<void*> tmp_ptrs;
            const float** dkk = (const float**) upload(kk.data(), kk.size() * 8);
            const float** dkv = (const float**) upload(kv.data(), kv.size() * 8);
            tmp_ptrs.push_back((void*) dkk);
            tmp_ptrs.push_back((void*) dkv);
            mmb(false, true, L, L, HD, p.q, AQ, dkk, KV, p.s, L, p.n, 0.0f, 1.0f);
            // the chain's keys: steps r = 1..s (index r of Ks / Vs; the engine's chain step r + 1)
            std::vector<const float*> ks((size_t) s + 2, nullptr), vs((size_t) s + 2, nullptr);
            for (int r = 1; r <= s; ++r) {
                ks[(size_t) r + 1] = A[(size_t) r].kr;
                vs[(size_t) r + 1] = A[(size_t) r].v;
            }
            const float** dks = (const float**) upload(ks.data(), ks.size() * 8);
            const float** dvs = (const float**) upload(vs.data(), vs.size() * 8);
            tmp_ptrs.push_back((void*) dks);
            tmp_ptrs.push_back((void*) dvs);
            const int sc = s + 1;   // the chain step's number (step 0 = the engine's first)
            k_chain_dots<<<grid_for((int64_t) B * NH * L * s), 256, 0, st>>>(x.qr, dks, sc, B, L, NH, NKV, HD, x.ex);
            k_softmax_chain<<<(unsigned) ((int64_t) B * NH * L), 256, 0, st>>>(x.S, x.ex, x.pe, L, sc, s, scale);
            mmb(false, false, L, HD, L, (const float* const*) p.s, L, dkv, KV, p.o, AQ, p.n, 0.0f, 1.0f);
            k_chain_vals<<<grid_for((int64_t) N * AQ), 256, 0, st>>>(x.o, x.pe, dvs, sc, B, L, NH, NKV, HD);
            CK(cudaStreamSynchronize(st));
            for (void* q : tmp_ptrs) CK(cudaFree(q));
            tmp_ptrs.clear();
        }
        CK(cudaMemcpyAsync(x.x1, x.x0, (size_t) N * H * 4, cudaMemcpyDeviceToDevice, st));
        mm(false, true, N, H, AQ, x.o, AQ, W(iWo), AQ, x.x1, H, 1.0f);
        k_rms_fwd<<<warps(N), 256, 0, st>>>(x.x1, H, W(iFn), x.b, H, x.inv_b, N, H, eps);
        mm(false, true, N, NFF, H, x.b, H, W(iWg), H, x.gg, NFF);
        mm(false, true, N, NFF, H, x.b, H, W(iWu), H, x.uu, NFF);
        k_swiglu_fwd<<<grid_for((int64_t) N * NFF), 256, 0, st>>>(x.gg, x.uu, x.hh, (int64_t) N * NFF);
        CK(cudaMemcpyAsync(x.x2, x.x1, (size_t) N * H * 4, cudaMemcpyDeviceToDevice, st));
        mm(false, true, N, H, NFF, x.hh, NFF, W(iWd), NFF, x.x2, H, 1.0f);
        k_rms_fwd<<<warps(N), 256, 0, st>>>(x.x2, H, W(iNo), x.out, H, x.inv_o, N, H, eps);
    };
    // the head over all rows: loss, right, picks and chances; with grad, dOut = dlogits head (scaled by gscale)
    const auto head_loss = [&](const Acts& x, bool grad, float gscale) {
        k_to_bf16<<<grid_for((int64_t) N * H), 256, 0, st>>>(x.out, out16, (int64_t) N * H);
        for (int r0 = 0; r0 < N; r0 += RS) {
            const int rows = std::min(RS, N - r0);
            mm16(false, true, rows, (int) V, H, out16 + (size_t) r0 * H, H, head, H, logits, (int) V);
            k_ce<<<rows, 1024, 0, st>>>(logits, (int) V, dTgt + r0, gscale, grad ? dlog : nullptr, d_loss, d_right, d_pick + r0, d_prob + r0,
                                        SK > 0 ? dSid + (size_t) r0 * SK : nullptr, SK > 0 ? dSp + (size_t) r0 * SK : nullptr, SK, d_agree);
            if (grad) {
                mm16(false, false, rows, H, (int) V, dlog, (int) V, head, H, dOut_part, H);
                CK(cudaMemcpyAsync(dOut + (size_t) r0 * H, dOut_part, (size_t) rows * H * 4, cudaMemcpyDeviceToDevice, st));
            }
        }
    };
    // the backward of step 0 from dOut (dOut is consumed)
    const auto backward = [&]() {
        Acts& x = A[0];
        k_rms_bwd<<<warps(N), 256, 0, st>>>(x.x2, H, W(iNo), x.inv_o, dOut, H, dX2, H, Gd(iNo), N, H, 0);
        // ffn
        mm(false, false, N, NFF, H, dX2, H, W(iWd), NFF, dH, NFF);
        if (P[iWd].train) mm(true, false, H, NFF, N, dX2, H, x.hh, NFF, Gd(iWd), NFF, 1.0f);
        k_swiglu_bwd<<<grid_for((int64_t) N * NFF), 256, 0, st>>>(x.gg, x.uu, dH, dGg, dUu, (int64_t) N * NFF);
        mm(false, false, N, H, NFF, dGg, NFF, W(iWg), H, dB, H);
        mm(false, false, N, H, NFF, dUu, NFF, W(iWu), H, dB, H, 1.0f);
        if (P[iWg].train) {
            mm(true, false, NFF, H, N, dGg, NFF, x.b, H, Gd(iWg), H, 1.0f);
            mm(true, false, NFF, H, N, dUu, NFF, x.b, H, Gd(iWu), H, 1.0f);
        }
        // dX1 = dX2 + ffn_norm backward (accumulated into dX2)
        k_rms_bwd<<<warps(N), 256, 0, st>>>(x.x1, H, W(iFn), x.inv_b, dB, H, dX2, H, Gd(iFn), N, H, 1);
        float* dX1 = dX2;
        // attention output
        mm(false, false, N, AQ, H, dX1, H, W(iWo), AQ, dO, AQ);
        mm(true, false, H, AQ, N, dX1, H, x.o, AQ, Gd(iWo), AQ, 1.0f);
        CK(cudaMemsetAsync(dKr, 0, (size_t) N * KV * 4, st));
        CK(cudaMemsetAsync(dV, 0, (size_t) N * KV * 4, st));
        for (int r = 0; r < G; ++r) {
            const BwdSet& p = bwd_ptr[(size_t) r];
            // dP = dO V^T; dV += P^T dO
            mmb(false, true, L, L, HD, p.dO, AQ, p.v, KV, p.dP, L, p.n, 0.0f, 1.0f);
            mmb(true, false, L, HD, L, p.p, L, p.dO, AQ, p.dv, KV, p.n, 1.0f, 1.0f);
        }
        k_softmax_bwd<<<(unsigned) ((int64_t) B * NH * L), 256, 0, st>>>(x.S, dS, L);
        for (int r = 0; r < G; ++r) {
            const BwdSet& p = bwd_ptr[(size_t) r];
            // dQ = scale dS K; dK += scale dS^T Q
            mmb(false, false, L, HD, L, (const float* const*) p.ds, L, p.k, KV, p.dq, AQ, p.n, 0.0f, scale);
            mmb(true, false, L, HD, L, (const float* const*) p.ds, L, p.q, AQ, p.dk, KV, p.n, 1.0f, scale);
        }
        k_rope<<<grid_for((int64_t) N * NH * HD / 2), 256, 0, st>>>(dQr, N, NH, HD, dPos, theta, 1);
        k_rope<<<grid_for((int64_t) N * NKV * HD / 2), 256, 0, st>>>(dKr, N, NKV, HD, dPos, theta, 1);
        k_rms_bwd<<<warps(N * NH), 256, 0, st>>>(x.q, HD, W(iQn), x.inv_q, dQr, HD, dQ, HD, Gd(iQn), N * NH, HD, 0);
        k_rms_bwd<<<warps(N * NKV), 256, 0, st>>>(x.k, HD, W(iKn), x.inv_k, dKr, HD, dK, HD, Gd(iKn), N * NKV, HD, 0);
        mm(false, false, N, H, AQ, dQ, AQ, W(iWq), H, dA, H);
        mm(false, false, N, H, KV, dK, KV, W(iWk), H, dA, H, 1.0f);
        mm(false, false, N, H, KV, dV, KV, W(iWv), H, dA, H, 1.0f);
        mm(true, false, AQ, H, N, dQ, AQ, x.a, H, Gd(iWq), H, 1.0f);
        mm(true, false, KV, H, N, dK, KV, x.a, H, Gd(iWk), H, 1.0f);
        mm(true, false, KV, H, N, dV, KV, x.a, H, Gd(iWv), H, 1.0f);
        // dX0 = dX1 + attn_norm backward
        CK(cudaMemcpyAsync(dX0, dX1, (size_t) N * H * 4, cudaMemcpyDeviceToDevice, st));
        k_rms_bwd<<<warps(N), 256, 0, st>>>(x.x0, H, W(iAn), x.inv_a, dA, H, dX0, H, Gd(iAn), N, H, 1);
        // fc and the input norms (their inputs are data: no dX)
        mm(true, false, H, 2 * H, N, dX0, H, x.cat, 2 * H, Gd(iFc), 2 * H, 1.0f);
        float* dCat = dGg;   // [N][2H] fits in N x NFF (NFF >= 2H)
        mm(false, false, N, 2 * H, H, dX0, H, W(iFc), 2 * H, dCat, 2 * H);
        k_rms_bwd<<<warps(N), 256, 0, st>>>(Ein, H, W(iNe), x.inv_e, dCat, 2 * H, nullptr, 0, Gd(iNe), N, H, 0);
        k_rms_bwd<<<warps(N), 256, 0, st>>>(Fin, H, W(iNh), x.inv_h, dCat + H, 2 * H, nullptr, 0, Gd(iNh), N, H, 0);
    };
    if (NFF < 2 * H) die("the ffn is narrower than 2 x width (the fc gradient's scratch)");

    // ---- the reader: the next batch's host buffers while the card runs this one
    const auto load_batch = [&](Host& h, uint32_t seed) {
        CK(cudaMemcpyAsync(dF, h.F.data(), h.F.size() * 2, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(dE16, h.E.data(), h.E.size() * 2, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(dTgt, h.tgt.data(), h.tgt.size() * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(dPos, h.pos.data(), h.pos.size() * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(dFok, h.fok.data(), h.fok.size(), cudaMemcpyHostToDevice, st));
        if (SK > 0) {
            CK(cudaMemcpyAsync(dSid, h.sid.data(), h.sid.size() * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(dSp, h.sp.data(), h.sp.size() * 4, cudaMemcpyHostToDevice, st));
        }
        k_prep<<<grid_for((int64_t) N * H), 256, 0, st>>>(dF, B, L, H, seed ? a.noise : 0.0f, seed, Fin, Tf);
        k_bf16_rows<<<grid_for((int64_t) N * H), 256, 0, st>>>(dE16, Ein, (int64_t) N * H);
        CK(cudaStreamSynchronize(st));
    };
    // the noise is relative to the rows' size: their mean RMS over a first batch
    if (a.noise > 0.0f && a.eval.empty() && !train_chunks.empty()) {
        Host h;
        fill_host(h, train_chunks, 0, B);
        double ss = 0.0;
        int64_t n = 0;
        for (size_t i = 0; i < h.F.size(); ++i)
            if (h.F[i]) { const float v = bf2f(h.F[i]); ss += v * v; ++n; }
        const float rms = (float) std::sqrt(ss / std::max<int64_t>(1, n));
        std::printf("rows' RMS %.3f: noise +-%.3f\n", rms, a.noise * rms);
        a.noise *= rms;
    }

    // ---- the check: S chained steps on the held-out chunks
    const auto check = [&](int max_chunks, bool chain, std::FILE* dout) {
        const int S = chain ? SMAX : 1;
        std::vector<double> right((size_t) S, 0.0), cnt((size_t) S, 0.0);
        double loss = 0.0, floss = 0.0, n_tok = 0.0, n_feat = 0.0;
        double chain_tok = 0.0, anchors = 0.0, agree = 0.0;
        const size_t lim = std::min<size_t>(test_chunks.size(), (size_t) max_chunks);
        Host h;
        std::vector<std::vector<int>> pick((size_t) S, std::vector<int>((size_t) N));
        std::vector<std::vector<float>> prob((size_t) S, std::vector<float>((size_t) N));
        for (size_t at = 0; at < lim; at += (size_t) B) {
            fill_host(h, test_chunks, at, B);
            load_batch(h, 0);
            for (int s = 0; s < S; ++s) {
                const float* hid = Fin;
                if (s > 0) {   // the step before's out, a row later
                    k_shift_rows<<<grid_for((int64_t) N * H), 256, 0, st>>>(A[(size_t) s - 1].out, dX2, B, L, H);
                    hid = dX2;
                }
                forward(s, hid);
                CK(cudaMemsetAsync(d_loss, 0, 8, st));
                CK(cudaMemsetAsync(d_right, 0, 4, st));
                CK(cudaMemsetAsync(d_agree, 0, 4, st));
                head_loss(A[(size_t) s], false, 1.0f);
                if (s == 0) k_feat<<<warps(N), 256, 0, st>>>(A[0].out, Tf, dFok, N, H, 1.0f, 1.0f, nullptr, d_loss + 1);
                float hl[2];
                int ha = 0;
                CK(cudaMemcpyAsync(hl, d_loss, 8, cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(&ha, d_agree, 4, cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(pick[(size_t) s].data(), d_pick, (size_t) N * 4, cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(prob[(size_t) s].data(), d_prob, (size_t) N * 4, cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                if (s == 0) { loss += hl[0]; floss += hl[1]; agree += ha; }
            }
            for (size_t c = 0; c < h.ch.size(); ++c) {
                const Chunk& k = h.ch[c];
                const Item& it = items[(size_t) k.item];
                for (int i = 0; i < k.len; ++i) {
                    const size_t r = c * L + i;
                    if (h.tgt[r] < 0) continue;
                    n_tok += 1;
                    if (h.fok[r]) n_feat += 1;
                    // step s at row i belongs to the chain anchored at i - s
                    for (int s = 0; s < S; ++s) {
                        const int ai = i - s;
                        if (ai < 0) continue;
                        bool before = true;   // the chain's steps before were right
                        for (int u = 0; u < s; ++u)
                            if (pick[(size_t) u][c * L + ai + u] != h.tgt[c * L + ai + u]) { before = false; break; }
                        if (!before) continue;
                        cnt[(size_t) s] += 1;
                        if (pick[(size_t) s][r] == h.tgt[r]) right[(size_t) s] += 1;
                    }
                    // the chain anchored here: its kept drafts
                    int kept = 0;
                    while (kept < S && i + kept < k.len && h.tgt[c * L + i + kept] >= 0 &&
                           pick[(size_t) kept][c * L + i + kept] == h.tgt[c * L + i + kept])
                        ++kept;
                    chain_tok += kept;
                    anchors += 1;
                    if (dout) {
                        std::fprintf(dout, "%d %d", k.item, k.p0 + i + 1);
                        for (int s = 0; s < S; ++s) {
                            const bool has = i + s < k.len;
                            std::fprintf(dout, " %d:%.4f", has ? pick[(size_t) s][c * L + i + s] : -1, has ? prob[(size_t) s][c * L + i + s] : 0.0f);
                        }
                        std::fputc('\n', dout);
                    }
                    (void) it;
                }
            }
        }
        std::printf("  held out (%zu chunks): loss %.3f, feature loss %.4f, first step is the model's likeliest %.3f; right by step "
                    "(when the steps before were):", lim, loss / std::max(1.0, n_tok), floss / std::max(1.0, n_feat), agree / std::max(1.0, n_tok));
        for (int s = 0; s < S; ++s) std::printf(" %.3f", right[(size_t) s] / std::max(1.0, cnt[(size_t) s]));
        std::printf("; kept per chain %.3f\n", chain_tok / std::max(1.0, anchors));
    };

    if (!a.eval.empty()) {
        std::FILE* dout = a.drafts_out.empty() ? nullptr : std::fopen(a.drafts_out.c_str(), "w");
        if (!a.drafts_out.empty() && !dout) die("cannot write " + a.drafts_out);
        check(1 << 30, true, dout);
        if (dout) std::fclose(dout);
        std::printf("done [%.0f s]\n", secs());
        return 0;
    }

    // ---- training
    const int64_t per_epoch = (int64_t) ((train_chunks.size() + B - 1) / B);
    const int64_t total_steps = a.max_steps > 0 ? std::min<int64_t>(a.max_steps, per_epoch * a.epochs) : per_epoch * a.epochs;
    std::printf("training: %d epochs of %lld steps (%d chunks of %d), lr %.1e, wd %.2f, feature weight %.2f [%.0f s]\n", a.epochs,
                (long long) per_epoch, B, L, a.lr, a.wd, a.reg, secs());
    check(a.eval_chunks, false, nullptr);
    std::mt19937 rng(99);
    int64_t step = 0;
    Host hb[2];
    std::mutex mu;
    std::condition_variable cv;
    for (int ep = 0; ep < a.epochs && step < total_steps; ++ep) {
        std::shuffle(train_chunks.begin(), train_chunks.end(), rng);
        // the reader fills one slot while the card runs the batch of the other (a slot is full until its rows are on the card)
        bool full[2] = {false, false}, stop = false;
        std::thread reader([&]() {
            for (int64_t b = 0; b < per_epoch; ++b) {
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&]() { return stop || !full[b % 2]; });
                    if (stop) return;
                }
                fill_host(hb[b % 2], train_chunks, (size_t) b * B, B);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    full[b % 2] = true;
                }
                cv.notify_all();
            }
        });
        double tl = 0.0, tf = 0.0, tfn = 0.0, tr = 0.0, tn = 0.0;
        int64_t nb = 0;
        for (int64_t b = 0; b < per_epoch && step < total_steps; ++b) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() { return full[b % 2]; });
            }
            Host& h = hb[b % 2];
            load_batch(h, (uint32_t) (step * 2654435761u + 17));
            int n_t = 0, n_f = 0;
            for (size_t i = 0; i < h.tgt.size(); ++i) { n_t += h.tgt[i] >= 0; n_f += h.fok[i]; }
            {
                std::lock_guard<std::mutex> lk(mu);
                full[b % 2] = false;   // its rows are on the card
            }
            cv.notify_all();
            for (const Param& p : P)
                if (p.train) CK(cudaMemsetAsync(p.g, 0, (size_t) p.n() * 4, st));
            forward(0, Fin);
            CK(cudaMemsetAsync(d_loss, 0, 8, st));
            CK(cudaMemsetAsync(d_right, 0, 4, st));
            CK(cudaMemsetAsync(d_agree, 0, 4, st));
            head_loss(A[0], true, 1.0f / std::max(1, n_t));
            k_feat<<<warps(N), 256, 0, st>>>(A[0].out, Tf, dFok, N, H, a.reg, 1.0f / std::max(1, n_f), dOut, d_loss + 1);
            backward();
            CK(cudaMemsetAsync(d_norm, 0, 4, st));
            for (const Param& p : P)
                if (p.train) k_sumsq<<<grid_for(p.n()), 256, 0, st>>>(p.g, p.n(), d_norm);
            float sq = 0.0f, hl[2];
            int hr = 0;
            CK(cudaMemcpyAsync(&sq, d_norm, 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(hl, d_loss, 8, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(&hr, d_right, 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (!std::isfinite(sq)) die("the gradient is not finite at step " + std::to_string(step));
            const float norm = std::sqrt(sq), gscale = norm > 1.0f ? 1.0f / norm : 1.0f;
            const double t = (double) step / (double) std::max<int64_t>(1, total_steps - 1), warm = 0.03;
            const double lr = t < warm ? a.lr * t / warm : a.lr * (0.05 + 0.95 * 0.5 * (1.0 + std::cos(kPi * (t - warm) / (1.0 - warm))));
            ++step;
            const float bc1 = 1.0f - std::pow(0.9f, (float) step), bc2 = 1.0f - std::pow(0.999f, (float) step);
            for (const Param& p : P)
                if (p.train) k_adamw<<<grid_for(p.n()), 256, 0, st>>>(p.w, p.g, p.m, p.v, p.n(), (float) lr, p.decay ? a.wd : 0.0f, gscale, bc1, bc2);
            tl += hl[0];
            tf += hl[1];
            tfn += n_f;
            tr += hr;
            tn += n_t;
            ++nb;
            if (step % 200 == 0)
                std::printf("  step %lld: loss %.3f, feature %.4f, right %.3f, |g| %.2f, lr %.1e [%.0f s]\n", (long long) step, tl / tn,
                            tf / std::max(1.0, tfn), tr / tn, norm, lr, secs());
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        reader.join();
        std::printf("epoch %d: loss %.3f, right %.3f [%.0f s]\n", ep + 1, tl / std::max(1.0, tn), tr / std::max(1.0, tn), secs());
        check(a.eval_chunks, false, nullptr);
        std::vector<std::pair<std::string, std::string>> kvs = {{"general.architecture", "mtp-drafter"}, {"mtp.base", arch}};
        std::vector<std::pair<std::string, uint32_t>> kvu = {{"mtp.embedding_length", (uint32_t) H}, {"mtp.head_count", (uint32_t) NH},
                                                             {"mtp.head_count_kv", (uint32_t) NKV}, {"mtp.key_length", (uint32_t) HD},
                                                             {"mtp.feed_forward_length", (uint32_t) NFF}};
        std::vector<std::pair<std::string, float>> kvf = {{"mtp.rms_epsilon", eps}, {"mtp.rope_freq_base", theta}};
        write_gguf(a.out, P, kvs, kvu, kvf);
        std::printf("wrote %s [%.0f s]\n", a.out.c_str(), secs());
    }
    std::fclose(dump);
    return 0;
}
