// src/spec/ptr_train.cu - the pointer drafter: the GRU drafter of gru_train.cu with attention as an RNN decoder has it
// (Luong) over the context's tokens and a copy head (pointer-generator). Each draft step's state queries a memory of the
// context's positions - a position's key from the embeddings of its token and the one before, its value from the token
// after it - and the step's draft is either the head's pick (the model's own head rows of the draft vocabulary) or a
// copy of a token that followed a matching place in the context, mixed by a learned gate. The copy reaches tokens the
// draft vocabulary lacks and the words of the conversation at hand (names, identifiers, a topic never trained on).
//
//   ptr_train --dump hidden.bin --index hidden_index.bin --gguf MODEL.gguf [--test-dump D --test-index I]
//             [--attn 128] [--emb 256] [--kind prose|code|think] [--vocab 8192] [--rank 512] [--steps 8] [--epochs 8]
//             [--batch 512] [--lr 2e-3] [--dropout 0.3] [--wd 0.1]
//
//   ptr_train --gen gen.bin --gguf MODEL.gguf --test-dump D --test-index I [--top 10] [...]
//
// --gen: what an engine run with BASALT_DUMP_GEN wrote (src/dense/session.cpp): the rows of the tokens the model itself
// wrote and their likeliest tokens. --top N teaches each step the model's N likeliest tokens (their probabilities, made
// to sum to 1: distillation); --top 1 its likeliest token; --top 0 the token it wrote (a sampled run's pick).
// --mem states: the memory is the model's own rows of the context (each position's row with its token's embedding as
// the key, with the next token's as the value), not the tokens alone: every draft step sees all the model's states
// before it. Needs --test-gen (a GEN1 file of the test answers, e.g. greedy answers recorded by the engine); with --dump
// every row of the training answers is loaded (--min-kind 0.9 keeps the answers mostly of --kind, to bound them).
// --attn 0 is the plain GRU drafter on the same data in the same batches (the baseline). --test-dump / --test-index:
// the drafting loop is checked on those answers (all of them; e.g. answers the engine wrote) instead of the index's
// held-out ones. The embeddings of the memory are the model's, through a fixed random projection to --emb values and
// unit RMS (the runtime makes the same table from the same seed). --out FILE writes the drafter as gru_train does (a
// .bgru the engine's draft-gru reads); only without attention (--attn 0) for now: the runtime has no attention yet.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/spec/gru_drafter.hpp"
#include "basalt/spec/text_state.hpp"
#include "basalt/kernels/dequant_bf16.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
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

int seek(std::FILE* f, uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, (int64_t) off, SEEK_SET);
#else
    return fseeko(f, (off_t) off, SEEK_SET);
#endif
}

[[noreturn]] void die(const std::string& m) {
    std::fprintf(stderr, "ptr_train: %s\n", m.c_str());
    std::exit(1);
}

// ---------------------------------------------------------------- kernels

constexpr uint32_t kSaltX = 1, kSaltPh = 2, kSaltE = 3, kSaltO = 4;

__device__ __forceinline__ uint32_t mix(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t x = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u ^ c * 0xC2B2AE3Du;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}
// dropout: 0 or 1 / (1 - p), the same for the same (seed, salt, index) in the forward and the backward pass
__device__ __forceinline__ float keep(uint32_t seed, uint32_t salt, uint64_t i, float p) {
    if (p <= 0.0f) return 1.0f;
    const float u = (float) (mix(seed, salt, (uint32_t) i ^ (uint32_t) (i >> 32) * 0x2545F491u) >> 8) * (1.0f / 16777216.0f);
    return u < p ? 0.0f : 1.0f / (1.0f - p);
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

#define LOOP(i, n) for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < (int64_t) (n); i += (int64_t) gridDim.x * blockDim.x)

__global__ void k_rows_in(const __nv_bfloat16* __restrict__ X, const int* __restrict__ idx, int B, int H, float p, uint32_t seed,
                          float* __restrict__ out) {
    LOOP(i, (int64_t) B * H) {
        const int b = (int) (i / H), h = (int) (i % H);
        out[i] = __bfloat162float(X[(int64_t) idx[b] * H + h]) * keep(seed, kSaltX, (uint64_t) i, p);
    }
}
__global__ void k_start(const float* __restrict__ Y, const float* __restrict__ b_in, int B, int R, float p, uint32_t seed,
                        float* __restrict__ PH, float* __restrict__ G0) {
    LOOP(i, (int64_t) B * 2 * R) {
        const int b = (int) (i / (2 * R)), j = (int) (i % (2 * R));
        const float v = Y[i] + b_in[j];
        if (j < R) PH[b * R + j] = v * keep(seed, kSaltPh, (uint64_t) b * R + j, p);
        else G0[b * R + j - R] = tanhf(v);
    }
}
__global__ void k_gather(const float* __restrict__ E, const int* __restrict__ tok, int rows, int W, float* __restrict__ out) {
    LOOP(i, (int64_t) rows * W) out[i] = E[(int64_t) tok[i / W] * W + i % W];
}
__global__ void k_bias_drop(float* __restrict__ Y, const float* __restrict__ b, int rows, int cols, float p, uint32_t seed,
                            uint32_t salt) {
    LOOP(i, (int64_t) rows * cols) Y[i] = (Y[i] + b[i % cols]) * keep(seed, salt, (uint64_t) i, p);
}
__global__ void k_build_u(const float* __restrict__ Ep, const float* __restrict__ PH, int B, int K, int R, float* __restrict__ U) {
    LOOP(i, (int64_t) K * B * 2 * R) {
        const int64_t r = i / (2 * R);
        const int j = (int) (i % (2 * R)), b = (int) (r % B);
        U[i] = j < R ? Ep[r * R + j] : PH[(int64_t) b * R + j - R];
    }
}
__global__ void k_gru_fwd(const float* __restrict__ GI, const float* __restrict__ GH, const float* __restrict__ Gp, int B, int R,
                          float* __restrict__ G, float* __restrict__ Rs, float* __restrict__ Zs, float* __restrict__ Ns,
                          float* __restrict__ GHn) {
    LOOP(i, (int64_t) B * R) {
        const int b = (int) (i / R), j = (int) (i % R);
        const float* gi = GI + (int64_t) b * 3 * R;
        const float* gh = GH + (int64_t) b * 3 * R;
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
// Oin [K*B][2R+A] = dropout([G (K*B rows), PH[b], C (K*B rows, A wide; none when A = 0)])
__global__ void k_build_oin(const float* __restrict__ Gall, const float* __restrict__ PH, const float* __restrict__ C, int B, int K,
                            int R, int A, float p, uint32_t seed, float* __restrict__ Oin) {
    const int W = 2 * R + A;
    LOOP(i, (int64_t) K * B * W) {
        const int64_t r = i / W;
        const int j = (int) (i % W), b = (int) (r % B);
        const float v = j < R ? Gall[r * R + j] : j < 2 * R ? PH[(int64_t) b * R + j - R] : C[r * A + j - 2 * R];
        Oin[i] = v * keep(seed, kSaltO, (uint64_t) i, p);
    }
}
// dOin [K*B][2R+A] through its dropout: the G part to dG, the PH part summed over the steps into dPH (set), the C part to dC
__global__ void k_split_oin(const float* __restrict__ dOin, int B, int K, int R, int A, float p, uint32_t seed, float* __restrict__ dG,
                            float* __restrict__ dPH, float* __restrict__ dC) {
    const int W = 2 * R + A;
    const int64_t nG = (int64_t) K * B * R, nC = (int64_t) K * B * A;
    LOOP(i, nG + (int64_t) B * R + nC) {
        if (i < nG) {
            const int64_t r = i / R;
            const int j = (int) (i % R);
            const int64_t at = r * W + j;
            dG[i] = dOin[at] * keep(seed, kSaltO, (uint64_t) at, p);
        } else if (i < nG + (int64_t) B * R) {
            const int64_t q = i - nG;
            const int b = (int) (q / R), j = (int) (q % R);
            float s = 0.0f;
            for (int k = 0; k < K; ++k) {
                const int64_t at = ((int64_t) k * B + b) * W + R + j;
                s += dOin[at] * keep(seed, kSaltO, (uint64_t) at, p);
            }
            dPH[q] = s;
        } else {
            const int64_t q = i - nG - (int64_t) B * R;
            const int64_t r = q / A;
            const int j = (int) (q % A);
            const int64_t at = r * W + 2 * R + j;
            dC[q] = dOin[at] * keep(seed, kSaltO, (uint64_t) at, p);
        }
    }
}
__global__ void k_gru_bwd(const float* __restrict__ dg, const float* __restrict__ Rs, const float* __restrict__ Zs,
                          const float* __restrict__ Ns, const float* __restrict__ GHn, const float* __restrict__ Gp, int B, int R,
                          float* __restrict__ dGI, float* __restrict__ dGH, float* __restrict__ dgp) {
    LOOP(i, (int64_t) B * R) {
        const int b = (int) (i / R), j = (int) (i % R);
        const float r = Rs[i], z = Zs[i], nn = Ns[i], hn = GHn[i], d = dg[i];
        const float dn = d * (1.0f - z), dz = d * (Gp[i] - nn);
        const float dan = dn * (1.0f - nn * nn);
        const float dr = dan * hn;
        const float dar = dr * r * (1.0f - r), daz = dz * z * (1.0f - z);
        float* gi = dGI + (int64_t) b * 3 * R;
        float* gh = dGH + (int64_t) b * 3 * R;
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
__global__ void k_split_u(const float* __restrict__ dU, int B, int K, int R, float p, uint32_t seed, float* __restrict__ dE,
                          float* __restrict__ dPH) {
    const int64_t nE = (int64_t) K * B * R;
    LOOP(i, nE + (int64_t) B * R) {
        if (i < nE) {
            const int64_t r = i / R;
            const int j = (int) (i % R);
            dE[i] = dU[r * 2 * R + j] * keep(seed, kSaltE, (uint64_t) i, p);
        } else {
            const int64_t q = i - nE;
            const int b = (int) (q / R), j = (int) (q % R);
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += dU[((int64_t) k * B + b) * 2 * R + R + j];
            dPH[q] += s;
        }
    }
}
__global__ void k_dstart(const float* __restrict__ dPH, const float* __restrict__ dG0, const float* __restrict__ G0, int B, int R,
                         float p, uint32_t seed, float* __restrict__ D) {
    LOOP(i, (int64_t) B * 2 * R) {
        const int b = (int) (i / (2 * R)), j = (int) (i % (2 * R));
        if (j < R) D[i] = dPH[b * R + j] * keep(seed, kSaltPh, (uint64_t) b * R + j, p);
        else {
            const float g = G0[b * R + j - R];
            D[i] = dG0[b * R + j - R] * (1.0f - g * g);
        }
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
__global__ void k_unk_grad(const float* __restrict__ dL, const float* __restrict__ O, int rows, int V1, int H, float* __restrict__ g) {
    for (int h = blockIdx.x * blockDim.x + threadIdx.x; h < H; h += gridDim.x * blockDim.x) {
        float s = 0.0f;
        for (int r = 0; r < rows; ++r) s += dL[(int64_t) r * V1 + V1 - 1] * O[(int64_t) r * H + h];
        g[h] += s;
    }
}
// rows scaled to unit RMS (the memory's embedding table)
__global__ void k_rms_rows(float* __restrict__ X, int64_t rows, int W) {
    for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
        float* x = X + r * W;
        float s = 0.0f;
        for (int j = threadIdx.x; j < W; j += blockDim.x) s += x[j] * x[j];
        __shared__ float sm[32];
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = s;
        __syncthreads();
        if (threadIdx.x == 0) {
            float t = 0.0f;
            for (int k = 0; k < (int) (blockDim.x >> 5); ++k) t += sm[k];
            sm[0] = rsqrtf(t / W + 1e-12f);
        }
        __syncthreads();
        const float sc = sm[0];
        for (int j = threadIdx.x; j < W; j += blockDim.x) x[j] *= sc;
        __syncthreads();
    }
}
// the memory's features: Xk [M][2E] = [Ered[cur], Ered[prev] (zeros before the first)], Xv [M][E] = Ered[next]
__global__ void k_mem_feats(const float* __restrict__ Ered, const int* __restrict__ cur, const int* __restrict__ prev,
                            const int* __restrict__ next, int M, int E, float* __restrict__ Xk, float* __restrict__ Xv) {
    LOOP(i, (int64_t) M * 3 * E) {
        const int64_t m = i / (3 * E);
        const int j = (int) (i % (3 * E));
        if (j < E) Xk[m * 2 * E + j] = Ered[(int64_t) cur[m] * E + j];
        else if (j < 2 * E) Xk[m * 2 * E + j] = prev[m] < 0 ? 0.0f : Ered[(int64_t) prev[m] * E + j - E];
        else Xv[m * E + j - 2 * E] = Ered[(int64_t) next[m] * E + j - 2 * E];
    }
}
// the memory's features from the model's rows: Xk [M][H+E] = [the cell's row, Ered[cur]], Xv [M][H+E] = [its row, Ered[next]]
__global__ void k_mem_states(const __nv_bfloat16* __restrict__ X, const int* __restrict__ xr, const float* __restrict__ Ered,
                             const int* __restrict__ cur, const int* __restrict__ next, int M, int H, int E, float* __restrict__ Xk,
                             float* __restrict__ Xv) {
    const int F = H + E;
    LOOP(i, (int64_t) M * F) {
        const int64_t m = i / F;
        const int j = (int) (i % F);
        if (j < H) {
            const float v = xr[m] < 0 ? 0.0f : __bfloat162float(X[(int64_t) xr[m] * H + j]);
            Xk[i] = v;
            Xv[i] = v;
        } else {
            Xk[i] = Ered[(int64_t) cur[m] * E + j - H];
            Xv[i] = Ered[(int64_t) next[m] * E + j - H];
        }
    }
}
// block-wide sum and max over 256 threads
__device__ float block_sum(float v, float* sm) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.0f;
    for (int k = 0; k < (int) (blockDim.x >> 5); ++k) t += sm[k];
    __syncthreads();
    return t;
}
__device__ void block_argmax(float& v, int& at, float* sm, int* si) {
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int a2 = __shfl_xor_sync(0xffffffffu, at, o);
        if (v2 > v || (v2 == v && a2 < at)) {
            v = v2;
            at = a2;
        }
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) {
        sm[threadIdx.x >> 5] = v;
        si[threadIdx.x >> 5] = at;
    }
    __syncthreads();
    v = sm[0];
    at = si[0];
    for (int k = 1; k < (int) (blockDim.x >> 5); ++k)
        if (sm[k] > v || (sm[k] == v && si[k] < at)) {
            v = sm[k];
            at = si[k];
        }
    __syncthreads();
}
// S [rows][M] scaled, the cells outside [lo[r % B], hi[r % B]] dropped, softmax in place (a block a row)
__global__ void k_att_softmax(float* __restrict__ S, int M, int B, const int* __restrict__ lo, const int* __restrict__ hi, float scale) {
    __shared__ float sm[32];
    __shared__ int si[32];
    const int r = blockIdx.x;
    float* s = S + (int64_t) r * M;
    const int a = lo[r % B], z = hi[r % B];
    float mx = -3.0e38f;
    int am = 0;
    for (int m = threadIdx.x; m < M; m += blockDim.x)
        if (m >= a && m <= z && s[m] * scale > mx) {
            mx = s[m] * scale;
            am = m;
        }
    block_argmax(mx, am, sm, si);
    float t = 0.0f;
    for (int m = threadIdx.x; m < M; m += blockDim.x) t += (m >= a && m <= z) ? expf(s[m] * scale - mx) : 0.0f;
    const float sum = block_sum(t, sm);
    for (int m = threadIdx.x; m < M; m += blockDim.x) s[m] = (m >= a && m <= z) ? expf(s[m] * scale - mx) / sum : 0.0f;
}
// in place: dA = P (dA - sum P dA) * scale (the scores' gradient), zero outside the row's cells
__global__ void k_att_softmax_bwd(const float* __restrict__ P, float* __restrict__ dA, int M, int B, const int* __restrict__ lo,
                                  const int* __restrict__ hi, float scale) {
    __shared__ float sm[32];
    const int r = blockIdx.x;
    const float* p = P + (int64_t) r * M;
    float* d = dA + (int64_t) r * M;
    const int a = lo[r % B], z = hi[r % B];
    float t = 0.0f;
    for (int m = threadIdx.x; m < M; m += blockDim.x) t += (m >= a && m <= z) ? p[m] * d[m] : 0.0f;
    const float dot = block_sum(t, sm);
    for (int m = threadIdx.x; m < M; m += blockDim.x) d[m] = (m >= a && m <= z) ? p[m] * (d[m] - dot) * scale : 0.0f;
}
// the gate's input: u[r] = [G_r, C_r] . wp + bp
__global__ void k_gate(const float* __restrict__ G, const float* __restrict__ C, const float* __restrict__ wp, const float* __restrict__ bp,
                       int rows, int R, int A, float* __restrict__ u) {
    __shared__ float sm[32];
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        float t = 0.0f;
        for (int j = threadIdx.x; j < R + A; j += blockDim.x) t += (j < R ? G[(int64_t) r * R + j] : C[(int64_t) r * A + j - R]) * wp[j];
        const float s = block_sum(t, sm);
        if (threadIdx.x == 0) u[r] = s + bp[0];
    }
}
// the gate back: dG[r] += du wp[:R], dC[r] += du wp[R:]
__global__ void k_gate_bwd(const float* __restrict__ du, const float* __restrict__ wp, int rows, int R, int A, float* __restrict__ dG,
                           float* __restrict__ dC) {
    LOOP(i, (int64_t) rows * (R + A)) {
        const int64_t r = i / (R + A);
        const int j = (int) (i % (R + A));
        if (j < R) dG[r * R + j] += du[r] * wp[j];
        else dC[r * A + j - R] += du[r] * wp[j];
    }
}

// The mixed draft of a row: the head's softmax P over V1 (its last entry UNK) weighted by the gate g, the attention
// weights of the cells that a token followed weighted by 1 - g. vid_of maps a token to its vocabulary entry (V: UNK).
// The pick is the head's best entry or the strongest cell's token, whichever has more mass (UNK: no draft).
struct Mix {
    float lse, g;
    int am;          // the head's argmax entry
    int cm;          // the strongest cell (-1: none)
};
__device__ Mix mix_stats(const float* row, const float* bias, const float* aw, const int* copy, int V1, int a, int z, float u,
                         float* sm, int* si) {
    Mix x;
    float mx = -3.0e38f;
    int am = 0;
    for (int c = threadIdx.x; c < V1; c += blockDim.x) {
        const float v = row[c] + bias[c];
        if (v > mx) {
            mx = v;
            am = c;
        }
    }
    block_argmax(mx, am, sm, si);
    float t = 0.0f;
    for (int c = threadIdx.x; c < V1; c += blockDim.x) t += expf(row[c] + bias[c] - mx);
    x.lse = mx + logf(block_sum(t, sm));
    x.am = am;
    x.g = sigm(u);
    float cv = -1.0f;
    int cm = -1;
    if (aw != nullptr) {
        for (int m = a + (int) threadIdx.x; m <= z; m += blockDim.x)
            if (aw[m] > cv) {
                cv = aw[m];
                cm = m;
            }
        block_argmax(cv, cm, sm, si);
    }
    x.cm = cm;
    return x;
}
// the copy mass of token t in the row's cells
__device__ float copy_mass(const float* aw, const int* copy, int a, int z, int t, float* sm) {
    float s = 0.0f;
    for (int m = a + (int) threadIdx.x; m <= z; m += blockDim.x) s += copy[m] == t ? aw[m] : 0.0f;
    return block_sum(s, sm);
}

// Training: the loss -sum_s q_s log P(target_s) over each row's TT targets (one of weight 1, or the model's likeliest
// tokens with their probabilities) with P = g Pv(target) + (1 - g) copy(target) (a target the head lacks and no cell
// offers is learnt as the head's UNK, so the drafter abstains); L becomes the head's logit gradient, dA the copy part of
// the attention weights' gradient, du the gate's; all times `scale`. acc[0] += loss, acc[1 + 2k] += the row's pick is
// its first target, acc[2 + 2k] += counted. Without attention (aw null) it is the plain cross entropy.
constexpr int kMaxTT = 16;
__global__ void k_ptr_loss(float* __restrict__ L, const float* __restrict__ bias, const float* __restrict__ AW, float* __restrict__ dA,
                           const int* __restrict__ copy, const int* __restrict__ lo, const int* __restrict__ hi, const float* __restrict__ U,
                           float* __restrict__ dU, const int* __restrict__ tvs, const int* __restrict__ treals, const float* __restrict__ tqs,
                           int TT, const int* __restrict__ vocab, const int* __restrict__ vid_of, int V1, int M, int B, float scale,
                           float* __restrict__ acc) {
    __shared__ float sm[32];
    __shared__ int si[32];
    __shared__ float s_w[kMaxTT], s_wc[kMaxTT];
    __shared__ int s_ti[kMaxTT], s_tr[kMaxTT];
    const int r = blockIdx.x;
    float* row = L + (int64_t) r * V1;
    const bool att = AW != nullptr;
    const float* aw = att ? AW + (int64_t) r * M : nullptr;
    float* da = att ? dA + (int64_t) r * M : nullptr;
    const int a = att ? lo[r % B] : 0, z = att ? hi[r % B] : -1;
    const int* tv = tvs + (int64_t) r * TT;
    const int* trv = treals + (int64_t) r * TT;
    const float* tq = tqs + (int64_t) r * TT;
    const int V = V1 - 1;
    if (tv[0] < 0) {
        for (int c = threadIdx.x; c < V1; c += blockDim.x) row[c] = 0.0f;
        if (att)
            for (int m = threadIdx.x; m < M; m += blockDim.x) da[m] = 0.0f;
        if (att && threadIdx.x == 0) dU[r] = 0.0f;
        return;
    }
    const Mix x = mix_stats(row, bias, aw, copy, V1, a, z, att ? U[r] : 30.0f, sm, si);
    const float g = att ? x.g : 1.0f;
    float loss = 0.0f, Wh = 0.0f, du = 0.0f;
    for (int sl = 0; sl < TT; ++sl) {   // (the same branch in every thread: the slots are the row's)
        const int t = tv[sl], tr = trv[sl];
        const float q = tq[sl];
        float w = 0.0f, wc = 0.0f;
        int ti = -1;
        if (t >= 0 && q > 0.0f) {
            const float ct = att ? copy_mass(aw, copy, a, z, tr, sm) : 0.0f;
            const bool copyable = ct > 0.0f;
            ti = (t < V || !copyable) ? t : -1;   // the head's part: the target's entry, UNK when nothing offers it, none when only a copy does
            const float pv = ti >= 0 ? expf(row[ti] + bias[ti] - x.lse) : 0.0f;
            const float cp = (t < V || copyable) ? ct : 0.0f;
            const float P = fmaxf(g * pv + (1.0f - g) * cp, 1e-30f);
            loss -= q * logf(P);
            w = ti >= 0 ? q * g * pv / P : 0.0f;
            Wh += w;
            if (att) {
                wc = (t < V || copyable) ? q * (1.0f - g) / P : 0.0f;
                du -= q * (pv - cp) / P * g * (1.0f - g);
            }
        }
        if (threadIdx.x == 0) {
            s_w[sl] = w;
            s_wc[sl] = wc;
            s_ti[sl] = ti;
            s_tr[sl] = t >= 0 && q > 0.0f ? tr : -1;
        }
    }
    // the pick: the head's best (its token) or the strongest cell's token, by mass
    int pick = -1;
    if (att) {
        const int vt = x.am < V ? vocab[x.am] : -1;
        const float sv = vt >= 0 ? g * expf(row[x.am] + bias[x.am] - x.lse) + (1.0f - g) * copy_mass(aw, copy, a, z, vt, sm)
                                 : g * expf(row[x.am] + bias[x.am] - x.lse);
        float sc = -1.0f;
        int ctk = -1;
        if (x.cm >= 0) {
            ctk = copy[x.cm];
            const int cv = vid_of[ctk];
            sc = (cv < V ? g * expf(row[cv] + bias[cv] - x.lse) : 0.0f) + (1.0f - g) * copy_mass(aw, copy, a, z, ctk, sm);
        }
        pick = sc > sv ? ctk : vt;
    } else {
        pick = x.am < V ? vocab[x.am] : -1;
    }
    __syncthreads();
    for (int c = threadIdx.x; c < V1; c += blockDim.x) row[c] = Wh * expf(row[c] + bias[c] - x.lse) * scale;
    __syncthreads();
    if (threadIdx.x == 0)
        for (int sl = 0; sl < TT; ++sl)
            if (s_ti[sl] >= 0) row[s_ti[sl]] -= s_w[sl] * scale;
    if (att) {
        for (int m = threadIdx.x; m < M; m += blockDim.x) {
            float v = 0.0f;
            if (m >= a && m <= z)
                for (int sl = 0; sl < TT; ++sl) v -= copy[m] == s_tr[sl] ? s_wc[sl] : 0.0f;
            da[m] = v * scale;
        }
        if (threadIdx.x == 0) dU[r] = du * scale;
    }
    if (threadIdx.x == 0) {
        const int k = r / B;
        atomicAdd(&acc[0], loss);
        atomicAdd(&acc[1 + 2 * k], pick == trv[0] ? 1.0f : 0.0f);
        atomicAdd(&acc[2 + 2 * k], 1.0f);
    }
}
// Drafting: each row's pick (a token, -1: none) and its mass
__global__ void k_ptr_pick(const float* __restrict__ L, const float* __restrict__ bias, const float* __restrict__ AW,
                           const int* __restrict__ copy, const int* __restrict__ lo, const int* __restrict__ hi, const float* __restrict__ U,
                           const int* __restrict__ vocab, const int* __restrict__ vid_of, int V1, int M, int B, int* __restrict__ tok,
                           float* __restrict__ prob) {
    __shared__ float sm[32];
    __shared__ int si[32];
    const int r = blockIdx.x;
    const float* row = L + (int64_t) r * V1;
    const bool att = AW != nullptr;
    const float* aw = att ? AW + (int64_t) r * M : nullptr;
    const int a = att ? lo[r % B] : 0, z = att ? hi[r % B] : -1, V = V1 - 1;
    const Mix x = mix_stats(row, bias, aw, copy, V1, a, z, att ? U[r] : 30.0f, sm, si);
    const float g = att ? x.g : 1.0f;
    const int vt = x.am < V ? vocab[x.am] : -1;
    const float hv = expf(row[x.am] + bias[x.am] - x.lse);
    const float sv = g * hv + (att && vt >= 0 ? (1.0f - g) * copy_mass(aw, copy, a, z, vt, sm) : 0.0f);
    float sc = -1.0f;
    int ctk = -1;
    if (att && x.cm >= 0) {
        ctk = copy[x.cm];
        const int cv = vid_of[ctk];
        sc = (cv < V ? g * expf(row[cv] + bias[cv] - x.lse) : 0.0f) + (1.0f - g) * copy_mass(aw, copy, a, z, ctk, sm);
    }
    if (threadIdx.x == 0) {
        if (sc > sv) {
            tok[r] = ctk;
            prob[r] = sc;
        } else {
            tok[r] = vt;
            prob[r] = sv;
        }
    }
}

dim3 grid_for(int64_t n) { return dim3((unsigned) std::min<int64_t>((n + 255) / 256, 4096)); }

// ---------------------------------------------------------------- host

cublasHandle_t g_blas;
// C [M][N] = alpha op(A) op(B) + beta C, all row-major; op(A) is M x K (A stored K x M when ta), op(B) K x N (N x K when tb)
void mm(bool ta, bool tb, int M, int N, int K, const float* A, const float* B, float* C, float beta = 0.0f, float alpha = 1.0f) {
    CB(cublasGemmEx(g_blas, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_32F,
                    tb ? K : N, A, CUDA_R_32F, ta ? M : K, &beta, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F_FAST_TF32,
                    CUBLAS_GEMM_DEFAULT));
}

struct Args {
    std::string dump, index, gguf, test_dump, test_index, kind, gen, out, test_gen, mem = "tokens";
    int vocab = 8192, rank = 512, steps = 8, epochs = 8, batch = 512, attn = 128, emb = 256, top = 10;
    float lr = 2e-3f, dropout = 0.3f, wd = 0.1f, min_kind = 0.0f;
};

struct Item {
    int set = 0, start = 0;
    std::vector<int32_t> ids;
    std::vector<uint8_t> ok;
    uint64_t from = 0, to = 0;
    std::unordered_map<int64_t, uint64_t> rows;
    std::vector<int32_t> top_id;   // --gen: each row's likeliest tokens (TT a row, -1: none) and their weights
    std::vector<float> top_q;
};

template <class T>
T* dalloc(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)));
    return p;
}

struct Param {
    const char* name;
    float* w;
    float* g;
    float* m;
    float* v;
    int64_t n;
};

std::vector<Item> read_index(const std::string& path) {
    std::vector<Item> items;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) die("cannot open " + path);
    char magic[4];
    uint32_t ver = 0, n = 0;
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "HIDX", 4) || std::fread(&ver, 4, 1, f) != 1 || ver != 1 ||
        std::fread(&n, 4, 1, f) != 1)
        die(path + ": not a HIDX v1 file");
    items.resize(n);
    for (Item& it : items) {
        uint32_t h[4];
        uint64_t r[2];
        if (std::fread(h, 4, 4, f) != 4 || std::fread(r, 8, 2, f) != 2) die(path + ": truncated");
        it.set = (int) h[0];
        it.start = (int) h[1];
        it.ids.resize(h[2]);
        it.from = r[0];
        it.to = r[1];
        if (std::fread(it.ids.data(), 4, it.ids.size(), f) != it.ids.size()) die(path + ": truncated");
    }
    std::fclose(f);
    return items;
}

// each item's rows: position -> byte offset in the dump; the rows' width
int map_rows(std::FILE* dump, const std::string& name, std::vector<Item>& items, int H) {
    for (Item& it : items) {
        uint64_t off = it.from;
        while (off < it.to) {
            int64_t pos;
            int32_t th[2];
            if (seek(dump, off) || std::fread(&pos, 8, 1, dump) != 1 || std::fread(th, 4, 2, dump) != 2) die(name + ": truncated record");
            if (H == 0) H = th[1];
            if (th[1] != H) die(name + ": rows of two widths");
            for (int t = 0; t < th[0]; ++t) it.rows[pos + t] = off + 16 + (uint64_t) t * H * 2;
            off += 16 + (uint64_t) th[0] * H * 2;
        }
    }
    return H;
}

// GEN1 records (src/dense/session.cpp, BASALT_DUMP_GEN): each session's rows in runs of following positions, an item
// each (start 0; ids: the rows' input tokens, then the last row's pick; rows by index). TT: the targets a row keeps
// (min(top, the file's), 1 for --top 0); their weights are the probabilities made to sum to 1. Returns the width.
int read_gen(const std::string& path, int top, std::vector<Item>& items, int& TT) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) die("cannot open " + path);
    struct Run { size_t item; int64_t end; };
    std::unordered_map<uint32_t, Run> open;
    uint64_t off = 0;
    int H = 0, KF = 0;
    int64_t recs = 0, rows = 0;
    for (;;) {
        uint32_t head[2];
        int64_t pos;
        int32_t d[3];
        if (std::fread(head, 4, 2, f) != 2) break;
        if (head[0] != 0x314E4547u || std::fread(&pos, 8, 1, f) != 1 || std::fread(d, 4, 3, f) != 3) die(path + ": not a GEN1 record");
        const int n = d[0];
        if (H == 0) {
            H = d[1];
            KF = d[2];
            TT = std::clamp(top, 1, std::min(KF, kMaxTT));
        }
        if (d[1] != H || d[2] != KF || n < 1) die(path + ": records of two shapes");
        std::vector<int32_t> in((size_t) n), nx((size_t) n), ids((size_t) n * KF);
        std::vector<float> lp((size_t) n * KF);
        if (std::fread(in.data(), 4, (size_t) n, f) != (size_t) n || std::fread(nx.data(), 4, (size_t) n, f) != (size_t) n) die(path + ": truncated");
        const uint64_t rows_at = off + 28 + 8ull * (uint64_t) n;
        if (seek(f, rows_at + 2ull * (uint64_t) n * (uint64_t) H) || std::fread(ids.data(), 4, ids.size(), f) != ids.size() ||
            std::fread(lp.data(), 4, lp.size(), f) != lp.size())
            die(path + ": truncated");
        off = rows_at + 2ull * (uint64_t) n * H + 8ull * (uint64_t) n * KF;
        auto it_run = open.find(head[1]);
        if (it_run == open.end() || it_run->second.end != pos) {
            items.emplace_back();
            it_run = open.insert_or_assign(head[1], Run{items.size() - 1, pos}).first;
        }
        Item& it = items[it_run->second.item];
        it.set = 1;
        if (!it.ids.empty()) it.ids.pop_back();   // the last pick: this record's first input
        for (int t = 0; t < n; ++t) {
            it.rows[(int64_t) it.ids.size()] = rows_at + 2ull * (uint64_t) t * H;
            it.ids.push_back(in[(size_t) t]);
            double zs = 0.0;
            for (int s2 = 0; s2 < TT; ++s2)
                if (ids[(size_t) t * KF + s2] >= 0 && std::isfinite(lp[(size_t) t * KF + s2])) zs += std::exp((double) lp[(size_t) t * KF + s2]);
            for (int s2 = 0; s2 < TT; ++s2) {
                const int32_t id = ids[(size_t) t * KF + s2];
                const float l = lp[(size_t) t * KF + s2];
                const bool real = id >= 0 && std::isfinite(l) && zs > 0.0;
                it.top_id.push_back(real ? id : -1);
                it.top_q.push_back(real ? (float) (std::exp((double) l) / zs) : 0.0f);
            }
        }
        it.ids.push_back(nx[(size_t) n - 1]);
        it_run->second.end = pos + n;
        ++recs;
        rows += n;
    }
    std::fclose(f);
    items.erase(std::remove_if(items.begin(), items.end(), [](const Item& it) { return it.ids.size() < 4; }), items.end());
    std::printf("%s: %lld records, %lld rows of width %d in %zu runs; %d likeliest tokens a row (the file has %d)\n", path.c_str(),
                (long long) recs, (long long) rows, H, items.size(), TT, KF);
    return H;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) die(k + " needs a value");
            return argv[++i];
        };
        if (k == "--dump") a.dump = val();
        else if (k == "--index") a.index = val();
        else if (k == "--gguf") a.gguf = val();
        else if (k == "--test-dump") a.test_dump = val();
        else if (k == "--test-index") a.test_index = val();
        else if (k == "--kind") a.kind = val();
        else if (k == "--gen") a.gen = val();
        else if (k == "--out") a.out = val();
        else if (k == "--test-gen") a.test_gen = val();
        else if (k == "--mem") a.mem = val();
        else if (k == "--min-kind") a.min_kind = std::stof(val());
        else if (k == "--top") a.top = std::stoi(val());
        else if (k == "--vocab") a.vocab = std::stoi(val());
        else if (k == "--rank") a.rank = std::stoi(val());
        else if (k == "--steps") a.steps = std::stoi(val());
        else if (k == "--epochs") a.epochs = std::stoi(val());
        else if (k == "--batch") a.batch = std::stoi(val());
        else if (k == "--attn") a.attn = std::stoi(val());
        else if (k == "--emb") a.emb = std::stoi(val());
        else if (k == "--lr") a.lr = std::stof(val());
        else if (k == "--dropout") a.dropout = std::stof(val());
        else if (k == "--wd") a.wd = std::stof(val());
        else die("unknown argument " + k);
    }
    const bool gen = !a.gen.empty();
    if (a.gguf.empty() || (!gen && (a.dump.empty() || a.index.empty()))) die("give --gguf and --dump with --index, or --gen");
    if (gen && a.test_index.empty() && a.test_gen.empty()) die("--gen needs a test: --test-gen, or --test-dump with --test-index");
    if (a.mem != "tokens" && a.mem != "states") die("--mem is tokens or states");
    if (!a.out.empty() && a.attn != 0) die("--out writes a drafter without attention (--attn 0)");
    if (a.test_dump.empty() != a.test_index.empty()) die("give --test-dump and --test-index together");
    const auto t0 = std::chrono::steady_clock::now();
    const auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    const int A = a.attn, E = a.emb;
    CB(cublasCreate(&g_blas));
    const bool att = A > 0;
    const bool states = a.mem == "states";
    if (states && (a.test_gen.empty() || !att)) die("--mem states needs --test-gen and --attn > 0");

    // ---- the answers, their kind and their rows; the test answers (another dump, or the index's held-out ones)
    std::vector<Item> items;
    int TT = 1, Hgen = 0;
    if (gen) Hgen = read_gen(a.gen, std::max(1, a.top), items, TT);
    else items = read_index(a.index);
    const bool picks = !gen || a.top <= 0;   // the targets: the written tokens
    if (picks) TT = 1;
    const bool test_gen = !a.test_gen.empty();
    const bool own_test = a.test_index.empty() && !test_gen;
    std::vector<Item> titems;
    int Htest = 0;
    if (test_gen) {
        int tt = 1;
        Htest = read_gen(a.test_gen, 1, titems, tt);
    } else if (!own_test) {
        titems = read_index(a.test_index);
    }
    basalt::GgufFile g(a.gguf);
    const std::vector<std::string> vocab_s = g.string_array("tokenizer.ggml.tokens");
    if (vocab_s.empty()) die(a.gguf + ": no tokenizer.ggml.tokens");
    const int NV = (int) vocab_s.size();
    {
        if (!a.kind.empty() && a.kind != "prose" && a.kind != "code" && a.kind != "think") die("--kind is prose, code or think");
        std::vector<uint8_t> cls;
        for (const std::string& v : vocab_s) cls.push_back(basalt::spec::token_class(v));
        const basalt::spec::TextKind want = a.kind == "code" ? basalt::spec::TextKind::Code
                                            : a.kind == "think" ? basalt::spec::TextKind::Think : basalt::spec::TextKind::Prose;
        for (std::vector<Item>* set : {&items, &titems}) {
            int64_t in_kind = 0, all = 0;
            for (Item& it : *set) {
                it.ok.assign(it.ids.size(), 1);
                if (a.kind.empty()) continue;
                uint8_t st = 0;
                for (size_t j = 0; j < it.ids.size(); ++j) {
                    const int32_t t = it.ids[j];
                    if (t >= 0 && t < (int32_t) cls.size()) st = basalt::spec::text_step(st, cls[(size_t) t]);
                    it.ok[j] = basalt::spec::text_kind(st) == want;
                    if ((int) j >= it.start) {
                        in_kind += it.ok[j];
                        ++all;
                    }
                }
            }
            if (!a.kind.empty() && !set->empty())
                std::printf("kind %s: %lld of %lld answer positions (%.1f%%)%s\n", a.kind.c_str(), (long long) in_kind, (long long) all,
                            100.0 * in_kind / std::max<int64_t>(1, all), set == &titems ? " in the test answers" : "");
        }
    }
    for (const std::vector<Item>* set : {&items, &titems})
        for (const Item& it : *set)
            for (const int32_t t : it.ids)
                if (t < 0 || t >= NV) die("a token id outside the model's vocabulary");
    if (gen) a.dump = a.gen;
    std::FILE* dump = std::fopen(a.dump.c_str(), "rb");
    if (!dump) die("cannot open " + a.dump);
    const int H = gen ? Hgen : map_rows(dump, a.dump, items, 0);
    if (test_gen) a.test_dump = a.test_gen;
    std::FILE* tdump = own_test ? dump : std::fopen(a.test_dump.c_str(), "rb");
    if (!tdump) die("cannot open " + a.test_dump);
    if (test_gen ? Htest != H : (!own_test && map_rows(tdump, a.test_dump, titems, H) != H)) die("the test rows are of another width");
    const int R = a.rank, K = a.steps;

    // ---- the draft vocabulary: the most frequent training answer tokens
    std::unordered_map<int32_t, int64_t> freq;
    for (const Item& it : items)
        if (it.set == 1)
            for (size_t j = (size_t) it.start; j < it.ids.size(); ++j)
                if (it.ok[j]) ++freq[it.ids[j]];
    std::vector<std::pair<int64_t, int32_t>> order;
    for (auto& [t, c] : freq) order.push_back({-c, t});
    std::sort(order.begin(), order.end());
    const int V = std::min<int>(a.vocab, (int) order.size()), V1 = V + 1;
    std::vector<int32_t> vocab((size_t) V);
    std::vector<int> vid_of((size_t) NV, V);
    int64_t covered = 0, total = 0;
    for (int i = 0; i < (int) order.size(); ++i) {
        total -= order[(size_t) i].first;
        if (i < V) {
            vocab[(size_t) i] = order[(size_t) i].second;
            vid_of[(size_t) order[(size_t) i].second] = i;
            covered -= order[(size_t) i].first;
        }
    }
    const auto vid = [&](int32_t t) { return vid_of[(size_t) t]; };

    // ---- examples, grouped by answer (the attention's memory is the answer's context): training answers' (95%),
    // validation (5%); test positions from the test answers
    std::vector<int> train_items, val_items;
    for (int i = 0; i < (int) items.size(); ++i) {
        const Item& it = items[(size_t) i];
        if (it.set != 1) continue;
        if (a.min_kind > 0.0f) {   // the answer mostly of the kind
            int64_t in = 0, all = 0;
            for (size_t j = (size_t) it.start; j < it.ids.size(); ++j) {
                in += it.ok[j];
                ++all;
            }
            if (all == 0 || (float) in < a.min_kind * (float) all) continue;
        }
        train_items.push_back(i);
    }
    std::mt19937 rng(0);
    std::shuffle(train_items.begin(), train_items.end(), rng);
    const size_t nval = train_items.size() / 20;
    val_items.assign(train_items.begin(), train_items.begin() + (long) nval);
    train_items.erase(train_items.begin(), train_items.begin() + (long) nval);
    struct Set {
        std::vector<uint64_t> off;   // the row's byte offset
        std::vector<int> prev;       // F[j+1] as a vocabulary entry
        std::vector<int> tgt;        // [n][K] entries, -1 past the answer
        std::vector<int> treal;      // [n][K] tokens, -1 past the answer
        std::vector<int> item, j;    // its answer and position
        std::vector<std::vector<int>> by_item;   // per answer of the set (in `items` order of the list given): its examples
        std::vector<int> items_of;               // the answers, in order
        std::vector<int> xi;                     // --gen: the example's row in the rows of all answers
    };
    const auto examples = [&](const std::vector<Item>& its, const std::vector<int>& which) {
        Set s;
        for (int ii : which) {
            const Item& it = its[(size_t) ii];
            s.items_of.push_back(ii);
            s.by_item.emplace_back();
            for (int j = it.start; j + 2 < (int) it.ids.size(); ++j) {
                if (!it.ok[(size_t) j + 1]) continue;
                const auto r = it.rows.find(j);
                if (r == it.rows.end()) continue;
                s.by_item.back().push_back((int) s.off.size());
                s.off.push_back(r->second);
                s.prev.push_back(vid(it.ids[(size_t) j + 1]));
                s.item.push_back(ii);
                s.j.push_back(j);
                for (int k = 0; k < K; ++k) {
                    const int at = j + 2 + k;
                    s.tgt.push_back(at < (int) it.ids.size() ? vid(it.ids[(size_t) at]) : -1);
                    s.treal.push_back(at < (int) it.ids.size() ? it.ids[(size_t) at] : -1);
                }
            }
        }
        return s;
    };
    Set tr = examples(items, train_items), va = examples(items, val_items);
    const int64_t N = (int64_t) tr.off.size(), NVAL = (int64_t) va.off.size();
    const auto load_rows = [&](std::FILE* f, const std::string& name, const std::vector<uint64_t>& offs) {
        if (offs.empty()) return (__nv_bfloat16*) nullptr;
        const size_t n = offs.size() * (size_t) H, bytes = n * 2;
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const bool on_card = bytes + (3ull << 30) < free_b;
        uint16_t* h = nullptr;
        if (on_card) h = static_cast<uint16_t*>(std::malloc(bytes));
        else CK(cudaHostAlloc((void**) &h, bytes, cudaHostAllocMapped));
        if (!h) die("no memory for the rows");
        for (size_t i = 0; i < offs.size(); ++i)
            if (seek(f, offs[i]) || std::fread(h + i * H, 2, (size_t) H, f) != (size_t) H) die(name + ": truncated row");
        __nv_bfloat16* d = nullptr;
        if (on_card) {
            d = dalloc<__nv_bfloat16>(n);
            CK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice));
            std::free(h);
        } else {
            CK(cudaHostGetDevicePointer((void**) &d, h, 0));
            std::printf("%.2f GiB of rows in page-locked RAM\n", bytes / 1073741824.0);
        }
        return d;
    };
    // --gen: every row of the answers on the card once (the examples' rows and the memory's), by index
    const auto all_rows = [&](std::FILE* f, const std::string& name, const std::vector<Item>& its, std::vector<std::vector<int>>& xrow,
                              const std::vector<char>* want) {
        std::vector<uint64_t> offs;
        xrow.assign(its.size(), {});
        for (size_t ii = 0; ii < its.size(); ++ii) {
            xrow[ii].assign(its[ii].ids.size(), -1);
            if (want && !(*want)[ii]) continue;
            for (size_t j = 0; j < its[ii].ids.size(); ++j) {
                const auto rr = its[ii].rows.find((int64_t) j);
                if (rr == its[ii].rows.end()) continue;
                xrow[ii][j] = (int) offs.size();
                offs.push_back(rr->second);
            }
        }
        return load_rows(f, name, offs);
    };
    std::vector<std::vector<int>> xrow, txrow;
    __nv_bfloat16 *Xtr = nullptr, *Xva = nullptr;
    if (gen || states) {   // (a prompt dump's: the rows of the training answers only)
        std::vector<char> want(items.size(), 0);
        for (const std::vector<int>* l : {&train_items, &val_items})
            for (int ii : *l) want[(size_t) ii] = 1;
        Xtr = Xva = all_rows(dump, a.dump, items, xrow, gen ? nullptr : &want);
        for (Set* st : {&tr, &va}) {
            st->xi.resize(st->off.size());
            for (size_t e = 0; e < st->off.size(); ++e) st->xi[e] = xrow[(size_t) st->item[e]][(size_t) st->j[e]];
        }
    } else {
        Xtr = load_rows(dump, a.dump, tr.off);
        Xva = load_rows(dump, a.dump, va.off);
    }
    std::printf("width %d, rank %d, steps %d, attention %d over %d-wide embeddings; vocabulary %d (%.1f%% of the answer tokens); "
                "train %lld positions, val %lld; loaded in %.0f s\n",
                H, R, K, A, E, V, 100.0 * covered / std::max<int64_t>(1, total), (long long) N, (long long) NVAL, secs());

    // ---- the model's head and embedding rows of the vocabulary; the memory's table (every token, projected)
    float* head = dalloc<float>((size_t) V1 * H);
    float* embd = dalloc<float>((size_t) V1 * H);
    CK(cudaMemset(head, 0, (size_t) V1 * H * 4));
    CK(cudaMemset(embd, 0, (size_t) V1 * H * 4));
    float* Ered = nullptr;
    {
        const basalt::TensorInfo* te = nullptr;
        const basalt::TensorInfo* to = nullptr;
        for (const auto& t : g.tensors()) {
            if (t.name == "token_embd.weight") te = &t;
            if (t.name == "output.weight") to = &t;
        }
        if (!te) die(a.gguf + ": no token_embd.weight");
        if (!to) to = te;
        for (const auto* t : {te, to}) {
            if (t->shape.size() != 2 || (int) t->shape[0] != H) die(a.gguf + ": " + t->name + " is not [" + std::to_string(H) + " x vocab]");
            if (!basalt::kernels::dequant_bf16_supported((int) t->type)) die(a.gguf + ": " + t->name + " has a type the dequantizer lacks");
            const uint64_t bytes = basalt::tensor_payload_bytes(*t);
            void* q = dalloc<uint8_t>(bytes);
            CK(cudaMemcpy(q, g.tensor_data(*t), bytes, cudaMemcpyHostToDevice));
            float* dst = t == te ? embd : head;
            for (int i = 0; i < V; ++i) basalt::kernels::dequant_f32((int) t->type, q, vocab[(size_t) i], 1, H, dst + (size_t) i * H, nullptr);
            if (t == te && att) {   // the memory's table: every token's embedding through a fixed projection, unit RMS
                std::vector<float> hp((size_t) H * E);
                std::mt19937 prj(20261211);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                for (float& x : hp) x = nd(prj);
                float* Pj = dalloc<float>(hp.size());
                CK(cudaMemcpy(Pj, hp.data(), hp.size() * 4, cudaMemcpyHostToDevice));
                Ered = dalloc<float>((size_t) NV * E);
                const int chunk = 2048;
                float* tmp = dalloc<float>((size_t) chunk * H);
                for (int r0 = 0; r0 < NV; r0 += chunk) {
                    const int n = std::min(chunk, NV - r0);
                    basalt::kernels::dequant_f32((int) t->type, q, r0, n, H, tmp, nullptr);
                    mm(false, false, n, E, H, tmp, Pj, Ered + (size_t) r0 * E);
                }
                k_rms_rows<<<4096, 256>>>(Ered, NV, E);
                CK(cudaDeviceSynchronize());
                CK(cudaFree(tmp));
                CK(cudaFree(Pj));
            }
            CK(cudaDeviceSynchronize());
            CK(cudaFree(q));
            if (to == te) {
                CK(cudaMemcpy(head, embd, (size_t) V * H * 4, cudaMemcpyDeviceToDevice));
                break;
            }
        }
    }
    int* d_vocab = dalloc<int>((size_t) V);
    int* d_vid = dalloc<int>((size_t) NV);
    CK(cudaMemcpy(d_vocab, vocab.data(), (size_t) V * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vid, vid_of.data(), (size_t) NV * 4, cudaMemcpyHostToDevice));

    // ---- parameters
    std::vector<Param> P;
    std::mt19937 prng(1234);
    const auto param = [&](const char* name, int64_t n, float bound) {
        Param p{name, dalloc<float>((size_t) n), dalloc<float>((size_t) n), dalloc<float>((size_t) n), dalloc<float>((size_t) n), n};
        std::vector<float> h((size_t) n);
        std::uniform_real_distribution<float> u(-bound, bound);
        for (float& x : h) x = bound > 0 ? u(prng) : 0.0f;
        CK(cudaMemcpy(p.w, h.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(p.m, 0, (size_t) n * 4));
        CK(cudaMemset(p.v, 0, (size_t) n * 4));
        P.push_back(p);
        return P.size() - 1;
    };
    const int WO = 2 * R + A;
    const int KW = states ? H + E : 2 * E, VW = states ? H + E : E;   // the memory's key and value features
    const float bH = 1.0f / std::sqrt((float) H), bO = 1.0f / std::sqrt((float) WO), bR = 1.0f / std::sqrt((float) R);
    const size_t iWin = param("w_in", 2LL * R * H, bH), ibin = param("b_in", 2LL * R, bH);
    const size_t iWpe = param("w_pe", (int64_t) R * H, bH), ibpe = param("b_pe", R, bH);
    const size_t iWih = param("w_ih", 3LL * R * 2 * R, bR), ibih = param("b_ih", 3LL * R, bR);
    const size_t iWhh = param("w_hh", 3LL * R * R, bR), ibhh = param("b_hh", 3LL * R, bR);
    const size_t iWout = param("w_out", (int64_t) H * WO, bO), ibout = param("b_out", H, bO);
    const size_t iUnk = param("unk", H, 0.0f), ibias = param("bias", V1, 0.0f);
    size_t iWq = 0, iWk = 0, iWv = 0, iWp = 0, ibp = 0;
    if (att) {
        iWq = param("w_q", (int64_t) A * R, bR);
        iWk = param("w_k", (int64_t) A * KW, 1.0f / std::sqrt((float) KW));
        iWv = param("w_v", (int64_t) A * VW, 1.0f / std::sqrt((float) VW));
        iWp = param("w_gate", R + A, 1.0f / std::sqrt((float) (R + A)));
        ibp = param("b_gate", 1, 0.0f);
        const float b0 = 2.0f;   // the gate starts on the head (g ~ 0.88): the copy is learnt where it pays
        CK(cudaMemcpy(P[ibp].w, &b0, 4, cudaMemcpyHostToDevice));
    }
    const auto W = [&](size_t i) { return P[i].w; };
    const auto G = [&](size_t i) { return P[i].g; };
    {
        CK(cudaFree(P[iUnk].w));
        P[iUnk].w = head + (size_t) V * H;
    }

    // ---- buffers; the memory holds the contexts of the answers a batch's positions come from (at most MMAX cells)
    const int B = a.batch, BK = B * K, MMAX = 16384;
    float* Xd = dalloc<float>((size_t) B * H);
    float* Y = dalloc<float>((size_t) B * 2 * R);
    float* PH = dalloc<float>((size_t) B * R);
    float* G0 = dalloc<float>((size_t) B * R);
    float* Eall = dalloc<float>((size_t) BK * H);
    float* Ep = dalloc<float>((size_t) BK * R);
    float* U = dalloc<float>((size_t) BK * 2 * R);
    float* GI = dalloc<float>((size_t) BK * 3 * R);
    float* GH = dalloc<float>((size_t) B * 3 * R);
    float* Gall = dalloc<float>((size_t) BK * R);
    float* Rs = dalloc<float>((size_t) BK * R);
    float* Zs = dalloc<float>((size_t) BK * R);
    float* Ns = dalloc<float>((size_t) BK * R);
    float* GHn = dalloc<float>((size_t) BK * R);
    float* Oin = dalloc<float>((size_t) BK * WO);
    float* O = dalloc<float>((size_t) BK * H);
    float* Lg = dalloc<float>((size_t) BK * V1);
    float* dO = dalloc<float>((size_t) BK * H);
    float* dOin = dalloc<float>((size_t) BK * WO);
    float* dG = dalloc<float>((size_t) BK * R);
    float* dPH = dalloc<float>((size_t) B * R);
    float* dg = dalloc<float>((size_t) B * R);
    float* dgp = dalloc<float>((size_t) B * R);
    float* dGI = dalloc<float>((size_t) BK * 3 * R);
    float* dGH = dalloc<float>((size_t) B * 3 * R);
    float* dU = dalloc<float>((size_t) BK * 2 * R);
    float* dE = dalloc<float>((size_t) BK * R);
    float* D = dalloc<float>((size_t) B * 2 * R);
    float* ones = dalloc<float>((size_t) std::max(BK, MMAX));
    float* acc = dalloc<float>(1 + 2 * (size_t) K + 1);
    int* d_idx = dalloc<int>((size_t) B);
    int* d_tok = dalloc<int>((size_t) BK);
    int* d_tgt = dalloc<int>((size_t) BK * TT);
    int* d_treal = dalloc<int>((size_t) BK * TT);
    float* d_tq = dalloc<float>((size_t) BK * TT);
    // attention
    float *Q = nullptr, *Km = nullptr, *Vm = nullptr, *Xk = nullptr, *Xv = nullptr, *S = nullptr, *dA = nullptr, *Cc = nullptr,
          *dC = nullptr, *dQ = nullptr, *dKm = nullptr, *dVm = nullptr, *Ug = nullptr, *dUg = nullptr;
    int *d_cur = nullptr, *d_prv = nullptr, *d_nxt = nullptr, *d_lo = nullptr, *d_hi = nullptr, *d_xr = nullptr;
    if (att) {
        Q = dalloc<float>((size_t) BK * A);
        Km = dalloc<float>((size_t) MMAX * A);
        Vm = dalloc<float>((size_t) MMAX * A);
        Xk = dalloc<float>((size_t) MMAX * KW);
        Xv = dalloc<float>((size_t) MMAX * VW);
        S = dalloc<float>((size_t) BK * MMAX);
        dA = dalloc<float>((size_t) BK * MMAX);
        Cc = dalloc<float>((size_t) BK * A);
        dC = dalloc<float>((size_t) BK * A);
        dQ = dalloc<float>((size_t) BK * A);
        dKm = dalloc<float>((size_t) MMAX * A);
        dVm = dalloc<float>((size_t) MMAX * A);
        Ug = dalloc<float>((size_t) BK);
        dUg = dalloc<float>((size_t) BK);
        d_cur = dalloc<int>((size_t) MMAX);
        d_prv = dalloc<int>((size_t) MMAX);
        d_nxt = dalloc<int>((size_t) MMAX);
        d_lo = dalloc<int>((size_t) B);
        d_hi = dalloc<int>((size_t) B);
        if (states) d_xr = dalloc<int>((size_t) MMAX);
    }
    {
        std::vector<float> h((size_t) std::max(BK, MMAX), 1.0f);
        CK(cudaMemcpy(ones, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    }
    const float ascale = att ? 1.0f / std::sqrt((float) A) : 1.0f;

    // The memory of the answers `its` of the batch rows (in order of first use): cells 0 .. len-2 of each (a cell's token,
    // the one before, the one after); a row's cells are its answer's up to its position. Returns the cells.
    std::vector<int> h_cur, h_prv, h_nxt, h_xr, h_lo((size_t) B), h_hi((size_t) B);
    const auto memory = [&](const std::vector<Item>& its, const std::vector<int>& row_item, const std::vector<int>& row_j,
                            const __nv_bfloat16* X, const std::vector<std::vector<int>>& xr) {
        h_cur.clear();
        h_prv.clear();
        h_nxt.clear();
        h_xr.clear();
        std::unordered_map<int, int> lo_of;
        for (size_t b = 0; b < row_item.size(); ++b) {
            const int ii = row_item[b];
            auto f = lo_of.find(ii);
            if (f == lo_of.end()) {
                const Item& it = its[(size_t) ii];
                f = lo_of.emplace(ii, (int) h_cur.size()).first;
                for (size_t i = 0; i + 1 < it.ids.size(); ++i) {
                    h_cur.push_back(it.ids[i]);
                    h_prv.push_back(i > 0 ? it.ids[i - 1] : -1);
                    h_nxt.push_back(it.ids[i + 1]);
                    if (states) h_xr.push_back(xr[(size_t) ii][i]);
                }
            }
            h_lo[b] = f->second;
            h_hi[b] = f->second + row_j[b];
        }
        const int M = (int) h_cur.size();
        if (M > MMAX) die("a batch's memory is over " + std::to_string(MMAX) + " cells");
        CK(cudaMemcpy(d_cur, h_cur.data(), (size_t) M * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_prv, h_prv.data(), (size_t) M * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_nxt, h_nxt.data(), (size_t) M * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_lo, h_lo.data(), (size_t) B * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_hi, h_hi.data(), (size_t) B * 4, cudaMemcpyHostToDevice));
        if (states) {
            CK(cudaMemcpy(d_xr, h_xr.data(), (size_t) M * 4, cudaMemcpyHostToDevice));
            k_mem_states<<<grid_for((int64_t) M * KW), 256>>>(X, d_xr, Ered, d_cur, d_nxt, M, H, E, Xk, Xv);
        } else {
            k_mem_feats<<<grid_for((int64_t) M * 3 * E), 256>>>(Ered, d_cur, d_prv, d_nxt, M, E, Xk, Xv);
        }
        mm(false, true, M, A, KW, Xk, W(iWk), Km);
        mm(false, true, M, A, VW, Xv, W(iWv), Vm);
        return M;
    };
    // attention of the K*B step rows over the memory: Q, S (softmax weights), C
    const auto attend = [&](const float* Gs, int rows, int M) {
        mm(false, true, rows, A, R, Gs, W(iWq), Q);
        mm(false, true, rows, M, A, Q, Km, S);
        k_att_softmax<<<rows, 256>>>(S, M, B, d_lo, d_hi, ascale);
        mm(false, false, rows, A, M, S, Vm, Cc);
        k_gate<<<std::min(rows, 4096), 256>>>(Gs, Cc, W(iWp), W(ibp), rows, R, A, Ug);
    };

    // one batch: rows idx of X (examples of the set), inputs and targets; train: dropout and the backward pass
    std::vector<int> h_tok((size_t) BK), h_tgt((size_t) BK * TT), h_treal((size_t) BK * TT);
    std::vector<float> h_tq((size_t) BK * TT);
    // step k's targets of the example at position j: the written token (or the model's likeliest tokens at the row before it)
    const auto slots = [&](const Item& it, int j, int k, int* tv, int* tr, float* q) {
        for (int sl = 0; sl < TT; ++sl) {
            tv[sl] = tr[sl] = -1;
            q[sl] = 0.0f;
        }
        const int at = j + 2 + k;
        if (at >= (int) it.ids.size()) return;
        if (picks || it.top_id.empty()) {
            tr[0] = it.ids[(size_t) at];
            tv[0] = vid(tr[0]);
            q[0] = 1.0f;
            return;
        }
        const size_t r0 = (size_t) (at - 1) * TT;
        for (int sl = 0; sl < TT; ++sl) {
            const int32_t id = it.top_id[r0 + sl];
            if (id < 0) continue;
            tr[sl] = id;
            tv[sl] = vid(id);
            q[sl] = it.top_q[r0 + sl];
        }
    };
    const auto batch = [&](const __nv_bfloat16* X, const Set& s, const std::vector<int>& idx, bool train, uint32_t seed) {
        const int b_n = (int) idx.size();
        const float p = train ? a.dropout : 0.0f;
        std::vector<int> row_item((size_t) B), row_j((size_t) B);
        for (int b = 0; b < B; ++b) {
            const int e = b < b_n ? idx[(size_t) b] : idx[0];
            row_item[(size_t) b] = s.item[(size_t) e];
            row_j[(size_t) b] = s.j[(size_t) e];
        }
        for (int k = 0; k < K; ++k)
            for (int b = 0; b < B; ++b) {
                const int e = b < b_n ? idx[(size_t) b] : idx[0];
                const int prev = k == 0 ? s.prev[(size_t) e] : s.tgt[(size_t) e * K + k - 1];
                h_tok[(size_t) k * B + b] = prev < 0 ? V : prev;
                const size_t o = ((size_t) k * B + b) * TT;
                if (b < b_n) {
                    slots(items[(size_t) s.item[(size_t) e]], s.j[(size_t) e], k, h_tgt.data() + o, h_treal.data() + o, h_tq.data() + o);
                } else {
                    for (int sl = 0; sl < TT; ++sl) {
                        h_tgt[o + sl] = h_treal[o + sl] = -1;
                        h_tq[o + sl] = 0.0f;
                    }
                }
            }
        std::vector<int> hi((size_t) B);
        for (int b = 0; b < B; ++b) {
            const int e = b < b_n ? idx[(size_t) b] : idx[0];
            hi[(size_t) b] = s.xi.empty() ? e : s.xi[(size_t) e];
        }
        CK(cudaMemcpy(d_idx, hi.data(), (size_t) B * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tok, h_tok.data(), (size_t) BK * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tgt, h_tgt.data(), h_tgt.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_treal, h_treal.data(), h_treal.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tq, h_tq.data(), h_tq.size() * 4, cudaMemcpyHostToDevice));
        int counted = 0;
        for (size_t i = 0; i < h_tgt.size(); i += (size_t) TT) counted += h_tgt[i] >= 0;
        const int M = att ? memory(items, row_item, row_j, X, xrow) : 0;
        // forward
        k_rows_in<<<grid_for((int64_t) B * H), 256>>>(X, d_idx, B, H, p, seed, Xd);
        mm(false, true, B, 2 * R, H, Xd, W(iWin), Y);
        k_start<<<grid_for((int64_t) B * 2 * R), 256>>>(Y, W(ibin), B, R, p, seed, PH, G0);
        k_gather<<<grid_for((int64_t) BK * H), 256>>>(embd, d_tok, BK, H, Eall);
        mm(false, true, BK, R, H, Eall, W(iWpe), Ep);
        k_bias_drop<<<grid_for((int64_t) BK * R), 256>>>(Ep, W(ibpe), BK, R, p, seed, kSaltE);
        k_build_u<<<grid_for((int64_t) BK * 2 * R), 256>>>(Ep, PH, B, K, R, U);
        mm(false, true, BK, 3 * R, 2 * R, U, W(iWih), GI);
        k_bias_drop<<<grid_for((int64_t) BK * 3 * R), 256>>>(GI, W(ibih), BK, 3 * R, 0.0f, 0, 0);
        for (int k = 0; k < K; ++k) {
            const float* gp = k == 0 ? G0 : Gall + (size_t) (k - 1) * B * R;
            mm(false, true, B, 3 * R, R, gp, W(iWhh), GH);
            k_bias_drop<<<grid_for((int64_t) B * 3 * R), 256>>>(GH, W(ibhh), B, 3 * R, 0.0f, 0, 0);
            const size_t o = (size_t) k * B * R;
            k_gru_fwd<<<grid_for((int64_t) B * R), 256>>>(GI + (size_t) k * B * 3 * R, GH, gp, B, R, Gall + o, Rs + o, Zs + o, Ns + o, GHn + o);
        }
        if (att) attend(Gall, BK, M);
        k_build_oin<<<grid_for((int64_t) BK * WO), 256>>>(Gall, PH, Cc, B, K, R, A, p, seed, Oin);
        mm(false, true, BK, H, WO, Oin, W(iWout), O);
        k_bias_drop<<<grid_for((int64_t) BK * H), 256>>>(O, W(ibout), BK, H, 0.0f, 0, 0);
        mm(false, true, BK, V1, H, O, head, Lg);
        CK(cudaMemset(acc, 0, (1 + 2 * (size_t) K) * 4));
        k_ptr_loss<<<BK, 256>>>(Lg, W(ibias), att ? S : nullptr, dA, d_nxt, d_lo, d_hi, Ug, dUg, d_tgt, d_treal, d_tq, TT, d_vocab, d_vid,
                                V1, M, B, 1.0f / std::max(1, counted), acc);
        if (!train) return counted;
        // backward
        mm(false, false, 1, V1, BK, ones, Lg, G(ibias), 1.0f);
        k_unk_grad<<<grid_for(H), 256>>>(Lg, O, BK, V1, H, G(iUnk));
        mm(false, false, BK, H, V1, Lg, head, dO);
        mm(true, false, H, WO, BK, dO, Oin, G(iWout), 1.0f);
        mm(false, false, 1, H, BK, ones, dO, G(ibout), 1.0f);
        mm(false, false, BK, WO, H, dO, W(iWout), dOin);
        k_split_oin<<<grid_for((int64_t) BK * R + (int64_t) B * R + (int64_t) BK * A), 256>>>(dOin, B, K, R, A, p, seed, dG, dPH, dC);
        if (att) {
            // the gate
            mm(false, false, 1, R, BK, dUg, Gall, G(iWp), 1.0f);
            mm(false, false, 1, A, BK, dUg, Cc, G(iWp) + R, 1.0f);
            mm(false, false, 1, 1, BK, ones, dUg, G(ibp), 1.0f);
            k_gate_bwd<<<grid_for((int64_t) BK * (R + A)), 256>>>(dUg, W(iWp), BK, R, A, dG, dC);
            // C = S Vm: the weights' gradient (beside the copy's, already in dA) and the values'
            mm(false, true, BK, M, A, dC, Vm, dA, 1.0f);
            mm(true, false, M, A, BK, S, dC, dVm);
            k_att_softmax_bwd<<<BK, 256>>>(S, dA, M, B, d_lo, d_hi, ascale);
            // scores = Q Km^T: the query's and the keys' gradients
            mm(false, false, BK, A, M, dA, Km, dQ);
            mm(true, false, M, A, BK, dA, Q, dKm);
            mm(true, false, A, R, BK, dQ, Gall, G(iWq), 1.0f);
            mm(false, false, BK, R, A, dQ, W(iWq), dG, 1.0f);
            mm(true, false, A, KW, M, dKm, Xk, G(iWk), 1.0f);
            mm(true, false, A, VW, M, dVm, Xv, G(iWv), 1.0f);
        }
        CK(cudaMemset(dg, 0, (size_t) B * R * 4));
        for (int k = K - 1; k >= 0; --k) {
            const size_t o = (size_t) k * B * R;
            const float* gp = k == 0 ? G0 : Gall + (size_t) (k - 1) * B * R;
            k_add<<<grid_for((int64_t) B * R), 256>>>(dg, dG + o, (int64_t) B * R);
            k_gru_bwd<<<grid_for((int64_t) B * R), 256>>>(dg, Rs + o, Zs + o, Ns + o, GHn + o, gp, B, R, dGI + (size_t) k * B * 3 * R, dGH, dgp);
            mm(true, false, 3 * R, R, B, dGH, gp, G(iWhh), 1.0f);
            mm(false, false, 1, 3 * R, B, ones, dGH, G(ibhh), 1.0f);
            mm(false, false, B, R, 3 * R, dGH, W(iWhh), dgp, 1.0f);
            std::swap(dg, dgp);
        }
        mm(true, false, 3 * R, 2 * R, BK, dGI, U, G(iWih), 1.0f);
        mm(false, false, 1, 3 * R, BK, ones, dGI, G(ibih), 1.0f);
        mm(false, false, BK, 2 * R, 3 * R, dGI, W(iWih), dU);
        k_split_u<<<grid_for((int64_t) BK * R + (int64_t) B * R), 256>>>(dU, B, K, R, p, seed, dE, dPH);
        mm(true, false, R, H, BK, dE, Eall, G(iWpe), 1.0f);
        mm(false, false, 1, R, BK, ones, dE, G(ibpe), 1.0f);
        k_dstart<<<grid_for((int64_t) B * 2 * R), 256>>>(dPH, dg, G0, B, R, p, seed, D);
        mm(true, false, 2 * R, H, B, D, Xd, G(iWin), 1.0f);
        mm(false, false, 1, 2 * R, B, ones, D, G(ibin), 1.0f);
        return counted;
    };
    // batches of a set: each answer's positions in pieces of up to 32 in a row, the pieces shuffled over the whole set
    // (a batch of 512 positions of one or two answers trains badly: its gradient is one text's), packed B positions a
    // batch with the memory of their answers within MMAX cells
    const int CH = 32;
    const auto batches = [&](const std::vector<Item>& its, const Set& s, bool shuffled) {
        std::vector<std::pair<int, std::vector<int>>> chunks;
        for (size_t ai = 0; ai < s.by_item.size(); ++ai) {
            const std::vector<int>& ex = s.by_item[ai];
            for (size_t c = 0; c < ex.size(); c += CH)
                chunks.push_back({(int) ai, std::vector<int>(ex.begin() + (long) c, ex.begin() + (long) std::min(ex.size(), c + CH))});
        }
        if (shuffled) std::shuffle(chunks.begin(), chunks.end(), rng);
        std::vector<std::vector<int>> out;
        std::vector<int> cur;
        std::unordered_map<int, int> seen;
        int cells = 0;
        for (const auto& [ai, ex] : chunks) {
            const int ii = s.items_of[(size_t) ai];
            const int len = (int) its[(size_t) ii].ids.size() - 1;
            const bool fresh = !seen.count(ii);
            if (!cur.empty() && ((int) (cur.size() + ex.size()) > B || (fresh && cells + len > MMAX))) {
                out.push_back(cur);
                cur.clear();
                seen.clear();
                cells = 0;
            }
            if (!seen.count(ii)) {
                seen[ii] = 1;
                cells += len;
            }
            cur.insert(cur.end(), ex.begin(), ex.end());
        }
        if (!cur.empty()) out.push_back(cur);
        return out;
    };

    // ---- training: AdamW, the gradient norm clipped at 1, one cycle of the rate (cosine up over 5%, then down)
    const auto va_batches = batches(items, va, false);
    const int64_t steps_per_epoch = (int64_t) batches(items, tr, false).size(), total_steps = steps_per_epoch * a.epochs;
    int64_t step = 0;
    float* d_norm = acc + 1 + 2 * K;
    for (int ep = 0; ep < a.epochs; ++ep) {
        double tl = 0.0;
        int nb = 0;
        for (const auto& idx : batches(items, tr, true)) {
            for (const Param& p : P) CK(cudaMemset(p.g, 0, (size_t) p.n * 4));
            const int counted = batch(Xtr, tr, idx, true, (uint32_t) (step * 2654435761u + 17));
            float h_acc = 0.0f;
            CK(cudaMemcpy(&h_acc, acc, 4, cudaMemcpyDeviceToHost));
            tl += h_acc / std::max(1, counted);
            ++nb;
            CK(cudaMemset(d_norm, 0, 4));
            for (const Param& p : P) k_sumsq<<<grid_for(p.n), 256>>>(p.g, p.n, d_norm);
            float sq = 0.0f;
            CK(cudaMemcpy(&sq, d_norm, 4, cudaMemcpyDeviceToHost));
            const float norm = std::sqrt(sq), gscale = norm > 1.0f ? 1.0f / norm : 1.0f;
            const double t = std::min(1.0, (double) step / (double) std::max<int64_t>(1, total_steps - 1)), warm = 0.05;
            const double lo = a.lr / 25.0, end = lo / 1e4;
            const double lr = t < warm ? lo + (a.lr - lo) * 0.5 * (1.0 - std::cos(kPi * t / warm))
                                       : end + (a.lr - end) * 0.5 * (1.0 + std::cos(kPi * (t - warm) / (1.0 - warm)));
            ++step;
            const float bc1 = 1.0f - std::pow(0.9f, (float) step), bc2 = 1.0f - std::pow(0.999f, (float) step);
            for (const Param& p : P) k_adamw<<<grid_for(p.n), 256>>>(p.w, p.g, p.m, p.v, p.n, (float) lr, a.wd, gscale, bc1, bc2);
        }
        double vl = 0.0;
        std::vector<double> right((size_t) K, 0.0), cnt((size_t) K, 0.0);
        for (const auto& idx : va_batches) {
            batch(Xva, va, idx, false, 0);
            std::vector<float> h(1 + 2 * (size_t) K);
            CK(cudaMemcpy(h.data(), acc, h.size() * 4, cudaMemcpyDeviceToHost));
            vl += h[0];
            for (int k = 0; k < K; ++k) {
                right[(size_t) k] += h[1 + 2 * (size_t) k];
                cnt[(size_t) k] += h[2 + 2 * (size_t) k];
            }
        }
        double ctot = 0.0;
        for (double c : cnt) ctot += c;
        std::printf("epoch %d: train loss %.3f, val loss %.3f, val top-1 by step", ep + 1, tl / std::max(1, nb), vl / std::max(1.0, ctot));
        for (int k = 0; k < K; ++k) std::printf(" %.2f", right[(size_t) k] / std::max(1.0, cnt[(size_t) k]));
        std::printf("  [%.0f s]\n", secs());
    }

    // ---- the test answers: greedy drafts after every position, then the drafting loop
    const std::vector<Item>& tits = own_test ? items : titems;
    std::vector<int> test_items;
    for (int i = 0; i < (int) tits.size(); ++i)
        if (!own_test || tits[(size_t) i].set != 1) test_items.push_back(i);
    float* EP = dalloc<float>((size_t) V1 * R);
    mm(false, true, V1, R, H, embd, W(iWpe), EP);
    k_bias_drop<<<grid_for((int64_t) V1 * R), 256>>>(EP, W(ibpe), V1, R, 0.0f, 0, 0);
    {
        struct Pos { int item, q; };
        std::vector<Pos> pos;
        std::vector<uint64_t> offs;
        std::vector<int> prev, pos_x;   // the position's row (in the test rows)
        __nv_bfloat16* Xt = test_gen ? all_rows(tdump, a.test_dump, tits, txrow, nullptr) : nullptr;
        for (int ii : test_items) {
            const Item& it = tits[(size_t) ii];
            for (int q = it.start + 1; q + 1 < (int) it.ids.size(); ++q) {
                if (!it.ok[(size_t) q]) continue;
                const auto r = it.rows.find(q - 1);
                if (r == it.rows.end()) continue;
                pos.push_back({ii, q});
                offs.push_back(r->second);
                pos_x.push_back(test_gen ? txrow[(size_t) ii][(size_t) q - 1] : (int) offs.size() - 1);
                prev.push_back(vid(it.ids[(size_t) q]));
            }
        }
        const int64_t NT = (int64_t) pos.size();
        if (!test_gen) Xt = load_rows(tdump, own_test ? a.dump : a.test_dump, offs);
        std::vector<int> dtok((size_t) NT * K, -1);
        std::vector<float> dprob((size_t) NT * K, 0.0f);
        int* d_cur_tok = dalloc<int>((size_t) B);
        float* d_p = dalloc<float>((size_t) B);
        float* Eb = dalloc<float>((size_t) B * R);
        float* Ub = dalloc<float>((size_t) B * 2 * R);
        float* Gs = dalloc<float>((size_t) 2 * B * R);
        float* GIb = dalloc<float>((size_t) B * 3 * R);
        for (int64_t at = 0; at < NT;) {
            // up to B positions, their answers' memory within MMAX cells
            std::vector<int> row_item, row_j;
            std::unordered_map<int, int> seen;
            int cells = 0, bn = 0;
            while (at + bn < NT && bn < B) {
                const int ii = pos[(size_t) (at + bn)].item;
                const int len = (int) tits[(size_t) ii].ids.size() - 1;
                if (!seen.count(ii)) {
                    if (cells + len > MMAX && bn > 0) break;
                    seen[ii] = 1;
                    cells += len;
                }
                row_item.push_back(ii);
                row_j.push_back(pos[(size_t) (at + bn)].q - 1);
                ++bn;
            }
            std::vector<int> idx((size_t) B), cur((size_t) B);
            for (int b = 0; b < B; ++b) {
                const int pi = (int) (at + std::min(b, bn - 1));
                idx[(size_t) b] = pos_x[(size_t) pi];
                cur[(size_t) b] = prev[(size_t) pi];
            }
            while ((int) row_item.size() < B) {
                row_item.push_back(row_item.back());
                row_j.push_back(row_j.back());
            }
            const int M = att ? memory(tits, row_item, row_j, Xt, txrow) : 0;
            CK(cudaMemcpy(d_idx, idx.data(), (size_t) B * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_cur_tok, cur.data(), (size_t) B * 4, cudaMemcpyHostToDevice));
            k_rows_in<<<grid_for((int64_t) B * H), 256>>>(Xt, d_idx, B, H, 0.0f, 0, Xd);
            mm(false, true, B, 2 * R, H, Xd, W(iWin), Y);
            k_start<<<grid_for((int64_t) B * 2 * R), 256>>>(Y, W(ibin), B, R, 0.0f, 0, PH, G0);
            float* gst = G0;
            for (int k = 0; k < K; ++k) {
                k_gather<<<grid_for((int64_t) B * R), 256>>>(EP, d_cur_tok, B, R, Eb);
                k_build_u<<<grid_for((int64_t) B * 2 * R), 256>>>(Eb, PH, B, 1, R, Ub);
                mm(false, true, B, 3 * R, 2 * R, Ub, W(iWih), GIb);
                k_bias_drop<<<grid_for((int64_t) B * 3 * R), 256>>>(GIb, W(ibih), B, 3 * R, 0.0f, 0, 0);
                mm(false, true, B, 3 * R, R, gst, W(iWhh), GH);
                k_bias_drop<<<grid_for((int64_t) B * 3 * R), 256>>>(GH, W(ibhh), B, 3 * R, 0.0f, 0, 0);
                float* gn = Gs + (size_t) (k & 1) * B * R;
                k_gru_fwd<<<grid_for((int64_t) B * R), 256>>>(GIb, GH, gst, B, R, gn, nullptr, nullptr, nullptr, nullptr);
                gst = gn;
                if (att) attend(gst, B, M);
                k_build_oin<<<grid_for((int64_t) B * WO), 256>>>(gst, PH, Cc, B, 1, R, A, 0.0f, 0, Oin);
                mm(false, true, B, H, WO, Oin, W(iWout), O);
                k_bias_drop<<<grid_for((int64_t) B * H), 256>>>(O, W(ibout), B, H, 0.0f, 0, 0);
                mm(false, true, B, V1, H, O, head, Lg);
                k_ptr_pick<<<B, 256>>>(Lg, W(ibias), att ? S : nullptr, d_nxt, d_lo, d_hi, Ug, d_vocab, d_vid, V1, M, B, d_cur_tok, d_p);
                std::vector<int> ht((size_t) B);
                std::vector<float> hp((size_t) B);
                CK(cudaMemcpy(ht.data(), d_cur_tok, (size_t) B * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hp.data(), d_p, (size_t) B * 4, cudaMemcpyDeviceToHost));
                for (int b = 0; b < bn; ++b) {
                    dtok[(size_t) (at + b) * K + k] = ht[(size_t) b];
                    dprob[(size_t) (at + b) * K + k] = hp[(size_t) b];
                }
                for (int b = 0; b < B; ++b) ht[(size_t) b] = ht[(size_t) b] < 0 ? V : vid(ht[(size_t) b]);   // the next input
                CK(cudaMemcpy(d_cur_tok, ht.data(), (size_t) B * 4, cudaMemcpyHostToDevice));
            }
            at += bn;
        }
        std::unordered_map<int64_t, int64_t> at_of;
        for (int64_t i = 0; i < NT; ++i) at_of[(int64_t) pos[(size_t) i].item * 1000000 + pos[(size_t) i].q] = i;
        int64_t copied = 0, drafts = 0;
        for (int64_t i = 0; i < NT * K; ++i)
            if (dtok[(size_t) i] >= 0) {
                ++drafts;
                copied += vid(dtok[(size_t) i]) == V;   // a token only the copy can give
            }
        std::printf("drafts outside the vocabulary (copied): %.1f%%\n", 100.0 * copied / std::max<int64_t>(1, drafts));
        for (float tau : {0.0f, 0.2f, 0.3f, 0.4f, 0.5f}) {
            int64_t steps_n = 0, kept = 0, drafted = 0;
            for (int ii : test_items) {
                const Item& it = tits[(size_t) ii];
                int q = it.start + 1;
                while (q + 1 < (int) it.ids.size()) {
                    if (!it.ok[(size_t) q]) {
                        ++q;
                        continue;
                    }
                    const auto f = at_of.find((int64_t) ii * 1000000 + q);
                    if (f == at_of.end()) break;
                    const int64_t i = f->second;
                    int L = 0;
                    while (L < K && dprob[(size_t) i * K + L] >= tau && dtok[(size_t) i * K + L] >= 0) ++L;
                    int k = 0;
                    while (k < L && q + 1 + k < (int) it.ids.size() && dtok[(size_t) i * K + k] == it.ids[(size_t) q + 1 + k]) ++k;
                    ++steps_n;
                    kept += k;
                    drafted += L;
                    q += k + 1;
                }
            }
            std::printf("%s, tau %.1f: kept per step %.3f, drafted per step %.2f (%lld steps)\n", own_test ? "held out" : "test", tau,
                        (double) kept / std::max<int64_t>(1, steps_n), (double) drafted / std::max<int64_t>(1, steps_n), (long long) steps_n);
        }
    }
    if (!a.out.empty()) {   // the file, as gru_train.cu writes it
        std::FILE* f = std::fopen(a.out.c_str(), "wb");
        if (!f) die("cannot write " + a.out);
        basalt::spec::GruHeader hd{};
        std::memcpy(hd.magic, basalt::spec::kGruMagic, 4);
        hd.version = basalt::spec::kGruVersion;
        hd.n_embd = (uint32_t) H;
        hd.rank = (uint32_t) R;
        hd.vocab = (uint32_t) V;
        hd.steps = (uint32_t) K;
        std::fwrite(&hd, sizeof hd, 1, f);
        std::fwrite(vocab.data(), 4, vocab.size(), f);
        const auto put = [&](const float* d, size_t n) {
            std::vector<float> h(n);
            CK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost));
            std::fwrite(h.data(), 4, n, f);
        };
        const basalt::spec::GruSizes z(hd);
        if (z.w_out != (size_t) H * WO) die("the drafter file's output layer is not this trainer's");
        put(W(iWin), z.w_in);
        put(W(ibin), z.b_in);
        put(EP, z.emb);
        put(W(iWih), z.w_ih);
        put(W(ibih), z.b_ih);
        put(W(iWhh), z.w_hh);
        put(W(ibhh), z.b_hh);
        put(W(iWout), z.w_out);
        put(W(ibout), z.b_out);
        {
            std::vector<float> h(z.head_bf16);
            CK(cudaMemcpy(h.data(), head, h.size() * 4, cudaMemcpyDeviceToHost));
            std::vector<__nv_bfloat16> b16(h.size());
            for (size_t i = 0; i < h.size(); ++i) b16[i] = __float2bfloat16(h[i]);
            std::fwrite(b16.data(), 2, b16.size(), f);
        }
        put(W(ibias), z.bias);
        std::fclose(f);
        std::printf("wrote %s\n", a.out.c_str());
    }
    std::printf("done [%.0f s]\n", secs());
    return 0;
}
