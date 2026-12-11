// tests/kernels/gqa_attn128_parity.cpp - the plain attention of the Llama-like decoders at head widths 128 and 64
// (docs/design/families.md): attn_qk_prepare without q/k norms and ungated, with per-pair frequency factors (Llama 3's
// rope_freqs), then gqa_prompt_attn and gqa_decode_attn on the fp16 cache, against a CPU reference in double precision.
// Four geometries: 16 query heads on 8 KV heads (Qwen3-0.6B) and 12 on 2 (Qwen2.5-1.5B) at 128; 14 on 2 (Qwen2.5-0.5B, a
// group of 7 that leaves rows of the prompt tile idle) and 32 on 8 (Llama-3.2-1B) at 64. Exit 77 without a GPU.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/gqa_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {


void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T> T* dev(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    return (T*) p;
}

template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "copy back");
    return h;
}

struct Err {
    double abs = 0;
    void add(double got, double want) { abs = std::max(abs, std::fabs(got - want)); }
};

// one row's heads rotated as the kernel does: NEOX pairs (i, i + HD / 2), the angle the fp32 position times the fp32
// frequency
template <int HD>
void ref_rope(const float* x, int heads, int64_t pos, const std::vector<float>& inv, double* y) {
    for (int h = 0; h < heads; ++h)
        for (int i = 0; i < HD / 2; ++i) {
            const double ang = (double) ((float) pos * inv[(size_t) i]);
            const double a = x[h * HD + i], b = x[h * HD + i + HD / 2];
            y[h * HD + i] = a * std::cos(ang) - b * std::sin(ang);
            y[h * HD + i + HD / 2] = b * std::cos(ang) + a * std::sin(ang);
        }
}

// out[h][d] of one query row over cells [0, visible), the scale 1/sqrt(HD)
// res (optional): cells of block c >> 6 count only when res[c >> 6] is nonzero (the magnifier's paged residency)
template <int HD>
void ref_attn(const float* q, const std::vector<uint16_t>& kc, const std::vector<uint16_t>& vc, int nh, int nkv,
              int64_t visible, double* out, const std::vector<uint8_t>* res = nullptr) {
    for (int h = 0; h < nh; ++h) {
        const int kvh = h / (nh / nkv);
        std::vector<double> s((size_t) visible);
        double mx = -1e300;
        for (int64_t c = 0; c < visible; ++c) {
            if (res && !(*res)[(size_t) (c >> 6)]) {
                s[(size_t) c] = -1e300;
                continue;
            }
            double d = 0;
            for (int i = 0; i < HD; ++i)
                d += (double) q[h * HD + i] * basalt::kernels::f32_from_f16(kc[((size_t) c * nkv + kvh) * HD + i]);
            s[(size_t) c] = d / std::sqrt((double) HD);
            mx = std::max(mx, s[(size_t) c]);
        }
        double l = 0;
        for (auto& x : s) {
            x = x <= -1e299 ? 0.0 : std::exp(x - mx);
            l += x;
        }
        for (int i = 0; i < HD; ++i) {
            double a = 0;
            for (int64_t c = 0; c < visible; ++c) a += s[(size_t) c] * basalt::kernels::f32_from_f16(vc[((size_t) c * nkv + kvh) * HD + i]);
            out[h * HD + i] = a / l;
        }
    }
}

template <int HD>
int run(int nh, int nkv) {
    constexpr int ROT = HD;
    std::mt19937 rng(11 + nh);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int T = 300, W = 4;   // a prompt of 300 positions, then a decode window of 4 rows
    const int64_t cap = 512;
    basalt::kernels::RopeSpec rope;
    rope.rot = ROT;
    rope.theta = 500000.0f;
    std::vector<float> inv(ROT / 2);
    for (int i = 0; i < ROT / 2; ++i) {
        rope.freq_factors[i] = i < 16 ? 1.0f : 1.0f + (float) (i % 7);   // Llama 3 keeps the fast pairs and slows the rest
        inv[(size_t) i] = (float) (std::pow(500000.0, -2.0 * i / ROT) / (double) rope.freq_factors[i]);
    }
    const int R = T + W;
    std::vector<float> q((size_t) R * nh * HD), k((size_t) R * nkv * HD), v(k.size());
    for (auto& x : q) x = nd(rng);
    for (auto& x : k) x = nd(rng);
    for (auto& x : v) x = nd(rng);
    std::vector<int32_t> pos((size_t) R * 3);
    for (int t = 0; t < R; ++t) pos[(size_t) t * 3] = pos[(size_t) t * 3 + 1] = pos[(size_t) t * 3 + 2] = t;
    float *d_q = dev<float>(q.size()), *d_k = dev<float>(k.size()), *d_v = dev<float>(v.size());
    float *d_qo = dev<float>(q.size()), *d_out = dev<float>(q.size());
    int32_t* d_pos = dev<int32_t>(pos.size());
    uint16_t *d_kc = dev<uint16_t>((size_t) cap * nkv * HD), *d_vc = dev<uint16_t>((size_t) cap * nkv * HD);
    float* d_scr = dev<float>(basalt::kernels::gqa_decode_scratch_floats(cap, W, nh, HD));
    ck(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(d_k, k.data(), k.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(d_v, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(d_pos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice), "copy");
    int fails = 0;

    // the prompt: rows 0 .. T-1 prepared (no norms, ungated) and attended
    basalt::kernels::attn_qk_prepare(d_q, d_k, d_v, nullptr, nullptr, 1e-5f, rope, d_pos, T, nh, nkv, d_qo, d_kc, d_vc, 0, nullptr,
                                     HD, false);
    basalt::kernels::gqa_prompt_attn(d_qo, d_kc, d_vc, nh, nkv, 0, T, d_out, nullptr, {}, nullptr, 0, {}, HD);
    // the decode window: rows T .. T+W-1 at positions T.., then their attention over every cell before and among them
    basalt::kernels::attn_qk_prepare(d_q + (size_t) T * nh * HD, d_k + (size_t) T * nkv * HD, d_v + (size_t) T * nkv * HD, nullptr,
                                     nullptr, 1e-5f, rope, d_pos + T * 3, W, nh, nkv, d_qo + (size_t) T * nh * HD, d_kc, d_vc, T,
                                     nullptr, HD, false);
    basalt::kernels::gqa_decode_attn(d_qo + (size_t) T * nh * HD, d_kc, d_vc, nh, nkv, T, W, d_scr, cap, d_out + (size_t) T * nh * HD,
                                     nullptr, nullptr, {}, nullptr, nullptr, {}, nullptr, HD);
    ck(cudaDeviceSynchronize(), "kernels");
    const std::vector<float> qo = down(d_qo, q.size()), out = down(d_out, q.size());
    const std::vector<uint16_t> kc = down(d_kc, (size_t) cap * nkv * HD), vc = down(d_vc, (size_t) cap * nkv * HD);

    // the rotation of q and k (k as the cache holds it, fp16), V stored as it is
    Err eq, ek, ev, ep, ed;
    std::vector<double> y((size_t) std::max(nh, nkv) * HD);
    for (int t = 0; t < R; ++t) {
        ref_rope<HD>(q.data() + (size_t) t * nh * HD, nh, t, inv, y.data());
        for (int i = 0; i < nh * HD; ++i) eq.add(qo[(size_t) t * nh * HD + i], y[(size_t) i]);
        ref_rope<HD>(k.data() + (size_t) t * nkv * HD, nkv, t, inv, y.data());
        for (int i = 0; i < nkv * HD; ++i) {
            ek.add(basalt::kernels::f32_from_f16(kc[(size_t) t * nkv * HD + i]), y[(size_t) i]);
            ev.add(basalt::kernels::f32_from_f16(vc[(size_t) t * nkv * HD + i]), v[(size_t) t * nkv * HD + i]);
        }
    }
    // the attention: every prompt row past a few cells, and every decode row (each sees its own cell and those before)
    std::vector<double> ref((size_t) nh * HD);
    for (int t = 0; t < R; t += (t < T ? 7 : 1)) {
        ref_attn<HD>(qo.data() + (size_t) t * nh * HD, kc, vc, nh, nkv, t + 1, ref.data());
        Err& e = t < T ? ep : ed;
        for (int i = 0; i < nh * HD; ++i) e.add(out[(size_t) t * nh * HD + i], ref[(size_t) i]);
    }
    std::printf("width %d, heads %d/%d: rope q %.2e, k %.2e (fp16), v %.2e; prompt attention %.2e, decode attention %.2e\n", HD, nh, nkv,
                eq.abs, ek.abs, ev.abs, ep.abs, ed.abs);
    if (eq.abs > 1e-3 || ek.abs > 2e-3 || ev.abs > 2e-3) ++fails;
    if (ep.abs > 5e-3) ++fails;   // fp16 q, K, V and P V sums on the tensor cores
    if (ed.abs > 1e-3) ++fails;

    // paged residency: blocks of 64 positions, blocks 1 and 3 archived (not on the card); the prompt and the window again,
    // each row whose own block is on the card against the reference over the resident cells only
    {
        std::vector<uint8_t> res((size_t) (cap >> 6), 1);
        res[1] = res[3] = 0;
        uint8_t* d_res = dev<uint8_t>(res.size());
        ck(cudaMemcpy(d_res, res.data(), res.size(), cudaMemcpyHostToDevice), "copy");
        basalt::kernels::KvFar paged;
        paged.res = d_res;
        paged.res_shift = 6;
        basalt::kernels::gqa_prompt_attn(d_qo, d_kc, d_vc, nh, nkv, 0, T, d_out, nullptr, {}, nullptr, 0, paged, HD);
        basalt::kernels::gqa_decode_attn(d_qo + (size_t) T * nh * HD, d_kc, d_vc, nh, nkv, T, W, d_scr, cap,
                                         d_out + (size_t) T * nh * HD, nullptr, nullptr, {}, nullptr, nullptr, paged, nullptr, HD);
        ck(cudaDeviceSynchronize(), "paged kernels");
        const std::vector<float> out2 = down(d_out, q.size());
        Err epp, edp;
        for (int t = 0; t < R; t += (t < T ? 5 : 1)) {
            if (!res[(size_t) (t >> 6)]) continue;
            ref_attn<HD>(qo.data() + (size_t) t * nh * HD, kc, vc, nh, nkv, t + 1, ref.data(), &res);
            Err& e = t < T ? epp : edp;
            for (int i = 0; i < nh * HD; ++i) e.add(out2[(size_t) t * nh * HD + i], ref[(size_t) i]);
        }
        std::printf("  paged (blocks 1, 3 archived): prompt attention %.2e, decode attention %.2e\n", epp.abs, edp.abs);
        if (epp.abs > 5e-3 || edp.abs > 1e-3) ++fails;
        cudaFree(d_res);
    }
    for (void* p : {(void*) d_q, (void*) d_k, (void*) d_v, (void*) d_qo, (void*) d_out, (void*) d_pos, (void*) d_kc, (void*) d_vc,
                    (void*) d_scr})
        cudaFree(p);
    return fails;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    // Qwen3-0.6B, Qwen2.5-1.5B (128 wide); Qwen2.5-0.5B (a group of 7: the prompt tile leaves rows idle), Llama-3.2-1B (64)
    const int fails = run<128>(16, 8) + run<128>(12, 2) + run<64>(14, 2) + run<64>(32, 8);
    std::printf("%s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
