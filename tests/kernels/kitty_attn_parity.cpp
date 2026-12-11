// tests/kernels/kitty_attn_parity.cpp - attention to Kitty pages (kitty_attn.hpp) against a CPU reference: random keys and
// values coded into blocks by the CPU codec, the reference attends over the decoded pages in double, the kernel's split
// partials merged on the host. The layouts of the decoder models: 32/8 and 24/8 and 12/2 heads at width 128, 32/8 and 14/2
// at 64, with and without boosted channels; windows of 1 to 40 rows. Exit 77 without a GPU.
#include "basalt/kernels/kitty.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/kitty_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

namespace kt = basalt::kernels::kitty;

template <class T>
T* dev(size_t n) {
    T* p = nullptr;
    if (cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)) != cudaSuccess) {
        std::printf("cudaMalloc failed\n");
        std::exit(1);
    }
    return p;
}

int run(int nh, int nkv, int hd, bool boost, int rows, int pages, int splits) {
    std::mt19937 rng((unsigned) (nh * 131 + hd * 7 + rows + (boost ? 1000 : 0)));
    std::normal_distribution<float> nd(0.f, 1.f);
    const kt::Layout L = kt::layout(hd, boost ? kt::boost(hd) : 0);
    const int slots = pages + 3;   // the pool holds more slots than the list names, in another order
    std::vector<uint8_t> pool((size_t) slots * nkv * L.size, 0);
    std::vector<int32_t> list(1 + pages);
    list[0] = pages;
    std::vector<int> perm(slots);
    for (int i = 0; i < slots; ++i) perm[(size_t) i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);   // the pages in slots of another order, each its own
    // decoded keys and values of the listed pages: [page][kv head][row][hd]
    std::vector<float> dk((size_t) pages * nkv * kt::kPage * hd), dv(dk.size());
    for (int p = 0; p < pages; ++p) {
        list[(size_t) 1 + p] = perm[(size_t) p];
        for (int h = 0; h < nkv; ++h) {
            std::vector<float> k((size_t) kt::kPage * hd), v(k.size());
            for (int r = 0; r < kt::kPage; ++r)
                for (int c = 0; c < hd; ++c) {
                    k[(size_t) r * hd + c] = nd(rng) * (c % 9 == 0 ? 3.0f : 1.0f);   // a few loud channels for the boost
                    v[(size_t) r * hd + c] = nd(rng);
                }
            uint8_t* blk = pool.data() + ((size_t) perm[(size_t) p] * nkv + h) * L.size;
            kt::encode_block(L, k.data(), hd, v.data(), hd, 0, kt::kPage, blk);
            kt::decode_block(L, blk, 0, kt::kPage, dk.data() + (((size_t) p * nkv + h) * kt::kPage) * hd,
                             dv.data() + (((size_t) p * nkv + h) * kt::kPage) * hd);
        }
    }
    std::vector<float> q((size_t) rows * nh * hd);
    for (auto& x : q) x = nd(rng);
    const float scale_log2 = (float) (1.0 / std::sqrt((double) hd) * 1.4426950408889634);
    const int s0 = 1, stride = s0 + splits + 1;
    uint8_t* d_pool = dev<uint8_t>(pool.size());
    int32_t* d_list = dev<int32_t>(list.size());
    float* d_q = dev<float>(q.size());
    float* d_part = dev<float>((size_t) rows * nh * stride * (hd + 2));
    cudaMemcpy(d_pool, pool.data(), pool.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_list, list.data(), list.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(d_part, 0, (size_t) rows * nh * stride * (hd + 2) * 4);
    basalt::kernels::KittyPages kp;
    kp.pool = d_pool;
    kp.list = d_list;
    kp.cap = pages;
    kp.splits = splits;
    kp.n_boost = L.n_boost;
    basalt::kernels::kitty_attn_partials(d_q, rows, nh, nkv, hd, scale_log2, kp, d_part, stride, s0, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("kernel failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    std::vector<float> part((size_t) rows * nh * stride * (hd + 2));
    cudaMemcpy(part.data(), d_part, part.size() * 4, cudaMemcpyDeviceToHost);
    double worst = 0.0;
    const int G = nh / nkv;
    std::vector<double> ref_score((size_t) slots, 0.0);   // the probe's reference: each page's share, over rows and heads
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < nh; ++h) {
            const int kvh = h / G;
            // the reference: softmax over every listed page's rows (fp16 queries as the kernel rounds them)
            std::vector<double> s((size_t) pages * kt::kPage);
            double mx = -1e300;
            for (int p = 0; p < pages; ++p)
                for (int i = 0; i < kt::kPage; ++i) {
                    double d = 0;
                    const float* kr = dk.data() + (((size_t) p * nkv + kvh) * kt::kPage + i) * hd;
                    for (int c = 0; c < hd; ++c) {
                        const float q16 = kt::half_to_float(kt::float_to_half(q[((size_t) r * nh + h) * hd + c] * scale_log2));
                        d += (double) q16 * kr[c];
                    }
                    s[(size_t) p * kt::kPage + i] = d;
                    mx = std::max(mx, d);
                }
            double l = 0;
            for (auto& x : s) l += (x = std::exp2(x - mx));
            for (int p = 0; p < pages; ++p) {
                double sp = 0;
                for (int i = 0; i < kt::kPage; ++i) sp += s[(size_t) p * kt::kPage + i];
                ref_score[(size_t) perm[(size_t) p]] += sp / l;
            }
            // the kernel: its splits' slots merged
            const float* pr = part.data() + ((size_t) r * nh + h) * stride * (hd + 2);
            double M = -1e300;
            for (int c = 0; c < splits; ++c) M = std::max(M, (double) pr[(size_t) (s0 + c) * (hd + 2)]);
            double kl = 0;
            std::vector<double> ka((size_t) hd, 0.0);
            for (int c = 0; c < splits; ++c) {
                const float* sl = pr + (size_t) (s0 + c) * (hd + 2);
                const double wgt = std::exp2((double) sl[0] - M);
                kl += sl[1] * wgt;
                for (int d = 0; d < hd; ++d) ka[(size_t) d] += sl[2 + d] * wgt;
            }
            for (int d = 0; d < hd; ++d) {
                double a = 0;
                for (int p = 0; p < pages; ++p)
                    for (int i = 0; i < kt::kPage; ++i)
                        a += s[(size_t) p * kt::kPage + i] * dv[(((size_t) p * nkv + kvh) * kt::kPage + i) * hd + d];
                worst = std::max(worst, std::fabs(ka[(size_t) d] / kl - a / l));
            }
        }
    // the probe: each page alone, its share summed into its slot's score
    double probe_worst = 0.0;
    {
        float* d_ml = dev<float>((size_t) 2 * pages * rows * nh);
        float* d_score = dev<float>((size_t) slots);
        cudaMemset(d_score, 0, (size_t) slots * 4);
        basalt::kernels::KittyPages pk = kp;
        pk.splits = pages;
        basalt::kernels::kitty_attn_probe(d_q, rows, nh, nkv, hd, scale_log2, pk, d_ml, d_score, nullptr);
        std::vector<float> score((size_t) slots);
        if (cudaMemcpy(score.data(), d_score, score.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::printf("probe failed: %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        for (int i = 0; i < slots; ++i) probe_worst = std::max(probe_worst, std::fabs(score[(size_t) i] - ref_score[(size_t) i]) / (rows * nh));
        cudaFree(d_ml);
        cudaFree(d_score);
    }
    cudaFree(d_pool);
    cudaFree(d_list);
    cudaFree(d_q);
    cudaFree(d_part);
    const bool ok = worst < 6e-3 && probe_worst < 1e-3;
    std::printf("heads %2d/%d width %3d boost %-3s rows %2d pages %d splits %d: largest output error %.2e, probe %.2e %s\n", nh, nkv,
                hd, boost ? "yes" : "no", rows, pages, splits, worst, probe_worst, ok ? "" : "FAIL");
    return ok ? 0 : 1;
}

// The whole call: positions [0, F) as Kitty pages (their cells off the card: NaN, never read), [F, N) as exact fp16 cells.
// A decode window of W rows at the end and a prompt chunk over [F, N) (in parts of 50 rows) against the reference over
// the decoded pages and the exact cells each row sees.
int run_combined(int nh, int nkv, int hd, bool boost) {
    std::mt19937 rng((unsigned) (nh * 17 + hd + (boost ? 5 : 0)));
    std::normal_distribution<float> nd(0.f, 1.f);
    const kt::Layout L = kt::layout(hd, boost ? kt::boost(hd) : 0);
    const int pages = 3, F = pages * kt::kPage, H = 140, N = F + H, W = 4, G = nh / nkv;
    const int64_t cap = N + 64;
    std::vector<float> k((size_t) N * nkv * hd), v(k.size());
    for (auto& x : k) x = nd(rng);
    for (auto& x : v) x = nd(rng);
    // the pages: slot = page, blocks [slot][kv head]
    std::vector<uint8_t> pool((size_t) pages * nkv * L.size);
    std::vector<float> rk(k), rv(v);   // what the reference reads: the pages decoded, the cells as fp16
    for (int pg = 0; pg < pages; ++pg)
        for (int h = 0; h < nkv; ++h) {
            std::vector<float> pk((size_t) kt::kPage * hd), pv(pk.size()), dk(pk.size()), dv(pk.size());
            for (int r = 0; r < kt::kPage; ++r)
                for (int c = 0; c < hd; ++c) {
                    pk[(size_t) r * hd + c] = k[(((size_t) pg * kt::kPage + r) * nkv + h) * hd + c];
                    pv[(size_t) r * hd + c] = v[(((size_t) pg * kt::kPage + r) * nkv + h) * hd + c];
                }
            uint8_t* blk = pool.data() + ((size_t) pg * nkv + h) * L.size;
            kt::encode_block(L, pk.data(), hd, pv.data(), hd, 0, kt::kPage, blk);
            kt::decode_block(L, blk, 0, kt::kPage, dk.data(), dv.data());
            for (int r = 0; r < kt::kPage; ++r)
                for (int c = 0; c < hd; ++c) {
                    rk[(((size_t) pg * kt::kPage + r) * nkv + h) * hd + c] = dk[(size_t) r * hd + c];
                    rv[(((size_t) pg * kt::kPage + r) * nkv + h) * hd + c] = dv[(size_t) r * hd + c];
                }
        }
    std::vector<uint16_t> kc((size_t) cap * nkv * hd, 0x7E00), vc(kc.size(), 0x7E00);   // NaN where no cell is
    for (size_t i = (size_t) F * nkv * hd; i < (size_t) N * nkv * hd; ++i) {
        kc[i] = kt::float_to_half(k[i]);
        vc[i] = kt::float_to_half(v[i]);
        rk[i] = kt::half_to_float(kc[i]);
        rv[i] = kt::half_to_float(vc[i]);
    }
    std::vector<uint8_t> res((size_t) (cap + 63) / 64, 1);
    for (int b = 0; b < F / 64; ++b) res[(size_t) b] = 0;
    std::vector<int32_t> list(1 + pages);
    list[0] = pages;
    for (int i = 0; i < pages; ++i) list[(size_t) 1 + i] = i;
    std::vector<float> q((size_t) H * nh * hd);
    for (auto& x : q) x = nd(rng);

    uint16_t *d_kc = dev<uint16_t>(kc.size()), *d_vc = dev<uint16_t>(vc.size());
    uint8_t *d_pool = dev<uint8_t>(pool.size()), *d_res = dev<uint8_t>(res.size());
    int32_t* d_list = dev<int32_t>(list.size());
    float *d_q = dev<float>(q.size()), *d_out = dev<float>(q.size());
    const int splits = 2;
    float* d_scr = dev<float>(basalt::kernels::gqa_decode_scratch_floats(cap, W, nh, hd, splits));
    float* d_ks = dev<float>((size_t) 50 * nh * (hd + 2));
    cudaMemcpy(d_kc, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vc, vc.data(), vc.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pool, pool.data(), pool.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_res, res.data(), res.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_list, list.data(), list.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
    basalt::kernels::KvFar paged;
    paged.res = d_res;
    paged.res_shift = 6;
    basalt::kernels::KittyPages kp;
    kp.pool = d_pool;
    kp.list = d_list;
    kp.cap = pages;
    kp.splits = splits;
    kp.n_boost = L.n_boost;
    const auto ref = [&](const float* qr, int64_t last, double* o) {   // one row: pages and cells up to position last
        for (int h = 0; h < nh; ++h) {
            const int kvh = h / G;
            std::vector<double> sc((size_t) last + 1);
            double mx = -1e300;
            for (int64_t c = 0; c <= last; ++c) {
                double d = 0;
                for (int i = 0; i < hd; ++i) d += (double) qr[(size_t) h * hd + i] * rk[((size_t) c * nkv + kvh) * hd + i];
                sc[(size_t) c] = d / std::sqrt((double) hd);
                mx = std::max(mx, sc[(size_t) c]);
            }
            double l = 0;
            for (auto& x : sc) l += (x = std::exp(x - mx));
            for (int i = 0; i < hd; ++i) {
                double a = 0;
                for (int64_t c = 0; c <= last; ++c) a += sc[(size_t) c] * rv[((size_t) c * nkv + kvh) * hd + i];
                o[(size_t) h * hd + i] = a / l;
            }
        }
    };
    std::vector<double> o((size_t) nh * hd);
    // decode: the last W rows (positions N - W ..), queries q rows H - W ..
    basalt::kernels::gqa_decode_attn(d_q + (size_t) (H - W) * nh * hd, d_kc, d_vc, nh, nkv, N - W, W, d_scr, cap, d_out, nullptr,
                                     nullptr, {}, nullptr, nullptr, paged, nullptr, hd, &kp);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("decode failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    std::vector<float> out((size_t) W * nh * hd);
    cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost);
    double ed = 0;
    for (int t = 0; t < W; ++t) {
        ref(q.data() + (size_t) (H - W + t) * nh * hd, N - W + t, o.data());
        for (int i = 0; i < nh * hd; ++i) ed = std::max(ed, std::fabs(out[(size_t) t * nh * hd + i] - o[(size_t) i]));
    }
    // the prompt chunk over [F, N) in parts of 50 rows
    basalt::kernels::gqa_prompt_attn(d_q, d_kc, d_vc, nh, nkv, F, H, d_out, nullptr, {}, nullptr, 0, paged, hd, &kp, d_ks, 50);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("prompt failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    out.resize((size_t) H * nh * hd);
    cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost);
    double ep = 0;
    for (int t = 0; t < H; t += 3) {
        ref(q.data() + (size_t) t * nh * hd, F + t, o.data());
        for (int i = 0; i < nh * hd; ++i) ep = std::max(ep, std::fabs(out[(size_t) t * nh * hd + i] - o[(size_t) i]));
    }
    for (void* ptr : {(void*) d_kc, (void*) d_vc, (void*) d_pool, (void*) d_res, (void*) d_list, (void*) d_q, (void*) d_out,
                      (void*) d_scr, (void*) d_ks})
        cudaFree(ptr);
    const bool ok = ed < 6e-3 && ep < 8e-3 && !std::isnan(ed) && !std::isnan(ep);
    std::printf("combined %2d/%d width %3d boost %-3s: decode %.2e, prompt %.2e %s\n", nh, nkv, hd, boost ? "yes" : "no", ed, ep,
                ok ? "" : "FAIL");
    return ok ? 0 : 1;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    int fails = 0;
    // Qwen3-8B (32/8, 128), Llama-3.2-3B (24/8), Qwen2.5-1.5B (12/2), Llama-3.2-1B (32/8, 64), Qwen2.5-0.5B (14/2, 64)
    fails += run(32, 8, 128, true, 1, 5, 2);
    fails += run(32, 8, 128, true, 8, 7, 3);
    fails += run(32, 8, 128, false, 40, 4, 1);
    fails += run(24, 8, 128, true, 5, 3, 2);
    fails += run(12, 2, 128, true, 9, 6, 4);
    fails += run(32, 8, 64, true, 1, 5, 2);
    fails += run(32, 8, 64, false, 33, 4, 2);
    fails += run(14, 2, 64, true, 8, 6, 3);
    // four tiles in one block and several blocks, with and without boost
    fails += run(32, 8, 128, true, 16, 4, 1);
    fails += run(32, 8, 128, false, 16, 4, 1);
    fails += run(32, 8, 128, true, 40, 4, 1);
    fails += run(32, 8, 128, false, 12, 4, 1);
    fails += run(32, 8, 128, false, 20, 4, 1);
    // the whole call: pages + cells, decode and prompt
    fails += run_combined(32, 8, 128, true);
    fails += run_combined(24, 8, 128, false);
    fails += run_combined(32, 8, 64, true);
    fails += run_combined(14, 2, 64, true);
    std::printf("%s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
