// tests/kernels/kitty_attn_parity.cpp - attention to Kitty pages (kitty_attn.hpp) against a CPU reference: random keys and
// values coded into blocks by the CPU codec, the reference attends over the decoded pages in double, the kernel's split
// partials merged on the host. The layouts of the decoder models: 32/8 and 24/8 and 12/2 heads at width 128, 32/8 and 14/2
// at 64, with and without boosted channels; windows of 1 to 40 rows. Exit 77 without a GPU.
#include "basalt/kernels/kitty.hpp"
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
    cudaFree(d_pool);
    cudaFree(d_list);
    cudaFree(d_q);
    cudaFree(d_part);
    const bool ok = worst < 6e-3;
    std::printf("heads %2d/%d width %3d boost %-3s rows %2d pages %d splits %d: largest output error %.2e %s\n", nh, nkv, hd,
                boost ? "yes" : "no", rows, pages, splits, worst, ok ? "" : "FAIL");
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
    std::printf("%s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
