// tests/kernels/kitty_encode_parity.cpp - the card's Kitty page encoder (kitty_attn.hpp kitty_encode_page) against the CPU
// encoder (kitty.hpp encode_block_f16), byte for byte: pages of a pooled cache laid out as the far tier's (a position's
// record holds every layer's K and V side by side, with a gap), head widths 128 and 64, with and without boosted
// channels, and pages built to catch the corners: normal values, a channel and a row of one value (scale 0), whole
// channels of zeros (sums that tie), huge and tiny values (fp16 overflow and subnormals), and the cache's own fp16 grid.
// Exit 77 without a GPU.
#include "basalt/kernels/kitty.hpp"
#include "basalt/kernels/kitty_attn.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace kt = basalt::kernels::kitty;

enum Kind { Normal, Constant, ZeroChannels, Extremes, Grid };

int run(int n_attn, int n_kv, int hd, bool boost, Kind kind, unsigned seed) {
    const int nb = boost ? kt::boost(hd) : 0;
    const kt::Layout L = kt::layout(hd, nb);
    const int page = 3;                                    // the page coded: positions [384, 512)
    const int positions = (page + 1) * kt::kPage;
    const int64_t gap = 96;                                // bytes between the layers' parts of a record
    std::vector<int64_t> k_off((size_t) n_attn), v_off((size_t) n_attn);
    int64_t at = 32;
    for (int a = 0; a < n_attn; ++a) {
        k_off[(size_t) a] = at;
        at += (int64_t) n_kv * hd * 2 + gap;
        v_off[(size_t) a] = at;
        at += (int64_t) n_kv * hd * 2 + gap;
    }
    const int64_t stride = at;
    std::vector<uint8_t> cells((size_t) positions * stride, 0);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> bits16(0, 0x7BFF);
    for (int p = 0; p < positions; ++p)
        for (int a = 0; a < n_attn; ++a)
            for (int part = 0; part < 2; ++part)
                for (int h = 0; h < n_kv; ++h)
                    for (int d = 0; d < hd; ++d) {
                        float x = nd(rng) * (part ? 0.7f : 2.5f) + (d % 7 == 0 ? 3.0f : 0.0f);
                        if (kind == Constant && (d == 5 || p % kt::kPage == 9)) x = 1.25f;
                        if (kind == ZeroChannels && d % 3 == 0) x = 0.0f;
                        if (kind == Extremes) x = (d % 5 == 0) ? x * 60000.0f : (d % 5 == 1 ? x * 1e-6f : x);
                        uint16_t hv = kt::float_to_half(x);
                        if (kind == Grid) hv = (uint16_t) (bits16(rng) | ((rng() & 1u) << 15));
                        const int64_t off = (int64_t) p * stride + (part ? v_off : k_off)[(size_t) a] + (int64_t) (h * hd + d) * 2;
                        std::memcpy(&cells[(size_t) off], &hv, 2);
                    }
    // the CPU's blocks
    std::vector<uint8_t> want((size_t) n_attn * n_kv * L.size, 0);
    const size_t row = (size_t) stride / 2;
    const uint8_t* pg = cells.data() + (size_t) page * kt::kPage * stride;
    for (int a = 0; a < n_attn; ++a)
        for (int h = 0; h < n_kv; ++h) {
            const uint16_t* k = reinterpret_cast<const uint16_t*>(pg + k_off[(size_t) a]) + (size_t) h * hd;
            const uint16_t* v = reinterpret_cast<const uint16_t*>(pg + v_off[(size_t) a]) + (size_t) h * hd;
            kt::encode_block_f16(L, k, row, v, row, 0, kt::kPage, want.data() + (size_t) (a * n_kv + h) * L.size);
        }
    // the card's
    uint8_t *d_cells = nullptr, *d_out = nullptr;
    int64_t *d_k = nullptr, *d_v = nullptr;
    if (cudaMalloc(&d_cells, cells.size()) != cudaSuccess || cudaMalloc(&d_out, want.size()) != cudaSuccess ||
        cudaMalloc(&d_k, k_off.size() * 8) != cudaSuccess || cudaMalloc(&d_v, v_off.size() * 8) != cudaSuccess) {
        std::printf("cudaMalloc failed\n");
        return 1;
    }
    cudaMemcpy(d_cells, cells.data(), cells.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, k_off.data(), k_off.size() * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, v_off.data(), v_off.size() * 8, cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0xA5, want.size());   // every byte must be written
    const bool ok = basalt::kernels::kitty_encode_page(d_cells, stride, (int64_t) page * kt::kPage, d_k, d_v, n_attn, n_kv, hd, nb,
                                                       d_out, nullptr);
    std::vector<uint8_t> got(want.size());
    const cudaError_t e = cudaDeviceSynchronize();
    cudaMemcpy(got.data(), d_out, got.size(), cudaMemcpyDeviceToHost);
    cudaFree(d_cells);
    cudaFree(d_out);
    cudaFree(d_k);
    cudaFree(d_v);
    static const char* names[] = {"normal", "constant", "zero channels", "extremes", "fp16 grid"};
    if (!ok || e != cudaSuccess) {
        std::printf("FAIL %d layers %d/%d hd %d boost %d %s: the launch failed (%s)\n", n_attn, n_kv, n_kv, hd, boost, names[kind],
                    cudaGetErrorString(e));
        return 1;
    }
    size_t diff = 0, first = got.size();
    for (size_t i = 0; i < got.size(); ++i)
        if (got[i] != want[i]) {
            ++diff;
            if (first == got.size()) first = i;
        }
    if (diff) {
        const size_t b = first / L.size, o = first % L.size;
        std::printf("FAIL hd %d boost %d %s: %zu of %zu bytes differ, the first in block %zu at byte %zu (kmeta %zu vmeta %zu "
                    "klo %zu khi %zu vc %zu)\n", hd, boost, names[kind], diff, got.size(), b, o, L.kmeta, L.vmeta, L.klo, L.khi,
                    L.vc);
        return 1;
    }
    std::printf("ok   hd %3d boost %d %-13s %d layers x %d heads: %zu bytes equal\n", hd, boost, names[kind], n_attn, n_kv,
                got.size());
    return 0;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    int fails = 0;
    unsigned seed = 1;
    for (int hd : {128, 64})
        for (bool boost : {true, false})
            for (Kind k : {Normal, Constant, ZeroChannels, Extremes, Grid}) fails += run(3, hd == 128 ? 8 : 2, hd, boost, k, seed++);
    std::printf(fails ? "%d FAILED\n" : "all equal\n", fails);
    return fails ? 1 : 0;
}
