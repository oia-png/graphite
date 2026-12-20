// tests/kernels/tile_gemm_test.cu - the tile product of Q4_K and Q6_K matrices (include/basalt/kernels/tile_gemm.hpp).
//
//   tile_gemm_test          correctness, for each format: random matrices and activations (Q8_1 from native_quantize_q8_1);
//                           every output against a float64 sum of the same integers and scales; every token's output
//                           in windows of 2..16 bit for bit its output alone, in windows of 17..128 its output in a window
//                           of 128 (the wide kernel's calls of 64); the card's repacker byte for byte the
//                           CPU converter's tiles; MMVQ's output beside it (informational)
//   tile_gemm_test --bench  GB/s of the tile product (1 to 128 tokens) and of MMVQ (1, 8) on the matrices of
//                           Qwen3-8B and Llama-3.2-3B in the types Q4_K_M gives them, against a read-only kernel's
//                           GB/s (the card's ceiling); each matrix cycles through copies larger than the L2 so its
//                           bytes come from memory
//   tile_gemm_test --one ROWS COLS TOKENS [q6]   one product 5 times (for a profiler)
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/tile_format.hpp"
#include "basalt/kernels/tile_gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <cstring>
#include <random>
#include <vector>

namespace tf = basalt::kernels::tiles;

namespace {

int failures = 0;
cudaStream_t g_st = nullptr;   // the engine's kernels want an explicit stream
#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                                 \
            std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

void check(bool ok, const char* what, double a = 0, double b = 0) {
    if (ok) return;
    if (++failures <= 20) std::printf("FAIL %s (%g %g)\n", what, a, b);
}

uint16_t to_half(float f) {
    const __half h = __float2half(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}
float from_half(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, 2);
    return __half2float(h);
}

struct Fmt {
    tf::Format f;
    const char* name;
    int block_bytes;   // a GGUF super-block
    int ggml_type;
};
const Fmt kQ4K{tf::Format::Q4K, "Q4_K", tf::kQ4KBytes, 12};
const Fmt kQ6K{tf::Format::Q6K, "Q6_K", tf::kQ6KBytes, 14};

// a Q4_K matrix like a real one: random 4-bit weights and 6-bit scales, d and dmin small positive FP16
std::vector<uint8_t> random_q4k(int64_t rows, int64_t cols, std::mt19937& rng) {
    std::vector<uint8_t> q((size_t) rows * (size_t) (cols / 256) * 144);
    std::uniform_real_distribution<float> du(0.0005f, 0.004f);
    for (size_t at = 0; at < q.size(); at += 144) {
        const uint16_t d = to_half(du(rng)), m = to_half(du(rng));
        std::memcpy(&q[at], &d, 2);
        std::memcpy(&q[at + 2], &m, 2);
        for (int i = 4; i < 144; ++i) q[at + i] = (uint8_t) (rng() & 0xFF);
    }
    return q;
}

// a Q6_K matrix: random 6-bit weights and int8 scales, d small positive FP16
std::vector<uint8_t> random_q6k(int64_t rows, int64_t cols, std::mt19937& rng) {
    std::vector<uint8_t> q((size_t) rows * (size_t) (cols / 256) * tf::kQ6KBytes);
    std::uniform_real_distribution<float> du(0.0005f, 0.004f);
    for (size_t at = 0; at < q.size(); at += tf::kQ6KBytes) {
        for (int i = 0; i < 208; ++i) q[at + i] = (uint8_t) (rng() & 0xFF);
        const uint16_t d = to_half(du(rng));
        std::memcpy(&q[at + 208], &d, 2);
    }
    return q;
}
std::vector<uint8_t> random_raw(const Fmt& F, int64_t rows, int64_t cols, std::mt19937& rng) {
    return F.f == tf::Format::Q4K ? random_q4k(rows, cols, rng) : random_q6k(rows, cols, rng);
}
// the CPU converter's tile arrays
void to_tiles(const Fmt& F, const std::vector<uint8_t>& raw, int64_t rows, int64_t cols, std::vector<uint8_t>& wt,
              std::vector<uint8_t>& st) {
    if (F.f == tf::Format::Q4K) {
        const tf::Q4KTileSizes sz = tf::q4k_tile_sizes(rows, cols);
        wt.assign(sz.weight_bytes, 0);
        st.assign(sz.scale_bytes, 0);
        tf::q4k_to_tiles(raw.data(), rows, cols, wt.data(), st.data(), 0, sz.row_tiles);
    } else {
        const tf::Q6KTileSizes sz = tf::q6k_tile_sizes(rows, cols);
        wt.assign(sz.weight_bytes, 0);
        st.assign(sz.scale_bytes, 0);
        tf::q6k_to_tiles(raw.data(), rows, cols, wt.data(), st.data(), 0, sz.row_tiles);
    }
}

// Q6_K's float64 reference: each scale group of 16 values an exact integer sum of (q - 32) * x times d * sc * d8
std::vector<double> reference_q6k(const std::vector<uint8_t>& w, int64_t rows, int64_t cols, const std::vector<uint8_t>& xq, int tokens) {
    std::vector<double> y((size_t) tokens * (size_t) rows, 0.0);
    const int64_t supers = cols / 256, xblocks = cols / 32;
    for (int t = 0; t < tokens; ++t)
        for (int64_t r = 0; r < rows; ++r) {
            double sum = 0.0;
            for (int64_t sb = 0; sb < supers; ++sb) {
                const uint8_t* b = w.data() + ((size_t) r * (size_t) supers + (size_t) sb) * tf::kQ6KBytes;
                uint16_t dh;
                std::memcpy(&dh, b + 208, 2);
                const double d = from_half(dh);
                for (int k16 = 0; k16 < 16; ++k16) {
                    const uint8_t* xb = xq.data() + ((size_t) t * (size_t) xblocks + (size_t) (sb * 8 + k16 / 2)) * 36;
                    uint16_t d8h;
                    std::memcpy(&d8h, xb, 2);
                    const auto* xi = reinterpret_cast<const int8_t*>(xb + 4 + 16 * (k16 % 2));
                    long long S = 0;
                    for (int i = 0; i < 16; ++i) {
                        const int k = 16 * k16 + i, n = k / 128, kk = k % 128, part = kk / 32, l = kk % 32;
                        const uint8_t ql = b[64 * n + l + (part & 1) * 32], qh = b[128 + 32 * n + l];
                        const int q = ((part < 2 ? ql : ql >> 4) & 0xF) | (((qh >> (2 * part)) & 3) << 4);
                        S += (long long) (q - 32) * xi[i];
                    }
                    sum += d * (double) (int8_t) b[192 + k16] * (double) from_half(d8h) * (double) S;
                }
            }
            y[(size_t) t * (size_t) rows + (size_t) r] = sum;
        }
    return y;
}

// the float64 reference: the same integer sums and scales the kernel uses, the minimum's term from each Q8_1 block's sum (as
// the device wrote them)
std::vector<double> reference(const std::vector<uint8_t>& w, int64_t rows, int64_t cols, const std::vector<uint8_t>& xq, int tokens) {
    std::vector<double> y((size_t) tokens * (size_t) rows, 0.0);
    const int64_t supers = cols / 256, xblocks = cols / 32;
    for (int t = 0; t < tokens; ++t)
        for (int64_t r = 0; r < rows; ++r) {
            double sum = 0.0;
            for (int64_t sb = 0; sb < supers; ++sb) {
                const uint8_t* b = w.data() + ((size_t) r * (size_t) supers + (size_t) sb) * 144;
                uint16_t dh, mh;
                std::memcpy(&dh, b, 2);
                std::memcpy(&mh, b + 2, 2);
                const double d = from_half(dh), dmin = from_half(mh);
                const uint8_t* sc = b + 4;
                for (int j = 0; j < 8; ++j) {
                    uint8_t s, m;
                    if (j < 4) {
                        s = sc[j] & 63;
                        m = sc[j + 4] & 63;
                    } else {
                        s = (uint8_t) ((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4));
                        m = (uint8_t) ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
                    }
                    const uint8_t* xb = xq.data() + ((size_t) t * (size_t) xblocks + (size_t) (sb * 8 + j)) * 36;
                    uint16_t d8h, s8h;
                    std::memcpy(&d8h, xb, 2);
                    std::memcpy(&s8h, xb + 2, 2);
                    const double d8 = from_half(d8h), s8 = from_half(s8h);   // Q8_1's scale and the block's sum
                    const auto* xi = reinterpret_cast<const int8_t*>(xb + 4);
                    long long S = 0, A = 0;
                    for (int i = 0; i < 32; ++i) {
                        const int c = j / 2, x = (j % 2) * 32 + i;
                        const uint8_t byte = b[16 + 32 * c + (x % 32)];
                        const int v = x < 32 ? (byte & 0xF) : (byte >> 4);
                        S += (long long) v * xi[i];
                        A += xi[i];
                    }
                    sum += d * s * d8 * (double) S - dmin * m * s8;
                    (void) A;
                }
            }
            y[(size_t) t * (size_t) rows + (size_t) r] = sum;
        }
    return y;
}

struct Dev {
    void *raw = nullptr, *w = nullptr, *s = nullptr, *x = nullptr, *xq = nullptr;
    float *y = nullptr, *y1 = nullptr, *ws = nullptr;
    int* tickets = nullptr;
};

int sm_count() {
    int dev = 0, sms = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    return sms;
}

void correctness(const Fmt& F, int64_t rows, int64_t cols, std::mt19937& rng) {
    const int sms = sm_count();
    const std::vector<uint8_t> raw = random_raw(F, rows, cols, rng);
    std::vector<uint8_t> wt, st;
    to_tiles(F, raw, rows, cols, wt, st);
    std::vector<float> x((size_t) tf::kMaxTokens * (size_t) cols);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : x) v = nd(rng);

    Dev d;
    const size_t xq_bytes = (size_t) tf::kMaxTokens * (size_t) (cols / 32) * 36;
    CK(cudaMalloc(&d.raw, raw.size()));
    CK(cudaMalloc(&d.w, wt.size()));
    CK(cudaMalloc(&d.s, st.size()));
    CK(cudaMalloc(&d.x, x.size() * 4));
    CK(cudaMalloc(&d.xq, xq_bytes));
    CK(cudaMalloc(&d.y, (size_t) tf::kMaxTokens * (size_t) rows * 4));
    CK(cudaMalloc(&d.y1, (size_t) tf::kMaxTokens * (size_t) rows * 4));
    const size_t wsb = tf::tile_workspace_bytes(rows, cols, sms);
    if (wsb) CK(cudaMalloc(&d.ws, wsb));
    CK(cudaMalloc(&d.tickets, tf::tile_ticket_bytes(rows)));
    CK(cudaMemset(d.tickets, 0, tf::tile_ticket_bytes(rows)));
    CK(cudaMemcpy(d.raw, raw.data(), raw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.w, wt.data(), wt.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.s, st.data(), st.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    basalt::kernels::native_quantize_q8_1((const float*) d.x, d.xq, (int) cols, tf::kMaxTokens, g_st);
    CK(cudaStreamSynchronize(g_st));
    std::vector<uint8_t> xq(xq_bytes);
    CK(cudaMemcpy(xq.data(), d.xq, xq_bytes, cudaMemcpyDeviceToHost));

    // 0. the card's repacker gives the CPU converter's bytes
    {
        void *dw = nullptr, *ds = nullptr;
        CK(cudaMalloc(&dw, wt.size()));
        CK(cudaMalloc(&ds, st.size()));
        check(tf::tiles_on_device(F.f, d.raw, rows, cols, dw, ds, g_st), "repack launch");
        CK(cudaStreamSynchronize(g_st));
        std::vector<uint8_t> w2(wt.size()), s2(st.size());
        CK(cudaMemcpy(w2.data(), dw, w2.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s2.data(), ds, s2.size(), cudaMemcpyDeviceToHost));
        check(w2 == wt && s2 == st, "card repacker equals the CPU converter", (double) rows, (double) cols);
        cudaFree(dw);
        cudaFree(ds);
        // and the unpacker gives the GGUF bytes back (a prompt chunk's MMQ reads them)
        void* back = nullptr;
        CK(cudaMalloc(&back, raw.size()));
        CK(cudaMemsetAsync(back, 0xEE, raw.size(), g_st));
        check(tf::tiles_to_raw(F.f, d.w, d.s, rows, cols, back, g_st), "unpack launch");
        CK(cudaStreamSynchronize(g_st));
        std::vector<uint8_t> r2(raw.size());
        CK(cudaMemcpy(r2.data(), back, r2.size(), cudaMemcpyDeviceToHost));
        check(r2 == raw, "card unpacker gives back the GGUF bytes", (double) rows, (double) cols);
        cudaFree(back);
    }

    // 1. against float64 (128 tokens on small matrices, 32 on large ones: the reference runs on the CPU)
    const int RT = rows * cols <= ((int64_t) 4 << 20) ? 128 : 32;
    check(tf::tile_gemm(F.f, d.w, d.s, rows, cols, d.xq, RT, d.y, d.ws, d.tickets, sms, g_st), "launch");
    CK(cudaStreamSynchronize(g_st));
    std::vector<float> y((size_t) RT * (size_t) rows);
    CK(cudaMemcpy(y.data(), d.y, y.size() * 4, cudaMemcpyDeviceToHost));
    const std::vector<double> ref = F.f == tf::Format::Q4K ? reference(raw, rows, cols, xq, RT) : reference_q6k(raw, rows, cols, xq, RT);
    double scale = 0.0, worst = 0.0;
    for (const double v : ref) scale = std::max(scale, std::fabs(v));
    for (size_t i = 0; i < y.size(); ++i) worst = std::max(worst, std::fabs((double) y[i] - ref[i]));
    check(worst <= 2e-5 * scale + 1e-6, "a window against float64", worst, scale);
    std::vector<float> wide((size_t) tf::kMaxTokens * (size_t) rows);   // every token in the widest window
    check(tf::tile_gemm(F.f, d.w, d.s, rows, cols, d.xq, tf::kMaxTokens, d.y, d.ws, d.tickets, sms, g_st), "launch, 128");
    CK(cudaMemcpy(wide.data(), d.y, wide.size() * 4, cudaMemcpyDeviceToHost));

    // 2. a token alone gives the bits it gets in any window
    std::vector<float> alone((size_t) tf::kMaxTokens * (size_t) rows);
    for (int t = 0; t < tf::kMaxTokens; ++t) {
        const void* xt = static_cast<const uint8_t*>(d.xq) + (size_t) t * (size_t) (cols / 32) * 36;
        check(tf::tile_gemm(F.f, d.w, d.s, rows, cols, xt, 1, d.y1, d.ws, d.tickets, sms, g_st), "launch, 1 token", t);
        CK(cudaGetLastError());
        CK(cudaMemcpy(alone.data() + (size_t) t * (size_t) rows, d.y1, (size_t) rows * 4, cudaMemcpyDeviceToHost));
    }
    double worst_narrow = 0.0;   // every token alone against float64
    for (size_t i = 0; i < ref.size(); ++i) worst_narrow = std::max(worst_narrow, std::fabs((double) alone[i] - ref[i]));
    check(worst_narrow <= 2e-5 * scale + 1e-6, "tokens alone against float64", worst_narrow, scale);
    int windows_equal = 0;
    const int widths[] = {2, 3, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 40, 63, 64, 65, 100, 127, 128};
    for (const int T : widths) {
        CK(cudaMemsetAsync(d.y, 0xFF, (size_t) tf::kMaxTokens * (size_t) rows * 4, g_st));   // no earlier answer may pass
        check(tf::tile_gemm(F.f, d.w, d.s, rows, cols, d.xq, T, d.y, d.ws, d.tickets, sms, g_st), "launch, window", T);
        CK(cudaGetLastError());
        std::vector<float> yw((size_t) T * (size_t) rows);
        CK(cudaMemcpy(yw.data(), d.y, yw.size() * 4, cudaMemcpyDeviceToHost));
        const bool same = std::memcmp(yw.data(), (T <= 16 ? alone : wide).data(), yw.size() * 4) == 0;   // the narrow kernel's windows, the wide one's
        check(same, "window equals tokens alone", T, (double) rows);
        windows_equal += same;
    }

    // 3. MMVQ beside it (8 tokens), informational
    basalt::kernels::native_mmvq(F.ggml_type, d.raw, d.xq, d.y1, (int) cols, (int) rows, 8, g_st);
    CK(cudaStreamSynchronize(g_st));
    std::vector<float> ym((size_t) 8 * (size_t) rows);
    CK(cudaMemcpy(ym.data(), d.y1, ym.size() * 4, cudaMemcpyDeviceToHost));
    double mm = 0.0;
    for (size_t i = 0; i < ym.size(); ++i) mm = std::max(mm, std::fabs((double) ym[i] - ref[i]));
    std::printf("  %s %5lld x %5lld  split %d: max |window - f64| %.3g, |alone - f64| %.3g, |mmvq - f64| %.3g (of %.3g); %d/19 windows bit-equal\n",
                F.name, (long long) rows, (long long) cols, tf::tile_ksplit(rows, cols, sms), worst, worst_narrow, mm, scale, windows_equal);
    for (void* p : {d.raw, d.w, d.s, d.x, d.xq, (void*) d.y, (void*) d.y1, (void*) d.ws, (void*) d.tickets}) cudaFree(p);
}

// ---- the benchmark

__global__ void read_kernel(const uint4* __restrict__ p, size_t n, unsigned* out) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = __ldcs(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) *out = acc;
}

double ceiling_gbs() {
    const size_t bytes = (size_t) 1 << 30;
    uint4* p = nullptr;
    unsigned* o = nullptr;
    CK(cudaMalloc(&p, bytes));
    CK(cudaMalloc(&o, 4));
    CK(cudaMemset(p, 1, bytes));
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    const int sms = sm_count();
    for (int i = 0; i < 3; ++i) read_kernel<<<sms * 8, 512, 0, g_st>>>(p, bytes / 16, o);
    cudaEventRecord(a, g_st);
    const int reps = 10;
    for (int i = 0; i < reps; ++i) read_kernel<<<sms * 8, 512, 0, g_st>>>(p, bytes / 16, o);
    cudaEventRecord(b, g_st);
    CK(cudaEventSynchronize(b));
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaFree(p);
    cudaFree(o);
    return (double) bytes * reps / (ms * 1e-3) / 1e9;
}

void bench(const Fmt& F, const char* name, int64_t rows, int64_t cols, double ceil_gbs, std::mt19937& rng) {
    const int sms = sm_count();
    const std::vector<uint8_t> raw = random_raw(F, rows, cols, rng);
    std::vector<uint8_t> wt, st;
    to_tiles(F, raw, rows, cols, wt, st);
    const size_t tile_bytes = wt.size() + st.size();
    const int copies = (int) std::max<size_t>(2, ((size_t) 256 << 20) / raw.size() + 1);
    std::vector<void*> craw(copies), cw(copies), cs(copies);
    for (int c = 0; c < copies; ++c) {
        CK(cudaMalloc(&craw[c], raw.size()));
        CK(cudaMalloc(&cw[c], wt.size()));
        CK(cudaMalloc(&cs[c], st.size()));
        CK(cudaMemcpy(craw[c], raw.data(), raw.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(cw[c], wt.data(), wt.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(cs[c], st.data(), st.size(), cudaMemcpyHostToDevice));
    }
    std::vector<float> x((size_t) tf::kMaxTokens * (size_t) cols, 0.5f);
    float *dx = nullptr, *dy = nullptr, *ws = nullptr;
    void* xq = nullptr;
    int* tickets = nullptr;
    CK(cudaMalloc(&dx, x.size() * 4));
    CK(cudaMalloc(&xq, (size_t) tf::kMaxTokens * (size_t) (cols / 32) * 36));
    CK(cudaMalloc(&dy, (size_t) tf::kMaxTokens * (size_t) rows * 4));
    const size_t wsb = tf::tile_workspace_bytes(rows, cols, sms);
    if (wsb) CK(cudaMalloc(&ws, wsb));
    CK(cudaMalloc(&tickets, tf::tile_ticket_bytes(rows)));
    CK(cudaMemset(tickets, 0, tf::tile_ticket_bytes(rows)));
    CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    basalt::kernels::native_quantize_q8_1(dx, xq, (int) cols, tf::kMaxTokens, g_st);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    const auto time_us = [&](auto&& run) {
        for (int i = 0; i < copies; ++i) run(i % copies);
        cudaEventRecord(a, g_st);
        const int reps = 20 * copies;
        for (int i = 0; i < reps; ++i) run(i % copies);
        cudaEventRecord(b, g_st);
        CK(cudaEventSynchronize(b));
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        return 1000.0 * ms / reps;
    };
    std::printf("%-18s %s %5lld x %5lld  ", name, F.name, (long long) rows, (long long) cols);
    for (const int T : {1, 8}) {
        const double us = time_us([&](int c) { basalt::kernels::native_mmvq(F.ggml_type, craw[c], xq, dy, (int) cols, (int) rows, T, g_st); });
        const double gbs = (double) raw.size() / (us * 1e-6) / 1e9;
        std::printf(" mmvq%-2d %6.1f us %5.0f GB/s %3.0f%% |", T, us, gbs, 100 * gbs / ceil_gbs);
    }
    for (const int T : {1, 8, 16, 32, 64, 128}) {
        const double us = time_us([&](int c) { tf::tile_gemm(F.f, cw[c], cs[c], rows, cols, xq, T, dy, ws, tickets, sms, g_st); });
        const double gbs = (double) tile_bytes / (us * 1e-6) / 1e9;
        std::printf(" tile%-2d %6.1f us %5.0f GB/s %3.0f%% |", T, us, gbs, 100 * gbs / ceil_gbs);
    }
    {   // a prompt chunk's unpacking (the bytes read and written)
        const double us = time_us([&](int c) { tf::tiles_to_raw(F.f, cw[c], cs[c], rows, cols, craw[c], g_st); });
        const double gbs = (double) (tile_bytes + raw.size()) / (us * 1e-6) / 1e9;
        std::printf(" unpack %6.1f us %5.0f GB/s", us, gbs);
    }
    std::printf("\n");
    CK(cudaGetLastError());
    for (int c = 0; c < copies; ++c) {
        cudaFree(craw[c]);
        cudaFree(cw[c]);
        cudaFree(cs[c]);
    }
    for (void* p : {(void*) dx, xq, (void*) dy, (void*) ws, (void*) tickets}) cudaFree(p);
}

}  // namespace

static int run_main(int argc, char** argv);
int main(int argc, char** argv) {
    try {
        return run_main(argc, argv);
    } catch (const std::exception& e) {
        std::printf("exception: %s\n", e.what());
        return 3;
    }
}
static int run_main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // a crash keeps what was printed
    CK(cudaStreamCreate(&g_st));
    std::mt19937 rng(20261217);
    const bool bench_mode = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    if (argc > 4 && std::strcmp(argv[1], "--one") == 0) {   // one product, 5 times (for a profiler): --one ROWS COLS TOKENS [q6]
        const int64_t rows = std::atoll(argv[2]), cols = std::atoll(argv[3]);
        const int T = std::atoi(argv[4]), sms = sm_count();
        const Fmt& F = argc > 5 && std::strcmp(argv[5], "q6") == 0 ? kQ6K : kQ4K;
        const std::vector<uint8_t> raw = random_raw(F, rows, cols, rng);
        std::vector<uint8_t> wt, st;
        to_tiles(F, raw, rows, cols, wt, st);
        void *w = nullptr, *sc = nullptr, *xq = nullptr;
        float *x = nullptr, *y = nullptr, *ws = nullptr;
        int* tk = nullptr;
        CK(cudaMalloc(&w, wt.size()));
        CK(cudaMalloc(&sc, st.size()));
        CK(cudaMalloc(&x, (size_t) T * (size_t) cols * 4));
        CK(cudaMalloc(&xq, (size_t) T * (size_t) (cols / 32) * 36));
        CK(cudaMalloc(&y, (size_t) T * (size_t) rows * 4));
        const size_t wsb = tf::tile_workspace_bytes(rows, cols, sms);
        if (wsb) CK(cudaMalloc(&ws, wsb));
        CK(cudaMalloc(&tk, tf::tile_ticket_bytes(rows)));
        CK(cudaMemset(tk, 0, tf::tile_ticket_bytes(rows)));
        CK(cudaMemcpy(w, wt.data(), wt.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(sc, st.data(), st.size(), cudaMemcpyHostToDevice));
        CK(cudaMemset(x, 0, (size_t) T * (size_t) cols * 4));
        basalt::kernels::native_quantize_q8_1(x, xq, (int) cols, T, g_st);
        for (int i = 0; i < 5; ++i) tf::tile_gemm(F.f, w, sc, rows, cols, xq, T, y, ws, tk, sms, g_st);
        CK(cudaStreamSynchronize(g_st));
        std::printf("one: %s %lld x %lld, %d tokens, 5 products\n", F.name, (long long) rows, (long long) cols, T);
        return 0;
    }
    if (!bench_mode) {
        std::printf("tile_gemm_test: correctness\n");
        const int64_t shapes[][2] = {{16, 256}, {17, 512}, {100, 1024}, {1024, 3072}, {1024, 4096}, {4096, 4096}, {300, 12288}, {200, 8192}};
        for (const Fmt* F : {&kQ4K, &kQ6K})
            for (const auto& s : shapes) correctness(*F, s[0], s[1], rng);
        if (failures) {
            std::printf("tile_gemm_test: %d failures\n", failures);
            return 1;
        }
        std::printf("tile_gemm_test: PASS\n");
        return 0;
    }
    const double ceil_gbs = ceiling_gbs();
    std::printf("read-only kernel: %.0f GB/s (the ceiling below)\n", ceil_gbs);
    struct Shape { const char* name; int64_t rows, cols; const Fmt* f; };
    const Shape shapes[] = {   // Q4_K_M: Q6_K for attn_v and ffn_down in half the layers, Q4_K for the rest
        {"qwen3-8b q, o", 4096, 4096, &kQ4K},     {"qwen3-8b k, v", 1024, 4096, &kQ4K},  {"qwen3-8b v", 1024, 4096, &kQ6K},
        {"qwen3-8b gate, up", 12288, 4096, &kQ4K}, {"qwen3-8b down", 4096, 12288, &kQ4K}, {"qwen3-8b down", 4096, 12288, &kQ6K},
        {"llama-3b q, o", 3072, 3072, &kQ4K},     {"llama-3b k, v", 1024, 3072, &kQ4K},  {"llama-3b v", 1024, 3072, &kQ6K},
        {"llama-3b gate, up", 8192, 3072, &kQ4K}, {"llama-3b down", 3072, 8192, &kQ4K}, {"llama-3b down", 3072, 8192, &kQ6K}};
    for (const Shape& s : shapes) bench(*s.f, s.name, s.rows, s.cols, ceil_gbs, rng);
    return 0;
}
