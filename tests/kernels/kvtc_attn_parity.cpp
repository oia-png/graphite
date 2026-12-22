// tests/kernels/kvtc_attn_parity.cpp - decode attention over packed cells (kernels/kvtc_attn.hpp) against an fp64 CPU
// reference: a real calibration's tables on the card (kvtc::Codec), random records in a packed pool, a block table of
// packed, exact and hidden blocks, rows with their own selections (one the whole prefix, one with no packed cell). The
// reference decodes each selected packed cell's record (the fp16 basis the card holds), turns the key by RoPE at the
// cell's position, scores the query out of the Hadamard domain and sums the values in the Hadamard domain: the partial's
// maximum, sum and accumulator per row and head. A row's partial is also bitwise the same alone as inside the window.
//   kvtc_attn_parity CALIBRATION.kvtc   (77: no file)
#include "basalt/core/kv_tiers/kvtc_codec.hpp"
#include "basalt/core/kv_tiers/kvtc_fit.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/kvtc_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <vector>

namespace k = basalt::kernels;
namespace kt = basalt::core::kv_tiers::kvtc;

namespace {
constexpr int HD = 256, G = 8, NKV = 2, NH = 16, NROT = 64, HALF = 32, PAGE = 4;
constexpr int CAP = 2051, BLOCKS = 600, CELLS = BLOCKS * PAGE, SLOTS = 64, LAYER = 3;
constexpr int STRIDE_STEP = 4, WIDTH_AT = 3, NKV_AT = 1;
constexpr double BASE = 1e7;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T> T* dup(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 256), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up");
    return d;
}

void fwht(double* x) {   // normalized, its own inverse
    for (int h = 1; h < HD; h *= 2)
        for (int i = 0; i < HD; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const double a = x[j], b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
    for (int i = 0; i < HD; ++i) x[i] /= 16.0;
}

struct Row {
    std::vector<int32_t> ids;
    int width = 0, nkv = 0;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || !std::filesystem::exists(argv[1])) {
        std::printf("kvtc_attn_parity: no calibration file given: skipped\n");
        return 77;
    }
    std::string err;
    kt::Calibration cal;
    if (!kt::read_calibration(argv[1], cal, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    kt::Codec codec;
    if (!codec.load(argv[1], 0, err) || !codec.prepare_reading(err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    const k::KvtcTables T = codec.tables();
    const int64_t rec = codec.record_bytes(), D = cal.g.dims();
    std::mt19937_64 rng(5);
    // the pool: random records (every symbol is a valid code)
    std::vector<uint8_t> pool((size_t) (SLOTS * rec));
    for (auto& b : pool) b = (uint8_t) (rng() & 0xff);
    // the table: packed, exact and hidden blocks in turn
    std::vector<int32_t> table(BLOCKS);
    for (int b = 0; b < BLOCKS; ++b)
        table[b] = b % 3 == 0 ? -16 - (b / 3) % SLOTS : b % 3 == 1 ? b : -3;
    // rows: a wide selection, a random one, the whole prefix, one without packed cells, the full width
    std::vector<Row> rows(5);
    for (int c = 0; c < 2048; ++c) rows[0].ids.push_back(c);
    {
        std::vector<int32_t> all(CELLS);
        for (int c = 0; c < CELLS; ++c) all[c] = c;
        std::shuffle(all.begin(), all.end(), rng);
        rows[1].ids.assign(all.begin(), all.begin() + 700);
        std::sort(rows[1].ids.begin(), rows[1].ids.end());
        std::shuffle(all.begin(), all.end(), rng);
        rows[4].ids.assign(all.begin(), all.begin() + CAP);
        std::sort(rows[4].ids.begin(), rows[4].ids.end());
    }
    for (int c = 0; c < CELLS && (int) rows[3].ids.size() < 900; ++c)
        if ((c / PAGE) % 3 != 0) rows[3].ids.push_back(c);
    for (int r : {0, 1, 3, 4}) {
        rows[r].width = (int) rows[r].ids.size();
        rows[r].nkv = CELLS;
    }
    rows[2].width = rows[2].nkv = 1500;   // the whole prefix: the ids are the positions
    const int R = (int) rows.size();
    std::vector<int32_t> ids((size_t) R * CAP, 0), steps((size_t) R * STRIDE_STEP, 0);
    for (int r = 0; r < R; ++r) {
        std::copy(rows[r].ids.begin(), rows[r].ids.end(), ids.begin() + (size_t) r * CAP);
        steps[(size_t) r * STRIDE_STEP + WIDTH_AT] = rows[r].width;
        steps[(size_t) r * STRIDE_STEP + NKV_AT] = rows[r].nkv;
    }
    std::normal_distribution<float> gn(0.0f, 1.0f);
    std::vector<float> q((size_t) R * NH * HD);
    for (auto& v : q) v = gn(rng) * 0.6f;
    std::vector<float> cosv((size_t) CELLS * HALF), sinv((size_t) CELLS * HALF);
    for (int p = 0; p < CELLS; ++p)
        for (int i = 0; i < HALF; ++i) {
            const double ang = (double) p * std::pow(BASE, -2.0 * i / NROT);
            cosv[(size_t) p * HALF + i] = (float) std::cos(ang);
            sinv[(size_t) p * HALF + i] = (float) std::sin(ang);
        }
    const int chunk = 17, n_chunks = chunk + 1;
    const long long stride = (long long) n_chunks * NH * (HD + 2) + 64;
    // the card
    uint8_t* d_pool = dup(pool);
    int32_t* d_table = dup(table);
    int32_t* d_ids = dup(ids);
    int32_t* d_steps = dup(steps);
    float* d_q = dup(q);
    float* d_cos = dup(cosv);
    float* d_sin = dup(sinv);
    float* d_part = nullptr;
    ck(cudaMalloc(&d_part, (size_t) (R * stride) * 4), "malloc");
    const size_t sb = k::kvtc_attn_scratch_bytes(R, CAP, BLOCKS, T);
    void* d_s = nullptr;
    ck(cudaMalloc(&d_s, sb), "malloc");
    k::KvtcAttnArgs a;
    a.t = T;
    a.pool = d_pool;
    a.rec_bytes = rec;
    a.layer = LAYER;
    a.table = d_table;
    a.page = PAGE;
    a.q = d_q;
    a.ids = d_ids;
    a.steps = d_steps;
    a.step_stride = STRIDE_STEP;
    a.width_at = WIDTH_AT;
    a.nkv_at = NKV_AT;
    a.rows = R;
    a.cap = CAP;
    a.cos_tab = d_cos;
    a.sin_tab = d_sin;
    a.part = d_part;
    a.stride = stride;
    a.n_chunks = n_chunks;
    a.chunk = chunk;
    if (!k::kvtc_attn_scratch_init(d_s, R, CAP, BLOCKS, T, a.s, nullptr)) {
        std::fprintf(stderr, "scratch init failed\n");
        return 2;
    }
    ck(cudaMemset(d_part, 0, (size_t) (R * stride) * 4), "memset");
    k::kvtc_packed_attn(a, nullptr);
    k::kvtc_packed_attn(a, nullptr);   // twice: the scratch comes back clean after a window
    ck(cudaDeviceSynchronize(), "packed attention");
    {   // the time of one call (one layer of a window of these rows)
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "event");
        ck(cudaEventCreate(&e1), "event");
        constexpr int kReps = 20;
        cudaEventRecord(e0);
        for (int i = 0; i < kReps; ++i) k::kvtc_packed_attn(a, nullptr);
        cudaEventRecord(e1);
        ck(cudaEventSynchronize(e1), "timing");
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        int64_t packed_cells = 0;
        for (int r = 0; r < R; ++r)
            for (int e = 0; e < rows[r].width; ++e)
                packed_cells += table[(rows[r].width == rows[r].nkv ? e : rows[r].ids[e]) / PAGE] <= -16;
        std::printf("one call: %.3f ms for %d rows, %lld packed cells (%.2f us a cell)\n", ms / kReps, R,
                    (long long) packed_cells, 1000.0 * ms / kReps / (double) packed_cells);
    }
    std::vector<float> part((size_t) (R * stride));
    ck(cudaMemcpy(part.data(), d_part, part.size() * 4, cudaMemcpyDeviceToHost), "down");
    int32_t counts[4] = {};
    ck(cudaMemcpy(counts, a.s.counts, sizeof counts, cudaMemcpyDeviceToHost), "down");
    std::printf("cells dropped from the union: %d\n", counts[3]);
    bool ok = counts[3] == 0;
    // the host reference: each component's bit offset, the fp16 basis
    uint32_t pay = 0;
    std::vector<uint32_t> off[2];
    for (int t = 0; t < 2; ++t)
        for (uint8_t b : cal.t[t].bits) pay += b;
    for (int t = 0; t < 2; ++t) {
        uint32_t at = t == 0 ? 0u : (uint32_t) cal.t[0].payload_bits();
        for (uint8_t b : cal.t[t].bits) {
            off[t].push_back(at);
            at += b;
        }
    }
    auto h16 = [](float v) { return (double) k::f32_from_f16(k::f16_from_f32(v)); };
    auto coeffs = [&](int slot, int cell, int t, std::vector<double>& y) {
        const uint8_t* r0 = pool.data() + (size_t) slot * rec;
        const int K = (int) cal.t[t].bits.size();
        y.assign((size_t) K, 0.0);
        for (int c = 0; c < K; ++c) {
            const uint64_t bit = (uint64_t) cell * pay + off[t][c];
            uint32_t w = 0;
            for (int j = 0; j < 4; ++j) {
                const uint64_t at = bit / 8 + j;
                w |= (uint32_t) (at < (uint64_t) rec ? r0[at] : 0) << (8 * j);
            }
            const uint32_t s = (w >> (bit % 8)) & ((1u << cal.t[t].bits[c]) - 1u);
            y[c] = (double) (float) (cal.t[t].lo[c] + ((float) s + 0.5f) * cal.t[t].step[c]);
        }
    };
    double worst_acc = 0, worst_m = 0, worst_l = 0;
    int packed_rows = 0;
    std::vector<double> yk, yv;
    for (int r = 0; r < R; ++r) {
        std::vector<int32_t> cells;
        for (int e = 0; e < rows[r].width; ++e) {
            const int cell = rows[r].width == rows[r].nkv ? e : rows[r].ids[e];
            if (table[cell / PAGE] <= -16) cells.push_back(cell);
        }
        if (!cells.empty()) ++packed_rows;
        for (int kvh = 0; kvh < NKV; ++kvh) {
            const size_t col = (size_t) (LAYER * NKV + kvh) * HD;
            // keys and values of the cells, raw domain (each record cell decoded once)
            std::vector<std::vector<double>> K(cells.size(), std::vector<double>(HD)), V = K;
            std::vector<std::vector<double>> ck_((size_t) SLOTS * PAGE), cv_((size_t) SLOTS * PAGE);
            for (size_t j = 0; j < cells.size(); ++j) {
                const int cell = cells[j], slot = -16 - table[cell / PAGE];
                const size_t key = (size_t) slot * PAGE + cell % PAGE;
                if (ck_[key].empty()) {
                    coeffs(slot, cell % PAGE, 0, yk);
                    coeffs(slot, cell % PAGE, 1, yv);
                    ck_[key].assign(HD, 0.0);
                    cv_[key].assign(HD, 0.0);
                    for (int d = 0; d < HD; ++d) {
                        double kv = cal.t[0].mean[col + d], vv = cal.t[1].mean[col + d];
                        for (size_t c = 0; c < yk.size(); ++c) kv += yk[c] * h16(cal.t[0].basis[c * D + col + d]);
                        for (size_t c = 0; c < yv.size(); ++c) vv += yv[c] * h16(cal.t[1].basis[c * D + col + d]);
                        ck_[key][d] = kv;
                        cv_[key][d] = vv;
                    }
                }
                K[j] = ck_[key];
                V[j] = cv_[key];
                for (int i = 0; i < HALF; ++i) {   // RoPE at the cell's position
                    const double ang = (double) cell * std::pow(BASE, -2.0 * i / NROT), c = std::cos(ang), s = std::sin(ang);
                    const double x0 = K[j][i], x1 = K[j][i + HALF];
                    K[j][i] = x0 * c - x1 * s;
                    K[j][i + HALF] = x0 * s + x1 * c;
                }
            }
            for (int h = 0; h < G; ++h) {
                const int hh = kvh * G + h;
                double qr[HD];
                for (int d = 0; d < HD; ++d) qr[d] = q[((size_t) r * NH + hh) * HD + d];
                fwht(qr);
                std::vector<double> x(cells.size());
                double m = -INFINITY;
                for (size_t j = 0; j < cells.size(); ++j) {
                    double s = 0;
                    for (int d = 0; d < HD; ++d) s += qr[d] * K[j][d];
                    x[j] = s * (1.4426950408889634 / 16.0);
                    m = std::max(m, x[j]);
                }
                double l = 0, acc[HD] = {};
                for (size_t j = 0; j < cells.size(); ++j) {
                    const double p = std::exp2(x[j] - m);
                    l += p;
                    for (int d = 0; d < HD; ++d) acc[d] += p * V[j][d];
                }
                fwht(acc);
                const float* pa = part.data() + (size_t) r * stride;
                const float* pm = pa + (size_t) n_chunks * NKV * G * HD;
                const float* pl = pm + (size_t) n_chunks * NKV * G;
                const int slot = kvh * n_chunks + chunk;
                const double gl = pl[slot * G + h];
                if (cells.empty()) {
                    if (gl != 0.0) {
                        std::fprintf(stderr, "row %d head %d: no packed cell, l %g\n", r, hh, gl);
                        ok = false;
                    }
                    continue;
                }
                const double gm = pm[slot * G + h];
                worst_m = std::max(worst_m, std::fabs(gm - m));
                worst_l = std::max(worst_l, std::fabs(gl - l) / l);
                double e = 0, n = 0;
                for (int d = 0; d < HD; ++d) {
                    const double g = pa[((size_t) slot * G + h) * HD + d];
                    e += (g - acc[d]) * (g - acc[d]);
                    n += acc[d] * acc[d];
                }
                worst_acc = std::max(worst_acc, std::sqrt(e / (n + 1e-300)));
            }
        }
    }
    std::printf("packed partials of %d rows (%d with packed cells): worst |m - ref| %.2e (log2), |l - ref| / l %.2e, "
                "|acc - ref| / |ref| %.2e\n", R, packed_rows, worst_m, worst_l, worst_acc);
    ok = ok && worst_m < 2e-2 && worst_l < 3e-2 && worst_acc < 3e-2;
    // a row alone gives its partial bit for bit
    {
        const int r = 1;
        std::vector<int32_t> ids1(ids.begin() + (size_t) r * CAP, ids.begin() + (size_t) (r + 1) * CAP);
        std::vector<int32_t> st1(steps.begin() + (size_t) r * STRIDE_STEP, steps.begin() + (size_t) (r + 1) * STRIDE_STEP);
        std::vector<float> q1(q.begin() + (size_t) r * NH * HD, q.begin() + (size_t) (r + 1) * NH * HD);
        ck(cudaMemcpy(d_ids, ids1.data(), ids1.size() * 4, cudaMemcpyHostToDevice), "up");
        ck(cudaMemcpy(d_steps, st1.data(), st1.size() * 4, cudaMemcpyHostToDevice), "up");
        ck(cudaMemcpy(d_q, q1.data(), q1.size() * 4, cudaMemcpyHostToDevice), "up");
        ck(cudaMemset(d_part, 0, (size_t) (R * stride) * 4), "memset");
        a.rows = 1;
        k::kvtc_packed_attn(a, nullptr);
        ck(cudaDeviceSynchronize(), "one row");
        std::vector<float> one((size_t) stride);
        ck(cudaMemcpy(one.data(), d_part, one.size() * 4, cudaMemcpyDeviceToHost), "down");
        const float* pa = part.data() + (size_t) r * stride;
        size_t diff = 0;
        for (int kvh = 0; kvh < NKV; ++kvh) {
            const int slot = kvh * n_chunks + chunk;
            for (int i = 0; i < G * HD; ++i)
                diff += std::memcmp(&pa[(size_t) slot * G * HD + i], &one[(size_t) slot * G * HD + i], 4) != 0;
        }
        std::printf("row %d alone against inside the window: %zu of %d values differ\n", r, diff, NKV * G * HD);
        ok = ok && diff == 0;
    }
    std::printf(ok ? "kvtc_attn_parity: ALL OK\n" : "kvtc_attn_parity: FAILED\n");
    return ok ? 0 : 1;
}
