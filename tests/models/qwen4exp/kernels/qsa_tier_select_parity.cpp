// tests/models/qwen4exp/kernels/qsa_tier_select_parity.cpp - the QSA selection with the K/V tiers' block table
// (kernels/kv_blocks.cuh): every block scorer, given a table with hidden blocks, against itself on the same keys with no
// table and the same blocks masked on the host. Per scorer: the visible blocks' scores bitwise equal, the hidden ones
// -inf, the tail block unchanged, a host-copy entry (-1) scored as exact; the top-k ids of both bitwise equal and no
// selected cell in a hidden block. The 128-wide indexer (decode rows, the warp, tensor-core, BF16 and segment scorers)
// and the 256-wide one (warp, tensor-core, FP16 MMA, segment).
//   qsa_tier_select_parity
#include "basalt/kernels/kv_blocks.cuh"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
template <typename T> void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
std::vector<__half> as_half(const std::vector<float>& v) {
    std::vector<__half> h(v.size());
    for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half_rn(v[i]);
    return h;
}

constexpr int64_t MAXB = 32769;   // 131,076 cells
constexpr int NQ = 40;            // rows of the widest call
int g_fail = 0;

struct Rig {
    k::QsaShapes s;
    int dim = 0;
    __half *pooled = nullptr, *dead = nullptr;
    float* q = nullptr;
    int32_t* steps = nullptr;
    int32_t* table = nullptr;
    float *a = nullptr, *b = nullptr;
    int32_t *ids_a = nullptr, *ids_b = nullptr;
    int64_t cap = 0;
    std::vector<int32_t> h_table, h_steps;
    std::vector<int> nbid;
};

// The table: block 0 and the newest 96 blocks below every row's tail exact, about half of the rest hidden, a few host
// copies (-1: upstream's streaming, which the selection scores as exact), exact entries on permuted slots.
void make_table(Rig& r, std::mt19937& rng, double hide) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const int top = *std::max_element(r.nbid.begin(), r.nbid.end());
    const int low = *std::min_element(r.nbid.begin(), r.nbid.end());
    r.h_table.assign((size_t) MAXB, 0);
    std::vector<int32_t> slots((size_t) MAXB);
    for (int64_t i = 0; i < MAXB; ++i) slots[(size_t) i] = (int32_t) i;
    std::shuffle(slots.begin(), slots.end(), rng);
    for (int64_t b = 0; b < MAXB; ++b) {
        int32_t e = slots[(size_t) b];
        const bool keep = b == 0 || b >= low - 96;
        if (!keep && b <= top) {
            const double x = u(rng);
            if (x < hide) e = k::kKvBlockHidden;
            else if (x < hide + 0.01) e = k::kKvBlockHost;
        }
        r.h_table[(size_t) b] = e;
    }
    up(r.table, r.h_table);
}

void make_rows(Rig& r, std::mt19937& rng, int nq, std::vector<int> nkv) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> q((size_t) nq * r.s.idx_n_head * r.dim);
    for (auto& x : q) x = nd(rng);
    up(r.q, q);
    r.h_steps.assign((size_t) nq * k::kStepCount, 0);
    r.nbid.assign((size_t) nq, 0);
    for (int i = 0; i < nq; ++i) {
        r.h_steps[(size_t) i * k::kStepCount + k::kStepPos] = nkv[(size_t) i] - 1;
        r.h_steps[(size_t) i * k::kStepCount + k::kStepNKv] = nkv[(size_t) i];
        r.h_steps[(size_t) i * k::kStepCount + k::kStepNBid] = nkv[(size_t) i] / (int) r.s.idx_block;
        r.h_steps[(size_t) i * k::kStepCount + k::kStepWidth] = (int32_t) k::qsa_selection_width(nkv[(size_t) i], r.s);
        r.nbid[(size_t) i] = nkv[(size_t) i] / (int) r.s.idx_block;
    }
    up(r.steps, r.h_steps);
}

// one scorer: with the table into r.a, without into r.b; then both selections
void check(Rig& r, int nq, const char* label, const std::function<void(const int32_t* blocks, float* out)>& score) {
    const size_t n = (size_t) nq * MAXB;
    ck(cudaMemset(r.a, 0, n * 4), "z");
    ck(cudaMemset(r.b, 0, n * 4), "z");
    score(r.table, r.a);
    score(nullptr, r.b);
    ck(cudaDeviceSynchronize(), label);
    std::vector<float> got = down(r.a, n), ref = down(r.b, n);
    int64_t bad = 0, hidden = 0, host = 0;
    for (int i = 0; i < nq; ++i) {
        const int nb = r.nbid[(size_t) i];
        for (int64_t b = 0; b <= nb && b < MAXB; ++b) {
            const float g = got[(size_t) i * MAXB + b], f = ref[(size_t) i * MAXB + b];
            const int32_t e = r.h_table[(size_t) b];
            if (b < nb && e == k::kKvBlockHidden) {
                ++hidden;
                bad += !(std::isinf(g) && g < 0);
                ref[(size_t) i * MAXB + b] = -INFINITY;   // the same block masked on the host
            } else {
                host += b < nb && e == k::kKvBlockHost;
                bad += std::memcmp(&g, &f, 4) != 0;
            }
        }
    }
    up(r.b, ref);
    const int64_t active = *std::max_element(r.nbid.begin(), r.nbid.end()) + 1;
    k::qsa_block_topk(r.a, r.steps, nq, MAXB, r.cap, r.s, r.ids_a, nullptr, active);
    k::qsa_block_topk(r.b, r.steps, nq, MAXB, r.cap, r.s, r.ids_b, nullptr, active);
    ck(cudaDeviceSynchronize(), "topk");
    const auto ia = down(r.ids_a, (size_t) nq * r.cap), ib = down(r.ids_b, (size_t) nq * r.cap);
    int64_t id_diff = 0, in_hidden = 0;
    for (int i = 0; i < nq; ++i) {
        const int w = r.h_steps[(size_t) i * k::kStepCount + k::kStepWidth];
        for (int j = 0; j < w; ++j) {
            const int32_t x = ia[(size_t) i * r.cap + j], y = ib[(size_t) i * r.cap + j];
            id_diff += x != y;
            const int64_t blk = x / r.s.idx_block;
            in_hidden += x >= 0 && blk < r.nbid[(size_t) i] && r.h_table[(size_t) blk] == k::kKvBlockHidden;
        }
    }
    const bool ok = bad == 0 && id_diff == 0 && in_hidden == 0 && hidden > 0;
    g_fail += !ok;
    std::printf("%-34s scores: %lld hidden -inf, %lld host scored, %lld wrong | ids: %lld differ, %lld in hidden blocks  %s\n",
                label, (long long) hidden, (long long) host, (long long) bad, (long long) id_diff, (long long) in_hidden,
                ok ? "ok" : "FAIL");
}

Rig make_rig(int dim) {
    Rig r;
    r.s = k::qsa_real_shapes();
    r.s.idx_dim = dim;
    r.dim = dim;
    std::mt19937 rng((unsigned) dim);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> pooled((size_t) MAXB * dim), dead((size_t) dim);
    for (auto& x : pooled) x = nd(rng);
    for (auto& x : dead) x = nd(rng);
    r.pooled = dalloc<__half>(pooled.size());
    r.dead = dalloc<__half>(dead.size());
    up(r.pooled, as_half(pooled));
    up(r.dead, as_half(dead));
    r.q = dalloc<float>((size_t) NQ * r.s.idx_n_head * dim);
    r.steps = dalloc<int32_t>((size_t) NQ * k::kStepCount);
    r.table = dalloc<int32_t>((size_t) MAXB);
    r.a = dalloc<float>((size_t) NQ * MAXB);
    r.b = dalloc<float>((size_t) NQ * MAXB);
    r.cap = k::qsa_selection_width(INT64_MAX, r.s);
    r.ids_a = dalloc<int32_t>((size_t) NQ * r.cap);
    r.ids_b = dalloc<int32_t>((size_t) NQ * r.cap);
    return r;
}

std::vector<int> lengths(std::mt19937& rng, int nq, int lo, int hi) {
    std::uniform_int_distribution<int> d(lo, hi);
    std::vector<int> v((size_t) nq);
    for (auto& x : v) x = d(rng);
    std::sort(v.begin(), v.end());
    return v;
}

// the segment entry over two slots that share the keys, each with the table (rows on slot 1) or without (slot 0)
void check_seg(Rig& r, int nq, const char* label) {
    k::QsaSegSlot slots[2];
    for (k::QsaSegSlot& sl : slots) {
        sl.pooled = r.pooled;
        sl.dead = r.dead;
        sl.pooled_stride = (int32_t) r.dim;
    }
    slots[1].tier_blocks = r.table;
    k::QsaSegSlot* d_slots = dalloc<k::QsaSegSlot>(2);
    ck(cudaMemcpy(d_slots, slots, sizeof slots, cudaMemcpyHostToDevice), "slots");
    std::vector<k::QsaSeg> rows_t((size_t) k::kQsaSegMaxRows), rows_n((size_t) k::kQsaSegMaxRows);
    for (int i = 0; i < k::kQsaSegMaxRows; ++i) {
        rows_t[(size_t) i].slot = 1;
        rows_n[(size_t) i].slot = 0;
        rows_t[(size_t) i].len = rows_n[(size_t) i].len = nq;
    }
    k::QsaSeg* d_rt = dalloc<k::QsaSeg>(rows_t.size());
    k::QsaSeg* d_rn = dalloc<k::QsaSeg>(rows_n.size());
    up(d_rt, rows_t);
    up(d_rn, rows_n);
    check(r, nq, label, [&](const int32_t* blocks, float* out) {
        k::QsaSegTable tab;
        tab.slots = d_slots;
        tab.rows = blocks ? d_rt : d_rn;
        tab.segs = tab.rows;
        tab.n_rows = k::kQsaSegMaxRows;
        tab.n_seg = 1;
        k::qsa_block_scores_seg(tab, r.q, r.steps, nq, MAXB, r.s, out, nullptr, false);
    });
    cudaFree(d_slots);
    cudaFree(d_rt);
    cudaFree(d_rn);
}

}  // namespace

int main() {
    std::mt19937 rng(11);
    {   // the 128-wide indexer (Qwen4-35B-A3B)
        Rig r = make_rig(128);
        const int64_t ID = 128;
        for (int nq : {1, 3, 8}) {
            make_rows(r, rng, nq, lengths(rng, nq, 120000, 131072));
            make_table(r, rng, 0.5);
            const std::string label = "128 decode rows (rg), " + std::to_string(nq) + " rows";
            check(r, nq, label.c_str(), [&](const int32_t* blocks, float* out) {
                k::qsa_block_scores(r.pooled, ID, r.dead, r.q, r.steps, nq, MAXB, r.s, out, nullptr, -1, true, blocks);
            });
        }
        make_rows(r, rng, 12, lengths(rng, 12, 40000, 131072));
        make_table(r, rng, 0.9);   // few visible blocks: still more cells than a selection
        check(r, 12, "128 warp kernel (active), 12 rows", [&](const int32_t* blocks, float* out) {
            const int64_t act = *std::max_element(r.nbid.begin(), r.nbid.end()) + 1;
            k::qsa_block_scores(r.pooled, ID, r.dead, r.q, r.steps, 12, MAXB, r.s, out, nullptr, act, false, blocks);
        });
        make_rows(r, rng, 20, lengths(rng, 20, 60000, 131072));
        make_table(r, rng, 0.5);
        check(r, 20, "128 tensor cores (3xTF32), 20 rows", [&](const int32_t* blocks, float* out) {
            const int64_t act = *std::max_element(r.nbid.begin(), r.nbid.end()) + 1;
            if (!k::qsa_block_scores_tc(r.pooled, ID, r.dead, r.q, r.steps, 20, MAXB, r.s, out, nullptr, act, blocks))
                std::printf("  (tensor-core scorer declined)\n");
        });
        if (k::qsa_block_scores_bf16_ready(r.s)) {
            make_rows(r, rng, NQ, lengths(rng, NQ, 60000, 131072));
            make_table(r, rng, 0.5);
            check(r, NQ, "128 BF16 MMA, 40 rows", [&](const int32_t* blocks, float* out) {
                const int64_t act = *std::max_element(r.nbid.begin(), r.nbid.end()) + 1;
                k::qsa_block_scores_bf16(r.pooled, ID, r.dead, r.q, r.steps, NQ, MAXB, r.s, out, nullptr, act, blocks);
            });
        }
        make_rows(r, rng, 6, lengths(rng, 6, 90000, 131072));
        make_table(r, rng, 0.5);
        check_seg(r, 6, "128 segment rows, 6 rows");
    }
    {   // the 256-wide indexer
        Rig r = make_rig(256);
        const int64_t ID = 256;
        make_rows(r, rng, 4, lengths(rng, 4, 100000, 131072));
        make_table(r, rng, 0.5);
        check(r, 4, "256 warp kernel, 4 rows", [&](const int32_t* blocks, float* out) {
            k::qsa_block_scores(r.pooled, ID, r.dead, r.q, r.steps, 4, MAXB, r.s, out, nullptr, -1, false, blocks);
        });
        make_rows(r, rng, 20, lengths(rng, 20, 60000, 131072));
        make_table(r, rng, 0.5);
        check(r, 20, "256 tensor cores (3xTF32), 20 rows", [&](const int32_t* blocks, float* out) {
            const int64_t act = *std::max_element(r.nbid.begin(), r.nbid.end()) + 1;
            if (!k::qsa_block_scores_tc(r.pooled, ID, r.dead, r.q, r.steps, 20, MAXB, r.s, out, nullptr, act, blocks))
                std::printf("  (tensor-core scorer declined)\n");
        });
        check(r, 20, "256 FP16 MMA, 20 rows", [&](const int32_t* blocks, float* out) {
            const int64_t act = *std::max_element(r.nbid.begin(), r.nbid.end()) + 1;
            if (!k::qsa_block_scores_h16_wide(r.pooled, ID, r.dead, r.q, r.steps, 20, MAXB, r.s, out, nullptr, act, blocks))
                std::printf("  (FP16 scorer declined)\n");
        });
        make_rows(r, rng, 5, lengths(rng, 5, 90000, 131072));
        make_table(r, rng, 0.5);
        check_seg(r, 5, "256 segment rows, 5 rows");
    }
    std::printf("%s\n", g_fail == 0 ? "ALL OK" : "FAILURES");
    return g_fail == 0 ? 0 : 1;
}
