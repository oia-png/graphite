// tests/models/qwen4exp/kernels/kvtc_merge_parity.cpp - decode attention with packed cells (the MEMORY mode) on
// Qwen4-35B-A3B's shape with a real KVTC calibration: the packed cells' partial (kernels/kvtc_attn.hpp) folded into the
// verify kernel's merge (qsa_dec_attn, NVFP4 pools, rotated output turned back, gated).
//   1. No packed block in the table: the merged and gated outputs are bit for bit those of the merge without the packed
//      chunk.
//   2. Exact, packed and hidden blocks (and every block packed): the output against an fp64 CPU reference over the same
//      cells, the exact ones from their NVFP4 pages, the packed ones from their records (fp16 basis, RoPE at the cell's
//      position, through the Hadamard).
//   3. The same blocks restored exact (their records decoded into NVFP4 pages, as the magnifier does): the difference
//      from the packed reading, which is the pages' NVFP4 rounding (the CPU references' own difference beside it).
//   4. A row alone is bit for bit the row inside the window.
// Then the time of the packed path for one layer of the window.
//   kvtc_merge_parity CALIBRATION.kvtc   (77: no file)
#include "basalt/core/kv_tiers/kvtc_codec.hpp"
#include "basalt/core/kv_tiers/kvtc_fit.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/kvtc_attn.hpp"
#include "basalt/kernels/kvtc_union.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/rope.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "nvfp4_oracle.hpp"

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
constexpr int HD = 256, G = 8, NKV = 2, NH = 16, NROT = 64, HALF = 32, PAGE = 4, ROWB = 144, LAYER = 3;
constexpr int BLOCKS = 1024, CELLS = BLOCKS * PAGE;

int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
template <typename T> void up(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up");
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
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
    int pos = 0, width = 0;
    std::vector<int32_t> ids;   // empty: the whole prefix
    int cell(int e) const { return ids.empty() ? e : ids[(size_t) e]; }
};
}  // namespace

int main(int argc, char** argv) {
    namespace q4 = basalt::models::qwen4exp;
    if (argc < 2 || !std::filesystem::exists(argv[1])) {
        std::printf("kvtc_merge_parity: no calibration file given: skipped\n");
        return 77;
    }
    q4::active_shape_index_ref() = q4::kA3bShape;
    k::QsaShapes s;
    s.n_head = q4::kA3b.heads; s.n_head_kv = 2; s.head_dim = 256; s.n_rot = 64; s.idx_n_head = 4;
    s.idx_dim = q4::kA3b.idx_dim; s.idx_block = 4; s.idx_top_k = 2048; s.page_size = PAGE;
    std::string err;
    kt::Calibration cal;
    kt::Codec codec;
    if (!kt::read_calibration(argv[1], cal, err) || !codec.load(argv[1], 0, err) || !codec.prepare_reading(err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    const int64_t rec = codec.record_bytes(), D = cal.g.dims();
    const int cap = (int) k::qsa_selection_width(k::kTopkMaxCells, s);
    std::mt19937_64 rng(23);
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");

    // records of every block, random symbols; the RoPE tables
    std::vector<uint8_t> recs((size_t) (BLOCKS * rec));
    for (auto& b : recs) b = (uint8_t) (rng() & 0xff);
    std::vector<float> cosv((size_t) CELLS * HALF), sinv((size_t) CELLS * HALF);
    for (int p = 0; p < CELLS; ++p)
        for (int i = 0; i < HALF; ++i) {
            const double ang = (double) p * std::pow(cal.g.rope_base, -2.0 * i / NROT);
            cosv[(size_t) p * HALF + i] = (float) std::cos(ang);
            sinv[(size_t) p * HALF + i] = (float) std::sin(ang);
        }
    float* d_cos = dalloc<float>(cosv.size());
    float* d_sin = dalloc<float>(sinv.size());
    up(d_cos, cosv);
    up(d_sin, sinv);
    uint8_t* d_pool = dalloc<uint8_t>(recs.size() + k::kKvtcPoolTail);   // slot b holds block b's record
    up(d_pool, recs);
    // the layer's NVFP4 pages: every block's record decoded (page b = block b), as the magnifier restores one
    uint8_t* d_kpg = dalloc<uint8_t>((size_t) BLOCKS * NKV * PAGE * ROWB);
    uint8_t* d_vpg = dalloc<uint8_t>((size_t) BLOCKS * NKV * PAGE * ROWB);
    {
        k::KvtcPools kp, vp;
        kp.layers = vp.layers = codec.layers();
        for (int l = 0; l < codec.layers(); ++l) {
            kp.base[l] = d_kpg;
            vp.base[l] = d_vpg;
            kp.mul[l] = vp.mul[l] = 1;
        }
        std::vector<int32_t> blocks(BLOCKS);
        for (int b = 0; b < BLOCKS; ++b) blocks[(size_t) b] = b;
        if (!codec.decompress(kp, vp, LAYER, blocks.data(), blocks.data(), BLOCKS, d_cos, d_sin, recs.data(), st, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 2;
        }
    }
    const std::vector<uint8_t> kpg = down(d_kpg, (size_t) BLOCKS * NKV * PAGE * ROWB);
    const std::vector<uint8_t> vpg = down(d_vpg, (size_t) BLOCKS * NKV * PAGE * ROWB);

    // the CPU's cells, in the Hadamard domain: from a page (NVFP4) or from a record (coefficients, RoPE at the cell)
    uint32_t pay = 0;
    std::vector<uint32_t> off[2];
    for (int t = 0; t < 2; ++t) pay += (uint32_t) cal.t[t].payload_bits();
    for (int t = 0; t < 2; ++t) {
        uint32_t at = t == 0 ? 0u : (uint32_t) cal.t[0].payload_bits();
        for (uint8_t b : cal.t[t].bits) {
            off[t].push_back(at);
            at += b;
        }
    }
    auto h16 = [](float v) { return (double) k::f32_from_f16(k::f16_from_f32(v)); };
    // the layer's basis columns as the card holds them (fp16): [table][component][kvh * 256 + d]
    std::vector<double> bas[2];
    for (int t = 0; t < 2; ++t) {
        const size_t kept = cal.t[t].bits.size();
        bas[t].resize(kept * NKV * HD);
        for (size_t c = 0; c < kept; ++c)
            for (int j = 0; j < NKV * HD; ++j)
                bas[t][c * NKV * HD + (size_t) j] = h16(cal.t[t].basis[c * (size_t) D + (size_t) LAYER * NKV * HD + (size_t) j]);
    }
    auto from_page = [&](const std::vector<uint8_t>& pg, int page, int kvh, int c, double* out) {
        const uint8_t* row = pg.data() + ((size_t) (page * NKV + kvh) * PAGE + c) * ROWB;
        for (int b = 0; b < HD / 32; ++b) {
            k::block_q4_0 blk;
            std::memcpy(&blk, row + b * sizeof(k::block_q4_0), sizeof(k::block_q4_0));
            for (int d = 0; d < 32; ++d) out[b * 32 + d] = nvfp4::value_of(blk, d);
        }
    };
    auto from_record = [&](int slot, int cell, int t, int kvh, double* out) {
        const uint8_t* r0 = recs.data() + (size_t) slot * rec;
        const size_t col = (size_t) (LAYER * NKV + kvh) * HD;
        for (int d = 0; d < HD; ++d) out[d] = cal.t[t].mean[col + d];
        for (size_t c = 0; c < cal.t[t].bits.size(); ++c) {
            const uint64_t bit = (uint64_t) (cell % PAGE) * pay + off[t][c];
            uint32_t w = 0;
            for (int j = 0; j < 4; ++j) {
                const uint64_t at = bit / 8 + j;
                w |= (uint32_t) (at < (uint64_t) rec ? r0[at] : 0) << (8 * j);
            }
            const uint32_t sym = (w >> (bit % 8)) & ((1u << cal.t[t].bits[c]) - 1u);
            const double y = (double) (float) (cal.t[t].lo[c] + ((float) sym + 0.5f) * cal.t[t].step[c]);
            const double* bc = bas[t].data() + c * NKV * HD + (size_t) kvh * HD;
            for (int d = 0; d < HD; ++d) out[d] += y * bc[d];
        }
        if (t == 0)
            for (int i = 0; i < HALF; ++i) {   // RoPE at the cell's position
                const double ang = (double) cell * std::pow(cal.g.rope_base, -2.0 * i / NROT);
                const double cs = std::cos(ang), sn = std::sin(ang), x0 = out[i], x1 = out[i + HALF];
                out[i] = x0 * cs - x1 * sn;
                out[i + HALF] = x0 * sn + x1 * cs;
            }
        fwht(out);
    };

    {   // the pages against the records they were decoded from (the pages' NVFP4 rounding)
        double ek = 0, nk = 0, ev = 0, nv = 0;
        for (int b = 0; b < BLOCKS; b += 61)
            for (int kvh = 0; kvh < NKV; ++kvh) {
                double pk[HD], rk[HD], pv[HD], rv[HD];
                from_page(kpg, b, kvh, 2, pk);
                from_record(b, b * PAGE + 2, 0, kvh, rk);
                from_page(vpg, b, kvh, 2, pv);
                from_record(b, b * PAGE + 2, 1, kvh, rv);
                for (int d = 0; d < HD; ++d) {
                    ek += (pk[d] - rk[d]) * (pk[d] - rk[d]);
                    nk += rk[d] * rk[d];
                    ev += (pv[d] - rv[d]) * (pv[d] - rv[d]);
                    nv += rv[d] * rv[d];
                }
            }
        std::printf("0. pages against their records: K %.3f, V %.3f (rel. RMS), K rms %.3g, V rms %.3g\n",
                    std::sqrt(ek / nk), std::sqrt(ev / nv), std::sqrt(nk / (17.0 * NKV * HD)), std::sqrt(nv / (17.0 * NKV * HD)));
    }
    // queries scaled for scores of a few units over these keys
    double kss = 0;
    int kn = 0;
    for (int b = 0; b < BLOCKS; b += 37) {
        double kv[HD];
        from_page(kpg, b, 0, 1, kv);
        for (double v : kv) kss += v * v;
        kn += HD;
    }
    const double qscale = 2.5 / std::sqrt(kss / kn);
    // rows: the whole prefix, sparse ones, the full width, a short prefix
    std::vector<Row> rows(6);
    rows[0].pos = 1499;
    rows[0].width = 1500;
    rows[5].pos = 6;
    rows[5].width = 7;
    {
        std::vector<int32_t> all(CELLS);
        const int widths[4] = {2048, 900, 700, cap};
        const int pos[4] = {CELLS - 1, 4000, CELLS - 1, CELLS - 2};
        for (int i = 0; i < 4; ++i) {
            Row& r = rows[(size_t) i + 1];
            for (int c = 0; c < CELLS; ++c) all[(size_t) c] = c;
            std::shuffle(all.begin(), all.begin() + pos[i] + 1, rng);
            r.ids.assign(all.begin(), all.begin() + widths[i]);
            std::sort(r.ids.begin(), r.ids.end());
            r.pos = pos[i];
            r.width = widths[i];
        }
    }
    const int R = (int) rows.size();
    std::vector<int32_t> h_ids((size_t) R * cap, 0), h_steps((size_t) R * k::kStepCount, 0);
    for (int r = 0; r < R; ++r) {
        k::qsa_step_fill(h_steps.data() + (size_t) r * k::kStepCount, rows[(size_t) r].pos, s);
        h_steps[(size_t) r * k::kStepCount + k::kStepWidth] = rows[(size_t) r].width;
        // the selection writes a whole-prefix row's ids too (the identity): a window that groups it with a sparse row
        // reads them
        for (int e = 0; e < rows[(size_t) r].width; ++e) h_ids[(size_t) r * cap + (size_t) e] = rows[(size_t) r].cell(e);
    }
    std::normal_distribution<double> gn(0.0, 1.0);
    std::vector<float> h_q((size_t) R * NH * HD), h_qf((size_t) R * NH * 2 * HD);
    for (auto& v : h_q) v = (float) (gn(rng) * qscale);
    for (auto& v : h_qf) v = (float) (gn(rng) * 2.0);
    int32_t* d_ids = dalloc<int32_t>(h_ids.size());
    int32_t* d_steps = dalloc<int32_t>(h_steps.size());
    float* d_q = dalloc<float>(h_q.size());
    float* d_qf = dalloc<float>(h_qf.size());
    up(d_ids, h_ids);
    up(d_steps, h_steps);
    up(d_q, h_q);
    up(d_qf, h_qf);
    int32_t* d_table = dalloc<int32_t>(BLOCKS);
    const size_t sf = k::qsa_decode_attn_scratch_floats(cap, s);
    float* d_scr = dalloc<float>(sf * R);
    const size_t outn = (size_t) R * NH * HD;
    float* d_attn = dalloc<float>(outn);
    float* d_gated = dalloc<float>(outn);
    const k::KvtcTables T = codec.tables();
    void* d_ks = nullptr;
    ck(cudaMalloc(&d_ks, k::kvtc_attn_scratch_bytes(R, cap, BLOCKS, T)), "malloc");
    k::KvtcAttnArgs ka;
    ka.t = T;
    ka.pool = d_pool;
    ka.rec_bytes = rec;
    ka.layer = LAYER;
    ka.table = d_table;
    ka.page = PAGE;
    ka.step_stride = k::kStepCount;
    ka.width_at = k::kStepWidth;
    ka.nkv_at = k::kStepNKv;
    ka.cap = cap;
    ka.cos_tab = d_cos;
    ka.sin_tab = d_sin;
    ka.stride = (long long) sf;
    ka.chunk = k::qsa_dec_attn_packed_chunk(cap);
    ka.n_chunks = ka.chunk + 1;
    if (!k::kvtc_attn_scratch_init(d_ks, R, cap, BLOCKS, T, ka.s, st)) {
        std::fprintf(stderr, "scratch init failed\n");
        return 2;
    }
    k::QsaAttnPools pools;
    pools.page_table = d_table;
    pools.k_q4 = d_kpg;
    pools.v_q4 = d_vpg;
    pools.kv_fp4 = true;
    // rows [r0, r0 + n) of the window, with or without the packed chunk
    auto run = [&](const std::vector<int32_t>& table, bool packed, int r0, int n) {
        up(d_table, table);
        ka.q = d_q + (size_t) r0 * NH * HD;
        ka.ids = d_ids + (size_t) r0 * cap;
        ka.steps = d_steps + (size_t) r0 * k::kStepCount;
        ka.rows = n;
        ka.part = d_scr;
        if (packed) k::kvtc_packed_attn(ka, st);
        k::qsa_dec_attn(ka.q, pools, ka.ids, ka.steps, cap, s, d_scr, d_attn, n, st, d_qf + (size_t) r0 * NH * 2 * HD,
                        d_gated, nullptr, nullptr, true, packed);
        ck(cudaStreamSynchronize(st), "attention");
        return std::make_pair(down(d_attn, (size_t) n * NH * HD), down(d_gated, (size_t) n * NH * HD));
    };
    auto bitdiff = [](const std::vector<float>& a, const std::vector<float>& b, size_t at, size_t n) {
        size_t d = 0;
        for (size_t i = 0; i < n; ++i) d += std::memcmp(&a[i], &b[at + i], 4) != 0;
        return d;
    };
    // the CPU reference of every row (rotated output turned back); a record's cells decoded once (slot b = block b)
    std::vector<std::vector<double>> rc[2];
    rc[0].resize((size_t) CELLS * NKV);
    rc[1].resize((size_t) CELLS * NKV);
    auto cached = [&](int cell, int t, int kvh) -> const std::vector<double>& {
        std::vector<double>& v = rc[t][(size_t) cell * NKV + kvh];
        if (v.empty()) {
            v.resize(HD);
            from_record(cell / PAGE, cell, t, kvh, v.data());
        }
        return v;
    };
    auto reference = [&](const std::vector<int32_t>& table) {
        std::vector<double> out(outn, 0.0);
        std::vector<double> kc, vc;
        for (int r = 0; r < R; ++r) {
            const Row& row = rows[(size_t) r];
            for (int kvh = 0; kvh < NKV; ++kvh) {
                std::vector<std::vector<double>> K, V;
                for (int e = 0; e < row.width; ++e) {
                    const int cell = row.cell(e), ent = table[(size_t) (cell / PAGE)];
                    if (ent == -3) continue;
                    std::vector<double> kx(HD), vx(HD);
                    if (ent >= 0) {
                        from_page(kpg, ent, kvh, cell % PAGE, kx.data());
                        from_page(vpg, ent, kvh, cell % PAGE, vx.data());
                    } else {
                        kx = cached(cell, 0, kvh);
                        vx = cached(cell, 1, kvh);
                    }
                    K.push_back(std::move(kx));
                    V.push_back(std::move(vx));
                }
                for (int h = 0; h < G; ++h) {
                    const float* q = h_q.data() + ((size_t) r * NH + kvh * G + h) * HD;
                    std::vector<double> x(K.size());
                    double m = -INFINITY;
                    for (size_t j = 0; j < K.size(); ++j) {
                        double sc = 0;
                        for (int d = 0; d < HD; ++d) sc += (double) q[d] * K[j][(size_t) d];
                        x[j] = sc / 16.0;
                        m = std::max(m, x[j]);
                    }
                    double l = 0, acc[HD] = {};
                    for (size_t j = 0; j < K.size(); ++j) {
                        const double p = std::exp(x[j] - m);
                        l += p;
                        for (int d = 0; d < HD; ++d) acc[d] += p * V[j][(size_t) d];
                    }
                    for (int d = 0; d < HD; ++d) acc[d] = l > 0 ? acc[d] / l : 0.0;
                    fwht(acc);
                    for (int d = 0; d < HD; ++d) out[((size_t) r * NH + kvh * G + h) * HD + d] = acc[d];
                }
            }
        }
        return out;
    };
    // the worst relative L2 distance over the rows' heads
    auto worst = [&](const auto& a, const auto& b) {
        double w = 0;
        for (size_t hh = 0; hh < outn / HD; ++hh) {
            double e = 0, n = 0;
            for (int d = 0; d < HD; ++d) {
                const double x = (double) a[hh * HD + d], y = (double) b[hh * HD + d];
                e += (x - y) * (x - y);
                n += y * y;
            }
            w = std::max(w, std::sqrt(e / (n + 1e-300)));
        }
        return w;
    };

    std::vector<int32_t> t_exact(BLOCKS), t_mixed(BLOCKS), t_packed(BLOCKS);
    for (int b = 0; b < BLOCKS; ++b) {
        t_exact[(size_t) b] = b;
        t_mixed[(size_t) b] = b % 3 == 0 ? -16 - b : b % 3 == 1 ? b : -3;
        t_packed[(size_t) b] = -16 - b;
    }
    // 1. no packed block: bit for bit the merge without the packed chunk
    const auto ex0 = run(t_exact, false, 0, R);
    const auto ex1 = run(t_exact, true, 0, R);
    {
        const size_t da = bitdiff(ex0.first, ex1.first, 0, outn), dg = bitdiff(ex0.second, ex1.second, 0, outn);
        if (da || dg) ++g_fail;
        std::printf("1. no packed block, packed chunk on vs off: %s (attn %zu, gated %zu of %zu differ)\n",
                    da || dg ? "FAIL" : "bitwise", da, dg, outn);
    }
    // 2. against the CPU reference
    const auto ref_exact = reference(t_exact);
    const auto ref_mixed = reference(t_mixed);
    const auto ref_packed = reference(t_packed);
    const auto mx = run(t_mixed, true, 0, R);
    const auto pk = run(t_packed, true, 0, R);
    {
        const double e0 = worst(ex0.first, ref_exact), e1 = worst(mx.first, ref_mixed), e2 = worst(pk.first, ref_packed);
        const bool bad = e0 > 2e-2 || e1 > 2e-2 || e2 > 2e-2;
        if (bad) ++g_fail;
        if (bad) {   // by row
            std::string per;
            for (int r = 0; r < R; ++r) {
                const size_t o = (size_t) r * NH * HD, n = (size_t) NH * HD;
                const std::vector<float> a(ex0.first.begin() + o, ex0.first.begin() + o + n);
                const std::vector<double> b(ref_exact.begin() + o, ref_exact.begin() + o + n);
                double w = 0;
                for (int hh = 0; hh < NH; ++hh) {
                    double e = 0, m = 0;
                    for (int dd = 0; dd < HD; ++dd) {
                        const double x = a[(size_t) hh * HD + dd], y = b[(size_t) hh * HD + dd];
                        e += (x - y) * (x - y);
                        m += y * y;
                    }
                    w = std::max(w, std::sqrt(e / (m + 1e-300)));
                }
                char buf[32];
                std::snprintf(buf, sizeof buf, " %.2e", w);
                per += buf;
            }
            std::printf("   all exact against fp64, by row:%s\n", per.c_str());
        }
        std::printf("2. against fp64 on the CPU, worst |out - ref| / |ref| of a head: all exact %.2e, exact + packed + "
                    "hidden %.2e, all packed %.2e: %s\n", e0, e1, e2, bad ? "FAIL" : "ok");
    }
    // 3. the packed reading against the same blocks restored exact
    {
        const double g = worst(pk.first, ex0.first), c = worst(ref_packed, ref_exact);
        const bool bad = g > 1.5 * c + 2e-2;
        if (bad) ++g_fail;
        std::printf("3. all packed against the same blocks restored exact: worst %.3f (the CPU references' NVFP4 "
                    "rounding: %.3f): %s\n", g, c, bad ? "FAIL" : "ok");
    }
    // 4. each row alone
    {
        size_t d = 0;
        std::string per;
        for (int r = 0; r < R; ++r) {
            const auto one = run(t_mixed, true, r, 1);
            const size_t dr = bitdiff(one.first, mx.first, (size_t) r * NH * HD, (size_t) NH * HD) +
                              bitdiff(one.second, mx.second, (size_t) r * NH * HD, (size_t) NH * HD);
            per += " " + std::to_string(dr);
            d += dr;
        }
        if (d) ++g_fail;
        std::printf("4. each row alone against inside the window: %s (values differing by row:%s)\n", d ? "FAIL" : "bitwise",
                    per.c_str());
    }
    {   // no cell dropped from the union
        const auto cnt = down(ka.s.counts, 4);
        if (cnt[3] != 0) ++g_fail;
        std::printf("   cells dropped from the union: %d\n", cnt[3]);
    }
    {   // the time of the packed path, one layer of this window, every selected block packed
        up(d_table, t_packed);
        ka.q = d_q;
        ka.ids = d_ids;
        ka.steps = d_steps;
        ka.rows = R;
        int64_t cells = 0;
        for (const Row& r : rows) cells += r.width;
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "event");
        ck(cudaEventCreate(&e1), "event");
        constexpr int kReps = 50;
        k::kvtc_packed_attn(ka, st);
        cudaEventRecord(e0, st);
        for (int i = 0; i < kReps; ++i) k::kvtc_packed_attn(ka, st);
        cudaEventRecord(e1, st);
        ck(cudaEventSynchronize(e1), "timing");
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        cudaEventRecord(e0, st);
        for (int i = 0; i < kReps; ++i)
            k::qsa_dec_attn(d_q, pools, d_ids, d_steps, cap, s, d_scr, d_attn, R, st, d_qf, d_gated, nullptr, nullptr,
                            true, true);
        cudaEventRecord(e1, st);
        ck(cudaEventSynchronize(e1), "timing");
        float ms2 = 0;
        cudaEventElapsedTime(&ms2, e0, e1);
        std::printf("   time, one layer, %d rows, %lld cells all packed: packed partial %.1f us, the exact chunks and "
                    "merge %.1f us\n", R, (long long) cells, 1000.0 * ms / kReps, 1000.0 * ms2 / kReps);
        float st_ms[k::kKvtcAttnStages] = {}, sum[k::kKvtcAttnStages] = {};
        for (int i = 0; i < 10; ++i) {
            k::kvtc_packed_attn_timed(ka, st, st_ms);
            for (int j = 0; j < k::kKvtcAttnStages; ++j) sum[j] += st_ms[j];
        }
        std::printf("   stages (us):");
        for (int j = 0; j < k::kKvtcAttnStages; ++j) std::printf(" %s %.1f", k::kvtc_attn_stage(j), 100.0 * sum[j]);
        std::printf("\n");
        // the RoPE table in page-locked host memory the card reads through the bus, against the card's own table; the
        // L2 is flushed before each call (between layers other data passes through it)
        void* hrope = nullptr;
        uint8_t* flush = dalloc<uint8_t>((size_t) 96 << 20);
        if (cudaHostAlloc(&hrope, (cosv.size() + sinv.size()) * 4, cudaHostAllocMapped) == cudaSuccess) {
            std::memcpy(hrope, cosv.data(), cosv.size() * 4);
            std::memcpy((float*) hrope + cosv.size(), sinv.data(), sinv.size() * 4);
            void* dh = nullptr;
            cudaHostGetDevicePointer(&dh, hrope, 0);
            auto flushed = [&](const float* c, const float* sn) {
                ka.cos_tab = c;
                ka.sin_tab = sn;
                float total = 0;
                for (int i = 0; i < 20; ++i) {
                    cudaMemsetAsync(flush, i & 0xff, (size_t) 96 << 20, st);
                    cudaEventRecord(e0, st);
                    k::kvtc_packed_attn(ka, st);
                    cudaEventRecord(e1, st);
                    ck(cudaEventSynchronize(e1), "timing");
                    float t = 0;
                    cudaEventElapsedTime(&t, e0, e1);
                    total += t;
                }
                return 1000.0f * total / 20;
            };
            const float on_card = flushed(d_cos, d_sin), on_host = flushed((const float*) dh, (const float*) dh + cosv.size());
            // the composed rotation (two small tables on the card) with the table left in host memory: its time, and
            // its partials against the table's
            basalt::kernels::RopeScaling sc;
            sc.freq_base = cal.g.rope_base;
            const int lo_n = 1 << k::kKvtcRopeLoBits, n_hi = (CELLS + lo_n - 1) / lo_n;
            std::vector<float> rh((size_t) n_hi * HALF * 2), rl((size_t) lo_n * HALF * 2);
            k::build_rope_pair_tables(NROT, sc, CELLS, k::kKvtcRopeLoBits, rh.data(), rl.data());
            float* d_rh = dalloc<float>(rh.size());
            float* d_rl = dalloc<float>(rl.size());
            up(d_rh, rh);
            up(d_rl, rl);
            ka.cos_tab = d_cos;
            ka.sin_tab = d_sin;
            k::kvtc_packed_attn(ka, st);
            const auto part_table = down(d_scr, sf * R);
            ka.rope_hi = (const float2*) d_rh;
            ka.rope_lo = (const float2*) d_rl;
            k::kvtc_packed_attn(ka, st);
            const auto part_comp = down(d_scr, sf * R);
            // each head's packed partial as an output (acc / l, 256 values) and its log2 maximum: the composed rotation
            // against the table's, the output relative to its norm, m absolute
            double worst_o = 0, worst_m = 0;
            const int nc = ka.n_chunks, ch = ka.chunk;
            for (int r = 0; r < R; ++r) {
                const float* pt = part_table.data() + (size_t) r * sf;
                const float* pc = part_comp.data() + (size_t) r * sf;
                const size_t mo = (size_t) nc * NKV * G * HD, lo_ = mo + (size_t) nc * NKV * G;
                for (int kvh = 0; kvh < NKV; ++kvh)
                    for (int h = 0; h < G; ++h) {
                        const int slot = kvh * nc + ch;
                        const double lt = pt[lo_ + (size_t) slot * G + h], lc = pc[lo_ + (size_t) slot * G + h];
                        if (!(lt > 0) || !(lc > 0)) continue;
                        worst_m = std::max(worst_m, (double) std::fabs(pt[mo + (size_t) slot * G + h] -
                                                                       pc[mo + (size_t) slot * G + h]));
                        double d2 = 0, n2 = 0;
                        for (int i = 0; i < HD; ++i) {
                            const size_t at = ((size_t) slot * G + h) * HD + i;
                            const double ot = pt[at] / lt, oc = pc[at] / lc;
                            d2 += (oc - ot) * (oc - ot);
                            n2 += ot * ot;
                        }
                        if (n2 > 0) worst_o = std::max(worst_o, std::sqrt(d2 / n2));
                    }
            }
            const float composed = flushed((const float*) dh, (const float*) dh + cosv.size());
            ka.rope_hi = nullptr;
            ka.rope_lo = nullptr;
            // the pool in page-locked host memory instead: a window's (or a row group's) whole records gathered to the
            // card first (scattered slots of a pool of 16,384 records), then read as now. Measured: the gather alone
            // for the union sizes of the logs (1,800 blocks a decode window, 2,048 a row group), L2 flushed
            {
                constexpr int64_t kHostRecs = 16384;
                const int64_t rb = (int64_t) (recs.size() / BLOCKS);
                void* hp = nullptr;
                if (cudaHostAlloc(&hp, (size_t) (kHostRecs * rb + k::kKvtcPoolTail), cudaHostAllocMapped) == cudaSuccess) {
                    for (int64_t i = 0; i < kHostRecs; ++i)
                        std::memcpy((uint8_t*) hp + i * rb, recs.data() + (i % BLOCKS) * rb, (size_t) rb);
                    void* hd = nullptr;
                    cudaHostGetDevicePointer(&hd, hp, 0);
                    std::mt19937 pick(7);
                    std::vector<int32_t> saved(2048), order(2048);
                    for (int i = 0; i < 2048; ++i) {
                        saved[(size_t) i] = -16 - (int32_t) (pick() % kHostRecs);   // a packed entry: its slot
                        order[(size_t) i] = i;
                    }
                    int32_t* d_saved = dalloc<int32_t>(saved.size());
                    int32_t* d_order = dalloc<int32_t>(order.size());
                    up(d_saved, saved);
                    up(d_order, order);
                    uint8_t* stage = dalloc<uint8_t>((size_t) (2048 * rb));
                    auto gather = [&](int64_t n) {
                        float total = 0;
                        for (int i = 0; i < 20; ++i) {
                            cudaMemsetAsync(flush, i & 0xff, (size_t) 96 << 20, st);
                            cudaEventRecord(e0, st);
                            k::kvtc_union_gather((const uint8_t*) hd, rb, d_saved, d_order, n, stage, st);
                            cudaEventRecord(e1, st);
                            ck(cudaEventSynchronize(e1), "timing");
                            float t = 0;
                            cudaEventElapsedTime(&t, e0, e1);
                            total += t;
                        }
                        return 1000.0f * total / 20;
                    };
                    const float g1800 = gather(1800), g2048 = gather(2048);
                    std::printf("   pool in page-locked host memory: gathering 1,800 records (%.1f MB) %.1f us, 2,048 "
                                "(%.1f MB) %.1f us (%.1f GB/s); a decode window's layer: gather + packed partial "
                                "%.1f us against %.1f us from the card pool (x%.2f)\n",
                                1800.0 * rb / 1e6, g1800, 2048.0 * rb / 1e6, g2048, 2048.0 * rb / (g2048 * 1e3),
                                g1800 + on_card, on_card, (g1800 + on_card) / on_card);
                    cudaFreeHost(hp);
                }
            }
            if (worst_o > 1e-3 || worst_m > 1e-3) ++g_fail;
            std::printf("   L2 flushed before each call: packed partial %.1f us with the RoPE table on the card, %.1f us "
                        "with it in page-locked host memory, %.1f us composed from two small tables (partials against "
                        "the table's: outputs worst rel. %.1e, log2 maxima %.1e)\n", on_card, on_host, composed, worst_o, worst_m);
            ka.cos_tab = d_cos;
            ka.sin_tab = d_sin;
            cudaFreeHost(hrope);
        }
    }
    std::printf(g_fail ? "kvtc_merge_parity: FAILED\n" : "kvtc_merge_parity: ALL OK\n");
    return g_fail ? 1 : 0;
}
