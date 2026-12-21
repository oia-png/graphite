// src/program/route_eval_main.cpp - basalt-route-eval DIR: how well a later layer's router predicts that layer's
// experts from an earlier layer's router input, read from a route tap (--diag-route-tap, core/route_tap.hpp;
// docs/design/expert-lookahead.md). CPU only.
//
// Visit v's router input x_v is fed to the routers of visits v+1 .. v+3 (distance d); their top k + slack is the
// prediction, scored against what those visits really chose. A miss is a chosen expert the card did not hold as its
// window looked it up (the tap's residency), or that a simulated card cache of C slots does not hold. The replay prices
// a token on a drive and a bus: with no lookahead every layer waits for its misses; with lookahead D the guesses of the
// next D layers are read while the layers before them compute.
#include "basalt/core/route_tap.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using basalt::core::RouteGate;
using basalt::core::RouteTapReader;
using basalt::core::TapHeader;

constexpr int kD = 4;   // distances 0 (the router's own choice again: the check) .. 3

struct Options {
    std::string dir;
    std::vector<int> slack;           // empty: 0, k/2, k
    std::vector<int> cache = {500, 1000, 1500, 2000, 3000, 4000};
    double train_frac = 0.5;
    int threads = 0;
    int64_t max_rows = 0;
    int warm = 256;                   // kept rows the simulated cache fills on before it counts
    double layer_us = 460, router_frac = 0.5, ssd_gbps = 5.0, ssd_lat_us = 100, bus_gbps = 20.0;
    bool per_layer = true;
};

void usage() {
    std::printf(
        "basalt-route-eval DIR [options]: lookahead accuracy from a route tap (--diag-route-tap DIR)\n"
        "  --slack A,B,..      extra guesses beyond k (default 0,k/2,k)\n"
        "  --cache C,..        simulated card cache sizes, experts in all (default 500,1000,1500,2000,3000,4000)\n"
        "  --train-frac F      the kept rows the token table and the frequency baseline learn from (default 0.5)\n"
        "  --warm N            kept rows the simulated cache fills on before it counts (default 256)\n"
        "  --layer-us U        replay: a layer's GPU time (default 460)\n"
        "  --router-frac F     replay: the share of a layer before its router (default 0.5)\n"
        "  --ssd-gbps B        replay: the drive's read rate, GB/s (default 5)\n"
        "  --ssd-lat-us L      replay: a read's latency (default 100)\n"
        "  --bus-gbps P        replay: the host-to-card copy rate, GB/s (default 20)\n"
        "  --threads N         (default: every core)\n"
        "  --max-rows N        read at most N rows\n"
        "  --no-per-layer      leave out the per-layer table\n");
}

std::vector<int> parse_list(const char* s) {
    std::vector<int> out;
    for (const char* p = s; *p;) {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) break;
        out.push_back((int) v);
        p = *end == ',' ? end + 1 : end;
    }
    return out;
}

float dot(const float* a, const float* b, int n) {
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int i = 0;
    for (; i + 8 <= n; i += 8)
        for (int j = 0; j < 8; ++j) s[j] += a[i + j] * b[i + j];
    float t = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    for (; i < n; ++i) t += a[i] * b[i];
    return t;
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float sqrt_softplus(float x) { return std::sqrt(x > 20.0f ? x : std::log1p(std::exp(x))); }

struct Row {
    uint32_t run = 0, window = 0;
    int32_t token = 0;
    int64_t pos = 0;
    uint8_t kept = 0, card_known = 0;
};

struct Data {
    TapHeader h{};
    int V = 0, NE = 0, K = 0, NI = 0, KP = 0, CB = 0;
    std::vector<uint64_t> blob;
    std::vector<Row> rows;
    std::vector<int16_t> real;    // [r][v][K]
    std::vector<uint8_t> card;    // [r][v][CB]
    std::vector<int16_t> pred;    // [r][v][d][KP]; -1 where v - d < 0
    int16_t* pred_at(size_t r, int v, int d) { return pred.data() + (((r * V + v) * kD + d) * (size_t) KP); }
    const int16_t* pred_at(size_t r, int v, int d) const {
        return pred.data() + (((r * V + v) * kD + d) * (size_t) KP);
    }
    const int16_t* real_at(size_t r, int v) const { return real.data() + (r * V + v) * (size_t) K; }
    bool on_card(size_t r, int v, int e) const {
        return (card[(r * V + v) * (size_t) CB + (size_t) (e >> 3)] >> (e & 7)) & 1;
    }
};

// ---- pass 1: read the rows, compute every prediction

void predict_block(Data& D, const RouteTapReader& rd, const std::vector<RouteTapReader::Row>& block, size_t r0, int threads) {
    const TapHeader& h = D.h;
    const int V = D.V, NE = D.NE, NI = D.NI, KP = D.KP, RR = (int) h.router_rows;
    const RouteGate gate = (RouteGate) h.gate;
    const float* W = rd.routers().data();
    const float* B = rd.bias().empty() ? nullptr : rd.bias().data();
    std::atomic<int> next{0};
    auto work = [&] {
        std::vector<float> logit((size_t) RR), score((size_t) NE);
        std::vector<int> idx((size_t) NE);
        for (int m; (m = next.fetch_add(1)) < V;) {
            const float* Wm = W + (size_t) m * RR * NI;
            const float* bm = B != nullptr ? B + (size_t) m * NE : nullptr;
            for (size_t i = 0; i < block.size(); ++i) {
                for (int d = 0; d < kD; ++d) {
                    int16_t* out = D.pred_at(r0 + i, m, d);
                    const int src = m - d;
                    if (src < 0) {
                        std::fill(out, out + KP, (int16_t) -1);
                        continue;
                    }
                    const float* x = block[i].x.data() + (size_t) src * NI;
                    for (int e = 0; e < RR; ++e) logit[(size_t) e] = dot(Wm + (size_t) e * NI, x, NI);
                    for (int e = 0; e < NE; ++e) {
                        float s;
                        switch (gate) {
                        case RouteGate::Sigmoid: s = sigmoid(logit[(size_t) e]); break;
                        case RouteGate::SqrtSoftplus: s = sqrt_softplus(logit[(size_t) e]); break;
                        case RouteGate::SigmoidPair: s = sigmoid(logit[(size_t) e]) + sigmoid(logit[(size_t) (e + NE)]); break;
                        default: s = logit[(size_t) e]; break;
                        }
                        score[(size_t) e] = bm != nullptr ? s + bm[e] : s;
                    }
                    std::iota(idx.begin(), idx.end(), 0);
                    std::partial_sort(idx.begin(), idx.begin() + KP, idx.end(), [&](int a, int b) {
                        return score[(size_t) a] > score[(size_t) b] || (score[(size_t) a] == score[(size_t) b] && a < b);
                    });
                    for (int j = 0; j < KP; ++j) out[j] = (int16_t) idx[(size_t) j];
                }
            }
        }
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; ++t) pool.emplace_back(work);
    work();
    for (std::thread& t : pool) t.join();
}

bool load(Data& D, const Options& o, int threads, int smax) {
    RouteTapReader rd;
    std::string err;
    if (!rd.open(o.dir, err)) {
        std::fprintf(stderr, "basalt-route-eval: %s\n", err.c_str());
        return false;
    }
    D.h = rd.header();
    D.V = (int) D.h.visits;
    D.NE = (int) D.h.n_expert;
    D.K = (int) D.h.top_k;
    D.NI = (int) D.h.n_in;
    D.KP = std::min(D.NE, D.K + smax);
    D.CB = (D.NE + 7) / 8;
    D.blob = rd.blob_bytes();
    const size_t B = 32;
    std::vector<RouteTapReader::Row> block;
    block.reserve(B);
    RouteTapReader::Row row;
    auto flush = [&] {
        if (block.empty()) return;
        const size_t r0 = D.rows.size() - block.size();
        D.pred.resize(D.rows.size() * (size_t) D.V * kD * (size_t) D.KP);
        predict_block(D, rd, block, r0, threads);
        block.clear();
    };
    while ((o.max_rows <= 0 || (int64_t) D.rows.size() < o.max_rows) && rd.next(row)) {
        Row m;
        m.run = row.h.run;
        m.window = row.h.window;
        m.token = row.h.token;
        m.pos = row.h.pos;
        m.kept = row.h.kept;
        m.card_known = (uint8_t) (row.h.flags & 1u);
        D.rows.push_back(m);
        for (int v = 0; v < D.V; ++v)
            for (int j = 0; j < D.K; ++j) D.real.push_back((int16_t) row.ids[(size_t) v * D.K + j]);
        D.card.insert(D.card.end(), row.card.begin(), row.card.end());
        block.push_back(row);
        if (block.size() == B) flush();
        if (D.rows.size() % 1024 == 0) std::fprintf(stderr, "\r%zu rows", D.rows.size());
    }
    flush();
    std::fprintf(stderr, "\r%zu rows read\n", D.rows.size());
    return !D.rows.empty();
}

// ---- helpers over the stored sets

bool in(const int16_t* s, int n, int e) {
    for (int i = 0; i < n; ++i)
        if (s[i] == e) return true;
    return false;
}

struct Ratio {
    double hit = 0, all = 0;
    void add(double h, double a) { hit += h; all += a; }
    double r() const { return all > 0 ? hit / all : 0.0; }
};

std::string pct(double r) {
    char b[16];
    std::snprintf(b, sizeof b, "%5.1f%%", 100.0 * r);
    return b;
}

// ---- the simulated card cache (per layer, LRU or the train part's hottest)

struct Cache {
    int V = 0, NE = 0, cap = 0;
    bool lru = true;
    std::vector<uint32_t> stamp;   // [v][e]: 0 = not held
    std::vector<int> count;
    uint32_t clock = 0;
    void init(int v, int ne, int c, bool is_lru, const std::vector<std::vector<int>>* hot) {
        V = v; NE = ne; cap = std::max(1, std::min(c, ne)); lru = is_lru;
        stamp.assign((size_t) V * NE, 0);
        count.assign((size_t) V, 0);
        clock = 1;
        if (!lru && hot != nullptr)
            for (int l = 0; l < V; ++l)
                for (int j = 0; j < cap && j < (int) (*hot)[(size_t) l].size(); ++j) {
                    stamp[(size_t) l * NE + (*hot)[(size_t) l][(size_t) j]] = 1;
                    ++count[(size_t) l];
                }
    }
    bool holds(int v, int e) const { return stamp[(size_t) v * NE + e] != 0; }
    void touch(int v, const int16_t* ids, int k) {   // after the layer's lookup
        if (!lru) return;
        ++clock;
        uint32_t* st = stamp.data() + (size_t) v * NE;
        for (int j = 0; j < k; ++j)   // the hits first: stamped now, so no miss of this lookup evicts them
            if (ids[j] >= 0 && st[ids[j]] != 0) st[ids[j]] = clock;
        for (int j = 0; j < k; ++j) {
            const int e = ids[j];
            if (e < 0 || st[e] != 0) continue;
            if (count[(size_t) v] >= cap) {   // the layer's least recently used gives way
                int victim = -1;
                uint32_t best = UINT32_MAX;
                for (int x = 0; x < NE; ++x)
                    if (st[x] != 0 && st[x] != clock && st[x] < best) { best = st[x]; victim = x; }
                if (victim < 0) continue;
                st[victim] = 0;
                --count[(size_t) v];
            }
            st[e] = clock;
            ++count[(size_t) v];
        }
    }
};

// ---- the replay of one token sequence on a drive and a bus

// The design's reader (docs/design/expert-lookahead.md, ExpertStream): requests wait in a queue ordered by their layer
// (the nearest first), then by arrival; the drive starts the next one when it is free, reading at its rate, and a read
// lands its latency later and crosses the bus after it. A guess not yet started is dropped once its layer's router
// refutes it, or once a nearer guess for its layer leaves it out; a started read always completes.
struct Replay {
    int D = 0;                                        // lookahead distance (0: on demand)
    double drive = 0, bus = 0;                        // when the drive and the bus are next free (us)
    double now = 0, stall = 0, bytes = 0, wrong_bytes = 0;
    int64_t tokens = 0;
    std::vector<double> land;                         // [v][e]: landing time; kNone, or kQueued while it waits
    struct Req { int v, e; double at; uint64_t seq; bool guess; };
    std::vector<Req> queue;
    uint64_t seq = 0;
    static constexpr double kNone = -1.0, kQueued = -2.0;

    void push(int v, int e, bool guess, int NE) {
        double& l = land[(size_t) v * NE + e];
        if (l != kNone) return;
        l = kQueued;
        queue.push_back({v, e, now, seq++, guess});
    }
    // starts the queue's first request; its bytes `b`, its rates in bytes a us
    template <class Blob, class Real>
    void start_next(int NE, const Blob& blob, const Real& is_real, double B, double P, double lat) {
        size_t best = 0;
        for (size_t i = 1; i < queue.size(); ++i)
            if (queue[i].v < queue[best].v || (queue[i].v == queue[best].v && queue[i].seq < queue[best].seq)) best = i;
        const Req q = queue[best];
        queue.erase(queue.begin() + (std::ptrdiff_t) best);
        const double b = blob(q.v);
        const double start = std::max(drive, q.at);
        drive = start + b / B;
        bus = std::max(drive + lat, bus) + b / P;
        land[(size_t) q.v * NE + q.e] = bus;
        bytes += b;
        if (q.guess && !is_real(q.v, q.e)) wrong_bytes += b;
    }
    // drops the queued guesses for layer v that `keep` leaves out
    template <class Keep>
    void drop(int v, int NE, const Keep& keep) {
        for (size_t i = 0; i < queue.size();) {
            if (queue[i].v == v && queue[i].guess && !keep(queue[i].e)) {
                land[(size_t) v * NE + queue[i].e] = kNone;
                queue.erase(queue.begin() + (std::ptrdiff_t) i);
            } else {
                ++i;
            }
        }
    }
};

}  // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "basalt-route-eval: %s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { usage(); return 0; }
        else if (a == "--slack") o.slack = parse_list(val());
        else if (a == "--cache") o.cache = parse_list(val());
        else if (a == "--train-frac") o.train_frac = std::atof(val());
        else if (a == "--warm") o.warm = std::atoi(val());
        else if (a == "--layer-us") o.layer_us = std::atof(val());
        else if (a == "--router-frac") o.router_frac = std::atof(val());
        else if (a == "--ssd-gbps") o.ssd_gbps = std::atof(val());
        else if (a == "--ssd-lat-us") o.ssd_lat_us = std::atof(val());
        else if (a == "--bus-gbps") o.bus_gbps = std::atof(val());
        else if (a == "--threads") o.threads = std::atoi(val());
        else if (a == "--max-rows") o.max_rows = std::atoll(val());
        else if (a == "--no-per-layer") o.per_layer = false;
        else if (!a.empty() && a[0] == '-') { std::fprintf(stderr, "basalt-route-eval: unknown option %s\n", a.c_str()); return 2; }
        else o.dir = a;
    }
    if (o.dir.empty()) { usage(); return 2; }
    const int threads = o.threads > 0 ? o.threads : std::max(1, (int) std::thread::hardware_concurrency());

    // the header first, for the slacks' default
    int K0 = 0;
    {
        RouteTapReader probe;
        std::string err;
        if (!probe.open(o.dir, err)) { std::fprintf(stderr, "basalt-route-eval: %s\n", err.c_str()); return 1; }
        K0 = (int) probe.header().top_k;
    }
    if (o.slack.empty()) o.slack = {0, K0 / 2, K0};
    const int smax = *std::max_element(o.slack.begin(), o.slack.end());
    Data D;
    if (!load(D, o, threads, smax)) { std::fprintf(stderr, "basalt-route-eval: no rows\n"); return 1; }
    const int V = D.V, K = D.K, NE = D.NE;
    const size_t R = D.rows.size();
    const char* gates[] = {"softmax", "sigmoid", "sqrt-softplus", "sigmoid pair"};
    // the kept rows in order: one sequence per run; a position that does not follow starts a new one
    std::vector<size_t> kept;
    size_t n_card = 0;
    for (size_t r = 0; r < R; ++r) {
        if (D.rows[r].kept != 0) kept.push_back(r);
        n_card += D.rows[r].card_known;
    }
    std::vector<int> prev((size_t) R, -1);   // the kept row before a kept row in its sequence
    for (size_t i = 1; i < kept.size(); ++i) {
        const Row& a = D.rows[kept[i - 1]];
        const Row& b = D.rows[kept[i]];
        if (a.run == b.run && b.pos == a.pos + 1) prev[kept[i]] = (int) kept[i - 1];
    }
    double mean_blob = 0;
    for (uint64_t b : D.blob) mean_blob += (double) b;
    mean_blob /= (double) V;
    std::printf("route tap %s\n  model %s: %d visits x %d experts, top-%d, %s, router input %d wide, blob %.2f MB\n",
                o.dir.c_str(), D.h.model, V, NE, K, gates[D.h.gate < 4 ? D.h.gate : 0], D.NI, mean_blob / 1e6);
    std::printf("  rows %zu (kept %zu, with residency %zu), slacks", R, kept.size(), n_card);
    for (int s : o.slack) std::printf(" %d", s);
    std::printf("\n\n");

    // ---- the check: the routers recomputed on their own input give the recorded choice
    {
        Ratio rec;
        size_t exact = 0, n = 0;
        for (size_t r = 0; r < R; ++r)
            for (int v = 0; v < V; ++v) {
                const int16_t* p = D.pred_at(r, v, 0);
                const int16_t* t = D.real_at(r, v);
                int h = 0;
                for (int j = 0; j < K; ++j) h += in(p, K, t[j]) ? 1 : 0;
                rec.add(h, K);
                exact += h == K ? 1 : 0;
                ++n;
            }
        std::printf("check (distance 0: each router on its own input): recall %s, same set %s\n\n", pct(rec.r()).c_str(),
                    pct((double) exact / (double) n).c_str());
    }

    // ---- recall by distance and slack, and the misses the card had
    std::printf("recall of the real top-%d, every row (miss recall: the chosen experts the card did not hold)\n", K);
    std::printf("  d  slack  recall   miss-recall  useful/token  wrong/token (experts; MB)\n");
    double card_hit = 0, card_all = 0, miss_per_token = 0;
    for (size_t r = 0; r < R; ++r) {
        if (!D.rows[r].card_known) continue;
        for (int v = 0; v < V; ++v) {
            const int16_t* t = D.real_at(r, v);
            for (int j = 0; j < K; ++j) {
                if (t[j] < 0) continue;
                card_all += 1;
                card_hit += D.on_card(r, v, t[j]) ? 1 : 0;
            }
        }
    }
    miss_per_token = n_card > 0 ? (card_all - card_hit) / (double) n_card : 0.0;
    for (int d = 1; d < kD; ++d)
        for (int s : o.slack) {
            const int n = std::min(D.KP, K + s);
            Ratio rec, mrec;
            double useful = 0, wrong = 0, wrong_bytes = 0, useful_bytes = 0;
            for (size_t r = 0; r < R; ++r)
                for (int v = d; v < V; ++v) {
                    const int16_t* p = D.pred_at(r, v, d);
                    const int16_t* t = D.real_at(r, v);
                    int h = 0;
                    for (int j = 0; j < K; ++j) h += in(p, n, t[j]) ? 1 : 0;
                    rec.add(h, K);
                    if (!D.rows[r].card_known) continue;
                    for (int j = 0; j < K; ++j)
                        if (t[j] >= 0 && !D.on_card(r, v, t[j])) mrec.add(in(p, n, t[j]) ? 1 : 0, 1);
                    for (int j = 0; j < n; ++j) {
                        const int e = p[j];
                        if (e < 0 || D.on_card(r, v, e)) continue;
                        if (in(t, K, e)) { useful += 1; useful_bytes += (double) D.blob[(size_t) v]; }
                        else { wrong += 1; wrong_bytes += (double) D.blob[(size_t) v]; }
                    }
                }
            const double nt = n_card > 0 ? (double) n_card : 1.0;
            std::printf("  %d  %5d  %s  %s       %6.1f        %6.1f  (%.0f MB useful, %.0f MB wrong)\n", d, s,
                        pct(rec.r()).c_str(), pct(mrec.r()).c_str(), useful / nt, wrong / nt, useful_bytes / nt / 1e6,
                        wrong_bytes / nt / 1e6);
        }
    std::printf("  the card held %s of the chosen experts: %.1f misses a token (%.0f MB at the mean blob)\n\n",
                pct(card_all > 0 ? card_hit / card_all : 0).c_str(), miss_per_token, miss_per_token * mean_blob / 1e6);

    if (o.per_layer) {
        const int s_mid = o.slack.size() > 1 ? o.slack[1] : o.slack[0];
        std::printf("per target layer: recall at slack 0 / slack %d, and miss recall at slack %d\n", s_mid, s_mid);
        std::printf("  layer  card-hit   d=1 recall      d=2 recall      d=3 recall      d=1 miss  d=2 miss  d=3 miss\n");
        for (int v = 0; v < V; ++v) {
            Ratio ch;
            Ratio rc[kD][2], mr[kD];
            for (size_t r = 0; r < R; ++r) {
                const int16_t* t = D.real_at(r, v);
                if (D.rows[r].card_known)
                    for (int j = 0; j < K; ++j) ch.add(t[j] >= 0 && D.on_card(r, v, t[j]) ? 1 : 0, 1);
                for (int d = 1; d < kD && d <= v; ++d) {
                    const int16_t* p = D.pred_at(r, v, d);
                    int h0 = 0, h1 = 0;
                    for (int j = 0; j < K; ++j) {
                        h0 += in(p, K, t[j]) ? 1 : 0;
                        h1 += in(p, std::min(D.KP, K + s_mid), t[j]) ? 1 : 0;
                    }
                    rc[d][0].add(h0, K);
                    rc[d][1].add(h1, K);
                    if (D.rows[r].card_known)
                        for (int j = 0; j < K; ++j)
                            if (t[j] >= 0 && !D.on_card(r, v, t[j]))
                                mr[d].add(in(p, std::min(D.KP, K + s_mid), t[j]) ? 1 : 0, 1);
                }
            }
            std::printf("  %5d  %s ", v, pct(ch.r()).c_str());
            for (int d = 1; d < kD; ++d)
                if (d <= v) std::printf("  %s/%s", pct(rc[d][0].r()).c_str(), pct(rc[d][1].r()).c_str());
                else std::printf("  %15s", "-");
            for (int d = 1; d < kD; ++d)
                if (d <= v) std::printf("   %s", pct(mr[d].r()).c_str());
                else std::printf("   %6s", "-");
            std::printf("\n");
        }
        std::printf("\n");
    }

    // ---- the baselines: the previous token's set, the train part's hottest, the token table (first layers)
    const size_t n_train = (size_t) ((double) kept.size() * o.train_frac);
    std::vector<std::vector<uint32_t>> freq((size_t) V, std::vector<uint32_t>((size_t) NE, 0));
    const int TL = std::min(V, 4);   // the token table's layers
    std::unordered_map<int32_t, std::vector<uint16_t>> table;
    for (size_t i = 0; i < n_train; ++i) {
        const size_t r = kept[i];
        std::vector<uint16_t>& tc = table[D.rows[r].token];
        if (tc.empty()) tc.assign((size_t) TL * NE, 0);
        for (int v = 0; v < V; ++v) {
            const int16_t* t = D.real_at(r, v);
            for (int j = 0; j < K; ++j)
                if (t[j] >= 0) {
                    ++freq[(size_t) v][(size_t) t[j]];
                    if (v < TL && tc[(size_t) v * NE + t[j]] < 65535) ++tc[(size_t) v * NE + t[j]];
                }
        }
    }
    std::vector<std::vector<int>> hot((size_t) V);   // the train part's experts by use, per layer
    for (int v = 0; v < V; ++v) {
        hot[(size_t) v].resize((size_t) NE);
        std::iota(hot[(size_t) v].begin(), hot[(size_t) v].end(), 0);
        std::stable_sort(hot[(size_t) v].begin(), hot[(size_t) v].end(),
                         [&](int a, int b) { return freq[(size_t) v][(size_t) a] > freq[(size_t) v][(size_t) b]; });
    }
    {
        const int s_mid = o.slack.size() > 1 ? o.slack[1] : o.slack[0];
        const int n = std::min(NE, K + s_mid);
        std::printf("baselines on the test part (%zu kept rows after the first %zu), slack %d: recall / miss recall\n",
                    kept.size() - n_train, n_train, s_mid);
        std::printf("  layer  previous token     hottest (train)    token table        lookahead d=1      d=2\n");
        size_t seen = 0, total = 0;
        for (int v = 0; v < V; ++v) {
            Ratio pr, pm, fr, fm, tr, tm, l1, l1m, l2, l2m;
            for (size_t i = n_train; i < kept.size(); ++i) {
                const size_t r = kept[i];
                const int16_t* t = D.real_at(r, v);
                const bool ck = D.rows[r].card_known != 0;
                std::vector<int16_t> tab;
                if (v < TL) {
                    const auto it = table.find(D.rows[r].token);
                    if (v == 0) { ++total; seen += it != table.end() ? 1 : 0; }
                    std::vector<int> order(hot[(size_t) v]);
                    if (it != table.end()) {
                        const uint16_t* c = it->second.data() + (size_t) v * NE;
                        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return c[a] > c[b]; });
                    }
                    for (int j = 0; j < n; ++j) tab.push_back((int16_t) order[(size_t) j]);
                }
                std::vector<int16_t> fz;
                for (int j = 0; j < n; ++j) fz.push_back((int16_t) hot[(size_t) v][(size_t) j]);
                for (int j = 0; j < K; ++j) {
                    const int e = t[j];
                    if (e < 0) continue;
                    const bool miss = ck && !D.on_card(r, v, e);
                    if (prev[r] >= 0) {
                        const bool h = in(D.real_at((size_t) prev[r], v), K, e);
                        pr.add(h, 1);
                        if (miss) pm.add(h, 1);
                    }
                    const bool hf = in(fz.data(), n, e);
                    fr.add(hf, 1);
                    if (miss) fm.add(hf, 1);
                    if (v < TL) {
                        const bool ht = in(tab.data(), n, e);
                        tr.add(ht, 1);
                        if (miss) tm.add(ht, 1);
                    }
                    if (v >= 1) {
                        const bool h1 = in(D.pred_at(r, v, 1), n, e);
                        l1.add(h1, 1);
                        if (miss) l1m.add(h1, 1);
                    }
                    if (v >= 2) {
                        const bool h2 = in(D.pred_at(r, v, 2), n, e);
                        l2.add(h2, 1);
                        if (miss) l2m.add(h2, 1);
                    }
                }
            }
            if (v >= TL && v % 4 != 3 && v != V - 1) continue;   // the first layers and every fourth after them
            auto two = [](const Ratio& a, const Ratio& b) { return pct(a.r()) + " / " + pct(b.r()); };
            std::printf("  %5d  %s  %s  %s  %s  %s\n", v, two(pr, pm).c_str(), two(fr, fm).c_str(),
                        v < TL ? two(tr, tm).c_str() : "       -         ", v >= 1 ? two(l1, l1m).c_str() : "       -         ",
                        v >= 2 ? two(l2, l2m).c_str() : "       -");
        }
        std::printf("  the token table knew %s of the test tokens\n\n", pct(total > 0 ? (double) seen / (double) total : 0).c_str());
    }

    // ---- the simulated card cache over the kept rows, and the replay on a drive and a bus
    {
        const int s_mid = o.slack.size() > 1 ? o.slack[1] : o.slack[0];
        const int n = std::min(D.KP, K + s_mid);
        std::printf("simulated card cache (per-layer share of C experts), kept rows after %d warm-up rows, slack %d\n", o.warm, s_mid);
        std::printf("  replay: layer %.0f us (router at %.0f%%), drive %.1f GB/s + %.0f us, bus %.1f GB/s; GPU-only %.1f tok/s\n",
                    o.layer_us, 100.0 * o.router_frac, o.ssd_gbps, o.ssd_lat_us, o.bus_gbps, 1e6 / (o.layer_us * V));
        std::printf("      C  policy  hit     miss/tok  MB/tok   miss-recall d=1 d=2 d=3   wrong MB/tok d=1   "
                    "tok/s: demand  D=1    D=2    D=3   SSD MB/tok (wrong) D=0, D=1, D=3\n");
        const double Bb = o.ssd_gbps * 1e3, Pb = o.bus_gbps * 1e3;   // bytes per us
        for (int C : o.cache)
            for (int pol = 0; pol < 2; ++pol) {
                Cache cache;
                cache.init(V, NE, C / V, pol == 0, &hot);
                Ratio hit;
                Ratio mrec[kD];
                double misses = 0, wrong1 = 0;
                int64_t counted = 0;
                Replay rp[4];
                for (int i = 0; i < 4; ++i) {
                    rp[i].D = i;
                    rp[i].land.assign((size_t) V * NE, -1.0);
                }
                for (size_t i = 0; i < kept.size(); ++i) {
                    const size_t r = kept[i];
                    const bool count = (int) i >= o.warm;
                    if (count) {
                        ++counted;
                        for (int v = 0; v < V; ++v) {
                            const int16_t* t = D.real_at(r, v);
                            for (int j = 0; j < K; ++j) {
                                if (t[j] < 0) continue;
                                const bool h = cache.holds(v, t[j]);
                                hit.add(h, 1);
                                if (h) continue;
                                misses += 1;
                                for (int d = 1; d < kD && d <= v; ++d) mrec[d].add(in(D.pred_at(r, v, d), n, t[j]) ? 1 : 0, 1);
                            }
                            if (v >= 1) {
                                const int16_t* p = D.pred_at(r, v, 1);
                                for (int j = 0; j < n; ++j)
                                    if (p[j] >= 0 && !cache.holds(v, p[j]) && !in(t, K, p[j])) wrong1 += 1;
                            }
                        }
                        // the replay of this token against the cache as it stands (pol 0 only: the LRU card)
                        if (pol == 0)
                            for (Replay& q : rp) {
                                std::fill(q.land.begin(), q.land.end(), Replay::kNone);
                                q.queue.clear();
                                auto blob = [&](int v) { return (double) D.blob[(size_t) v]; };
                                auto is_real = [&](int v, int e) { return in(D.real_at(r, v), K, e); };
                                auto start = [&] { q.start_next(NE, blob, is_real, Bb, Pb, o.ssd_lat_us); };
                                for (int v = 0; v < V; ++v) {
                                    const double router = q.now + o.router_frac * o.layer_us;   // the mixer, then the router
                                    while (!q.queue.empty() && q.drive < router) start();   // the drive works meanwhile
                                    q.now = std::max(q.now, router);
                                    const int16_t* t = D.real_at(r, v);
                                    q.drop(v, NE, [&](int e) { return in(t, K, e); });   // refuted guesses go
                                    for (int j = 0; j < K; ++j)   // its own misses not asked for yet: now, first in line
                                        if (t[j] >= 0 && !cache.holds(v, t[j])) q.push(v, t[j], false, NE);
                                    for (int d = 1; d <= q.D && v + d < V; ++d) {   // the next layers' guesses, nearest first
                                        const int16_t* p = D.pred_at(r, v + d, d);
                                        q.drop(v + d, NE, [&](int e) { return in(p, n, e); });   // the nearer guess replaces
                                        for (int j = 0; j < n; ++j)
                                            if (p[j] >= 0 && !cache.holds(v + d, p[j])) q.push(v + d, p[j], true, NE);
                                    }
                                    for (;;) {   // the layer waits for its misses (the queue's first in line)
                                        bool queued = false;
                                        for (int j = 0; j < K && !queued; ++j)
                                            queued = t[j] >= 0 && q.land[(size_t) v * NE + t[j]] == Replay::kQueued;
                                        if (!queued) break;
                                        start();
                                    }
                                    double ready = q.now;
                                    for (int j = 0; j < K; ++j)
                                        if (t[j] >= 0 && !cache.holds(v, t[j]))
                                            ready = std::max(ready, q.land[(size_t) v * NE + t[j]]);
                                    q.stall += ready - q.now;
                                    q.now = ready + (1.0 - o.router_frac) * o.layer_us;
                                }
                                q.queue.clear();   // the last layers' guesses die with the token
                                ++q.tokens;
                            }
                    }
                    for (int v = 0; v < V; ++v) cache.touch(v, D.real_at(r, v), K);
                }
                if (counted == 0) continue;
                const double ct = (double) counted;
                std::printf("  %5d  %-6s  %s  %6.1f  %7.1f    %s %s %s     %7.1f       ", C, pol == 0 ? "LRU" : "static",
                            pct(hit.r()).c_str(), misses / ct, misses / ct * mean_blob / 1e6, pct(mrec[1].r()).c_str(),
                            pct(mrec[2].r()).c_str(), pct(mrec[3].r()).c_str(), wrong1 / ct * mean_blob / 1e6);
                if (pol == 0) {
                    for (const Replay& q : rp) std::printf("  %6.1f", q.now > 0 ? 1e6 * (double) q.tokens / q.now : 0.0);
                    std::printf("   %.0f, %.0f (%.0f), %.0f (%.0f)", rp[0].bytes / ct / 1e6, rp[1].bytes / ct / 1e6,
                                rp[1].wrong_bytes / ct / 1e6, rp[3].bytes / ct / 1e6, rp[3].wrong_bytes / ct / 1e6);
                }
                std::printf("\n");
            }
        std::printf("\n");
    }
    return 0;
}
