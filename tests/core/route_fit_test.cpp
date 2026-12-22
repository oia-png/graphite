// tests/core/route_fit_test.cpp - basalt-route-fit on a synthetic tap whose next inputs are a known linear map of the ones
// before: the learned matrices are the routers times that map, they find the choices the unchanged routers miss, the
// held-out prompts change nothing, and the file reads back as written. No GPU.
#include "../../src/program/route_fit.hpp"

#include "basalt/core/route_ahead.hpp"
#include "basalt/kernels/bf16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#ifndef BASALT_TEST_TMPDIR
#define BASALT_TEST_TMPDIR "."
#endif

namespace {

namespace core = basalt::core;
using basalt::kernels::bf16_from_f32;
using basalt::kernels::f32_from_bf16;

int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

constexpr int V = 3, N = 24, E = 20, K = 3, PROMPTS = 12, ROWS = 80, HELD = 3;

struct Model {
    core::RouteGate gate;
    std::vector<uint16_t> router;               // [V][E][N]
    std::vector<float> bias;                    // [V][E], empty for softmax
    std::vector<float> map;                     // [V - 1][N][N]: x of visit v + 1 = map x + shift
    std::vector<float> shift;
    explicit Model(core::RouteGate g) : gate(g) {
        std::mt19937 rng(11);
        std::normal_distribution<float> nd;
        for (int i = 0; i < V * E * N; ++i) router.push_back(bf16_from_f32(nd(rng) / std::sqrt((float) N)));
        for (int i = 0; i < (V - 1) * N * N; ++i) map.push_back(nd(rng) / std::sqrt((float) N));
        for (int i = 0; i < N; ++i) shift.push_back(nd(rng));
        if (g != core::RouteGate::Softmax)
            for (int i = 0; i < V * E; ++i) bias.push_back(0.1f * nd(rng));
    }
    float w(int v, int e, int i) const { return f32_from_bf16(router[(size_t) (v * E + e) * N + i]); }
    std::vector<int> pick(int v, const float* logits) const {
        std::vector<float> s(E);
        core::route_scores(gate, logits, bias.empty() ? nullptr : bias.data() + v * E, E, s.data());
        std::vector<int> o(E);
        std::iota(o.begin(), o.end(), 0);
        std::partial_sort(o.begin(), o.begin() + K, o.end(), [&](int a, int b) { return s[a] > s[b] || (s[a] == s[b] && a < b); });
        o.resize(K);
        return o;
    }
};

// the tap of PROMPTS prompts; `spoil`: the held-out prompts' inputs are huge
void write(const Model& m, const std::string& dir, bool spoil) {
    core::RouteTap::Spec s;
    s.dir = dir;
    s.model = "synthetic";
    s.visits = V;
    s.n_in = N;
    s.n_expert = E;
    s.top_k = K;
    s.gate = m.gate;
    s.has_bias = !m.bias.empty();
    s.blob_bytes.assign(V, 1000);
    core::RouteTap* tap = core::RouteTap::claim();
    std::string err;
    check(tap != nullptr && tap->open(s, m.router.data(), m.bias.empty() ? nullptr : m.bias.data(), err), "the tap opens");
    std::mt19937 rng(5);
    std::normal_distribution<float> nd;
    std::vector<int32_t> res(V * E);
    for (int i = 0; i < V * E; ++i) res[i] = i % 2 == 0 ? i : -1;
    constexpr int T = 4;
    for (int p = 0; p < PROMPTS; ++p)
        for (int r = 0; r < ROWS; r += T) {
            std::vector<float> x(V * T * N);
            std::vector<int32_t> ids(V * T * K), tok(T, 1);
            for (int t = 0; t < T; ++t)
                for (int v = 0; v < V; ++v) {
                    float* xv = x.data() + (v * T + t) * N;
                    const float* before = v > 0 ? x.data() + ((v - 1) * T + t) * N : nullptr;
                    for (int i = 0; i < N; ++i) {
                        xv[i] = v == 0 ? nd(rng) : m.shift[i] + 1e-3f * nd(rng);
                        for (int j = 0; v > 0 && j < N; ++j) xv[i] += m.map[((v - 1) * N + i) * N + j] * before[j];
                    }
                    std::vector<float> l(E, 0.0f);
                    for (int e = 0; e < E; ++e)
                        for (int i = 0; i < N; ++i) l[e] += m.w(v, e, i) * xv[i];
                    const std::vector<int> o = m.pick(v, l.data());
                    std::copy(o.begin(), o.end(), ids.begin() + (v * T + t) * K);
                }
            if (spoil && p >= PROMPTS - HELD)
                for (float& f : x) f = 1e6f;
            tap->window(T, tok.data(), r, x.data(), ids.data(), T, res.data());
            tap->keep(T);
        }
    tap->release();
}

void run(core::RouteGate gate, const std::string& name) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::path(BASALT_TEST_TMPDIR) / ("route_fit_test_" + name);
    std::error_code ec;
    fs::remove_all(dir, ec);
    const Model m(gate);
    write(m, (dir / "a").string(), false);
    write(m, (dir / "b").string(), true);
    basalt::program::RouteFitOptions o;
    o.threads = 2;
    double worst_learned = 1, best_same = 0;
    o.report = [&](int, int, const core::PredictorVisit& p, double unchanged, int64_t n) {
        check(n > 0, "off-card experts were counted");
        worst_learned = std::min(worst_learned, (double) p.recall);
        best_same = std::max(best_same, unchanged);
    };
    core::RoutePredictors a, b, back;
    std::string err;
    check(basalt::program::fit_route_predictors((dir / "a").string(), o, a, err), "the fit runs");
    check(worst_learned > 0.95, "the learned routers find the choices on prompts left out");
    check(best_same < worst_learned - 0.2, "the unchanged routers do not");
    check(a.h.holdout_row == (uint64_t) (PROMPTS - HELD) * ROWS && a.h.fit_rows == a.h.holdout_row, "a quarter of the prompts is held out");

    double off = 0, size = 0;   // against router x map (softmax: less the experts' mean, which its choice does not see)
    for (int d = 1; d <= 2; ++d)
        for (int v = d; v < V; ++v) {
            std::vector<double> t(E * N);
            for (int e = 0; e < E; ++e)
                for (int i = 0; i < N; ++i) t[e * N + i] = m.w(v, e, i);
            for (int s = v - 1; s >= v - d; --s) {
                std::vector<double> n(E * N, 0.0);
                for (int e = 0; e < E; ++e)
                    for (int i = 0; i < N; ++i)
                        for (int j = 0; j < N; ++j) n[e * N + j] += t[e * N + i] * m.map[(s * N + i) * N + j];
                t = n;
            }
            for (int i = 0; i < N && gate == core::RouteGate::Softmax; ++i) {
                double mean = 0;
                for (int e = 0; e < E; ++e) mean += t[e * N + i] / E;
                for (int e = 0; e < E; ++e) t[e * N + i] -= mean;
            }
            for (int k = 0; k < E * N; ++k) {
                off += std::pow(t[k] - f32_from_bf16(a.matrix(d, v)[k]), 2);
                size += t[k] * t[k];
            }
            check(a.visit[a.at(d, v)].chance_a > 0, "a better margin is a better chance");
        }
    off = std::sqrt(off / size);   // (the ridge pulls every weight a little to zero)
    std::printf("%s: the learned weights are off by %.3f of their size, recall %.3f against %.3f\n", name.c_str(), off, worst_learned, best_same);
    check(off < 0.1, "the learned matrices are the routers times the map");

    o.report = nullptr;
    check(basalt::program::fit_route_predictors((dir / "b").string(), o, b, err), "the fit runs on the spoiled tap");
    check(a.w == b.w && a.offset == b.offset, "the held-out prompts change nothing");

    const std::string file = (dir / "p.route-ahead").string();
    check(a.save(file, err) && back.load(file, err), "the file reads back");
    check(back.w == a.w && back.offset == a.offset && std::memcmp(&back.h, &a.h, sizeof a.h) == 0, "as it was written");
    fs::resize_file(file, fs::file_size(file) - 1, ec);
    check(!ec && !back.load(file, err), "a file cut short is refused");

    // through a projection that keeps every input (a rotation of them), and at work: what RouteAhead guesses is what the
    // learned routers rank first, without the experts it is told to skip
    basalt::program::RouteFitOptions q = o;
    q.proj_rows = N;
    for (int v = 0; v < V; ++v)
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) q.project.push_back(j == (i + 5) % N ? 1.0f : 0.0f);
    q.scores = (dir / "scores.bin").string();
    q.score_top = K + 2;
    double worst = 1;
    q.report = [&](int, int, const core::PredictorVisit& p, double, int64_t) { worst = std::min(worst, (double) p.recall); };
    core::RoutePredictors c;
    check(basalt::program::fit_route_predictors((dir / "a").string(), q, c, err), "the fit runs through a projection");
    check(worst > 0.95, "and finds the choices");
    check(fs::file_size(q.scores) == sizeof(basalt::program::ScoreHeader) + (size_t) PROMPTS * ROWS * 2 * V * (K + 2) * 4, "the scores are whole");
    check(c.save(file, err), "its file is written");
    core::RouteAhead ahead;
    check(!ahead.open(file, V, N + 1, E, K, nullptr, err), "rows of another width are refused");
    {   // a projection narrower than the routers' input: what it keeps still finds most of the choices
        basalt::program::RouteFitOptions narrow = o;
        narrow.proj_rows = N - 2;
        for (int v = 0; v < V; ++v)
            for (int i = 0; i < N - 2; ++i)
                for (int j = 0; j < N; ++j) narrow.project.push_back(j == i ? 1.0f : 0.0f);
        double least = 1;
        narrow.report = [&](int, int, const core::PredictorVisit& p, double, int64_t) { least = std::min(least, (double) p.recall); };
        core::RoutePredictors few;
        check(basalt::program::fit_route_predictors((dir / "a").string(), narrow, few, err), "the fit runs through a narrow projection");
        std::printf("%s: without 2 of %d inputs, recall %.3f\n", name.c_str(), N, least);
        check(least > 0.5, "and finds most of the choices");
    }
    check(ahead.open(file, V, N, E, K, m.bias.empty() ? nullptr : m.bias.data(), err), "the learned routers open");
    std::mt19937 rng(9);
    std::normal_distribution<float> nd;
    std::vector<float> x(N), rot(N), next(N), l(E, 0.0f);
    for (float& f : x) f = nd(rng);
    for (int i = 0; i < N; ++i) rot[i] = x[(i + 5) % N];
    for (int i = 0; i < N; ++i) {
        next[i] = m.shift[i];
        for (int j = 0; j < N; ++j) next[i] += m.map[i * N + j] * x[j];
    }
    for (int e = 0; e < E; ++e)
        for (int i = 0; i < N; ++i) l[e] += m.w(1, e, i) * next[i];
    const std::vector<int> want = m.pick(1, l.data());
    std::vector<uint8_t> skip(E, 0);
    int32_t got[E];
    int n = ahead.guess(0, 1, rot.data(), 1, 0.05f, skip.data(), K, got), hit = 0;
    for (int i = 0; i < n; ++i) hit += std::find(want.begin(), want.end(), got[i]) != want.end();
    check(n == K && hit >= K - 1, "the guesses are the next visit's choices");
    skip[(size_t) got[0]] = 1;
    const int first = got[0];
    n = ahead.guess(0, 1, rot.data(), 1, 0.05f, skip.data(), K, got);
    check(n > 0 && std::find(got, got + n, first) == got + n, "a skipped expert is not guessed");
    check(ahead.guess(V - 1, 1, rot.data(), 1, 0.05f, nullptr, K, got) == 0, "nothing follows the last visit");

    // the fast product against the plain one, a width it takes and one it does not
    for (const int w : {64, 40}) {
        std::vector<uint16_t> mw(3 * w);
        std::vector<float> xw(w);
        for (uint16_t& u : mw) u = bf16_from_f32(nd(rng));
        for (float& f : xw) f = nd(rng);
        const float b[3] = {0.5f, -1.0f, 0.0f};
        float y[3];
        core::bf16_times(mw.data(), b, xw.data(), 3, w, y);
        for (int r = 0; r < 3; ++r) {
            double t = b[r];
            for (int i = 0; i < w; ++i) t += (double) f32_from_bf16(mw[(size_t) (r * w + i)]) * xw[(size_t) i];
            check(std::fabs(t - y[r]) < 1e-4, "the product is right");
        }
    }

    o.holdout = 0.75;
    check(!basalt::program::fit_route_predictors((dir / "a").string(), o, b, err), "fewer prompts than folds are refused");
}

}  // namespace

int main() {
    run(core::RouteGate::Softmax, "softmax");
    run(core::RouteGate::Sigmoid, "sigmoid");
    std::printf(g_fail == 0 ? "route_fit_test: ok\n" : "route_fit_test: %d failures\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
