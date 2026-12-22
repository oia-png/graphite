// src/program/route_fit.cpp - see route_fit.hpp. Visits are read from the last to the first, one visit's inputs in memory at
// a time: a visit gives its own logits as the targets of the visits before it, then is the input of those after it.
#include "route_fit.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/platform/file.hpp"
#include "../vision/cpu_pool.hpp"
#include "../vision/gemm_cpu.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <utility>

namespace basalt::program {
namespace {

using core::PredictorVisit;
using core::RouteGate;
using core::RowHead;
using core::TapHeader;
using vision::gemm_f32w;
using vision::vision_parallel_for;
using Floats = std::vector<float>;

constexpr int kBlock = 64;          // the factor's and the solves' block
constexpr int kCalRows = 4000;      // rows the chances are fitted on, at most

// Rows [r0, r1) x columns [c0, c1) of the row-major `a` of `stride` columns, packed.
void pack(const float* a, int stride, int r0, int r1, int c0, int c1, Floats& out) {
    const size_t c = (size_t) (c1 - c0);
    out.resize((size_t) (r1 - r0) * c);
    for (int r = r0; r < r1; ++r) std::memcpy(out.data() + (size_t) (r - r0) * c, a + (size_t) r * stride + c0, c * 4);
}

Floats transposed(const float* a, int rows, int cols, int threads) {
    Floats t((size_t) rows * cols);
    vision_parallel_for(cols, threads, [&](int lo, int hi) {
        for (int r = 0; r < rows; ++r)
            for (int c = lo; c < hi; ++c) t[(size_t) c * rows + r] = a[(size_t) r * cols + c];
    });
    return t;
}

// The lower Cholesky factor of the symmetric `a` [n][n], in place (above the diagonal is not read). False: not positive.
bool cholesky(Floats& a, int n, int threads) {
    Floats x, y;
    for (int j = 0; j < n; j += kBlock) {
        const int nb = std::min(kBlock, n - j), m = n - j;
        if (j > 0) {   // the block column less what the columns before it hold; its own rows are the first nb of x
            pack(a.data(), n, j, n, 0, j, x);
            y.resize((size_t) m * nb);
            gemm_f32w(x.data(), x.data(), y.data(), m, nb, j, threads);
            for (int r = 0; r < m; ++r)
                for (int c = 0; c < nb; ++c) a[(size_t) (j + r) * n + j + c] -= y[(size_t) r * nb + c];
        }
        const auto row = [&](int r, int c_end) {   // row r's columns [j, c_end) against the block's factor
            float* ar = a.data() + (size_t) r * n;
            for (int c = j; c < c_end; ++c) {
                const float* ac = a.data() + (size_t) c * n;
                double s = ar[c];
                for (int k = j; k < c; ++k) s -= (double) ar[k] * ac[k];
                ar[c] = (float) (s / ac[c]);
            }
        };
        for (int c = j; c < j + nb; ++c) {
            row(c, c);
            const float* ac = a.data() + (size_t) c * n;
            double d = ac[c];
            for (int k = j; k < c; ++k) d -= (double) ac[k] * ac[k];
            if (!(d > 0.0)) return false;
            a[(size_t) c * n + c] = (float) std::sqrt(d);
        }
        vision_parallel_for(m - nb, threads, [&](int lo, int hi) {
            for (int r = lo; r < hi; ++r) row(j + nb + r, j + nb);
        });
    }
    return true;
}

// Every row b of `b` [rows][n] becomes the d with (L L^T) d = b.
void solve(const Floats& l, int n, Floats& b, int rows, int threads) {
    Floats x, w, y;
    const auto less = [&](int j, int nb, int k) {   // b's columns [j, j + nb) less y = x w^T, k columns wide
        y.resize((size_t) rows * nb);
        gemm_f32w(x.data(), w.data(), y.data(), rows, nb, k, threads);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < nb; ++c) b[(size_t) r * n + j + c] -= y[(size_t) r * nb + c];
    };
    for (int j = 0; j < n; j += kBlock) {
        const int nb = std::min(kBlock, n - j);
        if (j > 0) {
            pack(b.data(), n, 0, rows, 0, j, x);
            pack(l.data(), n, j, j + nb, 0, j, w);
            less(j, nb, j);
        }
        for (int r = 0; r < rows; ++r) {
            float* br = b.data() + (size_t) r * n;
            for (int c = j; c < j + nb; ++c) {
                const float* lc = l.data() + (size_t) c * n;
                double s = br[c];
                for (int k = j; k < c; ++k) s -= (double) lc[k] * br[k];
                br[c] = (float) (s / lc[c]);
            }
        }
    }
    for (int j = (n - 1) / kBlock * kBlock; j >= 0; j -= kBlock) {
        const int j1 = std::min(n, j + kBlock), nb = j1 - j, k = n - j1;
        if (k > 0) {
            pack(b.data(), n, 0, rows, j1, n, x);
            w.resize((size_t) nb * k);
            for (int c = 0; c < nb; ++c)
                for (int i = 0; i < k; ++i) w[(size_t) c * k + i] = l[(size_t) (j1 + i) * n + j + c];
            less(j, nb, k);
        }
        for (int r = 0; r < rows; ++r) {
            float* br = b.data() + (size_t) r * n;
            for (int c = j1 - 1; c >= j; --c) {
                double s = br[c];
                for (int i = c + 1; i < j1; ++i) s -= (double) l[(size_t) i * n + c] * br[i];
                br[c] = (float) (s / l[(size_t) c * n + c]);
            }
        }
    }
}

// The tap's rows by position: heads, choices and residency in memory, inputs a visit at a time.
struct Tap {
    TapHeader h{};
    uint64_t rec = 0, rows = 0;
    std::FILE* f = nullptr;
    int fd = -1;
    std::vector<RowHead> head;
    std::vector<int32_t> ids;       // [rows][visits][top_k]
    std::vector<uint8_t> card;      // [rows][visits][CB]
    size_t card_bytes() const { return (h.n_expert + 7) / 8; }
    ~Tap() { if (f != nullptr) std::fclose(f); }

    bool open(const std::string& dir, const TapHeader& th, std::string& err) {
        h = th;
        rec = core::tap_record_bytes(h);
        const std::string path = (std::filesystem::path(dir) / "rows.bin").string();
        uint64_t size = 0;
        if (platform::file_size(path, size)) f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) { err = "cannot read " + path; return false; }
        fd = platform::file_fd(f);
        rows = size / rec;   // (a last record cut short is left out)
        const size_t vk = (size_t) h.visits * h.top_k, vc = h.visits * card_bytes();
        const uint64_t tail = sizeof(RowHead) + (uint64_t) h.visits * h.n_in * 4;
        head.resize(rows);
        ids.resize(rows * vk);
        card.resize(rows * vc);
        std::vector<uint8_t> t(vk * 4 + vc);
        for (uint64_t r = 0; r < rows; ++r) {
            if (!platform::pread_all(fd, &head[r], sizeof(RowHead), r * rec) || head[r].magic != core::kRowMagic ||
                !platform::pread_all(fd, t.data(), t.size(), r * rec + tail)) {
                err = path + " has a broken record " + std::to_string(r);
                return false;
            }
            std::memcpy(ids.data() + r * vk, t.data(), vk * 4);
            std::memcpy(card.data() + r * vc, t.data() + vk * 4, vc);
        }
        return true;
    }
    bool inputs(int v, const std::vector<uint32_t>& which, Floats& x, int threads) const {
        const size_t n = h.n_in;
        x.resize(which.size() * n);
        std::atomic<bool> ok{true};
        vision_parallel_for((int) which.size(), threads, [&](int lo, int hi) {
            for (int i = lo; i < hi; ++i)
                if (!platform::pread_all(fd, x.data() + (size_t) i * n, n * 4,
                                         which[(size_t) i] * rec + sizeof(RowHead) + (uint64_t) v * n * 4))
                    ok = false;
        });
        return ok;
    }
    bool counts(uint32_t r, int v, int e) const {   // a chosen expert the scores are about: off the card, if known
        return (head[r].flags & 1u) == 0 ||
               !core::tap_on_card(card.data() + ((size_t) r * h.visits + (size_t) v) * card_bytes(), e);
    }
};

// Sums over a set of rows: the inputs, their products, and per distance the targets and their products with the inputs.
struct Moments {
    double n = 0;
    std::vector<double> x;
    Floats g;                               // [N][N]
    std::vector<std::vector<double>> t;     // per distance [RR]
    std::vector<Floats> c;                  // per distance [RR][N]
    void add(const Moments& o, float sign) {
        n += sign * o.n;
        for (size_t i = 0; i < x.size(); ++i) x[i] += sign * o.x[i];
        for (size_t i = 0; i < g.size(); ++i) g[i] += sign * o.g[i];
        for (size_t d = 0; d < t.size(); ++d) {
            for (size_t i = 0; i < t[d].size(); ++i) t[d][i] += sign * o.t[d][i];
            for (size_t i = 0; i < c[d].size(); ++i) c[d][i] += sign * o.c[d][i];
        }
    }
};

struct Linear {     // logits = x p^T + b
    Floats p, b;
};

struct Hits { int64_t hit = 0, all = 0; };

class Fit {
public:
    Fit(const Tap& tap, const RouteFitOptions& o, const Floats& routers, const Floats& bias)
        : tap_(tap), o_(o), bias_(bias), V((int) tap.h.visits), NI((int) tap.h.n_in),
          N(o.proj_rows > 0 ? o.proj_rows : (int) tap.h.n_in), E((int) tap.h.n_expert), K((int) tap.h.top_k),
          RR((int) tap.h.router_rows), gate_((RouteGate) tap.h.gate), w_(routers) {
        if (gate_ != RouteGate::Softmax) return;
        for (int v = 0; v < V; ++v)   // softmax ignores a shift common to a row's logits: the routers without it
            for (int i = 0; i < NI; ++i) {
                double m = 0;
                for (int e = 0; e < E; ++e) m += w_[at(v, e, i)];
                for (int e = 0; e < E; ++e) w_[at(v, e, i)] -= (float) (m / E);
            }
    }
    bool run(const std::vector<int>& prompt, int train_prompts, core::RoutePredictors& out, std::string& err);

private:
    size_t at(int v, int r, int i) const { return ((size_t) v * RR + r) * NI + i; }
    bool projected() const { return N != NI || !o_.project.empty(); }
    Moments moments(int lo, int hi, const std::vector<const Floats*>& target) const;
    bool learn(const Moments& m, int u, double lambda, std::vector<Linear>& out, std::string& err) const;
    void scores(const Linear& q, int v, int lo, int hi, Hits& h, float* cal, int16_t* best = nullptr) const;
    void chance(const Floats& margin, int v, PredictorVisit& p) const;

    const Tap& tap_;
    const RouteFitOptions& o_;
    const Floats& bias_;
    const int V, NI, N, E, K, RR;   // NI the router's input width, N the predictors'
    const RouteGate gate_;
    Floats w_;                      // [V][RR][NI]
    std::vector<uint32_t> row_;     // the training rows, a fold after another
    int cal_step_ = 1;
    Floats x_;                      // the input visit's rows, less their mean
};

Moments Fit::moments(int lo, int hi, const std::vector<const Floats*>& target) const {
    const int n = hi - lo;
    Moments m;
    m.n = n;
    m.x.assign((size_t) N, 0.0);
    m.g.assign((size_t) N * N, 0.0f);
    const float* x = x_.data() + (size_t) lo * N;
    for (int r = 0; r < n; ++r)
        for (int i = 0; i < N; ++i) m.x[(size_t) i] += x[(size_t) r * N + i];
    const Floats xt = transposed(x, n, N, o_.threads);
    constexpr int kRows = 256;
    Floats y;
    for (int i0 = 0; i0 < N; i0 += kRows) {   // the lower triangle a block of rows at a time, then its mirror
        const int i1 = std::min(N, i0 + kRows);
        y.resize((size_t) (i1 - i0) * i1);
        gemm_f32w(xt.data() + (size_t) i0 * n, xt.data(), y.data(), i1 - i0, i1, n, o_.threads);
        for (int i = i0; i < i1; ++i)
            for (int j = 0; j <= i; ++j)
                m.g[(size_t) i * N + j] = m.g[(size_t) j * N + i] = y[(size_t) (i - i0) * i1 + j];
    }
    for (const Floats* t : target) {
        const float* tr = t->data() + (size_t) lo * RR;
        std::vector<double> s((size_t) RR, 0.0);
        for (int r = 0; r < n; ++r)
            for (int e = 0; e < RR; ++e) s[(size_t) e] += tr[(size_t) r * RR + e];
        const Floats tt = transposed(tr, n, RR, o_.threads);
        Floats c((size_t) RR * N);
        gemm_f32w(tt.data(), xt.data(), c.data(), RR, N, n, o_.threads);
        m.t.push_back(std::move(s));
        m.c.push_back(std::move(c));
    }
    return m;
}

// The maps from visit u's input to visits u + 1 .. at one ridge, from a set's sums.
bool Fit::learn(const Moments& m, int u, double lambda, std::vector<Linear>& out, std::string& err) const {
    const size_t n2 = (size_t) N * N;
    Floats g(n2);
    double energy = 0;
    for (int i = 0; i < N; ++i) {
        const double mi = m.x[(size_t) i] / m.n;
        for (int j = 0; j < N; ++j) g[(size_t) i * N + j] = (float) (m.g[(size_t) i * N + j] - mi * m.x[(size_t) j]);
        energy += g[(size_t) i * N + i];
    }
    Floats l(g);
    for (int i = 0; i < N; ++i) l[(size_t) i * N + i] += (float) (lambda * energy / m.n);
    if (!cholesky(l, N, o_.threads)) { err = "the inputs' products are not positive (a larger --lambda)"; return false; }
    out.resize(m.t.size());
    Floats hg((size_t) RR * N);
    for (size_t d = 0; d < m.t.size(); ++d) {
        // a prior only where the predictors read what the routers read: the target visit's router, each expert scaled
        const float* w = projected() ? nullptr : w_.data() + at(u + 1 + (int) d, 0, 0);
        if (w != nullptr) gemm_f32w(w, g.data(), hg.data(), RR, N, N, o_.threads);
        Floats rhs((size_t) RR * N), scale((size_t) RR);
        for (int e = 0; e < RR; ++e) {
            const double te = m.t[d][(size_t) e] / m.n;
            double var = 0, cov = 0;
            for (int i = 0; i < N; ++i) {
                const size_t k = (size_t) e * N + i;
                rhs[k] = (float) (m.c[d][k] - te * m.x[(size_t) i]);
                if (w == nullptr) continue;
                var += (double) hg[k] * w[k];
                cov += (double) rhs[k] * w[k];
            }
            if (w == nullptr) continue;
            scale[(size_t) e] = var > 0 ? (float) (cov / var) : 0.0f;
            for (int i = 0; i < N; ++i) rhs[(size_t) e * N + i] -= scale[(size_t) e] * hg[(size_t) e * N + i];
        }
        solve(l, N, rhs, RR, o_.threads);
        Linear& q = out[d];
        q.b.resize((size_t) RR);
        for (int e = 0; e < RR; ++e) {
            double b = m.t[d][(size_t) e] / m.n;
            for (int i = 0; i < N; ++i) {
                float& p = rhs[(size_t) e * N + i];
                if (w != nullptr) p += scale[(size_t) e] * w[(size_t) e * N + i];
                b -= p * m.x[(size_t) i] / m.n;
            }
            q.b[(size_t) e] = (float) b;
        }
        q.p = std::move(rhs);
    }
    return true;
}

// `q` on the training rows [lo, hi) against visit v's choices; `cal`: the margins of every cal_step_-th row, or null;
// `best`: the rows' first score_top experts, {expert, margin x 256} by position in row_, or null.
void Fit::scores(const Linear& q, int v, int lo, int hi, Hits& h, float* cal, int16_t* best) const {
    const int n = hi - lo;
    Floats z((size_t) n * RR);
    gemm_f32w(x_.data() + (size_t) lo * N, q.p.data(), z.data(), n, RR, N, o_.threads);
    std::atomic<int64_t> hit{0}, all{0};
    vision_parallel_for(n, o_.threads, [&](int a, int b) {
        Floats s((size_t) E), top((size_t) E);
        int64_t nh = 0, na = 0;
        for (int r = a; r < b; ++r) {
            float* zr = z.data() + (size_t) r * RR;
            for (int e = 0; e < RR; ++e) zr[e] += q.b[(size_t) e];
            core::route_scores(gate_, zr, bias_.empty() ? nullptr : bias_.data() + (size_t) v * E, E, s.data());
            top = s;
            std::nth_element(top.begin(), top.begin() + (K - 1), top.end(), std::greater<float>());
            const float kth = top[(size_t) K - 1];
            const uint32_t row = row_[(size_t) (lo + r)];
            const int32_t* id = tap_.ids.data() + ((size_t) row * V + (size_t) v) * K;
            for (int j = 0; j < K; ++j) {
                if (id[j] < 0 || !tap_.counts(row, v, id[j])) continue;
                ++na;
                nh += s[(size_t) id[j]] >= kth ? 1 : 0;   // (a NaN is a miss)
            }
            if (cal != nullptr && (lo + r) % cal_step_ == 0)
                for (int e = 0; e < E; ++e) cal[(size_t) ((lo + r) / cal_step_) * E + e] = s[(size_t) e] - kth;
            if (best != nullptr) {
                std::vector<int> by((size_t) E);
                for (int e = 0; e < E; ++e) by[(size_t) e] = e;
                std::partial_sort(by.begin(), by.begin() + o_.score_top, by.end(), [&](int x, int y) { return s[(size_t) x] > s[(size_t) y]; });
                int16_t* to = best + (size_t) (lo + r) * o_.score_top * 2;
                for (int j = 0; j < o_.score_top; ++j) {
                    to[2 * j] = (int16_t) by[(size_t) j];
                    to[2 * j + 1] = (int16_t) std::lround(std::clamp((s[(size_t) by[(size_t) j]] - kth) * 256.0f, -32767.0f, 32767.0f));
                }
            }
        }
        hit += nh;
        all += na;
    });
    h.hit += hit;
    h.all += all;
}

// The logistic fit of "chosen" on the margin, over the experts that count: Newton steps, halved until the loss falls.
void Fit::chance(const Floats& margin, int v, PredictorVisit& p) const {
    std::vector<std::pair<float, uint8_t>> s;
    std::vector<uint8_t> is((size_t) E);
    for (size_t i = 0; i * cal_step_ < row_.size(); ++i) {
        const uint32_t row = row_[i * cal_step_];
        const int32_t* id = tap_.ids.data() + ((size_t) row * V + (size_t) v) * K;
        std::fill(is.begin(), is.end(), (uint8_t) 0);
        for (int j = 0; j < K; ++j)
            if (id[j] >= 0) is[(size_t) id[j]] = 1;
        for (int e = 0; e < E; ++e)
            if (tap_.counts(row, v, e)) s.emplace_back(margin[i * E + e], is[(size_t) e]);
    }
    if (s.empty()) return;
    const double weak = 1e-6 * (double) s.size();   // keeps the slope finite when the margins separate the choices
    const auto loss = [&](double a, double b) {
        double t = weak * a * a / 2;
        for (const auto& [m, y] : s) {
            const double z = a * m + b;
            t += (z > 0 ? z + std::log1p(std::exp(-z)) : std::log1p(std::exp(z))) - (y ? z : 0.0);
        }
        return t;
    };
    double a = 0, b = 0, now = loss(a, b);
    for (int it = 0; it < 30; ++it) {
        double ga = weak * a, gb = 0, haa = weak + 1e-9, hab = 0, hbb = 1e-9;
        for (const auto& [m, y] : s) {
            const double q = 1.0 / (1.0 + std::exp(-(a * m + b))), g = q - y, w = q * (1 - q);
            ga += g * m; gb += g; haa += w * m * m; hab += w * m; hbb += w;
        }
        const double det = haa * hbb - hab * hab;
        if (!(det > 0)) break;
        double da = (hbb * ga - hab * gb) / det, db = (haa * gb - hab * ga) / det, next = loss(a - da, b - db);
        for (int h = 0; h < 20 && !(next <= now); ++h) { da /= 2; db /= 2; next = loss(a - da, b - db); }
        if (!(next < now)) break;
        a -= da;
        b -= db;
        const bool done = now - next < 1e-7 * now;
        now = next;
        if (done) break;
    }
    p.chance_a = (float) a;
    p.chance_b = (float) b;
}

bool Fit::run(const std::vector<int>& prompt, int train_prompts, core::RoutePredictors& out, std::string& err) {
    const int F = o_.folds, L = (int) o_.lambdas.size();
    std::vector<int> begin((size_t) F + 1, 0);
    for (int f = 0; f < F; ++f) {
        for (uint32_t r = 0; r < (uint32_t) tap_.rows; ++r)
            if (prompt[r] < train_prompts && prompt[r] % F == f) row_.push_back(r);
        begin[(size_t) f + 1] = (int) row_.size();
    }
    const int R = (int) row_.size();
    cal_step_ = std::max(1, (R + kCalRows - 1) / kCalRows);
    const size_t cal_rows = (size_t) ((R + cal_step_ - 1) / cal_step_);
    out.h.fit_rows = (uint64_t) R;
    std::vector<Floats> target((size_t) V);
    const size_t top2 = (size_t) o_.score_top * 2;
    std::vector<int16_t> best_rows, out_rows;   // one visit's by position in row_, and all of them [rows][distances][visits]
    if (!o_.scores.empty()) out_rows.assign((size_t) tap_.rows * o_.distances * V * top2, -1);
    for (int u = V - 1; u >= 0; --u) {
        if (!tap_.inputs(u, row_, x_, o_.threads)) { err = "the tap's rows could not be read"; return false; }
        if (u > 0) {   // this visit's logits, for the visits before it
            target[(size_t) u].resize((size_t) R * RR);
            gemm_f32w(x_.data(), w_.data() + at(u, 0, 0), target[(size_t) u].data(), R, RR, NI, o_.threads);
        }
        const int D = std::min(o_.distances, V - 1 - u);
        if (u + o_.distances + 1 < V) Floats().swap(target[(size_t) (u + o_.distances + 1)]);
        if (D <= 0) continue;
        if (projected()) {
            Floats y((size_t) R * N);
            gemm_f32w(x_.data(), o_.project.data() + (size_t) u * N * NI, y.data(), R, N, NI, o_.threads);
            x_.swap(y);
        }
        std::vector<double> mean((size_t) N, 0.0);
        for (int r = 0; r < R; ++r)
            for (int i = 0; i < N; ++i) mean[(size_t) i] += x_[(size_t) r * N + i];
        for (double& m : mean) m /= R;
        for (int r = 0; r < R; ++r)
            for (int i = 0; i < N; ++i) x_[(size_t) r * N + i] -= (float) mean[(size_t) i];
        std::vector<const Floats*> t;
        for (int d = 0; d < D; ++d) t.push_back(&target[(size_t) (u + 1 + d)]);

        std::vector<Moments> fold;
        for (int f = 0; f < F; ++f) fold.push_back(moments(begin[(size_t) f], begin[(size_t) f + 1], t));
        Moments all = fold[0];
        for (int f = 1; f < F; ++f) all.add(fold[(size_t) f], 1.0f);

        std::vector<Hits> hits((size_t) L * D), plain((size_t) D);
        std::vector<Floats> margin((size_t) L * D, Floats(cal_rows * E));
        std::vector<Linear> q;
        for (int d = 0; d < D && !projected(); ++d) {   // the unchanged router on the same rows (x_ lost its mean: the offsets give it back)
            const float* w = w_.data() + at(u + 1 + d, 0, 0);
            Linear same{Floats(w, w + (size_t) RR * N), Floats((size_t) RR)};
            for (int e = 0; e < RR; ++e) {
                double b = 0;
                for (int i = 0; i < N; ++i) b += w[(size_t) e * N + i] * mean[(size_t) i];
                same.b[(size_t) e] = (float) b;
            }
            scores(same, u + 1 + d, 0, R, plain[(size_t) d], nullptr);
        }
        for (int f = 0; f < F; ++f) {
            Moments rest = all;
            rest.add(fold[(size_t) f], -1.0f);
            for (int i = 0; i < L; ++i) {
                if (!learn(rest, u, o_.lambdas[(size_t) i], q, err)) return false;
                for (int d = 0; d < D; ++d)
                    scores(q[(size_t) d], u + 1 + d, begin[(size_t) f], begin[(size_t) f + 1], hits[(size_t) (i * D + d)],
                           margin[(size_t) (i * D + d)].data());
            }
        }
        std::vector<int> best((size_t) D, 0);
        for (int d = 0; d < D; ++d)
            for (int i = 1; i < L; ++i)
                if (hits[(size_t) (i * D + d)].hit > hits[(size_t) (best[(size_t) d] * D + d)].hit) best[(size_t) d] = i;
        for (int d = 0; d < D && !o_.scores.empty(); ++d) {   // every row by the predictors that did not see its prompt
            best_rows.assign((size_t) R * top2, -1);
            for (int f = 0; f < F; ++f) {
                Moments rest = all;
                rest.add(fold[(size_t) f], -1.0f);
                if (!learn(rest, u, o_.lambdas[(size_t) best[(size_t) d]], q, err)) return false;
                Hits unused;
                scores(q[(size_t) d], u + 1 + d, begin[(size_t) f], begin[(size_t) f + 1], unused, nullptr, best_rows.data());
            }
            for (int r = 0; r < R; ++r)
                std::memcpy(out_rows.data() + (((size_t) row_[(size_t) r] * o_.distances + (size_t) d) * V + (size_t) (u + 1 + d)) * top2,
                            best_rows.data() + (size_t) r * top2, top2 * sizeof(int16_t));
        }
        for (int i = 0; i < L; ++i) {   // the chosen ridges on every training row
            if (std::find(best.begin(), best.end(), i) == best.end()) continue;
            if (!learn(all, u, o_.lambdas[(size_t) i], q, err)) return false;
            for (int d = 0; d < D; ++d) {
                if (best[(size_t) d] != i) continue;
                const int v = u + 1 + d;
                const Hits& h = hits[(size_t) (i * D + d)];
                uint16_t* w = out.matrix(d + 1, v);
                float* b = out.offsets(d + 1, v);
                for (int e = 0; e < RR; ++e) {   // the offset takes the inputs' mean through the rounded row
                    double s = q[(size_t) d].b[(size_t) e];
                    for (int k = 0; k < N; ++k) {
                        const uint16_t r = kernels::bf16_from_f32(q[(size_t) d].p[(size_t) e * N + k]);
                        w[(size_t) e * N + k] = r;
                        s -= kernels::f32_from_bf16(r) * mean[(size_t) k];
                    }
                    b[e] = (float) s;
                }
                PredictorVisit& p = out.visit[out.at(d + 1, v)];
                p.lambda = (float) o_.lambdas[(size_t) i];
                p.recall = h.all > 0 ? (float) ((double) h.hit / (double) h.all) : 0.0f;
                chance(margin[(size_t) (i * D + d)], v, p);
                const Hits& s = plain[(size_t) d];
                if (o_.report) o_.report(d + 1, v, p, s.all > 0 ? (double) s.hit / (double) s.all : 0.0, h.all);
            }
        }
    }
    if (o_.scores.empty()) return true;
    std::FILE* f = std::fopen(o_.scores.c_str(), "wb");
    if (f == nullptr) { err = "cannot write " + o_.scores; return false; }
    ScoreHeader sh{};
    std::memcpy(sh.magic, "RSCORE01", 8);
    sh.rows = (uint32_t) tap_.rows;
    sh.distances = (uint32_t) o_.distances;
    sh.visits = (uint32_t) V;
    sh.top = (uint32_t) o_.score_top;
    const bool ok = std::fwrite(&sh, sizeof sh, 1, f) == 1 && std::fwrite(out_rows.data(), 2, out_rows.size(), f) == out_rows.size();
    if (std::fclose(f) != 0 || !ok) { err = "could not write " + o_.scores; return false; }
    return true;
}

}  // namespace

bool fit_route_predictors(const std::string& tap_dir, const RouteFitOptions& o, core::RoutePredictors& out, std::string& err) {
    core::RouteTapReader rd;
    if (!rd.open(tap_dir, err)) return false;
    const TapHeader& h = rd.header();
    if (o.distances < 1 || o.distances >= (int) h.visits || o.folds < 2 || o.lambdas.empty() || o.holdout < 0 || o.holdout >= 1) {
        err = "the fit needs 1 <= distances < the tap's visits, 2 folds, a ridge and a holdout in [0, 1)";
        return false;
    }
    Tap tap;
    if (!tap.open(tap_dir, h, err)) return false;
    const std::vector<int> prompt = core::tap_prompts(tap.head);
    const int prompts = prompt.empty() ? 0 : prompt.back() + 1;
    const int train = prompts - (int) std::ceil(prompts * o.holdout - 1e-9);
    if (train < o.folds) {
        err = "the tap holds " + std::to_string(prompts) + " prompts, " + std::to_string(train) + " of them to learn from: fewer than the " +
              std::to_string(o.folds) + " folds";
        return false;
    }
    if (o.proj_rows < 0 || o.project.size() != (size_t) o.proj_rows * h.visits * h.n_in ||
        (!o.scores.empty() && (o.score_top < 1 || o.score_top > (int) h.n_expert))) {
        err = "the projection is not [visits][rows][router input], or the scores' width is not within the experts";
        return false;
    }
    core::TapHeader shape = h;
    if (o.proj_rows > 0) shape.n_in = (uint32_t) o.proj_rows;
    out.shape(shape, o.distances);
    out.h.holdout_row = (uint64_t) (std::lower_bound(prompt.begin(), prompt.end(), train) - prompt.begin());
    std::vector<uint16_t> bf(rd.routers().size());
    for (size_t i = 0; i < bf.size(); ++i) bf[i] = kernels::bf16_from_f32(rd.routers()[i]);   // exact: they were BF16
    out.h.routers_id = core::route_weights_id(bf.data(), bf.size(), rd.bias().empty() ? nullptr : rd.bias().data(), rd.bias().size());
    return Fit(tap, o, rd.routers(), rd.bias()).run(prompt, train, out, err);
}

}  // namespace basalt::program
