// src/core/kv_tiers/kvtc_fit.cpp - see include/basalt/core/kv_tiers/kvtc_fit.hpp.
#include "basalt/core/kv_tiers/kvtc_fit.hpp"
#include "basalt/core/kv_tiers/sym_eigen.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <queue>
#include <thread>
#include <utility>

namespace basalt::core::kv_tiers::kvtc {
namespace {

constexpr char kMomentsMagic[8] = {'K', 'V', 'T', 'C', 'M', 'O', 'M', '1'};
constexpr char kCalibMagic[8] = {'K', 'V', 'T', 'C', 'Q', 'W', '4', '0'};

int threads_of(int t) { return t > 0 ? t : (int) std::max(1u, std::thread::hardware_concurrency()); }

// tasks 0..n-1 on `threads` threads
void parallel(int64_t n, int threads, const std::function<void(int64_t)>& f) {
    const int64_t k = std::max<int64_t>(1, std::min<int64_t>(threads, n));
    std::atomic<int64_t> next{0};
    auto body = [&] {
        for (int64_t t; (t = next.fetch_add(1)) < n;) f(t);
    };
    std::vector<std::thread> ts;
    for (int64_t i = 1; i < k; ++i) ts.emplace_back(body);
    body();
    for (std::thread& t : ts) t.join();
}

float dotf(const float* a, const float* b, int64_t n) {
    float s[8] = {};
    int64_t j = 0;
    for (; j + 8 <= n; j += 8)
        for (int q = 0; q < 8; ++q) s[q] += a[j + q] * b[j + q];
    for (; j < n; ++j) s[0] += a[j] * b[j];
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}

int64_t tri_at(int64_t dims, int64_t i, int64_t j) { return i * dims - i * (i - 1) / 2 + (j - i); }
int64_t tri_size(int64_t dims) { return dims * (dims + 1) / 2; }

struct File {
    std::FILE* f = nullptr;
    File(const std::string& path, const char* mode) : f(std::fopen(path.c_str(), mode)) {}
    ~File() {
        if (f) std::fclose(f);
    }
    template <class T>
    bool put(const T* p, size_t n) { return n == 0 || std::fwrite(p, sizeof(T), n, f) == n; }
    template <class T>
    bool get(T* p, size_t n) { return n == 0 || std::fread(p, sizeof(T), n, f) == n; }
    bool close() {
        const bool ok = std::fclose(f) == 0;
        f = nullptr;
        return ok;
    }
};

bool read_header(File& in, const char (&magic)[8], Geometry& g) {
    char m[8];
    uint32_t h[7];
    if (!in.get(m, 8) || std::memcmp(m, magic, 8) != 0 || !in.get(h, 7) || h[0] != 1 || !in.get(&g.rope_base, 1))
        return false;
    g.layers = (int) h[1];
    g.heads = (int) h[2];
    g.head_dim = (int) h[3];
    g.cells = (int) h[4];
    g.n_rot = (int) h[5];
    return g.layers > 0 && g.heads > 0 && g.head_dim > 0 && g.cells > 0 && g.dims() <= (1 << 16);
}

bool write_header(File& out, const char (&magic)[8], const Geometry& g) {
    const uint32_t h[7] = {1, (uint32_t) g.layers, (uint32_t) g.heads, (uint32_t) g.head_dim, (uint32_t) g.cells,
                           (uint32_t) g.n_rot, 0};
    return out.put(magic, 8) && out.put(h, 7) && out.put(&g.rope_base, 1);
}

// The best gaussian uniform quantizer's step, in standard deviations, for 1..8 bits.
constexpr double kGaussStep[8] = {1.596, 0.9957, 0.5860, 0.3352, 0.1881, 0.1041, 0.0569, 0.0308};

double gauss_step(int b) { return b <= 8 ? kGaussStep[b - 1] : kGaussStep[7] * std::ldexp(0.9, 8 - b); }

// the mean squared error of a symmetric mid-rise uniform quantizer of b bits and this step (the codec's rule:
// lo = -2^(b-1) step, symbol floor((y - lo) / step) clamped, decoded at its cell's middle)
double quant_mse(const std::vector<float>& y, int b, double step) {
    const double levels = std::ldexp(1.0, b), half = levels / 2;
    double s = 0;
    for (float v : y) {
        double q = std::floor((double) v / step + half);
        q = std::min(std::max(q, 0.0), levels - 1);
        const double d = (double) v - (q + 0.5 - half) * step;
        s += d * d;
    }
    return s / (double) y.size();
}

// the step of the least error for b bits: a log grid around the gaussian optimum, then a golden section
std::pair<double, double> best_step(const std::vector<float>& y, int b, double sigma) {
    constexpr int kGrid = 33;
    const double g0 = gauss_step(b) * sigma;
    double best = 0, best_mse = INFINITY;
    int at = 0;
    std::vector<double> grid(kGrid);
    for (int i = 0; i < kGrid; ++i) {
        grid[(size_t) i] = g0 * std::pow(4.0, (double) (i - kGrid / 2) / (kGrid / 2));
        const double e = quant_mse(y, b, grid[(size_t) i]);
        if (e < best_mse) {
            best_mse = e;
            best = grid[(size_t) i];
            at = i;
        }
    }
    double lo = grid[(size_t) std::max(0, at - 1)], hi = grid[(size_t) std::min(kGrid - 1, at + 1)];
    const double r = 0.5 * (std::sqrt(5.0) - 1);
    double x1 = hi - r * (hi - lo), x2 = lo + r * (hi - lo);
    double f1 = quant_mse(y, b, x1), f2 = quant_mse(y, b, x2);
    for (int it = 0; it < 30; ++it) {
        if (f1 < f2) {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - r * (hi - lo);
            f1 = quant_mse(y, b, x1);
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + r * (hi - lo);
            f2 = quant_mse(y, b, x2);
        }
    }
    if (f1 < best_mse) {
        best = x1;
        best_mse = f1;
    }
    if (f2 < best_mse) {
        best = x2;
        best_mse = f2;
    }
    return {best, best_mse};
}

}  // namespace

bool Geometry::same(const Geometry& o) const {
    return layers == o.layers && heads == o.heads && head_dim == o.head_dim && cells == o.cells && n_rot == o.n_rot &&
           rope_base == o.rope_base;
}

bool write_moments(const std::string& path, const Moments& m, std::string& err) {
    const int64_t D = m.g.dims();
    for (const Stats& s : m.t)
        if ((int64_t) s.mean.size() != D || (int64_t) s.m2.size() != tri_size(D) ||
            (int64_t) s.held.size() != m.held_rows * D) {
            err = "KVTC moments: inconsistent sizes";
            return false;
        }
    File out(path, "wb");
    const uint64_t held = (uint64_t) m.held_rows;
    bool ok = out.f != nullptr && write_header(out, kMomentsMagic, m.g) && out.put(&held, 1);
    for (int t = 0; t < 2 && ok; ++t) {
        const Stats& s = m.t[t];
        const uint64_t n = (uint64_t) s.n;
        ok = out.put(&n, 1) && out.put(s.mean.data(), s.mean.size()) && out.put(s.m2.data(), s.m2.size()) &&
             out.put(s.held.data(), s.held.size());
    }
    if (!ok || !out.close()) {
        err = "KVTC moments: writing " + path + " failed";
        return false;
    }
    return true;
}

bool read_moments(const std::string& path, Moments& m, std::string& err) {
    File in(path, "rb");
    uint64_t held = 0;
    if (in.f == nullptr || !read_header(in, kMomentsMagic, m.g) || !in.get(&held, 1) || held > (1u << 24)) {
        err = "KVTC moments: " + path + " is missing or not a moments file";
        return false;
    }
    m.held_rows = (int64_t) held;
    const int64_t D = m.g.dims();
    for (Stats& s : m.t) {
        uint64_t n = 0;
        s.mean.resize((size_t) D);
        s.m2.resize((size_t) tri_size(D));
        s.held.resize((size_t) (m.held_rows * D));
        if (!in.get(&n, 1) || !in.get(s.mean.data(), s.mean.size()) || !in.get(s.m2.data(), s.m2.size()) ||
            !in.get(s.held.data(), s.held.size())) {
            err = "KVTC moments: " + path + " is short";
            return false;
        }
        s.n = (int64_t) n;
    }
    return true;
}

bool merge_moments(Moments& into, const Moments& from, std::string& err) {
    if (into.g.dims() == 0) {
        into = from;
        return true;
    }
    if (!into.g.same(from.g)) {
        err = "KVTC moments: the files are of different geometries";
        return false;
    }
    const int64_t D = into.g.dims();
    for (int t = 0; t < 2; ++t) {
        Stats& a = into.t[t];
        const Stats& b = from.t[t];
        const double na = (double) a.n, nb = (double) b.n, n = na + nb;
        if (b.n > 0 && a.n > 0) {
            std::vector<double> delta((size_t) D);
            for (int64_t i = 0; i < D; ++i) delta[(size_t) i] = b.mean[(size_t) i] - a.mean[(size_t) i];
            const double w = na * nb / n;
            for (int64_t i = 0; i < D; ++i)
                for (int64_t j = i; j < D; ++j)
                    a.m2[(size_t) tri_at(D, i, j)] += b.m2[(size_t) tri_at(D, i, j)] + w * delta[(size_t) i] * delta[(size_t) j];
            for (int64_t i = 0; i < D; ++i) a.mean[(size_t) i] += delta[(size_t) i] * nb / n;
        } else if (b.n > 0) {
            a.mean = b.mean;
            a.m2 = b.m2;
        }
        a.n += b.n;
        a.held.insert(a.held.end(), b.held.begin(), b.held.end());
    }
    into.held_rows += from.held_rows;
    return true;
}

int64_t Table::payload_bits() const {
    int64_t s = 0;
    for (uint8_t b : bits) s += b;
    return s;
}

int64_t Calibration::record_bytes() const {
    return ((t[0].payload_bits() + t[1].payload_bits()) * g.cells + 7) / 8;
}

bool write_calibration(const std::string& path, const Calibration& c, std::string& err) {
    File out(path, "wb");
    bool ok = out.f != nullptr && write_header(out, kCalibMagic, c.g);
    for (int t = 0; t < 2 && ok; ++t) {
        const Table& tb = c.t[t];
        const uint32_t dk[2] = {(uint32_t) tb.dims, (uint32_t) tb.kept()};
        ok = out.put(dk, 2) && out.put(tb.mean.data(), tb.mean.size()) && out.put(tb.basis.data(), tb.basis.size()) &&
             out.put(tb.bits.data(), tb.bits.size()) && out.put(tb.lo.data(), tb.lo.size()) &&
             out.put(tb.step.data(), tb.step.size());
    }
    if (!ok || !out.close()) {
        err = "KVTC: writing " + path + " failed";
        return false;
    }
    return true;
}

bool read_calibration(const std::string& path, Calibration& c, std::string& err) {
    File in(path, "rb");
    if (in.f == nullptr || !read_header(in, kCalibMagic, c.g)) {
        err = "KVTC: " + path + " is missing or not a calibration file";
        return false;
    }
    for (Table& tb : c.t) {
        uint32_t dk[2];
        if (!in.get(dk, 2) || (int64_t) dk[0] != c.g.dims() || dk[1] == 0 || dk[1] > dk[0]) {
            err = "KVTC: " + path + " does not match its geometry";
            return false;
        }
        tb.dims = dk[0];
        tb.mean.resize(dk[0]);
        tb.basis.resize((size_t) dk[0] * dk[1]);
        tb.bits.resize(dk[1]);
        tb.lo.resize(dk[1]);
        tb.step.resize(dk[1]);
        if (!in.get(tb.mean.data(), tb.mean.size()) || !in.get(tb.basis.data(), tb.basis.size()) ||
            !in.get(tb.bits.data(), tb.bits.size()) || !in.get(tb.lo.data(), tb.lo.size()) ||
            !in.get(tb.step.data(), tb.step.size())) {
            err = "KVTC: " + path + " is short";
            return false;
        }
    }
    return true;
}

bool fit(const Moments& m, const FitOptions& o, Calibration& out, FitReport (&rep)[2], std::string& err) {
    const int64_t D = m.g.dims();
    const int threads = threads_of(o.threads);
    const int max_bits = std::min(16, std::max(1, o.max_bits));
    const int64_t budget = std::max<int64_t>(1, std::llround(o.bits * (double) D));
    const int64_t tune = (m.held_rows + 1) / 2;   // the even held-out rows
    if (D <= 0 || tune < 16) {
        err = "KVTC fit: at least 32 held-out rows are needed";
        return false;
    }
    out.g = m.g;
    for (int t = 0; t < 2; ++t) {
        const Stats& s = m.t[t];
        if (s.n < 2) {
            err = "KVTC fit: no positions in the moments";
            return false;
        }
        // the covariance, both triangles
        std::vector<double> C((size_t) (D * D));
        parallel(D, threads, [&](int64_t i) {
            for (int64_t j = i; j < D; ++j) {
                const double v = s.m2[(size_t) tri_at(D, i, j)] / (double) s.n;
                C[(size_t) (i * D + j)] = v;
                C[(size_t) (j * D + i)] = v;
            }
        });
        double total = 0, mean_energy = 0;
        for (int64_t i = 0; i < D; ++i) {
            total += C[(size_t) (i * D + i)];
            mean_energy += s.mean[(size_t) i] * s.mean[(size_t) i];
        }
        std::vector<double> lam, U;
        sym_eigen(C, D, lam, U, threads);
        for (double& l : lam) l = std::max(l, 0.0);
        // the tuning rows' coefficients, components in fp32
        std::vector<float> Uf(U.size());
        for (size_t i = 0; i < U.size(); ++i) Uf[i] = (float) U[i];
        std::vector<float> X((size_t) (tune * D));
        for (int64_t r = 0; r < tune; ++r)
            for (int64_t d = 0; d < D; ++d)
                X[(size_t) (r * D + d)] = (float) ((double) s.held[(size_t) (2 * r * D + d)] - s.mean[(size_t) d]);
        std::vector<float> Y((size_t) (tune * D));   // [component][row]
        constexpr int64_t kRows = 32;
        parallel((tune + kRows - 1) / kRows, threads, [&](int64_t rb) {
            const int64_t r0 = rb * kRows, r1 = std::min(tune, r0 + kRows);
            for (int64_t c = 0; c < D; ++c)
                for (int64_t r = r0; r < r1; ++r)
                    Y[(size_t) (c * tune + r)] = dotf(X.data() + r * D, Uf.data() + c * D, D);
        });
        // each component's distortion at 0..max_bits bits and the step of each width
        std::vector<double> dist((size_t) (D * (max_bits + 1)));
        std::vector<double> steps((size_t) (D * (max_bits + 1)), 0.0);
        parallel(D, threads, [&](int64_t c) {
            double* dc = dist.data() + c * (max_bits + 1);
            double* sc = steps.data() + c * (max_bits + 1);
            dc[0] = lam[(size_t) c];
            std::vector<float> y(Y.begin() + c * tune, Y.begin() + (c + 1) * tune);
            double var = 0;
            for (float v : y) var += (double) v * v;
            var /= (double) tune;
            for (int b = 1; b <= max_bits; ++b) {
                if (var <= 0 || lam[(size_t) c] <= 0) {
                    dc[b] = dc[b - 1];
                    sc[b] = 1;
                    continue;
                }
                const auto [st, mse] = best_step(y, b, std::sqrt(var));
                sc[b] = st;
                dc[b] = std::min(dc[b - 1], lam[(size_t) c] * mse / var);
            }
        });
        // bits by greedy marginal return
        std::vector<int> bits((size_t) D, 0);
        std::priority_queue<std::pair<double, int64_t>> heap;
        for (int64_t c = 0; c < D; ++c) heap.push({dist[(size_t) (c * (max_bits + 1))] - dist[(size_t) (c * (max_bits + 1) + 1)], c});
        for (int64_t used = 0; used < budget && !heap.empty();) {
            const auto [gain, c] = heap.top();
            heap.pop();
            if (!(gain > 0)) break;
            int& b = bits[(size_t) c];
            ++b;
            ++used;
            if (b < max_bits) {
                const double* dc = dist.data() + c * (max_bits + 1);
                heap.push({dc[b] - dc[b + 1], c});
            }
        }
        if (std::all_of(bits.begin(), bits.end(), [](int b) { return b == 0; })) bits[0] = 1;
        Table& tb = out.t[t];
        tb = Table{};
        tb.dims = D;
        tb.mean.resize((size_t) D);
        for (int64_t d = 0; d < D; ++d) tb.mean[(size_t) d] = (float) s.mean[(size_t) d];
        FitReport& R = rep[t];
        R = FitReport{};
        double err_sum = 0, kept_var = 0;
        for (int64_t c = 0; c < D; ++c) {
            const int b = bits[(size_t) c];
            err_sum += dist[(size_t) (c * (max_bits + 1) + b)];
            if (b == 0) continue;
            kept_var += lam[(size_t) c];
            const double st = steps[(size_t) (c * (max_bits + 1) + b)];
            tb.basis.insert(tb.basis.end(), Uf.begin() + c * D, Uf.begin() + (c + 1) * D);
            tb.bits.push_back((uint8_t) b);
            tb.step.push_back((float) st);
            tb.lo.push_back((float) (-std::ldexp(st, b - 1)));
            ++R.widths[(size_t) b];
        }
        R.kept = tb.kept();
        R.payload_bits = tb.payload_bits();
        R.energy = total > 0 ? kept_var / total : 0;
        R.predicted = (total + mean_energy) > 0 ? err_sum / (total + mean_energy) : 0;
    }
    return true;
}

bool evaluate(const Calibration& c, const Moments& m, int64_t first, int64_t stride, int threads, Eval& out,
              std::string& err) {
    if (!c.g.same(m.g)) {
        err = "KVTC: the calibration's geometry is not the moments'";
        return false;
    }
    const int64_t D = m.g.dims(), per_layer = (int64_t) m.g.heads * m.g.head_dim;
    threads = threads_of(threads);
    std::vector<int64_t> rows;
    for (int64_t r = first; r < m.held_rows; r += std::max<int64_t>(1, stride)) rows.push_back(r);
    out = Eval{};
    out.rows = (int64_t) rows.size();
    for (int t = 0; t < 2; ++t) {
        const Table& tb = c.t[t];
        const int64_t K = tb.kept();
        // the basis as the card holds it (fp16)
        std::vector<float> B(tb.basis.size());
        for (size_t i = 0; i < B.size(); ++i)
            B[i] = basalt::kernels::f32_from_f16(basalt::kernels::f16_from_f32(tb.basis[i]));
        std::vector<double> e_layer((size_t) m.g.layers, 0.0), r_layer((size_t) m.g.layers, 0.0);
        std::vector<std::vector<double>> pe((size_t) threads), pr((size_t) threads);
        std::atomic<int64_t> next{0};
        auto body = [&](int w) {
            std::vector<double>& E = pe[(size_t) w];
            std::vector<double>& Rr = pr[(size_t) w];
            E.assign((size_t) m.g.layers, 0.0);
            Rr.assign((size_t) m.g.layers, 0.0);
            std::vector<float> x((size_t) D), xc((size_t) D), y((size_t) K), xh((size_t) D);
            for (int64_t i; (i = next.fetch_add(1)) < (int64_t) rows.size();) {
                const float* src = m.t[t].held.data() + rows[(size_t) i] * D;
                for (int64_t d = 0; d < D; ++d) {
                    x[(size_t) d] = src[d];
                    xc[(size_t) d] = src[d] - tb.mean[(size_t) d];
                }
                for (int64_t k = 0; k < K; ++k) {
                    const float v = dotf(xc.data(), B.data() + k * D, D);
                    const float levels = std::ldexp(1.0f, tb.bits[(size_t) k]);
                    float q = std::floor((v - tb.lo[(size_t) k]) / tb.step[(size_t) k]);
                    q = std::fmin(std::fmax(q, 0.0f), levels - 1.0f);
                    // the readers' rounding (kernels/kvtc.hpp, kvtc_unpack): fma(s, step, lo + step / 2)
                    y[(size_t) k] = std::fma(q, tb.step[(size_t) k], tb.lo[(size_t) k] + 0.5f * tb.step[(size_t) k]);
                }
                std::fill(xh.begin(), xh.end(), 0.0f);
                for (int64_t k = 0; k < K; ++k) {
                    const float yk = y[(size_t) k];
                    const float* b = B.data() + k * D;
                    for (int64_t d = 0; d < D; ++d) xh[(size_t) d] += yk * b[d];
                }
                for (int64_t d = 0; d < D; ++d) {
                    const double r = (double) xh[(size_t) d] + tb.mean[(size_t) d] - x[(size_t) d];
                    E[(size_t) (d / per_layer)] += r * r;
                    Rr[(size_t) (d / per_layer)] += (double) x[(size_t) d] * x[(size_t) d];
                }
            }
        };
        std::vector<std::thread> ts;
        for (int w = 1; w < threads; ++w) ts.emplace_back(body, w);
        body(0);
        for (std::thread& th : ts) th.join();
        double e = 0, r = 0;
        for (int w = 0; w < threads; ++w)
            for (int l = 0; l < m.g.layers; ++l) {
                e_layer[(size_t) l] += pe[(size_t) w][(size_t) l];
                r_layer[(size_t) l] += pr[(size_t) w][(size_t) l];
            }
        out.layer[t].resize((size_t) m.g.layers);
        for (int l = 0; l < m.g.layers; ++l) {
            e += e_layer[(size_t) l];
            r += r_layer[(size_t) l];
            out.layer[t][(size_t) l] = r_layer[(size_t) l] > 0 ? std::sqrt(e_layer[(size_t) l] / r_layer[(size_t) l]) : 0;
        }
        out.rel[t] = r > 0 ? std::sqrt(e / r) : 0;
    }
    return true;
}

}  // namespace basalt::core::kv_tiers::kvtc
