// The KVTC fit (kvtc_fit.hpp) on synthetic positions with a known structure (gaussian and heavy-tailed components of
// falling scale, a mean, rotated by a random orthogonal basis): the moments file round trip and the merge of two halves
// against the whole, the fit's bit budget and quantizer rule, a gaussian component's step against the best gaussian
// quantizer's, the calibration file round trip, the evaluation against a direct double reference, and the error falling
// with the rate.
#include "basalt/core/kv_tiers/kvtc_fit.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace kt = basalt::core::kv_tiers::kvtc;

namespace {
int failures = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++failures;                                                       \
        }                                                                     \
    } while (0)

constexpr int kLayers = 2, kHeads = 2, kHeadDim = 32;
constexpr int64_t D = kLayers * kHeads * kHeadDim;

struct Source {
    std::vector<double> Q, scale, mean;   // x = mean + Q^T (scale * z), Q orthogonal [D][D]
    std::mt19937_64 rng;
    explicit Source(uint32_t seed) : rng(seed) {
        std::normal_distribution<double> g(0.0, 1.0);
        Q.resize((size_t) (D * D));
        for (double& q : Q) q = g(rng);
        for (int64_t i = 0; i < D; ++i) {
            double* qi = Q.data() + i * D;
            for (int64_t k = 0; k < i; ++k) {
                const double* qk = Q.data() + k * D;
                double d = 0;
                for (int64_t j = 0; j < D; ++j) d += qi[j] * qk[j];
                for (int64_t j = 0; j < D; ++j) qi[j] -= d * qk[j];
            }
            double s = 0;
            for (int64_t j = 0; j < D; ++j) s += qi[j] * qi[j];
            for (int64_t j = 0; j < D; ++j) qi[j] /= std::sqrt(s);
        }
        for (int64_t i = 0; i < D; ++i) {
            scale.push_back(3.0 * std::pow(2.0, -(double) i / 12.0));
            mean.push_back(0.5 * std::sin((double) i));
        }
    }
    // component 0 gaussian (the step check), component 1 laplace (heavy tails), the rest gaussian
    void draw(float* x) {
        std::normal_distribution<double> g(0.0, 1.0);
        std::exponential_distribution<double> ex(1.0);
        std::vector<double> z((size_t) D);
        for (int64_t i = 0; i < D; ++i) z[(size_t) i] = g(rng);
        z[1] = (rng() & 1 ? 1.0 : -1.0) * ex(rng) / std::sqrt(2.0);
        for (int64_t d = 0; d < D; ++d) {
            double v = mean[(size_t) d];
            for (int64_t i = 0; i < D; ++i) v += Q[(size_t) (i * D + d)] * scale[(size_t) i] * z[(size_t) i];
            x[d] = (float) v;
        }
    }
};

kt::Moments moments_of(Source& s, int64_t n, int64_t held) {
    kt::Moments m;
    m.g = kt::Geometry{kLayers, kHeads, kHeadDim, 4, 8, 1e6};
    m.held_rows = held;
    std::vector<float> rows[2];
    for (int t = 0; t < 2; ++t) {
        rows[t].resize((size_t) (n * D));
        for (int64_t r = 0; r < n; ++r) s.draw(rows[t].data() + r * D);
        kt::Stats& st = m.t[t];
        st.n = n;
        st.mean.assign((size_t) D, 0.0);
        for (int64_t r = 0; r < n; ++r)
            for (int64_t d = 0; d < D; ++d) st.mean[(size_t) d] += rows[t][(size_t) (r * D + d)];
        for (double& v : st.mean) v /= (double) n;
        st.m2.assign((size_t) (D * (D + 1) / 2), 0.0);
        for (int64_t r = 0; r < n; ++r) {
            const float* x = rows[t].data() + r * D;
            size_t at = 0;
            for (int64_t i = 0; i < D; ++i)
                for (int64_t j = i; j < D; ++j)
                    st.m2[at++] += (x[i] - st.mean[(size_t) i]) * (x[j] - st.mean[(size_t) j]);
        }
        st.held.resize((size_t) (held * D));
        for (int64_t r = 0; r < held; ++r) s.draw(st.held.data() + r * D);
    }
    return m;
}

double rel_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double e = 0, r = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        e += (a[i] - b[i]) * (a[i] - b[i]);
        r += a[i] * a[i];
    }
    return std::sqrt(e / (r + 1e-300));
}

// the codec's arithmetic in double, written out apart from evaluate()
double reference_error(const kt::Calibration& c, const kt::Moments& m, int t) {
    const kt::Table& tb = c.t[t];
    double e = 0, r = 0;
    for (int64_t row = 1; row < m.held_rows; row += 2) {
        const float* x = m.t[t].held.data() + row * D;
        std::vector<double> xh((size_t) D, 0.0);
        for (int64_t k = 0; k < tb.kept(); ++k) {
            double y = 0;
            for (int64_t d = 0; d < D; ++d)
                y += ((double) x[d] - tb.mean[(size_t) d]) *
                     basalt::kernels::f32_from_f16(basalt::kernels::f16_from_f32(tb.basis[(size_t) (k * D + d)]));
            const double levels = std::ldexp(1.0, tb.bits[(size_t) k]);
            double q = std::floor((y - tb.lo[(size_t) k]) / tb.step[(size_t) k]);
            q = std::fmin(std::fmax(q, 0.0), levels - 1);
            const double yh = tb.lo[(size_t) k] + (q + 0.5) * tb.step[(size_t) k];
            for (int64_t d = 0; d < D; ++d)
                xh[(size_t) d] +=
                    yh * basalt::kernels::f32_from_f16(basalt::kernels::f16_from_f32(tb.basis[(size_t) (k * D + d)]));
        }
        for (int64_t d = 0; d < D; ++d) {
            const double v = xh[(size_t) d] + tb.mean[(size_t) d];
            e += (v - x[d]) * (v - x[d]);
            r += (double) x[d] * x[d];
        }
    }
    return std::sqrt(e / r);
}

void moments_files() {
    Source s(1);
    kt::Moments a = moments_of(s, 3000, 40), b = moments_of(s, 5000, 24);
    const std::string dir = (std::filesystem::temp_directory_path() / "kvtc_fit_test").string();
    std::filesystem::create_directories(dir);
    const std::string path = dir + "/m.bin";
    std::string err;
    CHECK(kt::write_moments(path, a, err));
    kt::Moments back;
    CHECK(kt::read_moments(path, back, err));
    CHECK(back.g.same(a.g) && back.held_rows == a.held_rows && back.t[1].n == a.t[1].n);
    CHECK(back.t[0].m2 == a.t[0].m2 && back.t[1].mean == a.t[1].mean && back.t[1].held == a.t[1].held);
    // the merge of two sets against the sums of all their rows: same mean, same scatter
    kt::Moments whole;
    {
        // rebuild both sets' rows from a fresh source of the same seed
        Source s2(1);
        kt::Moments a2 = moments_of(s2, 3000, 40), b2 = moments_of(s2, 5000, 24);
        CHECK(a2.t[0].mean == a.t[0].mean);
        kt::Moments m = a2;
        CHECK(kt::merge_moments(m, b2, err));
        whole = m;
    }
    // the merged mean is the count-weighted mean; the scatter adds the between-set term
    for (int t = 0; t < 2; ++t) {
        std::vector<double> want((size_t) D);
        for (int64_t d = 0; d < D; ++d)
            want[(size_t) d] = (a.t[t].mean[(size_t) d] * 3000 + b.t[t].mean[(size_t) d] * 5000) / 8000;
        CHECK(rel_diff(want, whole.t[t].mean) < 1e-12);
        CHECK(whole.t[t].n == 8000);
        double tr_a = 0, tr_b = 0, tr_w = 0, between = 0;
        size_t at = 0;
        for (int64_t i = 0; i < D; ++i)
            for (int64_t j = i; j < D; ++j, ++at)
                if (i == j) {
                    tr_a += a.t[t].m2[at];
                    tr_b += b.t[t].m2[at];
                    tr_w += whole.t[t].m2[at];
                    const double dl = b.t[t].mean[(size_t) i] - a.t[t].mean[(size_t) i];
                    between += dl * dl * 3000.0 * 5000.0 / 8000.0;
                }
        CHECK(std::fabs(tr_w - (tr_a + tr_b + between)) < 1e-9 * tr_w);
    }
    CHECK(whole.held_rows == 64);
    std::filesystem::remove_all(dir);
}

void fit_and_evaluate() {
    Source s(2);
    const kt::Moments m = moments_of(s, 40000, 4096);
    std::string err;
    double last = 1e9;
    for (double bits : {0.5, 1.0, 2.0}) {
        kt::FitOptions o;
        o.bits = bits;
        o.threads = 4;
        kt::Calibration c;
        kt::FitReport rep[2];
        CHECK(kt::fit(m, o, c, rep, err));
        for (int t = 0; t < 2; ++t) {
            const kt::Table& tb = c.t[t];
            CHECK(tb.payload_bits() <= std::llround(bits * D));
            CHECK(tb.payload_bits() >= std::llround(bits * D) - 1);
            for (int64_t k = 0; k < tb.kept(); ++k) {
                CHECK(tb.bits[(size_t) k] >= 1 && tb.bits[(size_t) k] <= 8);
                CHECK(std::fabs(tb.lo[(size_t) k] + std::ldexp(tb.step[(size_t) k], tb.bits[(size_t) k] - 1)) <=
                      1e-6f * std::fabs(tb.lo[(size_t) k]));
            }
            double n2 = 0;
            for (int64_t d = 0; d < D; ++d) n2 += (double) tb.basis[(size_t) d] * tb.basis[(size_t) d];
            CHECK(std::fabs(n2 - 1.0) < 1e-5);   // unit components
        }
        kt::Eval e;
        CHECK(kt::evaluate(c, m, 1, 2, 3, e, err));
        CHECK(e.rows == 2048 && e.layer[0].size() == (size_t) kLayers);
        for (int t = 0; t < 2; ++t) {
            const double ref = reference_error(c, m, t);
            CHECK(std::fabs(e.rel[t] - ref) < 1e-4 * ref + 1e-6);
            // the fit's expectation from the moments and the tuning rows against the test rows
            CHECK(std::fabs(std::sqrt(rep[t].predicted) - e.rel[t]) < 0.15 * e.rel[t]);
        }
        std::printf("bits %.1f: K kept %lld, rel. RMS K %.4f V %.4f (expected %.4f)\n", bits, (long long) rep[0].kept,
                    e.rel[0], e.rel[1], std::sqrt(rep[0].predicted));
        CHECK(e.rel[0] < last);
        last = e.rel[0];
        if (bits == 1.0) {
            // the file round trip
            const std::string dir = (std::filesystem::temp_directory_path() / "kvtc_fit_test2").string();
            std::filesystem::create_directories(dir);
            const std::string path = dir + "/c.kvtc";
            CHECK(kt::write_calibration(path, c, err));
            kt::Calibration back;
            CHECK(kt::read_calibration(path, back, err));
            CHECK(back.g.same(c.g) && back.record_bytes() == c.record_bytes());
            for (int t = 0; t < 2; ++t)
                CHECK(back.t[t].basis == c.t[t].basis && back.t[t].bits == c.t[t].bits &&
                      back.t[t].step == c.t[t].step && back.t[t].lo == c.t[t].lo && back.t[t].mean == c.t[t].mean);
            std::filesystem::remove_all(dir);
        }
    }
}

// a component alone with gaussian samples: its step at each width near the best gaussian uniform quantizer's
void gaussian_steps() {
    const double best[4] = {1.596, 0.9957, 0.5860, 0.3352};
    for (int b = 1; b <= 4; ++b) {
        kt::Moments m;
        m.g = kt::Geometry{1, 1, 64, 4, 0, 1e6};
        const int64_t d = m.g.dims(), held = 16384;
        m.held_rows = held;
        std::mt19937_64 rng(11 + b);
        std::normal_distribution<double> g(0.0, 1.0);
        for (int t = 0; t < 2; ++t) {
            kt::Stats& st = m.t[t];
            st.n = 1000000;
            st.mean.assign((size_t) d, 0.0);
            st.m2.assign((size_t) (d * (d + 1) / 2), 0.0);
            // variance 1 in dimension 0, tiny elsewhere: all the bits go to component 0
            size_t at = 0;
            for (int64_t i = 0; i < d; ++i)
                for (int64_t j = i; j < d; ++j, ++at) st.m2[at] = i == j ? (i == 0 ? 1.0 : 1e-12) * (double) st.n : 0.0;
            st.held.assign((size_t) (held * d), 0.0f);
            for (int64_t r = 0; r < held; ++r) st.held[(size_t) (r * d)] = (float) g(rng);
        }
        kt::FitOptions o;
        o.bits = (double) b / (double) d;
        kt::Calibration c;
        kt::FitReport rep[2];
        std::string err;
        CHECK(kt::fit(m, o, c, rep, err));
        CHECK(c.t[0].kept() == 1 && c.t[0].bits[0] == b);
        const double ratio = c.t[0].step[0] / best[b - 1];
        if (std::fabs(ratio - 1.0) > 0.05) std::fprintf(stderr, "bits %d: step %.4f, gaussian %.4f\n", b, c.t[0].step[0], best[b - 1]);
        CHECK(std::fabs(ratio - 1.0) <= 0.05);
    }
}

}  // namespace

int main() {
    moments_files();
    fit_and_evaluate();
    gaussian_steps();
    if (failures == 0) std::printf("kvtc_fit_test: ALL OK\n");
    return failures == 0 ? 0 : 1;
}
