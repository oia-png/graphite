// src/core/kv_tiers/sym_eigen.cpp - see include/basalt/core/kv_tiers/sym_eigen.hpp.
#include "basalt/core/kv_tiers/sym_eigen.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <numeric>
#include <thread>

namespace basalt::core::kv_tiers {
namespace {

// A fixed set of workers; run() hands out tasks 0..n-1 to them and to the caller, and returns when all are done.
class Pool {
public:
    explicit Pool(int n) {
        for (int i = 1; i < n; ++i) workers_.emplace_back([this] { loop(); });
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> g(m_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (std::thread& t : workers_) t.join();
    }
    int size() const { return (int) workers_.size() + 1; }
    void run(int64_t tasks, const std::function<void(int64_t)>& f) {
        if (tasks <= 0) return;
        if (workers_.empty() || tasks == 1) {
            for (int64_t t = 0; t < tasks; ++t) f(t);
            return;
        }
        {
            std::lock_guard<std::mutex> g(m_);
            job_ = &f;
            tasks_ = tasks;
            next_.store(0);
            pending_ = (int) workers_.size();
            ++gen_;
        }
        cv_.notify_all();
        work();
        std::unique_lock<std::mutex> lk(m_);
        done_.wait(lk, [&] { return pending_ == 0; });
        job_ = nullptr;
    }

private:
    void work() {
        for (int64_t t; (t = next_.fetch_add(1)) < tasks_;) (*job_)(t);
    }
    void loop() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return gen_ != seen; });
                seen = gen_;
                if (stop_) return;
            }
            work();
            std::lock_guard<std::mutex> g(m_);
            if (--pending_ == 0) done_.notify_one();
        }
    }
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_, done_;
    const std::function<void(int64_t)>* job_ = nullptr;
    int64_t tasks_ = 0;
    std::atomic<int64_t> next_{0};
    int pending_ = 0;
    uint64_t gen_ = 0;
    bool stop_ = false;
};

// rows [0, m) in tasks of about `grain` rows: f(lo, hi)
void rows(Pool& pool, int64_t m, int64_t grain, const std::function<void(int64_t, int64_t)>& f) {
    if (m <= 0) return;
    if (m < 2 * grain || pool.size() == 1) {
        f(0, m);
        return;
    }
    const int64_t tasks = std::min<int64_t>((m + grain - 1) / grain, 8 * pool.size());
    const int64_t per = (m + tasks - 1) / tasks;
    pool.run(tasks, [&](int64_t t) {
        const int64_t lo = t * per, hi = std::min(m, lo + per);
        if (lo < hi) f(lo, hi);
    });
}

double dot(const double* a, const double* b, int64_t n) {
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int64_t j = 0;
    for (; j + 4 <= n; j += 4) {
        s0 += a[j] * b[j];
        s1 += a[j + 1] * b[j + 1];
        s2 += a[j + 2] * b[j + 2];
        s3 += a[j + 3] * b[j + 3];
    }
    for (; j < n; ++j) s0 += a[j] * b[j];
    return (s0 + s1) + (s2 + s3);
}

// x [L] -> the reflector H = I - tau v v^T with H x = beta e1; v overwrites x (v[0] = 1). tau 0: H = I.
void house(double* x, int64_t L, double& tau, double& beta) {
    const double alpha = x[0];
    double xn2 = 0;
    for (int64_t i = 1; i < L; ++i) xn2 += x[i] * x[i];
    if (xn2 == 0) {
        tau = 0;
        beta = alpha;
        x[0] = 1;
        return;
    }
    beta = -std::copysign(std::sqrt(alpha * alpha + xn2), alpha);
    tau = (beta - alpha) / beta;
    const double scale = 1.0 / (alpha - beta);
    for (int64_t i = 1; i < L; ++i) x[i] *= scale;
    x[0] = 1;
}

// A -> T = Q^T A Q tridiagonal: d [n], e [n] (e[i] couples i and i + 1); reflector k's v stays in row k from column
// k + 1 on, its scale in tau[k]. One pass over the trailing block a step: the rank-2 update of step k and the product
// of step k + 1 run together, row by row.
void tridiagonalize(double* A, int64_t n, std::vector<double>& d, std::vector<double>& e, std::vector<double>& tau,
                    Pool& pool) {
    d.assign((size_t) n, 0);
    e.assign((size_t) n, 0);
    tau.assign((size_t) n, 0);
    if (n == 1) {
        d[0] = A[0];
        return;
    }
    if (n == 2) {
        d[0] = A[0];
        e[0] = A[1];
        d[1] = A[3];
        return;
    }
    std::vector<double> p((size_t) n), np((size_t) n), w((size_t) n);
    // step 0's reflector and product
    {
        double beta = 0;
        d[0] = A[0];
        house(A + 1, n - 1, tau[0], beta);
        e[0] = beta;
        const double* v = A + 1;
        const double t = tau[0];
        rows(pool, n - 1, 64, [&](int64_t lo, int64_t hi) {
            for (int64_t i = lo; i < hi; ++i) p[(size_t) i] = t * dot(A + (1 + i) * n + 1, v, n - 1);
        });
    }
    for (int64_t k = 0; k + 2 < n; ++k) {
        const int64_t m = n - k - 1;   // the trailing block: indices k + 1 .. n - 1
        const double* v = A + k * n + k + 1;
        const double t = tau[(size_t) k];
        if (t != 0) {
            const double K = 0.5 * t * dot(p.data(), v, m);
            for (int64_t i = 0; i < m; ++i) w[(size_t) i] = p[(size_t) i] - K * v[i];
        } else {
            std::fill(w.begin(), w.begin() + m, 0.0);
        }
        // the block's first row, then its reflector (the next step's)
        double* r0 = A + (k + 1) * n + k + 1;
        for (int64_t j = 0; j < m; ++j) r0[j] -= v[0] * w[(size_t) j] + w[0] * v[j];
        const bool next = k + 3 < n;
        double nt = 0;
        if (next) {
            double beta = 0;
            d[(size_t) (k + 1)] = r0[0];
            house(r0 + 1, m - 1, tau[(size_t) (k + 1)], beta);
            e[(size_t) (k + 1)] = beta;
            nt = tau[(size_t) (k + 1)];
        }
        const double* nv = r0 + 1;
        rows(pool, m - 1, 64, [&](int64_t lo, int64_t hi) {
            for (int64_t i = lo + 1; i < hi + 1; ++i) {
                double* r = A + (k + 1 + i) * n + k + 2;   // columns k + 2 .. n - 1
                const double vi = v[i], wi = w[(size_t) i];
                const double* vj = v + 1;
                const double* wj = w.data() + 1;
                for (int64_t j = 0; j < m - 1; ++j) r[j] -= vi * wj[j] + wi * vj[j];
                if (next) np[(size_t) (i - 1)] = nt * dot(r, nv, m - 1);
            }
        });
        if (next) std::swap(p, np);
    }
    d[(size_t) (n - 2)] = A[(n - 2) * n + n - 2];
    e[(size_t) (n - 2)] = A[(n - 2) * n + n - 1];
    d[(size_t) (n - 1)] = A[(n - 1) * n + n - 1];
}

// Z = Q^T, Q = H_0 H_1 ... H_{n-3}: Z = I, then Z <- Z H_k for k from the last down, a block of reflectors per pass
// over the rows (a row stays in cache while the block's reflectors apply to it).
void accumulate(const double* A, int64_t n, const std::vector<double>& tau, double* Z, Pool& pool) {
    std::fill(Z, Z + n * n, 0.0);
    for (int64_t i = 0; i < n; ++i) Z[i * n + i] = 1;
    constexpr int64_t kBlock = 32;
    for (int64_t hi = n - 3; hi >= 0; hi -= kBlock) {
        const int64_t lo = std::max<int64_t>(0, hi - kBlock + 1);
        rows(pool, n - (lo + 1), 16, [&](int64_t a, int64_t b) {
            for (int64_t i = lo + 1 + a; i < lo + 1 + b; ++i) {
                double* z = Z + i * n;
                for (int64_t k = std::min(hi, i - 1); k >= lo; --k) {
                    const double t = tau[(size_t) k];
                    if (t == 0) continue;
                    const double* v = A + k * n + k + 1;
                    const int64_t m = n - k - 1;
                    const double s = t * dot(z + k + 1, v, m);
                    for (int64_t j = 0; j < m; ++j) z[k + 1 + j] -= s * v[j];
                }
            }
        });
    }
}

// The implicit QL iteration on (d, e). Its rotations of rows (i, i + 1) of Z are recorded and applied by column slices,
// a segment at a time: the scalar recurrence never reads Z.
void ql(std::vector<double>& d, std::vector<double>& e, double* Z, int64_t n, Pool& pool) {
    struct Sweep {
        int64_t top, count;
        size_t at;
    };
    std::vector<Sweep> sweeps;
    std::vector<double> cs;
    constexpr size_t kSegment = 1u << 20;   // rotations a segment
    constexpr int64_t kSlice = 32;          // columns a task
    auto apply = [&] {
        if (sweeps.empty()) return;
        const int64_t slices = (n + kSlice - 1) / kSlice;
        pool.run(slices, [&](int64_t sl) {
            const int64_t c0 = sl * kSlice, w = std::min(kSlice, n - c0);
            for (const Sweep& s : sweeps) {
                const double* r = cs.data() + 2 * s.at;
                for (int64_t q = 0; q < s.count; ++q) {
                    const int64_t i = s.top - q;
                    const double c = r[2 * q], sn = r[2 * q + 1];
                    double* a = Z + i * n + c0;
                    double* b = Z + (i + 1) * n + c0;
                    for (int64_t j = 0; j < w; ++j) {
                        const double h = b[j];
                        b[j] = sn * a[j] + c * h;
                        a[j] = c * a[j] - sn * h;
                    }
                }
            }
        });
        sweeps.clear();
        cs.clear();
    };
    const double eps = std::ldexp(1.0, -52);
    double f = 0, tst1 = 0;
    for (int64_t l = 0; l < n; ++l) {
        tst1 = std::max(tst1, std::fabs(d[(size_t) l]) + std::fabs(e[(size_t) l]));
        int64_t m = l;
        while (m < n - 1 && std::fabs(e[(size_t) m]) > eps * tst1) ++m;
        if (m > l) {
            for (int iter = 0; iter < 200; ++iter) {
                double g = d[(size_t) l];
                double p = (d[(size_t) (l + 1)] - g) / (2.0 * e[(size_t) l]);
                double r = std::hypot(p, 1.0);
                if (p < 0) r = -r;
                d[(size_t) l] = e[(size_t) l] / (p + r);
                d[(size_t) (l + 1)] = e[(size_t) l] * (p + r);
                const double dl1 = d[(size_t) (l + 1)];
                double h = g - d[(size_t) l];
                for (int64_t i = l + 2; i < n; ++i) d[(size_t) i] -= h;
                f += h;
                p = d[(size_t) m];
                double c = 1, c2 = 1, c3 = 1, s = 0, s2 = 0;
                const double el1 = e[(size_t) (l + 1)];
                sweeps.push_back({m - 1, m - l, cs.size() / 2});
                for (int64_t i = m - 1; i >= l; --i) {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[(size_t) i];
                    h = c * p;
                    r = std::hypot(p, e[(size_t) i]);
                    e[(size_t) (i + 1)] = s * r;
                    s = e[(size_t) i] / r;
                    c = p / r;
                    p = c * d[(size_t) i] - s * g;
                    d[(size_t) (i + 1)] = h + s * (c * g + s * d[(size_t) i]);
                    cs.push_back(c);
                    cs.push_back(s);
                }
                p = -s * s2 * c3 * el1 * e[(size_t) l] / dl1;
                e[(size_t) l] = s * p;
                d[(size_t) l] = c * p;
                if (cs.size() / 2 >= kSegment) apply();
                if (std::fabs(e[(size_t) l]) <= eps * tst1) break;
            }
        }
        d[(size_t) l] += f;
        e[(size_t) l] = 0;
    }
    apply();
}

}  // namespace

void sym_eigen(std::vector<double>& A, int64_t n, std::vector<double>& values, std::vector<double>& vectors,
               int threads) {
    values.clear();
    vectors.clear();
    if (n <= 0) return;
    if (threads <= 0) threads = (int) std::max(1u, std::thread::hardware_concurrency());
    Pool pool(threads);
    std::vector<double> d, e, tau;
    tridiagonalize(A.data(), n, d, e, tau, pool);
    std::vector<double> Z((size_t) (n * n));
    accumulate(A.data(), n, tau, Z.data(), pool);
    ql(d, e, Z.data(), n, pool);
    std::vector<int64_t> order((size_t) n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return d[(size_t) a] > d[(size_t) b]; });
    values.resize((size_t) n);
    // A's storage takes the sorted rows
    rows(pool, n, 16, [&](int64_t lo, int64_t hi) {
        for (int64_t i = lo; i < hi; ++i) {
            const int64_t src = order[(size_t) i];
            std::copy(Z.data() + src * n, Z.data() + (src + 1) * n, A.data() + i * n);
        }
    });
    for (int64_t i = 0; i < n; ++i) values[(size_t) i] = d[(size_t) order[(size_t) i]];
    vectors.swap(A);
}

}  // namespace basalt::core::kv_tiers
