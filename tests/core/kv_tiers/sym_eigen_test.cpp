// The symmetric eigen solver of the KVTC fit (sym_eigen.hpp): random matrices of several sizes, a diagonal one with
// repeated values, a rank-deficient one and a clustered spectrum; each answer is checked by its residual |A z - l z|,
// the vectors' orthonormality and the descending order; one and many threads agree.
#include "basalt/core/kv_tiers/sym_eigen.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace basalt::core::kv_tiers;

namespace {
int failures = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++failures;                                                       \
        }                                                                     \
    } while (0)

std::vector<double> random_symmetric(int64_t n, uint32_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> g(0.0, 1.0);
    std::vector<double> A((size_t) (n * n));
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = i; j < n; ++j) A[(size_t) (i * n + j)] = A[(size_t) (j * n + i)] = g(rng);
    return A;
}

// a random orthogonal Q (Gram-Schmidt of a random matrix) times diag(l) times Q^T
std::vector<double> with_spectrum(const std::vector<double>& l, uint32_t seed) {
    const int64_t n = (int64_t) l.size();
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> g(0.0, 1.0);
    std::vector<double> Q((size_t) (n * n));
    for (double& q : Q) q = g(rng);
    for (int64_t i = 0; i < n; ++i) {
        double* qi = Q.data() + i * n;
        for (int64_t k = 0; k < i; ++k) {
            const double* qk = Q.data() + k * n;
            double d = 0;
            for (int64_t j = 0; j < n; ++j) d += qi[j] * qk[j];
            for (int64_t j = 0; j < n; ++j) qi[j] -= d * qk[j];
        }
        double s = 0;
        for (int64_t j = 0; j < n; ++j) s += qi[j] * qi[j];
        for (int64_t j = 0; j < n; ++j) qi[j] /= std::sqrt(s);
    }
    std::vector<double> A((size_t) (n * n), 0.0);
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < n; ++j) {
            double s = 0;
            for (int64_t k = 0; k < n; ++k) s += Q[(size_t) (k * n + i)] * l[(size_t) k] * Q[(size_t) (k * n + j)];
            A[(size_t) (i * n + j)] = s;
        }
    return A;
}

// residual, orthonormality and order of the decomposition of A; returns the values
std::vector<double> check(const std::vector<double>& A, int64_t n, int threads, const char* what) {
    std::vector<double> work = A, values, Z;
    sym_eigen(work, n, values, Z, threads);
    CHECK((int64_t) values.size() == n && (int64_t) Z.size() == n * n);
    double norm = 0;
    for (double a : A) norm += a * a;
    norm = std::sqrt(norm) + 1e-300;
    double res = 0, orth = 0;
    for (int64_t i = 0; i < n; ++i) {
        const double* z = Z.data() + i * n;
        for (int64_t r = 0; r < n; ++r) {
            double s = 0;
            for (int64_t c = 0; c < n; ++c) s += A[(size_t) (r * n + c)] * z[c];
            res = std::max(res, std::fabs(s - values[(size_t) i] * z[r]));
        }
        for (int64_t j = i; j < n; ++j) {
            double s = 0;
            for (int64_t c = 0; c < n; ++c) s += z[c] * Z[(size_t) (j * n + c)];
            orth = std::max(orth, std::fabs(s - (i == j ? 1.0 : 0.0)));
        }
        if (i > 0) CHECK(values[(size_t) (i - 1)] >= values[(size_t) i]);
    }
    if (res / norm > 1e-11 || orth > 1e-11)
        std::fprintf(stderr, "%s n %lld: residual %.3g, orthonormality %.3g\n", what, (long long) n, res / norm, orth);
    CHECK(res / norm <= 1e-11);
    CHECK(orth <= 1e-11);
    return values;
}

void random_sizes() {
    for (int64_t n : {1, 2, 3, 4, 7, 33, 64, 129, 300})
        for (int threads : {1, 4}) check(random_symmetric(n, (uint32_t) (n * 7 + 1)), n, threads, "random");
}

void diagonal_repeated() {
    const int64_t n = 9;
    const double d[n] = {3, -1, 3, 0, 7, 7, 7, -2, 0};
    std::vector<double> A((size_t) (n * n), 0.0);
    for (int64_t i = 0; i < n; ++i) A[(size_t) (i * n + i)] = d[i];
    const std::vector<double> v = check(A, n, 2, "diagonal");
    std::vector<double> want(d, d + n);
    std::sort(want.begin(), want.end(), [](double a, double b) { return a > b; });
    for (int64_t i = 0; i < n; ++i) CHECK(std::fabs(v[(size_t) i] - want[(size_t) i]) < 1e-14);
}

void rank_deficient() {
    const int64_t n = 80, r = 3;
    std::mt19937_64 rng(5);
    std::normal_distribution<double> g(0.0, 1.0);
    std::vector<double> B((size_t) (n * r));
    for (double& b : B) b = g(rng);
    std::vector<double> A((size_t) (n * n), 0.0);
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < n; ++j)
            for (int64_t k = 0; k < r; ++k) A[(size_t) (i * n + j)] += B[(size_t) (i * r + k)] * B[(size_t) (j * r + k)];
    const std::vector<double> v = check(A, n, 3, "rank 3");
    for (int64_t i = 0; i < r; ++i) CHECK(v[(size_t) i] > 1.0);
    for (int64_t i = r; i < n; ++i) CHECK(std::fabs(v[(size_t) i]) < 1e-10 * v[0]);
}

void clustered() {
    std::vector<double> l;
    for (int i = 0; i < 20; ++i) l.push_back(1.0 + 1e-9 * i);
    for (int i = 0; i < 20; ++i) l.push_back(std::ldexp(1.0, -i));
    for (int i = 0; i < 10; ++i) l.push_back(-5.0);
    const std::vector<double> v = check(with_spectrum(l, 9), (int64_t) l.size(), 4, "clustered");
    std::sort(l.begin(), l.end(), [](double a, double b) { return a > b; });
    for (size_t i = 0; i < l.size(); ++i) CHECK(std::fabs(v[i] - l[i]) < 1e-12 * 5.0);
}

void threads_agree() {
    const int64_t n = 200;
    const std::vector<double> A = random_symmetric(n, 77);
    std::vector<double> a = A, b = A, va, vb, za, zb;
    sym_eigen(a, n, va, za, 1);
    sym_eigen(b, n, vb, zb, 8);
    for (int64_t i = 0; i < n; ++i) CHECK(std::fabs(va[(size_t) i] - vb[(size_t) i]) < 1e-12 * (1 + std::fabs(va[(size_t) i])));
}

void timing() {
    const int64_t n = 1024;
    std::vector<double> A = random_symmetric(n, 3), v, Z;
    const auto t0 = std::chrono::steady_clock::now();
    sym_eigen(A, n, v, Z, 0);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("sym_eigen n %lld: %.2f s\n", (long long) n, s);
}

}  // namespace

int main() {
    random_sizes();
    diagonal_repeated();
    rank_deficient();
    clustered();
    threads_agree();
    timing();
    if (failures == 0) std::printf("sym_eigen_test: ALL OK\n");
    return failures == 0 ? 0 : 1;
}
