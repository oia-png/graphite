// src/core/route_ahead.cpp - see include/basalt/core/route_ahead.hpp.
#include "basalt/core/route_ahead.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/platform/compiler.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace basalt::core {
namespace {

#if defined(__x86_64__) || defined(_M_X64)
// The product on AVX2 + FMA, n a multiple of 32.
BASALT_TARGET_AVX2_FMA_F16C void bf16_times_avx2(const uint16_t* w, const float* b, const float* x, int rows, int n, float* y) {
    const auto at = [](const uint16_t* p) BASALT_TARGET_AVX2_FMA_F16C {
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) p)), 16));
    };
    for (int r = 0; r < rows; ++r) {
        const uint16_t* p = w + (size_t) r * (size_t) n;
        __m256 s[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        for (int i = 0; i < n; i += 32) {
            s[0] = _mm256_fmadd_ps(at(p + i), _mm256_loadu_ps(x + i), s[0]);
            s[1] = _mm256_fmadd_ps(at(p + i + 8), _mm256_loadu_ps(x + i + 8), s[1]);
            s[2] = _mm256_fmadd_ps(at(p + i + 16), _mm256_loadu_ps(x + i + 16), s[2]);
            s[3] = _mm256_fmadd_ps(at(p + i + 24), _mm256_loadu_ps(x + i + 24), s[3]);
        }
        const __m256 a = _mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3]));
        const __m128 q = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        const __m128 h = _mm_add_ps(q, _mm_movehl_ps(q, q));
        y[r] = b[r] + _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps(h, h, 1)));
    }
    _mm256_zeroupper();
}
#endif

}  // namespace

void bf16_times(const uint16_t* w, const float* b, const float* x, int rows, int n, float* y) {
#if defined(__x86_64__) || defined(_M_X64)
    static const bool avx2 = platform::cpu_has_avx2();
    if (avx2 && n % 32 == 0) return bf16_times_avx2(w, b, x, rows, n, y);
#endif
    for (int r = 0; r < rows; ++r) {
        float s = b[r];
        const uint16_t* wr = w + (size_t) r * n;
        for (int i = 0; i < n; ++i) s += kernels::f32_from_bf16(wr[i]) * x[i];
        y[r] = s;
    }
}

bool RouteAhead::open(const std::string& path, uint32_t visits, uint32_t n_in, uint32_t n_expert, uint32_t top_k, const float* bias,
                      std::string& err) {
    RoutePredictors p;
    if (!p.load(path, err)) return false;
    if (p.h.visits != visits || p.h.n_in != n_in || p.h.n_expert != n_expert || p.h.top_k != top_k) {
        err = path + " was learned for another model: " + std::to_string(p.h.visits) + " visits of " + std::to_string(p.h.n_expert) +
              " experts, top " + std::to_string(p.h.top_k) + ", from rows of " + std::to_string(p.h.n_in);
        return false;
    }
    p_ = std::move(p);
    bias_.clear();
    if (bias != nullptr) bias_.assign(bias, bias + (size_t) visits * n_expert);
    logit_.assign(p_.h.router_rows, 0.0f);
    score_.assign(n_expert, 0.0f);
    top_.assign(n_expert, 0.0f);
    best_.assign(n_expert, 0.0f);
    order_.assign(n_expert, 0);
    return true;
}

int RouteAhead::guess(int v, int d, const float* x, int rows, float chance, const uint8_t* skip, int max, int32_t* out) {
    const int u = v + d, E = (int) p_.h.n_expert, K = (int) p_.h.top_k;
    if (!on() || d < 1 || d > (int) p_.h.distances || v < 0 || u >= (int) p_.h.visits || max <= 0) return 0;
    const PredictorVisit& pv = p_.visit[p_.at(d, u)];
    if (!(pv.chance_a > 0.0f)) return 0;
    // chance = sigmoid(a * margin + b), so the least margin a guess needs
    const float need = (std::log(chance / (1.0f - chance)) - pv.chance_b) / pv.chance_a;
    int n = 0;
    for (int r = 0; r < rows; ++r) {
        bf16_times(p_.matrix(d, u), p_.offsets(d, u), x + (size_t) r * p_.h.n_in, (int) p_.h.router_rows, (int) p_.h.n_in, logit_.data());
        route_scores((RouteGate) p_.h.gate, logit_.data(), bias_.empty() ? nullptr : bias_.data() + (size_t) u * E, E, score_.data());
        top_ = score_;
        std::nth_element(top_.begin(), top_.begin() + (K - 1), top_.end(), std::greater<float>());
        const float least = top_[(size_t) K - 1] + need;
        for (int e = 0; e < E; ++e) {
            if (!(score_[(size_t) e] >= least) || (skip != nullptr && skip[e])) continue;
            const float m = score_[(size_t) e] - top_[(size_t) K - 1];
            int32_t* const end = order_.data() + n;
            if (std::find(order_.data(), end, e) == end) {
                order_[(size_t) n++] = e;
                best_[(size_t) e] = m;
            } else {
                best_[(size_t) e] = std::max(best_[(size_t) e], m);
            }
        }
    }
    const int m = std::min(n, max);
    std::partial_sort(order_.begin(), order_.begin() + m, order_.begin() + n,
                      [&](int32_t a, int32_t b) { return best_[(size_t) a] > best_[(size_t) b]; });
    std::copy(order_.begin(), order_.begin() + m, out);
    return m;
}

}  // namespace basalt::core
