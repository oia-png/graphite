// include/basalt/core/route_ahead.hpp - the learned routers at work (core/route_predictor.hpp): from the rows a host has for
// its experts at one MoE visit, the experts a later visit is likely to choose, the likeliest first. Host code, one thread at
// a time. A guess only says what to bring early.
#pragma once

#include "basalt/core/route_predictor.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

class RouteAhead {
public:
    /// The predictors in `path` for a model of `visits` MoE visits a token, whose host rows are `n_in` wide; `bias`
    /// [visits][n_expert]: its selection-only bias, or null. False (with `err`): the file is not this model's.
    bool open(const std::string& path, uint32_t visits, uint32_t n_in, uint32_t n_expert, uint32_t top_k, const float* bias,
              std::string& err);
    bool on() const { return !p_.w.empty(); }
    int distances() const { return on() ? (int) p_.h.distances : 0; }

    /// The experts that visit v + d is likely to choose, from the rows [rows][n_in] visit v read: those `skip` [n_expert]
    /// does not mark whose chance is at least `chance`, `max` at most, the likeliest first. The count.
    int guess(int v, int d, const float* x, int rows, float chance, const uint8_t* skip, int max, int32_t* out);

private:
    RoutePredictors p_;
    std::vector<float> bias_, logit_, score_, top_, best_;
    std::vector<int32_t> order_;
};

/// y[r] = w[r] . x + b[r] for `rows` BF16 rows of `n` values.
void bf16_times(const uint16_t* w, const float* b, const float* x, int rows, int n, float* y);

}  // namespace basalt::core
