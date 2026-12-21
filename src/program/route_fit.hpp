// src/program/route_fit.hpp - learns routers that look ahead (core/route_predictor.hpp) from a route tap: basalt-route-fit's
// work, apart from its command line so that a test can run it.
#pragma once

#include "basalt/core/route_predictor.hpp"

#include <functional>
#include <string>
#include <vector>

namespace basalt::program {

struct RouteFitOptions {
    int distances = 2;
    int folds = 4;              ///< parts the prompts are split into to choose each ridge
    double holdout = 0.25;      ///< the last share of the prompts, left out of everything
    std::vector<double> lambdas = {0.03, 0.1, 0.3, 1.0, 3.0};   ///< in mean row energies
    int threads = 1;
    /// after each (distance, visit): the share of the chosen experts in the top k on prompts left out of the fit, learned
    /// and with the visit's own router unchanged, over `n` of them (those off the card, where the tap knows it)
    std::function<void(int d, int v, const core::PredictorVisit& p, double unchanged, int64_t n)> report;
};

/// The ridge W + D per target visit: the visit's router on the earlier input, each expert scaled, plus what the
/// residual logits still say about that input, pulled to zero. Prompts, never rows, are split.
bool fit_route_predictors(const std::string& tap_dir, const RouteFitOptions& o, core::RoutePredictors& out, std::string& err);

}  // namespace basalt::program
