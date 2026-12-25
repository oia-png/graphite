// src/models/mistral5/experts.hpp - what Mistral 5 tells core::TierExperts of its routed experts.
#pragma once

#include "basalt/core/tier_experts.hpp"

#include <memory>
#include <string>

namespace basalt::models::mistral5 {

class Mistral5Model;

/// The model's experts on its attached `tier`; `rows`: mapped host rows [m.window_rows() * n_used][n_latent] the pairs the
/// host brings land in.
std::unique_ptr<core::TierExperts> make_experts(const Mistral5Model& m, core::ExpertTier& tier, float* rows, std::string& err);

}  // namespace basalt::models::mistral5
