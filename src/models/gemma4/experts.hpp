// src/models/gemma4/experts.hpp - what Gemma 4 tells core::TierExperts of its routed experts.
#pragma once

#include "basalt/core/tier_experts.hpp"

#include <memory>
#include <string>

namespace basalt::models::gemma4 {

class Gemma4Model;

/// The model's experts on its attached `tier`; `rows`: mapped host rows [kRows * n_used][n_embd] the pairs the host
/// brings land in.
std::unique_ptr<core::TierExperts> make_experts(const Gemma4Model& m, core::ExpertTier& tier, float* rows, std::string& err);

}  // namespace basalt::models::gemma4
