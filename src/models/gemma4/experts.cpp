// src/models/gemma4/experts.cpp - see experts.hpp.
#include "models/gemma4/experts.hpp"

#include "models/gemma4/model.hpp"

namespace basalt::models::gemma4 {

std::unique_ptr<core::TierExperts> make_experts(const Gemma4Model& m, core::ExpertTier& tier, float* rows, std::string& err) {
    const Geometry& g = m.geo();
    core::TierExpertsSpec s;
    s.area = "basalt gemma4";
    s.name = "gemma4";
    s.n_layers = g.n_layers;
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.width = g.n_embd;
    s.rows = kRows;
    s.host_rows = rows;
    for (const ExpertLayer& el : m.pack().experts) {
        s.layout.push_back(kernels::native_expert_layout(el.gu_type, el.d_type, g.n_embd, g.n_ff_exp));
        s.layout.back().gelu = true;
        s.blob_bytes.push_back(el.blob_bytes);
    }
    s.near_misses = true;
    s.n_embd = g.n_embd;
    s.moves = m.stage_experts() > 0;   // every expert at home on the card and no staging: nothing ever moves
    return core::TierExperts::make(s, tier, err);
}

}  // namespace basalt::models::gemma4
