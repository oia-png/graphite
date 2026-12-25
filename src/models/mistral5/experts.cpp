// src/models/mistral5/experts.cpp - see experts.hpp.
#include "models/mistral5/experts.hpp"

#include "models/mistral5/model.hpp"

namespace basalt::models::mistral5 {

static_assert(kBatchCap <= kernels::kBellRows);

std::unique_ptr<core::TierExperts> make_experts(const Mistral5Model& m, core::ExpertTier& tier, float* rows, std::string& err) {
    const Geometry& g = m.geo();
    core::TierExpertsSpec s;
    s.area = "basalt mistral5";
    s.name = "mistral5";
    s.n_layers = (int) m.pack().experts.size();
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.width = g.n_latent;
    s.rows = m.window_rows();
    s.host_rows = rows;
    kernels::NativeExpertLayout layout = kernels::native_expert_layout(39, 39, g.n_latent, g.n_ff_exp);
    kernels::native_expert_gateless(layout, g.clamp);
    for (const ExpertLayer& el : m.pack().experts) {
        s.layout.push_back(layout);
        s.blob_bytes.push_back(el.blob_bytes);
    }
    s.card_to_card = s.over_bus = true;
    s.pack = m.flags().paths.front();
    s.routers.resize((size_t) g.n_moe);
    for (const BlockWeights& b : m.blocks())
        if (b.moe.layer >= 0 && b.moe.layer < g.n_moe) s.routers[(size_t) b.moe.layer] = {b.moe.bias, b.moe.router.w};
    s.n_embd = g.n_embd;
    s.gate = kernels::RouterGate::Sigmoid;
    s.near_misses = true;
    return core::TierExperts::make(s, tier, err);
}

}  // namespace basalt::models::mistral5
