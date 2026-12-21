// src/core/route_predictor.cpp - the predictor file and the rules it shares with the route tap's tools
// (include/basalt/core/route_predictor.hpp).
#include "basalt/core/route_predictor.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace basalt::core {

void RoutePredictors::shape(const TapHeader& t, int distances) {
    std::memset(&h, 0, sizeof h);
    std::memcpy(h.magic, kPredictorMagic, sizeof h.magic);
    h.version = 1;
    h.visits = t.visits;
    h.n_in = t.n_in;
    h.n_expert = t.n_expert;
    h.top_k = t.top_k;
    h.gate = t.gate;
    h.router_rows = t.router_rows;
    h.distances = (uint32_t) distances;
    std::memcpy(h.model, t.model, sizeof h.model);
    h.model[sizeof h.model - 1] = 0;
    const size_t n = (size_t) distances * h.visits;
    w.assign(n * h.router_rows * h.n_in, 0);
    offset.assign(n * h.router_rows, 0.0f);
    visit.assign(n, PredictorVisit{});
}

bool RoutePredictors::save(const std::string& path, std::string& err) const {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) { err = "cannot write " + path; return false; }
    bool ok = std::fwrite(&h, sizeof h, 1, f) == 1 && std::fwrite(w.data(), sizeof w[0], w.size(), f) == w.size() &&
              std::fwrite(offset.data(), sizeof offset[0], offset.size(), f) == offset.size() &&
              std::fwrite(visit.data(), sizeof visit[0], visit.size(), f) == visit.size();
    ok = std::fclose(f) == 0 && ok;
    if (!ok) err = "cannot write " + path;
    return ok;
}

bool RoutePredictors::load(const std::string& path, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { err = "cannot read " + path; return false; }
    bool ok = std::fread(&h, sizeof h, 1, f) == 1 && std::memcmp(h.magic, kPredictorMagic, sizeof h.magic) == 0 &&
              h.version == 1 && h.visits > 0 && h.visits <= 4096 && h.n_in > 0 && h.n_in <= 65536 && h.n_expert > 0 &&
              h.n_expert <= 65536 && h.top_k > 0 && h.top_k <= h.n_expert && h.distances > 0 && h.distances < h.visits &&
              h.gate <= (uint32_t) RouteGate::SigmoidPair &&
              h.router_rows == (h.gate == (uint32_t) RouteGate::SigmoidPair ? 2 * h.n_expert : h.n_expert);
    if (ok) {
        const size_t n = (size_t) h.distances * h.visits;
        w.resize(n * h.router_rows * h.n_in);
        offset.resize(n * h.router_rows);
        visit.resize(n);
        ok = std::fread(w.data(), sizeof w[0], w.size(), f) == w.size() &&
             std::fread(offset.data(), sizeof offset[0], offset.size(), f) == offset.size() &&
             std::fread(visit.data(), sizeof visit[0], visit.size(), f) == visit.size();
    }
    std::fclose(f);
    if (!ok) err = path + " is not a whole route predictor file";
    return ok;
}

uint64_t route_weights_id(const uint16_t* routers, uint64_t n, const float* bias, uint64_t n_bias) {
    uint64_t id = 1469598103934665603ull;   // FNV-1a, a value at a time
    for (uint64_t i = 0; i < n; ++i) id = (id ^ routers[i]) * 1099511628211ull;
    for (uint64_t i = 0; bias != nullptr && i < n_bias; ++i) {
        uint32_t u;
        std::memcpy(&u, bias + i, 4);
        id = (id ^ u) * 1099511628211ull;
    }
    return id;
}

void route_scores(RouteGate gate, const float* logits, const float* bias, int n_expert, float* out) {
    const auto sigmoid = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    for (int e = 0; e < n_expert; ++e) {
        const float x = logits[e];
        switch (gate) {
        case RouteGate::Sigmoid: out[e] = sigmoid(x); break;
        case RouteGate::SqrtSoftplus: out[e] = std::sqrt(x > 20.0f ? x : std::log1p(std::exp(x))); break;
        case RouteGate::SigmoidPair: out[e] = sigmoid(x) + sigmoid(logits[e + n_expert]); break;
        default: out[e] = x; break;
        }
        if (bias != nullptr) out[e] += bias[e];
    }
}

std::vector<int> tap_prompts(const std::vector<RowHead>& rows) {
    std::vector<int> prompt(rows.size(), 0);
    int now = -1;
    int64_t last = 0;
    uint32_t run = 0;
    for (size_t r = 0; r < rows.size(); ++r) {
        if (rows[r].kept != 0) {
            if (now < 0 || rows[r].run != run || rows[r].pos != last + 1) ++now;
            last = rows[r].pos;
            run = rows[r].run;
        }
        prompt[r] = now < 0 ? 0 : now;
    }
    return prompt;
}

}  // namespace basalt::core
