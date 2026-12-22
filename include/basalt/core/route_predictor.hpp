// include/basalt/core/route_predictor.hpp - learned routers that look ahead: for an MoE visit v and a distance d, a matrix
// of the router's shape and offsets that give visit v's router logits from the input visit v - d's router read
// (docs/design/expert-lookahead.md). basalt-route-fit learns them from a route tap and writes one file beside the pack. A
// prediction only says which experts to bring early; it never feeds the routing.
//
// The file: PredictorHeader, the matrices [distances][visits][router_rows][n_in] BF16, the offsets
// f32 [distances][visits][router_rows], PredictorVisit [distances][visits]. A visit before `d` has zeros at distance d.
#pragma once

#include "basalt/core/route_tap.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

struct PredictorHeader {
    char magic[8];              ///< kPredictorMagic
    uint32_t version;           ///< 1
    uint32_t visits, n_in, n_expert, top_k;
    uint32_t gate;              ///< RouteGate
    uint32_t router_rows;
    uint32_t distances;         ///< 1 .. distances are in the file
    uint64_t routers_id;        ///< route_weights_id of the routers it was learned for
    uint64_t fit_rows;          ///< the tap rows it learned from
    uint64_t holdout_row;       ///< the tap's rows from this one on were kept out (the tap's row count: none)
    uint64_t pack_bytes;        ///< the pack's size (0: not given)
    char pack[120];             ///< the pack's file name
    char model[64];
};
static_assert(sizeof(PredictorHeader) == 256, "the predictor header is 256 bytes");

/// One visit at one distance. The chance that a row picks an expert the card does not hold is
/// sigmoid(chance_a * (s - s_k) + chance_b): s its score by the gate's rule on the predicted logits, s_k the row's k-th best.
struct PredictorVisit {
    float chance_a, chance_b;
    float lambda;               ///< the ridge the other prompts chose, in mean row energies
    float recall;               ///< the chosen experts among the predicted top k, on prompts left out of that fit
};

inline constexpr char kPredictorMagic[8] = {'R', 'A', 'H', 'E', 'A', 'D', '0', '1'};

struct RoutePredictors {
    PredictorHeader h{};
    std::vector<uint16_t> w;
    std::vector<float> offset;
    std::vector<PredictorVisit> visit;

    /// The header's geometry from a tap's and zeroed arrays for distances 1 .. `distances`.
    void shape(const TapHeader& t, int distances);
    size_t at(int d, int v) const { return (size_t) (d - 1) * h.visits + (size_t) v; }
    uint16_t* matrix(int d, int v) { return w.data() + at(d, v) * h.router_rows * h.n_in; }
    const uint16_t* matrix(int d, int v) const { return w.data() + at(d, v) * h.router_rows * h.n_in; }
    float* offsets(int d, int v) { return offset.data() + at(d, v) * h.router_rows; }
    const float* offsets(int d, int v) const { return offset.data() + at(d, v) * h.router_rows; }
    bool save(const std::string& path, std::string& err) const;
    bool load(const std::string& path, std::string& err);
};

/// What tells one model's routers from another's of the same shape: a hash of their BF16 values and the biases (null: none).
uint64_t route_weights_id(const uint16_t* routers, uint64_t n, const float* bias, uint64_t n_bias);

/// The selection scores [n_expert] of one row from its router logits [router_rows] and the visit's bias (null: none).
void route_scores(RouteGate gate, const float* logits, const float* bias, int n_expert, float* out);

/// Each row's prompt, numbered from 0 in the file's order: a kept row that does not follow the last kept one starts a
/// prompt, and a rejected row belongs to the prompt it was drafted in.
std::vector<int> tap_prompts(const std::vector<RowHead>& rows);

}  // namespace basalt::core
