// include/basalt/spec/gru_format.hpp - the file of a GRU drafter (.bgru): a small recurrent network that drafts the
// tokens after a verify step from the model's own state (ReDrafter's idea, arXiv 2403.09919). Its inputs are the final
// hidden row after the output norm of the row that picked the bonus token, h (n_embd values), and that token; its
// first state comes from h, each step reads the previous token's embedding (the model's own rows through a learned
// projection, stored here already projected) and h projected, and scores a draft vocabulary (the most frequent tokens
// of the model's own answers) with the model's own head rows plus an UNK row. Trained by gru_train (src/spec).
//
// Layout, little-endian: the header, then the arrays in the order below, each float32 unless said otherwise.
//   vocab        int32 [V]          token id of each draft-vocabulary entry (entry V, not stored, is UNK)
//   w_in         [2R][H]            rows 0..R-1: the step input's projection of h (ph); R..2R-1: the first state's (g0)
//   b_in         [2R]
//   emb          [V+1][R]           the projected embedding of each entry (its own bias included; UNK: the bias)
//   w_ih, b_ih   [3R][2R], [3R]     GRU input gates (r, z, n) over [emb(x), ph]
//   w_hh, b_hh   [3R][R], [3R]      GRU state gates (r, z, n)
//   w_out, b_out [H][2R], [H]       back to the model's width from [g, ph]
//   head         bf16 [V+1][H]      the model's head rows of the vocabulary, then the learned UNK row
//   bias         [V+1]
// The cell: r = sig(ih_r + hh_r), z = sig(ih_z + hh_z), n = tanh(ih_n + r * hh_n), g' = (1 - z) n + z g.
#pragma once

#include <cstdint>

namespace basalt::spec {

inline constexpr char kGruMagic[4] = {'B', 'G', 'R', 'U'};
inline constexpr uint32_t kGruVersion = 1;

struct GruHeader {
    char magic[4];
    uint32_t version;
    uint32_t n_embd;     ///< H: the model's width
    uint32_t rank;       ///< R: the GRU's state
    uint32_t vocab;      ///< V: draft-vocabulary entries (UNK is entry V)
    uint32_t steps;      ///< the drafts a chain was trained for
    uint32_t reserved[2];
};

/// Floats of each array, in file order after the vocabulary ids.
struct GruSizes {
    uint64_t w_in, b_in, emb, w_ih, b_ih, w_hh, b_hh, w_out, b_out, head_bf16, bias;
    explicit GruSizes(const GruHeader& h) {
        const uint64_t H = h.n_embd, R = h.rank, V1 = (uint64_t) h.vocab + 1;
        w_in = 2 * R * H;
        b_in = 2 * R;
        emb = V1 * R;
        w_ih = 3 * R * 2 * R;
        b_ih = 3 * R;
        w_hh = 3 * R * R;
        b_hh = 3 * R;
        w_out = H * 2 * R;
        b_out = H;
        head_bf16 = V1 * H;
        bias = V1;
    }
};

}  // namespace basalt::spec
