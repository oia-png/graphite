// include/basalt/spec/markov_table.hpp - a Markov chain of a model's own text, as a block drafter that needs no
// training and no device memory (docs/design/families.md).
//
// The model writes text on many topics; for every context of 1..K tokens seen in it the table keeps the token that most
// often followed, that token's share of the context's followers and the context's count. A draft walks the chain: the
// longest context the table holds decides the next token, which joins the context for the next step. The drafts are
// verified by the model like any other, so a wrong one costs a rejected row, never a wrong answer.
//
// File (markov_build, src/spec/markov_build.cpp, writes it): "BMKV", uint32 version 1, uint32 K, uint32 vocabulary rows; then for each
// order o = 1..K: uint64 n, n x o int32 contexts sorted in lexicographic order, n int32 next tokens, n float32 shares,
// n uint32 counts. Little-endian.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::spec {

class MarkovTable {
public:
    bool load(const std::string& path, std::string& err);
    bool empty() const { return orders_.empty(); }
    int max_order() const { return (int) orders_.size(); }
    int vocab() const { return vocab_; }

    /// The token after ctx[0..n) by the longest context of it the table holds (seen `min_count` times or more): false
    /// when none is.
    bool next(const int32_t* ctx, int n, int32_t& tok, float& share, uint32_t min_count = 1) const;
    /// Up to `max_k` drafts after ctx[0..n), each with its share as its chance; the walk ends after a draft whose share
    /// is below `stop`. Returns how many.
    int propose(const int32_t* ctx, int n, int max_k, float stop, int32_t* out, float* chance, uint32_t min_count = 1) const;

private:
    struct Order {
        int o = 0;
        size_t n = 0;
        std::vector<int32_t> keys;     // n x o, sorted
        std::vector<int32_t> next;
        std::vector<float> share;
        std::vector<uint32_t> count;
    };
    std::vector<Order> orders_;   // orders_[o - 1]
    int vocab_ = 0;
};

}  // namespace basalt::spec
