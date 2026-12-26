// include/basalt/kernels/best_rows.hpp - each row's best scores over a stream of pieces, chosen on the card: a search
// over more keys than one scoring pass holds brings only what it found to the host (the K/V tiers' search of the parts).
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// What `rows` rows hold while the pieces go by: up to 2 * keep scores a row with their numbers, in one buffer of
/// bytes(), on the card or copied to the host whole.
struct BestRows {
    static constexpr int64_t kKeepMax = 512;
    int64_t rows = 0, keep = 0;   ///< keep <= kKeepMax

    int64_t room() const { return 2 * keep; }   ///< entries a row holds at most
    uint64_t bytes() const { return (uint64_t) (rows * (2 * room() + 2)) * 4; }
    float* score(void* b) const { return (float*) b; }                               ///< [rows][room()]
    int32_t* number(void* b) const { return (int32_t*) b + rows * room(); }          ///< [rows][room()], ascending in a row
    int32_t* count(void* b) const { return (int32_t*) b + 2 * rows * room(); }       ///< [rows]
    float* cut(void* b) const { return (float*) b + rows * (2 * room() + 1); }       ///< [rows]
};

/// The next piece: row r's score of number first + j is scores[r * stride + j], j < n; `first` goes up from piece to
/// piece. A score above the row's cut enters (the first piece, `fresh`: any above minus infinity). A row that then holds
/// more than room() entries keeps its best `keep` - the higher score, of equal ones the higher number - and its cut
/// becomes the best score it let go. At the end a row's best `keep` entries are the best `keep` of all its scores; of
/// scores equal to a cut the later ones stay out.
void best_rows_take(const float* scores, int64_t stride, int64_t n, int64_t first, const BestRows& b, void* best,
                    bool fresh, void* stream);

}  // namespace basalt::kernels
