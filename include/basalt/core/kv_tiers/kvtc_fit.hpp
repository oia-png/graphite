// include/basalt/core/kv_tiers/kvtc_fit.hpp - the KVTC calibration made from the engine's own K/V (CPU only;
// docs/design/kvtc-native.md): the moments a run gathers (kvtc_tap.hpp), the fit that turns them into a calibration
// file (KVTCQW40 v1, what kvtc_codec.hpp reads), and the error of a calibration on held-out positions, coded as the
// codec codes them.
//
// Moments file (KVTCMOM1, little endian): the magic, seven u32 (version 1, layers, KV heads, head width, cells a block,
// rotated dims, reserved), the RoPE base (f64), the held-out rows (u64); then for K and for V: the positions summed
// (u64), the mean [dims] (f64), the upper triangle of the centered scatter matrix, row by row (f64,
// dims * (dims + 1) / 2), the held-out rows [rows][dims] (f32; the same positions in both tables, not in the sums).
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::kv_tiers::kvtc {

struct Geometry {
    int layers = 0, heads = 0, head_dim = 0, cells = 0, n_rot = 0;
    double rope_base = 0;
    int64_t dims() const { return (int64_t) layers * heads * head_dim; }
    bool same(const Geometry& o) const;
};

/// One table's statistics (K or V).
struct Stats {
    int64_t n = 0;               ///< positions summed
    std::vector<double> mean;    ///< [dims]
    std::vector<double> m2;      ///< upper triangle of sum (x - mean)(x - mean)^T, row by row
    std::vector<float> held;     ///< [rows][dims]
};

struct Moments {
    Geometry g;
    int64_t held_rows = 0;
    Stats t[2];   ///< K, V
};

bool write_moments(const std::string& path, const Moments& m, std::string& err);
bool read_moments(const std::string& path, Moments& m, std::string& err);
/// into += from (Chan's pairwise formula; held-out rows appended).
bool merge_moments(Moments& into, const Moments& from, std::string& err);

/// One table of a calibration: the components kept, in PCA order.
struct Table {
    int64_t dims = 0;
    std::vector<float> mean;    ///< [dims]
    std::vector<float> basis;   ///< [kept][dims]
    std::vector<uint8_t> bits;  ///< [kept]
    std::vector<float> lo, step;
    int64_t kept() const { return (int64_t) bits.size(); }
    int64_t payload_bits() const;
};

struct Calibration {
    Geometry g;
    Table t[2];
    /// A block's record: both tables' symbols of every cell.
    int64_t record_bytes() const;
};

bool write_calibration(const std::string& path, const Calibration& c, std::string& err);
bool read_calibration(const std::string& path, Calibration& c, std::string& err);

struct FitOptions {
    double bits = 1.0;   ///< bits a value, on average, per table
    int max_bits = 8;    ///< widest component
    int threads = 0;     ///< 0: the hardware's
};

/// What the fit found, per table.
struct FitReport {
    int64_t kept = 0, payload_bits = 0;
    std::array<int64_t, 17> widths{};   ///< components per bit width
    double energy = 0;                  ///< the variance the kept components carry, of the total
    double predicted = 0;               ///< the expected squared error, relative to the raw values' energy
};

/// The calibration of `m` at `o.bits`: PCA of each table, each component's step per width measured on the even
/// held-out rows, bits by greedy marginal return on those distortions.
bool fit(const Moments& m, const FitOptions& o, Calibration& out, FitReport (&rep)[2], std::string& err);

/// The error of coding `rows` held-out rows (every `stride`-th from `first`) as the engine's codec does (fp16 basis):
/// sqrt(sum err^2 / sum x^2) per table and per layer.
struct Eval {
    int64_t rows = 0;
    double rel[2] = {0, 0};
    std::vector<double> layer[2];
};
bool evaluate(const Calibration& c, const Moments& m, int64_t first, int64_t stride, int threads, Eval& out,
              std::string& err);

}  // namespace basalt::core::kv_tiers::kvtc
