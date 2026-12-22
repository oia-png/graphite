// src/program/cli/kvtc.cpp - see kvtc.hpp.
#include "kvtc.hpp"

#include "basalt/core/kv_tiers/kvtc_fit.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::program::cli {
namespace {

namespace kt = basalt::core::kv_tiers::kvtc;

void usage() {
    std::printf(
        "usage: basalt kvtc fit OUT.kvtc MOMENTS... [--bits B] [--max-bits N] [--compare FILE] [--threads N]\n"
        "  A KVTC calibration (--kv-archive-codec) from the moments a run gathered: --exp kvtc_moments=1 with\n"
        "  --kv-window and --kv nvfp4 writes kvtc-moments.bin in --kv-archive-dir. Several moments files merge.\n"
        "  --bits B       bits a value on average, K and V each (default 1)\n"
        "  --max-bits N   widest component (default 8)\n"
        "  --compare FILE another calibration's error on the same held-out positions\n"
        "  --threads N    CPU threads (default: all)\n");
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void print_eval(const std::string& name, const kt::Eval& e) {
    std::printf("%s: rel. RMS error on %lld held-out positions: K %.4f  V %.4f\n", name.c_str(), (long long) e.rows,
                e.rel[0], e.rel[1]);
    std::printf("  per layer K:");
    for (double v : e.layer[0]) std::printf(" %.3f", v);
    std::printf("\n  per layer V:");
    for (double v : e.layer[1]) std::printf(" %.3f", v);
    std::printf("\n");
}

}  // namespace

int kvtc_subcommand(int argc, char** argv) {
    if (argc < 3 || std::strcmp(argv[2], "fit") != 0) {
        usage();
        return argc >= 3 && (std::strcmp(argv[2], "--help") == 0 || std::strcmp(argv[2], "-h") == 0) ? 0 : 2;
    }
    kt::FitOptions o;
    std::string out, compare;
    std::vector<std::string> inputs;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        const bool has_value = i + 1 < argc;
        if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else if (a == "--bits" && has_value) {
            o.bits = std::strtod(argv[++i], nullptr);
        } else if (a == "--max-bits" && has_value) {
            o.max_bits = std::atoi(argv[++i]);
        } else if (a == "--threads" && has_value) {
            o.threads = std::atoi(argv[++i]);
        } else if (a == "--compare" && has_value) {
            compare = argv[++i];
        } else if (a.rfind("--", 0) == 0) {
            basalt::log::error("basalt kvtc", "unknown or incomplete option %s", a.c_str());
            return 2;
        } else if (out.empty()) {
            out = a;
        } else {
            inputs.push_back(a);
        }
    }
    if (out.empty() || inputs.empty()) {
        usage();
        return 2;
    }
    if (!(o.bits > 0 && o.bits <= 16) || o.max_bits < 1 || o.max_bits > 16) {
        basalt::log::error("basalt kvtc", "--bits must be in (0, 16] and --max-bits in [1, 16]");
        return 2;
    }
    std::string err;
    kt::Moments m;
    for (const std::string& path : inputs) {
        kt::Moments one;
        if (!kt::read_moments(path, one, err) || !kt::merge_moments(m, one, err)) {
            basalt::log::error("basalt kvtc", "%s", err.c_str());
            return 1;
        }
    }
    // a held-out position whose K and V are all zero is a page nothing had written (a tap before it refused them): it
    // tunes and tests nothing
    {
        const int64_t D = m.g.dims();
        int64_t keep = 0, empty = 0;
        const auto zero = [](const float* x, int64_t n) { return std::all_of(x, x + n, [](float v) { return v == 0.0f; }); };
        for (int64_t r = 0; r < m.held_rows; ++r) {
            if (zero(m.t[0].held.data() + r * D, D) && zero(m.t[1].held.data() + r * D, D)) {
                ++empty;
                continue;
            }
            if (keep != r)
                for (int t = 0; t < 2; ++t)
                    std::copy(m.t[t].held.begin() + r * D, m.t[t].held.begin() + (r + 1) * D, m.t[t].held.begin() + keep * D);
            ++keep;
        }
        if (empty > 0) {
            for (int t = 0; t < 2; ++t) m.t[t].held.resize((size_t) (keep * D));
            m.held_rows = keep;
            std::printf("moments: %lld held-out positions were empty pages (all zero): left out\n", (long long) empty);
        }
    }
    std::printf("moments: %lld positions summed, %lld held out; %d layers x %d heads x %d (%lld values a position)\n",
                (long long) m.t[0].n, (long long) m.held_rows, m.g.layers, m.g.heads, m.g.head_dim,
                (long long) m.g.dims());
    const auto t0 = std::chrono::steady_clock::now();
    kt::Calibration cal;
    kt::FitReport rep[2];
    if (!kt::fit(m, o, cal, rep, err) || !kt::write_calibration(out, cal, err)) {
        basalt::log::error("basalt kvtc", "%s", err.c_str());
        return 1;
    }
    std::printf("fit in %.1f s at %.2f bits a value\n", seconds_since(t0), o.bits);
    for (int t = 0; t < 2; ++t) {
        const kt::FitReport& r = rep[t];
        std::printf("%s: %lld of %lld components kept, %lld bits a position, %.4f of the variance; widths:",
                    t == 0 ? "K" : "V", (long long) r.kept, (long long) m.g.dims(), (long long) r.payload_bits,
                    r.energy);
        for (size_t b = 1; b < r.widths.size(); ++b)
            if (r.widths[b] > 0) std::printf(" %zu:%lld", b, (long long) r.widths[b]);
        std::printf("; expected rel. RMS error %.4f\n", std::sqrt(r.predicted));
    }
    std::printf("wrote %s: a block's record %lld bytes\n", out.c_str(), (long long) cal.record_bytes());
    // the odd held-out rows: none of them tuned a quantizer
    kt::Eval e;
    if (!kt::evaluate(cal, m, 1, 2, o.threads, e, err)) {
        basalt::log::error("basalt kvtc", "%s", err.c_str());
        return 1;
    }
    print_eval(out, e);
    if (!compare.empty()) {
        kt::Calibration other;
        if (!kt::read_calibration(compare, other, err) || !kt::evaluate(other, m, 1, 2, o.threads, e, err)) {
            basalt::log::error("basalt kvtc", "%s", err.c_str());
            return 1;
        }
        std::printf("%s: a block's record %lld bytes\n", compare.c_str(), (long long) other.record_bytes());
        print_eval(compare, e);
    }
    return 0;
}

}  // namespace basalt::program::cli
