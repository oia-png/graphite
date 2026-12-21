// include/basalt/core/diag.hpp - the engine's diagnostic switches, set from the command line before any work starts.
#pragma once

#include <cstdlib>
#include <map>
#include <string>

namespace basalt::core {

struct Diag {
    bool profile = false;      ///< --profile: per-stage GPU stamps of the verify window (turns PDL off; not for A/B)
    bool wait_stats = false;   ///< --wait-stats: the MoE tail's wait counters, one report per 200 windows
    bool decode_timing = false;   ///< --decode-timing: the per-request decode timing line
    bool gap_warnings = false;      ///< --gap-warnings[=N|all]: a warning line per decode gap over N ms (50), rate-limited; all: no per-slot limit
    double gap_warnings_bar_ms = 50;
    bool gap_warnings_all = false;
    double trace_ring_s = 0;   ///< --trace-ring SECONDS (0-60): > 0 runs the flight recorder, dumping on request
    std::string trace_dir;     ///< --trace-dir DIR: where the dumps go (default: basalt-traces)
    double trace_gap_ms = 0;   ///< --trace-gap-ms MS: a decode gap of MS or more dumps the flight recorder (at most once a minute)
    std::string draft_log;     ///< --draft-log FILE: one line per verify window (width, accepted, ms)
    std::string dump_hidden;   ///< --dump-hidden FILE: the dense stack's prompt chunks' final hidden rows (gru_train's data)
    std::string route_tap;     ///< --diag-route-tap DIR: each decode row's router inputs and choices (core/route_tap.hpp)
    bool zero_doorbell = false;   ///< --force-zero-doorbell: every window on the zero-doorbell graph (a scheduling test)
    bool main_card_bits = false;   ///< --diag-main-card-bits: a stage on another card computes the main card's bits (its cuBLAS algorithms, the SM count its kernels plan by): the bitwise A/B of a peer or a split against one card
    std::map<std::string, double> exp;   ///< --exp NAME=V: short-lived experiment gates, removed when they resolve
    std::string exp_case;   ///< --exp <name>=PATH: path argument for an experiment gate
};

inline Diag& diagnostics() {
    static Diag d;
    return d;
}

// --exp NAME=VALUE[,...]: each gate into diagnostics().exp; false (with `err`) at an entry without a name and value.
inline bool parse_exp(const std::string& list, std::string& err) {
    for (size_t at = 0; at < list.size();) {
        size_t end = list.find(',', at);
        if (end == std::string::npos) end = list.size();
        const std::string kv = list.substr(at, end - at);
        at = end + 1;
        const size_t eq = kv.find('=');
        if (eq == std::string::npos || eq == 0) {
            err = "--exp needs NAME=VALUE";
            return false;
        }
        diagnostics().exp[kv.substr(0, eq)] = std::atof(kv.c_str() + eq + 1);
    }
    return true;
}

// The value of experiment gate `name` (--exp name=V), or `def` when it was not given.
inline double exp_flag(const char* name, double def = 0.0) {
    const auto& m = diagnostics().exp;
    const auto it = m.find(name);
    return it == m.end() ? def : it->second;
}

}  // namespace basalt::core
