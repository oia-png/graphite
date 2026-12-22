// src/program/route_fit_main.cpp - basalt-route-fit TAP --pack FILE: learns routers that look ahead from a route tap
// (--diag-route-tap) and writes them beside the pack (core/route_predictor.hpp; docs/design/expert-lookahead.md). CPU only.
#include "route_fit.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

namespace {

void usage() {
    std::printf(
        "basalt-route-fit TAP --pack FILE.basalt [options]: learns routers that look ahead from a route tap\n"
        "  --pack FILE      the model's pack: named in the file, which is written beside it as FILE.route-ahead\n"
        "  --out FILE       write there instead\n"
        "  --distances D    visits ahead, 1 .. D (default 2)\n"
        "  --holdout F      the last share of the prompts to keep out, for basalt-route-eval (default 0.25; 0: none)\n"
        "  --folds N        parts the other prompts are split into to choose each ridge (default 4)\n"
        "  --lambda A,B,..  the ridges to choose from, in mean row energies (default 0.03,0.1,0.3,1,3)\n"
        "  --project FILE   what the predictors read, as a product of the router's input: raw BF16 [visits][rows][router input]\n"
        "  --scores FILE    every row's best experts at each distance, by predictors that did not learn from its prompt\n"
        "  --threads N      (default: every core)\n");
}

}  // namespace

int main(int argc, char** argv) {
    constexpr const char* tag = "basalt-route-fit";
    basalt::program::RouteFitOptions o;
    o.threads = std::max(1, (int) std::thread::hardware_concurrency());
    std::string tap, pack, path, project, err;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto val = [&]() -> const char* {
            if (i + 1 >= argc) { basalt::log::error(tag, "%s needs a value", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { usage(); return 0; }
        else if (a == "--pack") pack = val();
        else if (a == "--out") path = val();
        else if (a == "--distances") o.distances = std::atoi(val());
        else if (a == "--holdout") o.holdout = std::atof(val());
        else if (a == "--folds") o.folds = std::atoi(val());
        else if (a == "--threads") o.threads = std::max(1, std::atoi(val()));
        else if (a == "--project") project = val();
        else if (a == "--scores") o.scores = val();
        else if (a == "--lambda") {
            o.lambdas.clear();
            for (const char* p = val(); *p != 0;) {
                char* end = nullptr;
                const double x = std::strtod(p, &end);
                if (end == p || !(x > 0)) { basalt::log::error(tag, "--lambda takes positive numbers"); return 2; }
                o.lambdas.push_back(x);
                p = *end == ',' ? end + 1 : end;
            }
        }
        else if (!a.empty() && a[0] == '-') { basalt::log::error(tag, "unknown option %s", a.c_str()); return 2; }
        else tap = a;
    }
    if (tap.empty() || (pack.empty() && path.empty())) { usage(); return 2; }
    uint64_t pack_bytes = 0;
    if (!pack.empty() && !basalt::platform::file_size(pack, pack_bytes)) {
        basalt::log::error(tag, "cannot read %s", pack.c_str());
        return 1;
    }
    if (path.empty()) path = std::filesystem::path(pack).replace_extension(".route-ahead").string();
    if (!project.empty()) {
        basalt::core::RouteTapReader rd;
        if (!rd.open(tap, err)) { basalt::log::error(tag, "%s", err.c_str()); return 1; }
        const size_t row = (size_t) rd.header().visits * rd.header().n_in;
        uint64_t bytes = 0;
        std::FILE* f = basalt::platform::file_size(project, bytes) ? std::fopen(project.c_str(), "rb") : nullptr;
        std::vector<uint16_t> raw(bytes / 2);
        const bool ok = f != nullptr && bytes > 0 && bytes % (row * 2) == 0 && std::fread(raw.data(), 2, raw.size(), f) == raw.size();
        if (f != nullptr) std::fclose(f);
        if (!ok) { basalt::log::error(tag, "%s is not BF16 [visits][rows][router input]", project.c_str()); return 1; }
        o.proj_rows = (int) (raw.size() / row);
        o.project.resize(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) o.project[i] = basalt::kernels::f32_from_bf16(raw[i]);
    }

    std::printf("chosen experts off the card found in the predicted top k, on prompts left out of each fit\n"
                "  distance  visit  ridge    unchanged  learned   experts\n");
    std::vector<double> learned((size_t) std::max(1, o.distances)), same(learned), all(learned);
    o.report = [&](int d, int v, const basalt::core::PredictorVisit& p, double unchanged, int64_t n) {
        std::printf("  %8d  %5d  %5.2f    %6.1f%%    %6.1f%%  %8lld\n", d, v, p.lambda, 100 * unchanged, 100.0 * p.recall, (long long) n);
        std::fflush(stdout);
        learned[(size_t) d - 1] += p.recall * (double) n;
        same[(size_t) d - 1] += unchanged * (double) n;
        all[(size_t) d - 1] += (double) n;
    };
    basalt::core::RoutePredictors out;
    if (!basalt::program::fit_route_predictors(tap, o, out, err)) { basalt::log::error(tag, "%s", err.c_str()); return 1; }
    std::snprintf(out.h.pack, sizeof out.h.pack, "%s", std::filesystem::path(pack).filename().string().c_str());
    out.h.pack_bytes = pack_bytes;
    for (int d = 1; d <= o.distances; ++d)
        if (all[(size_t) d - 1] > 0)
            std::printf("  distance %d, every visit: unchanged %.1f%%, learned %.1f%%\n", d, 100 * same[(size_t) d - 1] / all[(size_t) d - 1],
                        100 * learned[(size_t) d - 1] / all[(size_t) d - 1]);
    if (!out.save(path, err)) { basalt::log::error(tag, "%s", err.c_str()); return 1; }
    std::printf("%s: %llu rows learned from, the tap's rows from %llu on held out\n", path.c_str(),
                (unsigned long long) out.h.fit_rows, (unsigned long long) out.h.holdout_row);
    return 0;
}
