// tests/core/route_tap_test.cpp - the route tap (core/route_tap.hpp) writes what its reader reads back: the routers,
// every row's input, choice and residency bits, the kept marks of a window, a window that saw no keep, a second start
// that appends, and another model's tap refused in the same folder. No GPU.
#include "basalt/core/route_tap.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#ifndef BASALT_TEST_TMPDIR
#define BASALT_TEST_TMPDIR "."
#endif

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

constexpr int V = 3, N = 8, E = 12, K = 2, MT = 4;

basalt::core::RouteTap::Spec spec(const std::string& dir) {
    basalt::core::RouteTap::Spec s;
    s.dir = dir;
    s.model = "test";
    s.visits = V;
    s.n_in = N;
    s.n_expert = E;
    s.top_k = K;
    s.blob_bytes.assign(V, 1000);
    return s;
}

// the window of T rows: x value = v * 100 + t * 10 + i, ids (v + t, v + t + 1), even experts on the card
void window(basalt::core::RouteTap& tap, int T, int64_t pos0) {
    std::vector<float> x((size_t) V * MT * N);
    std::vector<int32_t> ids((size_t) V * MT * K), res((size_t) V * E);
    std::vector<int32_t> tok((size_t) T);
    for (int v = 0; v < V; ++v)
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < N; ++i) x[((size_t) v * MT + t) * N + i] = (float) (v * 100 + t * 10 + i);
            ids[((size_t) v * MT + t) * K] = v + t;
            ids[((size_t) v * MT + t) * K + 1] = v + t + 1;
        }
    for (int v = 0; v < V; ++v)
        for (int e = 0; e < E; ++e) res[(size_t) v * E + e] = e % 2 == 0 ? e : -1;
    for (int t = 0; t < T; ++t) tok[(size_t) t] = 500 + (int) pos0 + t;
    tap.window(T, tok.data(), pos0, x.data(), ids.data(), MT, res.data());
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::path(BASALT_TEST_TMPDIR) / "route_tap_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::vector<uint16_t> routers((size_t) V * E * N);
    for (size_t i = 0; i < routers.size(); ++i) routers[i] = (uint16_t) 0x3f80;   // 1.0 in BF16
    {
        basalt::core::RouteTap* tap = basalt::core::RouteTap::claim();
        check(tap != nullptr, "the first claim gets the tap");
        check(basalt::core::RouteTap::claim() == nullptr, "a second claim gets nothing");
        std::string err;
        check(tap->open(spec(dir.string()), routers.data(), nullptr, err), "the tap opens");
        window(*tap, 3, 10);
        tap->keep(2);
        window(*tap, 1, 12);   // no keep: written as not known when the next one comes
        window(*tap, 2, 13);
        tap->keep(2);
        tap->keep(1);          // a second keep finds nothing
        tap->release();
        check(tap->rows_written() == 6, "six rows written");
    }
    {   // a second start of the same model appends
        basalt::core::RouteTap* tap = basalt::core::RouteTap::claim();
        check(tap != nullptr, "the tap is free again");
        std::string err;
        check(tap->open(spec(dir.string()), routers.data(), nullptr, err), "the same model appends");
        window(*tap, 1, 15);
        tap->keep(1);
        tap->release();
        basalt::core::RouteTap::Spec other = spec(dir.string());
        other.n_expert = E + 4;
        tap = basalt::core::RouteTap::claim();
        check(!tap->open(other, routers.data(), nullptr, err), "another model's tap is refused");
        tap->release();
    }
    basalt::core::RouteTapReader rd;
    std::string err;
    check(rd.open(dir.string(), err), "the reader opens");
    check(rd.header().visits == V && rd.header().n_expert == E && rd.header().top_k == K, "the header reads back");
    check(rd.routers().size() == (size_t) V * E * N && rd.routers()[5] == 1.0f, "the routers read back as f32");
    const int kept[] = {1, 1, 0, 255, 1, 1, 1};
    const int64_t pos[] = {10, 11, 12, 12, 13, 14, 15};
    const int rows_of[] = {3, 3, 3, 1, 2, 2, 1};
    basalt::core::RouteTapReader::Row r;
    int n = 0;
    while (rd.next(r)) {
        if (n >= 7) { ++n; break; }
        const int t = r.h.row;
        check(r.h.kept == kept[n], "the kept marks");
        check(r.h.pos == pos[n] && r.h.token == 500 + (int) pos[n], "the position and token");
        check(r.h.rows == rows_of[n] && (r.h.flags & 1u) == 1u, "the window's rows and the residency flag");
        check(r.x[(size_t) 2 * N + 3] == (float) (200 + t * 10 + 3), "x of visit 2");
        check(r.ids[(size_t) 1 * K + 1] == 1 + t + 1, "the ids of visit 1");
        const uint8_t* c1 = r.card.data() + (size_t) 1 * ((E + 7) / 8);
        check(basalt::core::tap_on_card(c1, 4) && !basalt::core::tap_on_card(c1, 5), "the residency bits");
        ++n;
    }
    check(n == 7, "seven rows in all");
    std::printf(g_fail == 0 ? "route_tap_test: ok\n" : "route_tap_test: %d failures\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
