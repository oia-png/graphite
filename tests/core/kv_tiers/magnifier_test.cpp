// The magnifier of the K/V tiers (magnifier.hpp): heat is the share of probe rows that voted for a block, decayed from
// probe to probe; the hottest blocks of a range come first, equal heat the newer; a held block keeps its place against
// a newcomer within the hold margin and loses to a clearly hotter one; votes count a block once a row, skip identity
// selections and count only the range; the probe schedule chooses the zone and the own archive when they are due.
#include "basalt/core/kv_tiers/magnifier.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace basalt::core::kv_tiers;

namespace {
int failures = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++failures;                                                       \
        }                                                                     \
    } while (0)

bool near(float a, float b) { return std::fabs(a - b) < 1e-6f; }

void heat_and_decay() {
    Magnifier m;
    m.init(10, 0.5f, 0.0f);
    std::vector<int32_t> v(10, 0);
    v[3] = 4;
    v[7] = 2;
    m.add(v, 4);
    CHECK(near(m.heat()[3], 1.0f) && near(m.heat()[7], 0.5f) && near(m.heat()[0], 0.0f));
    std::vector<int32_t> w(10, 0);
    w[7] = 4;
    m.add(w, 4);
    CHECK(near(m.heat()[3], 0.5f) && near(m.heat()[7], 1.25f));
    m.add({}, 0);   // a probe that chose nothing: decay only
    CHECK(near(m.heat()[3], 0.25f));
    m.clear();
    CHECK(near(m.heat()[7], 0.0f));
}

void hottest_and_ties() {
    Magnifier m;
    m.init(8, 0.5f, 0.0f);
    std::vector<int32_t> v(8, 0);
    v[2] = 2;
    v[5] = 2;
    v[6] = 1;
    m.add(v, 2);
    const std::vector<int32_t> top = m.hottest(1, 8, 3);
    CHECK(top.size() == 3 && top[0] == 5 && top[1] == 2 && top[2] == 6);   // equal heat: the newer first
    const std::vector<int32_t> all = m.hottest(0, 4, 10);
    CHECK(all.size() == 4 && all[0] == 2 && all[1] == 3 && all[3] == 0);   // a range, then the newer among the cold
    CHECK(m.hottest(0, 8, 0).empty());
}

void held_margin() {
    Magnifier m;
    m.init(4, 1.0f, 0.25f);
    std::vector<int32_t> v(4, 0);
    v[0] = 10;   // held, heat 1.0
    v[1] = 12;   // newcomer, heat 1.2: within 25%
    m.add(v, 10);
    const std::vector<uint8_t> held = {1, 0, 0, 0};
    CHECK(m.hottest(0, 4, 1, &held)[0] == 0);   // the held block keeps its place
    CHECK(m.hottest(0, 4, 1)[0] == 1);          // without the hold the newcomer wins
    std::vector<int32_t> w(4, 0);
    w[1] = 5;   // the newcomer at 1.7 against 1.0 * 1.25
    m.add(w, 10);
    CHECK(m.hottest(0, 4, 1, &held)[0] == 1);
}

void votes() {
    // three rows of a selection of 4 cells, blocks of 4 cells: row 0 names blocks 1 and 5, row 1 is the identity,
    // row 2 names block 5 twice in a run and block 9 (out of the range)
    const int32_t ids[12] = {4, 5, 20, 21, 0, 1, 2, 3, 20, 22, 23, 36};
    const int32_t width[3] = {4, 4, 4}, n_kv[3] = {40, 4, 40};
    std::vector<int32_t> v;
    const VoteCount c = count_votes(ids, 3, 4, width, n_kv, 4, 1, 8, v);
    CHECK(c.probed == 2 && c.picks == 4 && c.wanted == 3);
    CHECK(v.size() == 8 && v[1] == 1 && v[5] == 2 && v[0] == 0);
}

// one row alone wants block 6, three rows share blocks 2 and 3: with two places the common vote drops 6, a row's best
// keeps it
void row_best() {
    const int32_t ids[16] = {8, 9, 12, 13, 8, 9, 12, 13, 8, 9, 12, 13, 12, 13, 24, 25};
    const int32_t width[4] = {4, 4, 4, 4}, n_kv[4] = {40, 40, 40, 40};
    std::vector<int32_t> v;
    const VoteCount c = count_votes(ids, 4, 4, width, n_kv, 4, 1, 8, v);
    CHECK(c.probed == 4 && v[2] == 3 && v[3] == 4 && v[6] == 1);
    Magnifier common;
    common.init(8, 0.5f, 0.0f);
    common.add(v, c.probed);
    const std::vector<int32_t> a = common.hottest(1, 8, 2);
    CHECK(a[0] == 3 && a[1] == 2);
    const int32_t best[8] = {12, 13, 12, 13, 12, 13, 24, 25};   // a block a row
    CHECK(add_row_best(best, 4, 2, 4, 1, 8, v) == 2);
    CHECK(v[3] == 8 && v[6] == 5 && v[2] == 3);
    Magnifier own;
    own.init(8, 0.5f, 0.0f);
    own.add(v, c.probed);
    const std::vector<int32_t> b = own.hottest(1, 8, 2);
    CHECK(b[0] == 3 && b[1] == 6);
    CHECK(add_row_best(best, 4, 2, 4, 1, 4, v) == 1);   // out of the range: block 6 is left alone
}

void schedule() {
    ProbeSchedule s;
    // a long read: the zone at the first chunk, then every kZoneEvery tokens and at the last chunk; the own archive at
    // the first chunk, every kOwnEvery tokens and at the last
    const int64_t end = 40000, C = 2048;
    int zones = 0, owns = 0;
    for (int64_t p0 = 0; p0 < end; p0 += C) {
        const int64_t T = std::min(C, end - p0);
        const ProbeSchedule::Due d = s.at(0, end, p0, T, 1, true, true);
        zones += d.zone;
        owns += d.own;
        if (p0 == 0) CHECK(d.zone && d.own);
        if (p0 + T >= end) CHECK(d.zone && d.own);
    }
    CHECK(zones == 4);   // 2048, 18432, 34816 and the end
    CHECK(owns == 6);    // 2048, 10240, 18432, 26624, 34816 and the end
    // a new conversation's first read chooses the zone at any length, after a reused prefix too; its later short reads
    // (the reply's header, the wrap-up) keep it; the first longer read chooses again (a short opener, then the
    // question), later ones only when due; without an own archive nothing of it is chosen
    ProbeSchedule t;
    CHECK(t.at(100, 120, 100, 20, 2, true, false).zone);
    CHECK(!t.at(120, 125, 120, 5, 2, true, false).zone);
    CHECK(!t.at(125, 140, 125, 15, 2, true, false).zone);
    CHECK(t.at(140, 300, 140, 160, 2, true, false).zone);
    CHECK(!t.at(300, 310, 300, 10, 2, true, false).zone);
    CHECK(!t.at(310, 500, 310, 190, 2, true, false).zone);
    CHECK(!t.at(0, 40, 0, 40, 2, true, false).zone);   // a short read after a rewind keeps it
    CHECK(t.at(0, 100, 0, 100, 2, true, false).zone);   // a longer one chooses again
    CHECK(!t.at(0, 120, 0, 120, 2, false, false).own);
    CHECK(t.at(0, 120, 0, 120, 3, true, false).zone);
}
}  // namespace

int main() {
    heat_and_decay();
    hottest_and_ties();
    held_margin();
    votes();
    row_best();
    schedule();
    if (failures == 0) std::printf("magnifier_test: ok\n");
    return failures == 0 ? 0 : 1;
}
