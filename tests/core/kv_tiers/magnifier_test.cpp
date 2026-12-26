// The magnifier of the K/V tiers (magnifier.hpp): heat is the share of probe rows that voted for a block, decayed from
// probe to probe; the hottest blocks of a range come first, equal heat the newer; a held block keeps its place against
// a newcomer within the hold margin and loses to a clearly hotter one; votes count a block once a row, skip identity
// selections and count only the range; the probe schedule chooses the zone and the own archive when they are due. A heat
// planned beside the one in use leaves that alone and is add()'s, bit for bit.
#include "basalt/core/kv_tiers/magnifier.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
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

void planned_heat() {
    std::mt19937 rng(11);
    Magnifier m, twin;
    m.init(200, 0.7f, 0.1f);
    twin.init(200, 0.7f, 0.1f);
    m.reserve_plan();
    std::vector<int32_t> tally(200), touched;
    for (int step = 0; step < 300; ++step) {
        std::vector<int32_t> votes(200, 0);
        tally.assign(200, 0);
        touched.clear();
        for (int i = (int) (rng() % 40); i > 0; --i) {
            const int32_t b = (int32_t) (rng() % 200);
            if (tally[(size_t) b] == 0) touched.push_back(b);
            votes[(size_t) b] = tally[(size_t) b] += 1 + (int32_t) (rng() % 9);
        }
        const int64_t rows = (int64_t) (rng() % 17);   // none, now and then: the votes count for nothing
        const std::vector<float> before = m.heat();
        m.plan(touched, tally, rows);
        CHECK(m.heat() == before);
        twin.add(votes, rows);
        CHECK(m.planned() == twin.heat());
        if (rng() % 4 == 0) {   // forgotten: the next plan starts from the heat in use
            twin = m;
            continue;
        }
        m.take_planned();
        CHECK(m.heat() == twin.heat());
    }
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

void zone_swaps() {
    // an empty zone is filled whole whatever a probe may replace, the hottest first
    std::vector<float> heat = {.1f, .9f, .3f, .8f, .2f, .7f, .6f, .5f};
    const std::vector<int32_t> order = {1, 3, 5, 6};
    ZoneSwap s = zone_swap(order, {-1, -1, -1, -1}, heat, 1);
    CHECK((s.incoming == order) && (s.slots == std::vector<int32_t>{0, 1, 2, 3}));
    // a full one keeps what is still wanted and gives up its coldest, no more than it may
    s = zone_swap(order, {0, 3, 2, 4}, heat, 2);
    CHECK((s.incoming == std::vector<int32_t>{1, 5}) && (s.slots == std::vector<int32_t>{0, 3, 2}));
    // half empty: the empty slots, then as many more as it may
    s = zone_swap(order, {2, -1, 0, -1}, heat, 1);
    CHECK((s.incoming == std::vector<int32_t>{1, 3, 5}) && (s.slots == std::vector<int32_t>{1, 3, 2, 0}));
    s = zone_swap(order, {1, 3, 5, 6}, heat, 4);
    CHECK(s.incoming.empty() && s.slots.empty());
    s = zone_swap({7}, {-1, -1}, heat, 0);   // fewer wanted than slots
    CHECK((s.incoming == std::vector<int32_t>{7}) && s.slots.size() == 2);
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
    // a new turn's question after an answer chooses, its wrap-up does not; so does one after a rewind, of any length from
    // kZoneTurn on, and the parts of one read are one turn
    CHECK(t.at(620, 640, 620, 20, 2, true, false).zone);
    CHECK(!t.at(640, 645, 640, 5, 2, true, false).zone);
    CHECK(!t.at(900, 908, 900, 8, 2, true, false).zone);
    CHECK(t.at(500, 530, 500, 30, 2, true, false).zone);
    CHECK(!t.at(500, 530, 510, 20, 2, true, false).zone);
    CHECK(t.at(500, 540, 500, 40, 2, true, false).zone);   // another question on top of the same past
    CHECK(!t.at(700, 717, 700, 17, 2, true, false, ReadOf::Reply).zone);   // its thinking closed: the reply goes on
    CHECK(t.at(800, 830, 800, 30, 2, true, false).zone);
    CHECK(!t.at(900, 910, 900, 10, 2, true, false).zone);   // a turn read in parts: the first is short, the next one chooses
    CHECK(t.at(910, 940, 910, 30, 2, true, false).zone);
    CHECK(!t.at(0, 12, 0, 12, 2, true, false).zone);   // a few tokens after a rewind keep it
    CHECK(t.at(12, 40, 12, 28, 2, true, false).zone);    // but the turn's next part chooses
    CHECK(!t.at(40, 80, 40, 40, 2, true, false).zone);
    CHECK(t.at(0, 100, 0, 100, 2, true, false).zone);   // a longer one chooses again
    CHECK(!t.at(0, 120, 0, 120, 2, false, false).own);
    CHECK(t.at(0, 120, 0, 120, 3, true, false).zone);
    // the question behind the text read before it chooses at any length, the reply's header behind it does not, nor does a
    // part that is not said to be the question
    ProbeSchedule q;
    CHECK(q.at(0, 20000, 0, 20000, 1, true, false).zone);
    CHECK(q.at(20000, 20009, 20000, 9, 1, true, false, ReadOf::Question).zone);
    CHECK(!q.at(20009, 20014, 20009, 5, 1, true, false).zone);
    CHECK(q.at(30000, 30200, 30000, 200, 1, true, false).zone);   // the next turn: the last answer, then the question
    CHECK(q.at(30200, 30240, 30200, 40, 1, true, false, ReadOf::Question).zone);
    CHECK(!q.at(30240, 30245, 30240, 5, 1, true, false).zone);
    CHECK(!q.at(30245, 30285, 30245, 40, 1, true, false).zone);
    // another one in its place, shorter than a turn that chooses; a long one chooses with its first rows and its last
    CHECK(q.at(30200, 30206, 30200, 6, 1, true, false, ReadOf::Question).zone);
    CHECK(q.at(31000, 41000, 31000, 4000, 1, true, false, ReadOf::Question).zone);
    CHECK(!q.at(31000, 41000, 35000, 4000, 1, true, false, ReadOf::Question).zone);
    CHECK(q.at(31000, 41000, 39000, 2000, 1, true, false, ReadOf::Question).zone);
}
}  // namespace

int main() {
    heat_and_decay();
    hottest_and_ties();
    held_margin();
    planned_heat();
    votes();
    row_best();
    zone_swaps();
    schedule();
    if (failures == 0) std::printf("magnifier_test: ok\n");
    return failures == 0 ? 0 : 1;
}
