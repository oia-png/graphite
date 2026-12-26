// When the magnifier follows an answer (follow_choice.hpp, FollowRule): the first choice half the distance into an answer,
// then one every N positions, each landed a boundary later or at once with no lag; a window tried again changes nothing; a
// rewind, a gap, a prompt's tokens or a batch window drop the choice under way; the first window after a short read asks and
// lands at once; the asked rows are always the answer's own and no window writes over them. Then long random runs of windows
// against those rules.
#include "basalt/core/kv_tiers/follow_choice.hpp"

#include <algorithm>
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

using Step = FollowRule::Step;

bool nothing(const Step& s) { return !s.drop && !s.land && s.rows == 0 && !s.land_now; }

void one_answer() {
    FollowRule r;
    r.init(8, 1);
    r.restart(1000);   // a prompt read up to 1000
    CHECK(nothing(r.window(1000, 1003, true, false, false, true)));   // no row of the answer yet
    Step s = r.window(1003, 1006, true, false, false, true);
    CHECK(nothing(s));   // three positions: half the distance is four
    s = r.window(1005, 1009, true, false, false, true);
    CHECK(s.rows == 5 && !s.land && !s.land_now && !s.drop);
    CHECK(nothing(r.window(1005, 1009, true, false, true, true)));   // the same window tried again: still under way
    s = r.window(1009, 1013, true, false, true, true);
    CHECK(s.land && s.rows == 0 && !s.drop);
    s = r.window(1013, 1017, true, false, false, true);
    CHECK(s.rows == 13 && !s.land);
    s = r.window(1021, 1025, true, false, true, true);   // a gap: no window of this answer wrote it
    CHECK(s.drop && !s.land && s.rows == 0);
    for (int64_t p = 1025; p < 1100; p += 4) s = r.window(p, p + 4, true, false, false, true);
    CHECK(s.rows == 0 || s.rows == FollowRule::kRows);   // never more than kRows
}

void no_lag() {
    FollowRule r;
    r.init(8, 0);
    r.restart(0);
    CHECK(nothing(r.window(0, 4, true, false, false, true)));
    const Step s = r.window(4, 8, true, false, false, true);
    CHECK(s.rows == 4 && s.land_now && !s.land);
    CHECK(nothing(r.window(8, 12, true, false, false, true)));   // eight positions after the last one, not four
    const Step t = r.window(12, 16, true, false, false, true);
    CHECK(t.rows == 12 && t.land_now);
}

void reads_and_batches() {
    FollowRule r;
    r.init(8, 1);
    r.restart(100);
    Step s = r.window(100, 105, true, false, false, true);
    s = r.window(105, 110, true, false, false, true);
    CHECK(s.rows == 5);
    s = r.window(110, 126, true, true, true, true);   // the next question, folded into windows
    CHECK(s.drop && !s.land && s.rows == 0);
    s = r.window(126, 130, true, true, false, true);
    CHECK(nothing(s));
    s = r.window(130, 134, true, false, false, true);   // its answer: chosen from the question's last rows, at once
    CHECK(s.rows == FollowRule::kRows && s.land_now && !s.drop);
    s = r.window(134, 138, true, false, false, true);
    CHECK(nothing(s));
    s = r.window(138, 142, true, false, false, true);
    CHECK(s.rows > 0 && !s.land_now);
    s = r.window(142, 146, false, false, true, true);   // a batch window keeps no rows
    CHECK(s.drop && s.rows == 0);
    s = r.window(146, 150, true, false, false, true);
    CHECK(nothing(s));   // the rows begin again behind it
    s = r.window(150, 154, true, false, false, true);
    CHECK(nothing(s));
    s = r.window(154, 158, true, false, false, true);
    CHECK(s.rows == 8);   // [146, 154), none of the batch window's
}

void rewinds() {
    FollowRule r;
    r.init(8, 1);
    r.restart(0);
    r.window(0, 6, true, false, false, true);
    Step s = r.window(6, 12, true, false, false, true);
    CHECK(s.rows == 6);
    s = r.window(3, 9, true, false, true, true);   // back before the last window
    CHECK(s.drop && s.rows == 0 && !s.land);
    s = r.window(9, 15, true, false, false, true);
    CHECK(s.rows == 6);   // [3, 9)
    s = r.window(10, 16, true, false, true, true);   // refused drafts: one of six rows stayed, the choice lands
    CHECK(s.land && !s.drop);
}

// a choice under way lands before a window that could write over its rows, however long the lag
void rows_stay() {
    FollowRule r;
    r.init(4, 40);
    r.restart(0);
    r.window(0, 16, true, false, false, true);
    Step s = r.window(16, 32, true, false, false, true);
    CHECK(s.rows == 16);
    s = r.window(32, 48, true, false, true, true);
    CHECK(nothing(s));
    s = r.window(48, 64, true, false, true, true);
    CHECK(nothing(s));   // [0, 64): every row still there
    s = r.window(50, 66, true, false, true, true);
    CHECK(s.land);
    // and a window too long for the ring asks for nothing
    r.restart(0);
    r.window(0, 16, true, false, false, true);
    CHECK(nothing(r.window(16, 16 + FollowRule::kKept - 15, true, false, false, true)));
}

struct Event {
    int64_t at = 0;
    Step step;
};

// a random conversation: accepted counts, windows tried again, rewinds, gaps, prompt chunks, short reads, batch windows
std::vector<Event> run(uint32_t seed, int64_t every, int64_t lag, bool check) {
    std::mt19937 rng(seed);
    FollowRule r;
    r.init(every, lag);
    std::vector<Event> out;
    int64_t pos = 0, from = 0;   // the end of what was accepted; the first row that may choose
    int64_t asked = -1, asked_rows = 0;
    bool busy = false, was_reading = false, first_after_read = false;
    const auto window = [&](int64_t lo, int64_t hi, bool keeps, bool reading, bool archive) {
        const Step s = r.window(lo, hi, keeps, reading, busy, archive);
        out.push_back({lo, s});
        if (!check) {
            busy = (busy && !s.drop && !s.land) || (s.rows > 0 && !s.land_now);
            return;
        }
        CHECK(!(s.drop && !busy) && !(s.land && !busy) && !(s.drop && s.land));
        const bool still = busy && !s.drop && !s.land;
        if (still) {
            CHECK(s.rows == 0 && !s.land_now);
            // nobody writes over the asked rows while they may still be copied
            CHECK(hi - (asked - asked_rows) <= FollowRule::kKept);
        }
        if (s.land) CHECK(keeps && !reading);
        if (s.rows > 0) {
            CHECK(keeps && !reading && archive);
            CHECK(s.rows <= FollowRule::kRows && lo - s.rows >= from && s.rows + hi - lo <= FollowRule::kKept);
            CHECK(s.land_now == (first_after_read || lag == 0));
            asked = lo;
            asked_rows = s.rows;
        } else {
            CHECK(!s.land_now);
        }
        busy = still || (s.rows > 0 && !s.land_now);
    };
    for (int step = 0; step < 4000; ++step) {
        const uint32_t dice = rng() % 100;
        if (dice < 2) {   // a prompt chunk: the tiers drop the choice and start the rule again behind it
            pos += 512;
            busy = false;
            r.restart(pos);
            from = pos;
            was_reading = false;
            continue;
        }
        if (dice < 4 && pos > 200) {   // a rewind
            pos -= 20 + (int64_t) (rng() % 100);
            window(pos, pos + 4, true, false, true);
            from = pos;
            was_reading = false;
            pos += 1 + (int64_t) (rng() % 4);
            continue;
        }
        const bool batch = dice < 6, reading = dice >= 6 && dice < 12, archive = dice != 50;
        const int64_t T = 1 + (int64_t) (rng() % 8);
        first_after_read = was_reading && !batch && !reading;
        if (reading && !was_reading) from = pos;
        window(pos, pos + T, !batch, reading, archive);
        if (batch) from = pos + T;
        if (dice % 7 == 0) window(pos, pos + T, !batch, reading, archive);   // tried again
        if (!batch) was_reading = reading;
        else was_reading = false;
        pos += batch || reading ? T : 1 + (int64_t) (rng() % (uint32_t) T);
    }
    return out;
}

void random_runs() {
    for (uint32_t seed = 1; seed <= 20; ++seed)
        for (int64_t every : {4, 8, 32})
            for (int64_t lag : {0, 1, 5, 200}) {
                const std::vector<Event> a = run(seed, every, lag, true), b = run(seed, every, lag, false);
                CHECK(a.size() == b.size());
                bool same = true;
                int64_t asks = 0;
                for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
                    same = same && a[i].at == b[i].at && a[i].step.rows == b[i].step.rows &&
                           a[i].step.land == b[i].step.land && a[i].step.drop == b[i].step.drop;
                    asks += a[i].step.rows > 0;
                }
                CHECK(same && asks > 20);
            }
}
}  // namespace

int main() {
    one_answer();
    no_lag();
    reads_and_batches();
    rewinds();
    rows_stay();
    random_runs();
    if (failures == 0) std::printf("follow_rule_test: ok\n");
    return failures == 0 ? 0 : 1;
}
