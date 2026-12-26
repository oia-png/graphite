// What an answer's rows choose (follow_choice.hpp, Chooser) against the pieces a prompt's choice is made of: count_votes and
// add_row_best, Magnifier::add, Magnifier::hottest and BlockRing::coldest. The same heat bit for bit, the same blocks
// brought back, the same pages taken, over random selections, heats, rings, zones and room; with fewer warm blocks than
// places, equal heat, denormal heat, an archive smaller than the magnifier, no free page, no block to take a page from, and
// a limit on what comes back. Asking changes neither the heat in use nor the ring.
#include "basalt/core/kv_tiers/follow_choice.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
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

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

struct Case {
    int64_t blocks = 0, zone = 0, archived = 0, keep = 0, fresh = 0, page = 4;
    int64_t rows = 0, cap = 0, best_cells = 0;
    std::vector<int32_t> ids, width, n_kv, best;
    BlockRing ring;
    Magnifier heat;
};

// what the prompt's pieces choose
Choice reference(const Case& c, Magnifier& heat) {
    Choice out;
    std::vector<int32_t> votes;
    const int64_t A = std::min(c.archived, c.blocks);
    const VoteCount n = count_votes(c.ids.data(), c.rows, c.cap, c.width.data(), c.n_kv.data(), c.page, c.zone, A, votes);
    if (c.best_cells > 0) out.firsts = add_row_best(c.best.data(), c.rows, c.best_cells, c.page, c.zone, A, votes);
    heat.add(votes, n.probed);
    out.probed = n.probed;
    out.picks = n.picks;
    out.named = n.wanted;
    std::vector<int32_t> want = heat.hottest(c.zone, A, std::min<int64_t>(std::max<int64_t>(0, A - c.zone), c.keep));
    std::vector<uint8_t> held((size_t) c.blocks, 0);
    std::vector<int32_t> miss;   // the hottest first, as hottest() gives them
    for (int32_t b : want) {
        held[(size_t) b] = 1;
        if (!c.ring.resident(b)) miss.push_back(b);
    }
    const int64_t free = c.ring.free_pages(), short_of = std::max<int64_t>((int64_t) miss.size() - free, 0);
    std::vector<int32_t> cold = c.ring.coldest(std::max<int64_t>(1, c.zone), A, &heat.heat(), &held, short_of);
    const int64_t n_in = std::min({(int64_t) miss.size(), free + (int64_t) cold.size(), c.fresh});
    out.left = (int64_t) miss.size() - n_in;
    miss.resize((size_t) n_in);
    cold.resize((size_t) std::min<int64_t>((int64_t) cold.size(), std::max<int64_t>(n_in - free, 0)));
    std::sort(miss.begin(), miss.end());
    out.in = miss;
    out.out = cold;
    return out;
}

void compare(Case& c, Chooser& chooser, int steps, std::mt19937& rng, const char* what) {
    Magnifier other = c.heat;
    c.heat.reserve_plan();
    for (int step = 0; step < steps; ++step) {
        ChoiceIn in;
        in.ids = c.ids.data();
        in.rows = c.rows;
        in.stride = c.cap;
        in.width = c.width.data();
        in.n_kv = c.n_kv.data();
        in.best = c.best_cells > 0 ? c.best.data() : nullptr;
        in.best_cells = c.best_cells;
        in.page = c.page;
        in.zone = c.zone;
        in.archived = c.archived;
        in.keep = c.keep;
        in.fresh = c.fresh;
        in.ring = &c.ring;
        const std::vector<float> before = c.heat.heat();
        Choice got;
        chooser.choose(c.heat, in, got);
        CHECK(same_bits(before, c.heat.heat()));
        const Choice want = reference(c, other);
        const bool same = got.in == want.in && got.out == want.out && got.probed == want.probed && got.picks == want.picks &&
                          got.named == want.named && got.firsts == want.firsts && got.left == want.left;
        if (!same)
            std::fprintf(stderr, "%s, step %d: %zu in (%zu), %zu out (%zu), probed %lld (%lld), picks %lld (%lld), named %lld "
                         "(%lld), firsts %lld (%lld), left %lld (%lld)\n", what, step, got.in.size(), want.in.size(),
                         got.out.size(), want.out.size(), (long long) got.probed, (long long) want.probed,
                         (long long) got.picks, (long long) want.picks, (long long) got.named, (long long) want.named,
                         (long long) got.firsts, (long long) want.firsts, (long long) got.left, (long long) want.left);
        CHECK(same);
        CHECK(same_bits(c.heat.planned(), other.heat()));
        CHECK(std::is_sorted(got.in.begin(), got.in.end()));
        // the landing: free pages first, then the victims' in turn
        c.heat.take_planned();
        size_t given = 0;
        for (int32_t b : got.in) {
            CHECK(!c.ring.resident(b));
            if (c.ring.free_pages() > 0) c.ring.take(b);
            else c.ring.hand_over(got.out[given++], b);
        }
        CHECK(given == got.out.size() && c.ring.consistent());
        // another set of rows: the same selection with some of its blocks moved
        for (int32_t& id : c.ids)
            if (rng() % 8 == 0) id = (int32_t) (rng() % (uint32_t) (c.blocks * c.page));
        for (int64_t r = 0; r < c.rows; ++r)
            std::sort(c.ids.begin() + (size_t) (r * c.cap), c.ids.begin() + (size_t) ((r + 1) * c.cap));
    }
}

Case random_case(std::mt19937& rng) {
    Case c;
    c.page = rng() % 4 == 0 ? 1 : 4;
    c.blocks = 64 + (int64_t) (rng() % 4000);
    c.archived = (int64_t) (rng() % (uint32_t) (c.blocks + 1));
    c.zone = rng() % 3 == 0 ? (int64_t) (rng() % (uint32_t) (c.archived + 1)) : 0;
    c.keep = 1 + (int64_t) (rng() % 600);
    c.fresh = rng() % 3 == 0 ? 1 + (int64_t) (rng() % 64) : 4096;
    c.rows = 1 + (int64_t) (rng() % 16);
    c.cap = 8 + (int64_t) (rng() % 200);
    c.best_cells = rng() % 3 == 0 ? 0 : c.page * (1 + (int64_t) (rng() % 4));
    const uint32_t cells = (uint32_t) (c.blocks * c.page), hot = 1 + rng() % cells;   // many rows look at one region
    c.ids.resize((size_t) (c.rows * c.cap));
    c.best.resize((size_t) (c.rows * c.best_cells));
    for (int64_t r = 0; r < c.rows; ++r) {
        for (int64_t j = 0; j < c.cap; ++j)
            c.ids[(size_t) (r * c.cap + j)] = (int32_t) (rng() % (rng() % 2 ? hot : cells));
        std::sort(c.ids.begin() + (size_t) (r * c.cap), c.ids.begin() + (size_t) ((r + 1) * c.cap));
        for (int64_t j = 0; j < c.best_cells; j += c.page) {   // whole blocks
            const int32_t b = (int32_t) (rng() % (uint32_t) c.blocks);
            for (int64_t k = 0; k < c.page; ++k) c.best[(size_t) (r * c.best_cells + j + k)] = (int32_t) (b * c.page + k);
        }
        c.width.push_back((int32_t) (rng() % 6 == 0 ? 1 + rng() % (uint32_t) c.cap : c.cap));
        c.n_kv.push_back(rng() % 8 == 0 ? c.width.back() : (int32_t) cells);   // now and then an identity selection
    }
    const int64_t pages = 1 + (int64_t) (rng() % (uint32_t) (c.blocks + 100));
    c.ring.init(c.blocks, pages, rng() % 4 == 0 ? pages / 8 : 0);
    // the exact window holds its pages; of the archive some blocks do
    for (int64_t b = 0; b < c.archived; ++b)
        if (rng() % 3 == 0) c.ring.give_up(b);
    for (int64_t b = c.archived; b < c.blocks && c.ring.free_pages() > 0; ++b)
        if (!c.ring.resident(b) && rng() % 2 == 0) c.ring.take(b);
    c.heat.init(c.blocks, 0.5f, 0.0f);
    const int warm = (int) (rng() % 4);
    for (int k = 0; k < warm; ++k) {
        std::vector<int32_t> v((size_t) c.blocks, 0);
        for (int64_t i = 0; i < c.blocks / 4; ++i) v[(size_t) (rng() % (uint32_t) c.blocks)] = (int32_t) (rng() % 5);
        c.heat.add(v, 4);
    }
    if (rng() % 4 == 0)
        for (int k = 0; k < 148; ++k) c.heat.add({}, 0);   // heats so small that they are denormal, or gone
    return c;
}

void random_cases() {
    Chooser chooser;   // one for all of them: its memory is used again
    int64_t back = 0, taken = 0, cut = 0;
    for (uint32_t seed = 1; seed <= 1500; ++seed) {
        std::mt19937 rng(seed);
        Case c = random_case(rng);
        chooser.init(c.blocks);
        Choice o;
        Magnifier probe = c.heat;
        const Choice w = reference(c, probe);
        back += !w.in.empty();
        taken += !w.out.empty();
        cut += w.left > 0;
        compare(c, chooser, 4, rng, ("case " + std::to_string(seed)).c_str());
        if (failures > 0) return;
    }
    CHECK(back > 500 && taken > 200 && cut > 100);   // the cases do say something
}

// the corners by hand: nothing archived, an empty choice, equal heat
void corners() {
    Chooser chooser;
    chooser.init(100);
    std::mt19937 rng(3);
    Case c;
    c.blocks = 100;
    c.keep = 10;
    c.fresh = 100;
    c.rows = 2;
    c.cap = 4;
    c.ids = {40, 41, 80, 81, 40, 41, 80, 81};
    c.width = {4, 4};
    c.n_kv = {400, 400};
    c.ring.init(100, 20);
    c.heat.init(100, 0.5f, 0.0f);
    compare(c, chooser, 2, rng, "nothing archived");
    c.archived = 5;   // fewer blocks than the magnifier holds, the picks outside
    compare(c, chooser, 2, rng, "a small archive");
    c.archived = 90;
    c.width = {4, 4};
    c.n_kv = {4, 4};   // two identity selections: nothing is probed, the coldest keep their order
    compare(c, chooser, 3, rng, "identity rows");
    c.keep = 0;
    c.n_kv = {400, 400};
    compare(c, chooser, 2, rng, "no magnifier");
    c.keep = 200;   // it could hold more than there is
    compare(c, chooser, 2, rng, "more places than blocks");
}
}  // namespace

int main() {
    corners();
    random_cases();
    if (failures == 0) std::printf("chooser_test: ok\n");
    return failures == 0 ? 0 : 1;
}
