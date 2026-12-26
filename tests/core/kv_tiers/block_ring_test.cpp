// The slot bookkeeping of the K/V tiers (block_ring.hpp): a fresh ring holds the first blocks on their own pages and
// hands out the rest in order, the lowest free page first (a follow-up turn stays on backed pages), give_up/take keep
// the map both ways, the dirty range covers exactly the touched blocks, a page passes from one block to another,
// the coldest blocks come by heat then age and skip the kept ones, pages popped for a failed read go back, and a long
// random run never loses or doubles a page.
#include "basalt/core/kv_tiers/block_ring.hpp"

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

void fresh_ring() {
    BlockRing r;
    r.init(20, 8);
    CHECK(r.blocks() == 20 && r.pages() == 8);
    CHECK(!r.dirty());   // init: the card's table starts as this
    for (int64_t b = 0; b < 8; ++b) CHECK(r.page_of(b) == b && r.block_on(b) == b);
    for (int64_t b = 8; b < 20; ++b) CHECK(!r.resident(b));
    CHECK(r.free_pages() == 0);
    CHECK(r.consistent());

    BlockRing big;   // more pages than blocks: the spare pages are free, the lowest taken first
    big.init(3, 6);
    CHECK(big.free_pages() == 3);
    big.give_up(1);
    CHECK(big.take(1) == 1);   // the page given back comes first
    big.give_up(2);
    big.give_up(1);
    const std::vector<int32_t> next = big.pop_free(5);
    CHECK(next.size() == 5 && next[0] == 1 && next[1] == 2 && next[2] == 3 && next[3] == 4 && next[4] == 5);
    big.put_back(next);
    CHECK(big.consistent());
}

void give_take_and_dirty() {
    BlockRing r;
    r.init(16, 6);
    r.give_up(2);
    r.give_up(4);
    r.give_up(4);   // a second time: nothing
    CHECK(r.free_pages() == 2);
    CHECK(r.dirty() && r.dirty_lo() == 2 && r.dirty_hi() == 4);
    r.mark_clean();
    CHECK(!r.dirty());
    const int32_t p = r.take(9);   // the lowest free page comes first
    CHECK(p == 2 && r.page_of(9) == 2 && r.block_on(2) == 9);
    CHECK(r.take(10) == 4);
    CHECK(r.dirty_lo() == 9 && r.dirty_hi() == 10);
    CHECK(r.missing(0, 16) == 16 - 6);
    CHECK(r.resident_in(0, 16) == 6);
    CHECK(r.resident_in(5, 5) == 0);
    CHECK(r.consistent());
    r.reset();
    CHECK(r.dirty_lo() == 0 && r.dirty_hi() == 15);
    CHECK(r.page_of(9) == -1 && r.page_of(2) == 2 && r.consistent());
}

void page_handed_over() {
    BlockRing r;
    r.init(16, 6);
    CHECK(r.hand_over(3, 11) == 3);
    CHECK(!r.resident(3) && r.page_of(11) == 3 && r.block_on(3) == 11);
    CHECK(r.dirty_lo() == 3 && r.dirty_hi() == 11);   // the entries of both
    CHECK(r.free_pages() == 0 && r.consistent());
}

void coldest_order() {
    BlockRing r;
    r.init(10, 10);
    std::vector<float> heat = {0, 5, 1, 1, 9, 0.5f};   // blocks past the end are cold (0)
    std::vector<uint8_t> keep(10, 0);
    keep[6] = 1;
    // [1, 9): resident 1..8; heat 1:5 2:1 3:1 4:9 5:0.5 6:kept 7:0 8:0
    const std::vector<int32_t> c3 = r.coldest(1, 9, &heat, &keep, 3);
    CHECK(c3.size() == 3 && c3[0] == 7 && c3[1] == 8 && c3[2] == 5);
    const std::vector<int32_t> all = r.coldest(1, 9, &heat, &keep, 100);
    CHECK(all.size() == 7 && all.back() == 4 && all[3] == 2 && all[4] == 3);   // equal heat: the older first
    r.give_up(7);
    const std::vector<int32_t> c1 = r.coldest(1, 9, nullptr, nullptr, 1);   // no heat: the oldest resident
    CHECK(c1.size() == 1 && c1[0] == 1);
    CHECK(r.coldest(1, 9, &heat, &keep, 0).empty());
}

void failed_read_gives_pages_back() {
    BlockRing r;
    r.init(12, 4);
    r.give_up(1);
    r.give_up(2);
    r.give_up(3);
    const std::vector<int32_t> got = r.pop_free(5);   // more than there are: what there is
    CHECK(got.size() == 3 && r.free_pages() == 0);
    r.put_back(got);
    CHECK(r.free_pages() == 3 && r.consistent());
    const std::vector<int32_t> again = r.pop_free(3);
    CHECK(again == got);   // the same pages in the same order
    for (size_t i = 0; i < again.size(); ++i) r.assign(8 + (int64_t) i, again[i]);
    CHECK(r.consistent() && r.resident(8) && r.resident(10) && r.dirty_hi() == 10);
}

// A follow-up turn never puts a block on a page past the cells backed for it: the ring starts on the identity, a decode
// window holds the pages of its look-ahead (blocks past the written end, past the backing), the next turn gives back
// the blocks from its start up and takes pages for its own lowest first.
void follow_up_stays_backed() {
    BlockRing r;
    r.init(4096, 1024);
    const int64_t written = 700, backed = 702, ahead_end = 956;   // blocks
    for (int64_t b = written - 10; b < ahead_end; ++b) r.give_up(b);   // a rewind into the last answer
    for (int64_t b = written - 10; b < written + 2; ++b) CHECK(r.take(b) < backed);
    CHECK(r.consistent());
}

// The last pages of a ring can be reserved: no block holds them and none is handed out.
void reserved_pages() {
    BlockRing r;
    r.init(40, 12, 4);
    CHECK(r.usable() == 8 && r.free_pages() == 0);
    for (int64_t b = 0; b < 8; ++b) CHECK(r.page_of(b) == b);
    CHECK(!r.resident(8) && r.consistent());
    for (int64_t b = 0; b < 8; ++b) r.give_up(b);
    const std::vector<int32_t> all = r.pop_free(20);
    CHECK(all.size() == 8);
    for (int32_t p : all) CHECK(p < 8);
    r.put_back(all);
    CHECK(r.consistent());
}

void random_run_keeps_every_page() {
    BlockRing r;
    r.init(500, 64);
    std::mt19937 rng(7);
    std::vector<float> heat(500);
    for (int step = 0; step < 20000; ++step) {
        const int64_t b = (int64_t) (rng() % 500);
        switch (rng() % 5) {
            case 0: r.give_up(b); break;
            case 4: {
                const int64_t to = (int64_t) (rng() % 500);
                if (!r.resident(b) || r.resident(to)) break;
                const int32_t p = r.page_of(b);
                CHECK(r.hand_over(b, to) == p && r.page_of(to) == p && r.block_on(p) == to && !r.resident(b));
                break;
            }
            case 1:
                if (!r.resident(b) && r.free_pages() > 0) r.take(b);
                break;
            case 2: {
                heat[(size_t) b] += 1.0f;
                const std::vector<int32_t> c = r.coldest(1, 500, &heat, nullptr, 2);
                for (int32_t x : c) r.give_up(x);
                break;
            }
            default: {
                std::vector<int32_t> got = r.pop_free(3);
                if (rng() % 2) {
                    r.put_back(got);
                } else {
                    for (int32_t p : got) {
                        int64_t t = (int64_t) (rng() % 500);
                        while (r.resident(t)) t = (t + 1) % 500;
                        r.assign(t, p);
                    }
                }
            }
        }
        if (step % 997 == 0) CHECK(r.consistent());
    }
    CHECK(r.consistent());
    CHECK(r.resident_in(0, 500) + r.free_pages() == 64);
}
}  // namespace

int main() {
    fresh_ring();
    give_take_and_dirty();
    page_handed_over();
    coldest_order();
    failed_read_gives_pages_back();
    follow_up_stays_backed();
    reserved_pages();
    random_run_keeps_every_page();
    if (failures) {
        std::fprintf(stderr, "block_ring_test: %d failures\n", failures);
        return 1;
    }
    std::printf("block_ring_test: ok\n");
    return 0;
}
