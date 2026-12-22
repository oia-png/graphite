// The MEMORY mode's packed pool bookkeeping (packed_ring.hpp) and the block table's view of it (tier_table.hpp): blocks
// take slots in turn and the oldest copy leaves when the pool is full; a rewind frees the slots of the blocks from its
// block on and the turn goes back over them; a reset frees everything; the table shows a block without a ring slot as
// packed only in the shown view, a ring slot always wins, and a long random run keeps the books consistent.
#include "basalt/core/kv_tiers/packed_ring.hpp"
#include "basalt/core/kv_tiers/tier_table.hpp"
#include "basalt/kernels/kv_blocks.cuh"

#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace basalt::core::kv_tiers;
namespace k = basalt::kernels;

namespace {
int failures = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++failures;                                                       \
        }                                                                     \
    } while (0)

void slots_in_turn() {
    PackedRing p;
    p.init(100, 4);
    int32_t ev = 0;
    for (int b = 10; b < 14; ++b) CHECK(p.put(b, ev) == b - 10 && ev == -1);
    CHECK(p.slot_of(12) == 2 && p.block_on(3) == 13);
    // full: the oldest copy (block 10) leaves for block 14
    CHECK(p.put(14, ev) == 0 && ev == 10);
    CHECK(p.slot_of(10) == -1 && p.slot_of(14) == 0);
    CHECK(p.put(15, ev) == 1 && ev == 11);
    CHECK(p.consistent());
    CHECK(p.slot_of(-1) == -1 && p.slot_of(1000) == -1);
    p.reset();
    for (int b = 0; b < 100; ++b) CHECK(p.slot_of(b) == -1);
    CHECK(p.put(7, ev) == 0 && ev == -1);
}

void rewind_frees_the_tail() {
    PackedRing p;
    p.init(100, 8);
    int32_t ev = 0;
    for (int b = 0; b < 6; ++b) p.put(b, ev);   // slots 0..5, the turn at 6
    std::vector<int32_t> dropped;
    p.drop_from(4, dropped);
    CHECK(dropped.size() == 2 && p.slot_of(4) == -1 && p.slot_of(5) == -1 && p.slot_of(3) == 3);
    // the turn went back over slots 4 and 5 (and the never used 6, 7 stay after them)
    CHECK(p.put(4, ev) == 4 && ev == -1);
    CHECK(p.consistent());
    // after a wrap: blocks 0..11 in 8 slots, blocks 4..11 held; a rewind to 9 frees the slots of 9, 10, 11 (1, 2, 3)
    p.reset();
    for (int b = 0; b < 12; ++b) p.put(b, ev);
    p.drop_from(9, dropped);
    CHECK(dropped.size() == 3 && p.slot_of(8) == 0 && p.slot_of(9) == -1);
    CHECK(p.put(9, ev) == 1 && ev == -1);
    CHECK(p.consistent());
}

int32_t want_entry(const BlockRing& r, const PackedRing& p, bool shown, int64_t b, int64_t mul) {
    if (r.resident(b)) return (int32_t) (r.page_of(b) * mul);
    if (shown && p.slot_of(b) >= 0) return k::kv_block_packed_entry(p.slot_of(b));
    return k::kKvBlockHidden;
}

bool matches(const TierTable& t, const BlockRing& r, const PackedRing& p, bool shown, int64_t mul) {
    for (int64_t b = 0; b < t.blocks(); ++b)
        if (t.entry(b) != want_entry(r, p, shown, b, mul)) return false;
    return true;
}

void table_views() {
    BlockRing r;
    r.init(40, 10);   // blocks 0..9 on slots 0..9
    PackedRing p;
    p.init(40, 6);
    TierTable t;
    t.init(nullptr, 40, 1, r);
    int32_t ev = 0;
    for (int b = 0; b < 4; ++b) p.put(b, ev);   // blocks 0..3 coded on the card
    r.give_up(1);
    r.give_up(2);
    t.sync(r, {&p, false});   // the prompt view: hidden
    CHECK(t.entry(1) == k::kKvBlockHidden && t.entry(2) == k::kKvBlockHidden && t.entry(0) == 0);
    for (int b = 0; b < 40; ++b) t.refresh(b, r, {&p, true});   // the decode view
    CHECK(t.entry(1) == k::kv_block_packed_entry(1) && t.entry(2) == k::kv_block_packed_entry(2));
    CHECK(k::kv_block_form(t.entry(1)) == k::KvBlockForm::packed && k::kv_block_packed(t.entry(2)) == 2);
    CHECK(t.entry(0) == 0 && t.entry(3) == 3);   // ring slots win
    CHECK(t.entry(20) == k::kKvBlockHidden);     // neither
    CHECK(matches(t, r, p, true, 1));
    // no pool: the old view
    t.sync(r);
    for (int b = 0; b < 40; ++b) t.refresh(b, r, {});
    CHECK(t.entry(1) == k::kKvBlockHidden);
}

void random_run() {
    std::mt19937 rng(7);
    BlockRing r;
    r.init(300, 40);
    PackedRing p;
    p.init(300, 25);
    TierTable t;
    t.init(nullptr, 300, 2, r);
    bool shown = false;
    int64_t next = 0;
    for (int it = 0; it < 4000; ++it) {
        const int op = (int) (rng() % 10);
        int32_t ev = -1;
        if (op < 4 && next < 300) {
            p.put(next, ev);
            t.refresh(next++, r, {&p, shown});
            if (ev >= 0) t.refresh(ev, r, {&p, shown});
        } else if (op < 6) {
            const int64_t b = (int64_t) (rng() % 300);
            if (r.resident(b)) r.give_up(b);
            else if (r.free_pages() > 0) r.take(b);
        } else if (op == 6) {
            shown = !shown;
            for (int64_t s = 0; s < p.slots(); ++s)
                if (p.block_on(s) >= 0) t.refresh(p.block_on(s), r, {&p, shown});
        } else if (op == 7 && next > 0) {
            std::vector<int32_t> dropped;
            next = (int64_t) (rng() % (uint32_t) next);
            p.drop_from(next, dropped);
            for (int32_t b : dropped) t.refresh(b, r, {&p, shown});
        }
        t.sync(r, {&p, shown});
        if (!p.consistent() || !matches(t, r, p, shown, 2)) {
            CHECK(false);
            break;
        }
    }
}

}  // namespace

int main() {
    slots_in_turn();
    rewind_frees_the_tail();
    table_views();
    random_run();
    if (failures == 0) std::printf("packed_ring_test: ok\n");
    return failures == 0 ? 0 : 1;
}
