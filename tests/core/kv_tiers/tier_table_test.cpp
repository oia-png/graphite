// The block table of the K/V tiers (tier_table.hpp): it starts as the ring's view with nothing changed, an entry
// changes only when its value does, the changed range covers exactly the touched entries, a sync from the ring writes
// the ring's dirty blocks (a block with a slot exact there, the others hidden) and leaves the ring clean, and a long
// random run keeps every entry equal to the ring's view.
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

bool matches(const TierTable& t, const BlockRing& r, int64_t mul) {
    for (int64_t b = 0; b < t.blocks(); ++b) {
        const int32_t want = r.resident(b) ? (int32_t) (r.page_of(b) * mul) : k::kKvBlockHidden;
        if (t.entry(b) != want) return false;
    }
    return true;
}

void starts_as_the_ring() {
    BlockRing r;
    r.init(40, 10);
    TierTable t;
    t.init(nullptr, 40, 6, r);
    CHECK(!t.changed());
    CHECK(matches(t, r, 6));
    CHECK(t.entry(0) == 0 && t.entry(9) == 54);
    CHECK(t.entry(10) == k::kKvBlockHidden && k::kv_block_form(t.entry(10)) == k::KvBlockForm::hidden);
    CHECK(k::kv_block_form(t.entry(3)) == k::KvBlockForm::exact && k::kv_block_slot(t.entry(3)) == 18);
}

void entries_and_ranges() {
    BlockRing r;
    r.init(40, 10);
    TierTable t;
    t.init(nullptr, 40, 1, r);
    t.set_exact(5, 5);   // the same value: no change
    CHECK(!t.changed());
    t.set_hidden(7);
    t.set(12, k::kv_block_packed_entry(3));
    CHECK(t.changed() && t.changed_lo() == 7 && t.changed_hi() == 12);
    CHECK(k::kv_block_form(t.entry(12)) == k::KvBlockForm::packed && k::kv_block_packed(t.entry(12)) == 3);
    t.set(20, k::kKvBlockHost);
    CHECK(k::kv_block_form(t.entry(20)) == k::KvBlockForm::host && t.changed_hi() == 20);
    t.mark_uploaded();
    CHECK(!t.changed());
    const int32_t tab[3] = {4, k::kKvBlockHidden, k::kKvBlockClaimed};
    CHECK(!k::kv_block_hidden(tab, 0) && k::kv_block_hidden(tab, 1) && !k::kv_block_hidden(tab, 2));
    CHECK(!k::kv_block_hidden(nullptr, 1));
    CHECK(k::kv_block_score(tab, 0, 2.5f) == 2.5f && k::kv_block_score(tab, 1, 2.5f) < -1e38f);
}

void sync_from_the_ring() {
    BlockRing r;
    r.init(40, 10);
    TierTable t;
    t.init(nullptr, 40, 4, r);
    r.give_up(2);
    r.take(15);   // takes the slot block 2 gave up
    CHECK(r.dirty());
    t.sync(r);
    CHECK(!r.dirty());
    CHECK(t.changed() && t.changed_lo() == 2 && t.changed_hi() == 15);
    CHECK(t.entry(2) == k::kKvBlockHidden && t.entry(15) == 8);
    CHECK(matches(t, r, 4));
    t.mark_uploaded();
    r.reset();   // a new conversation: every entry dirty, back to the start
    t.sync(r);
    CHECK(t.changed() && t.changed_lo() == 2 && t.changed_hi() == 15);
    CHECK(matches(t, r, 4));
}

void random_run_follows_the_ring() {
    BlockRing r;
    r.init(300, 37);
    TierTable t;
    t.init(nullptr, 300, 3, r);
    std::mt19937 rng(3);
    for (int step = 0; step < 20000; ++step) {
        const int64_t b = (int64_t) (rng() % 300);
        if (rng() % 2 == 0) r.give_up(b);
        else if (!r.resident(b) && r.free_pages() > 0) r.take(b);
        if (step % 97 == 0) {
            t.sync(r);
            CHECK(matches(t, r, 3));
            t.mark_uploaded();
        }
    }
    t.sync(r);
    CHECK(matches(t, r, 3));
}
}  // namespace

int main() {
    starts_as_the_ring();
    entries_and_ranges();
    sync_from_the_ring();
    random_run_follows_the_ring();
    if (failures == 0) std::printf("tier_table_test: ok\n");
    return failures == 0 ? 0 : 1;
}
