// tests/core/file_places_test.cpp - FilePlaces serves the experts of a file byte for byte, to visits of more experts than it
// has places too and beside copies on other threads; it keeps what is used often, takes back what a card gives up and gives its
// RAM back (no GPU).
#include "basalt/core/file_places.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifndef BASALT_TEST_TMPDIR
#define BASALT_TEST_TMPDIR "."
#endif

static std::atomic<int> g_fail{0};
#define CHECK(c)                                                       \
    do {                                                               \
        if (!(c)) {                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                  \
        }                                                              \
    } while (0)

using basalt::core::FilePlaces;

namespace {

constexpr int kLayers = 2, kExperts = 100;
constexpr int kPlaces = 70;

struct Pack {
    std::string path = std::string(BASALT_TEST_TMPDIR) + "/file_places_test.bin";
    std::vector<uint8_t> data;
    FilePlaces::Spec spec;

    Pack() {
        std::mt19937 rng(3);
        spec.area = "file places test";
        spec.path = path;
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        uint64_t at = 777;   // no expert starts on a page, and their sizes differ
        for (int o = 0; o < kLayers * kExperts; ++o) {
            const uint64_t bytes = 30000 + (uint64_t) (o / kExperts) * 9000 + (uint64_t) (o % 7) * 131;
            spec.experts.push_back({at, bytes});
            at += bytes + (uint64_t) (o % 3) * 17;
        }
        data.resize((size_t) at);
        for (uint8_t& b : data) b = (uint8_t) rng();
        std::FILE* f = std::fopen(path.c_str(), "wb");
        CHECK(f && std::fwrite(data.data(), 1, data.size(), f) == data.size());
        if (f) std::fclose(f);
        spec.room = room(kPlaces);
    }
    /// Bytes for `n` places: the largest expert, as deep in a page as the file holds it, in whole pages.
    uint64_t room(int n) const {
        uint64_t most = 0;
        for (const auto& e : spec.experts) most = std::max(most, e.off % 4096 + e.bytes);
        return (uint64_t) n * ((most + 4095) / 4096 * 4096);
    }
    bool same(int layer, int expert, const uint8_t* at) const {
        const auto& e = spec.experts[(size_t) (layer * kExperts + expert)];
        return std::memcmp(at, data.data() + e.off, (size_t) e.bytes) == 0;
    }
};

/// A visit that uses its experts as a decode layer does: each as it lands, and those that found no place in further rounds.
/// The reads it started; -1 when one of them failed.
int visit(FilePlaces& pool, const Pack& pack, int layer, std::vector<int32_t> want, int* rounds = nullptr) {
    int started = 0;
    std::string err;
    for (bool more = false; !want.empty(); more = true) {
        std::vector<const uint8_t*> host(want.size());
        std::vector<uint8_t> landed(want.size(), 1), used(want.size(), 0);
        const int reads = pool.visit(layer, want.data(), (int) want.size(), host.data(), landed.data(), more);
        const auto use = [&] {
            for (size_t i = 0; i < want.size(); ++i) {
                if (!landed[i] || used[i]) continue;
                used[i] = 1;
                CHECK(host[i] != nullptr && pack.same(layer, want[i], host[i]));
            }
        };
        use();   // the ones that lay in their places
        CHECK(std::count(used.begin(), used.end(), 1) + reads <= std::count_if(host.begin(), host.end(), [](const uint8_t* h) { return h; }));
        started += reads;
        pool.drive();
        if (rounds) ++*rounds;
        for (int got; (got = pool.await(landed.data(), /*all=*/false, err)) != 0;) {
            if (got < 0) return -1;
            use();
        }
        std::vector<int32_t> rest;
        for (size_t i = 0; i < want.size(); ++i) {
            CHECK(used[i] == (host[i] != nullptr));
            if (!used[i]) rest.push_back(want[i]);
        }
        CHECK(rest.size() < want.size());
        if (rest.size() >= want.size()) break;
        want = rest;
    }
    return started;
}

std::vector<int32_t> some(std::mt19937& rng, int n) {
    std::vector<int32_t> ids(kExperts);
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng);
    ids.resize((size_t) n);
    return ids;
}

}  // namespace

int main() {
    const Pack pack;
    std::string err;
    std::mt19937 rng(11);
    CHECK(FilePlaces::places_in(pack.spec, pack.spec.room) == kPlaces);
    CHECK(FilePlaces::places_in(pack.spec, pack.spec.room - 1) == kPlaces - 1);
    CHECK(FilePlaces::places_in(pack.spec, 1ull << 40) == kLayers * kExperts);
    {
        FilePlaces none;
        FilePlaces::Spec s = pack.spec;
        s.room = pack.room(FilePlaces::kLeast - 1);
        CHECK(!none.open(s, err) && !none.is_open());
    }

    {   // filled at the start by rank; visits of any size; copies on other threads meanwhile
        FilePlaces pool;
        CHECK(pool.open(pack.spec, err));
        CHECK(pool.is_open() && pool.places() == kPlaces && pool.bytes() == pack.spec.room);
        std::printf("file_places_test: %s\n", pool.how());
        std::vector<int32_t> rank(kLayers * kExperts);
        std::iota(rank.begin(), rank.end(), 0);
        std::shuffle(rank.begin(), rank.end(), rng);
        CHECK(pool.fill(rank, err));
        for (int l = 0; l < kLayers; ++l) {   // the first of the rank lie in their places
            std::vector<int32_t> first;
            for (int i = 0; i < kPlaces; ++i)
                if (rank[(size_t) i] / kExperts == l) first.push_back(rank[(size_t) i] % kExperts);
            CHECK(visit(pool, pack, l, first) == 0);
        }
        CHECK(pool.counts().served == kPlaces && pool.counts().read == 0);

        std::atomic<bool> stop{false};
        std::vector<std::thread> threads;
        for (int t = 0; t < 3; ++t)
            threads.emplace_back([&, t] {
                std::mt19937 r((unsigned) (100 + t));
                std::vector<uint8_t> room(80000);
                uint8_t* const page = room.data() + (4096 - (uintptr_t) room.data() % 4096) % 4096;
                std::string e;
                while (!stop.load()) {
                    const int l = (int) (r() % kLayers), x = (int) (r() % kExperts);
                    const bool around = r() % 2 == 0;
                    uint8_t* const dst = page + (around ? pack.spec.experts[(size_t) (l * kExperts + x)].off % 4096 : r() % 4096);
                    CHECK(pool.copy(l, x, dst, around, e));
                    CHECK(pack.same(l, x, dst));
                }
            });
        int most_rounds = 0;
        for (int w = 0; w < 400; ++w) {
            int rounds = 0;
            const int n = w % 10 == 9 ? kExperts : 1 + (int) (rng() % 40);
            CHECK(visit(pool, pack, w % kLayers, some(rng, n), &rounds) >= 0);
            most_rounds = std::max(most_rounds, rounds);
            if (w % 3 == 0) pool.leave();
        }
        stop = true;
        for (std::thread& t : threads) t.join();
        CHECK(most_rounds >= 2);   // a visit of every expert of a layer has more than the pool has places
        const FilePlaces::Counts c = pool.counts();
        CHECK(c.read > 0 && c.served > kPlaces && c.copied > 0 && c.read_bytes > 0 && c.shut == 0);
        std::printf("file_places_test: %lld served, %lld read, %lld copied (%.1f MB of them from the file)\n", (long long) c.served,
                    (long long) c.read, (long long) c.copied, (double) c.copied_bytes / 1e6);
    }

    {   // an expert used over and over keeps its place when as many others as there are places are used after it; one used
        // once at the same time does not
        for (const int keep : {32, 0}) {
            FilePlaces pool;
            FilePlaces::Spec s = pack.spec;
            s.keep_use = keep;
            CHECK(pool.open(s, err));
            for (int i = 0; i < 8; ++i) CHECK(visit(pool, pack, 0, {5}) == (i == 0));
            CHECK(visit(pool, pack, 0, {5, 6}) == 1);
            for (int from = 10; from < 10 + 78; from += 26) {
                std::vector<int32_t> others(26);
                std::iota(others.begin(), others.end(), from);
                CHECK(visit(pool, pack, 0, others) == 26);
            }
            CHECK(visit(pool, pack, 0, {5}) == (keep > 0 ? 0 : 1));
            CHECK(visit(pool, pack, 0, {6}) == 1);
        }
    }

    {   // the place of an expert held elsewhere goes next; places go back to the system and are taken again
        FilePlaces pool;
        CHECK(pool.open(pack.spec, err));
        std::vector<int32_t> rank(kPlaces);
        std::iota(rank.begin(), rank.end(), 0);
        CHECK(pool.fill(rank, err));
        const int32_t old = 33, fresh = 90;
        const uint8_t *was = nullptr, *is = nullptr;
        uint8_t landed = 0;
        CHECK(pool.visit(0, &old, 1, &was, &landed) == 0 && landed == 1);
        pool.let_go(0, old);   // in use: it stays
        CHECK(visit(pool, pack, 0, {old}) == 0);
        pool.leave();
        pool.let_go(0, old);
        CHECK(pool.visit(0, &fresh, 1, &is, &landed) == 1 && landed == 0);
        CHECK((uintptr_t) was / 4096 == (uintptr_t) is / 4096);
        CHECK(pool.await(&landed, true, err) == 1 && landed == 1 && pack.same(0, fresh, is));
        CHECK(pool.await(&landed, true, err) == 0);

        const uint64_t floor = 1ull << 30;
        pool.follow_ram(floor + (64ull << 20), floor, 1000);
        CHECK(pool.counts().shut == kPlaces - FilePlaces::kLeast);   // (more was asked for: the least stays)
        for (int w = 0; w < 40; ++w) CHECK(visit(pool, pack, w % kLayers, some(rng, 1 + (int) (rng() % kExperts))) >= 0);
        CHECK(pool.counts().shut == kPlaces - FilePlaces::kLeast);
        pool.follow_ram(floor * 8, floor, 2000);
        CHECK(pool.counts().shut > 0);   // room, but only since now
        pool.follow_ram(floor * 8, floor, 2000 + basalt::platform::ElasticRam::kSteadyMs);
        CHECK(pool.counts().shut == 0);
        for (int w = 0; w < 40; ++w) CHECK(visit(pool, pack, w % kLayers, some(rng, 1 + (int) (rng() % kExperts))) >= 0);
        CHECK(pool.take_for(1, 5) == nullptr);   // (nothing comes from a card here)
    }

    {   // experts that leave a card take places: nobody's until their bytes are there, then served like any other's
        FilePlaces::Spec s = pack.spec;
        s.from_card = true;
        FilePlaces pool;
        CHECK(pool.open(s, err));
        std::vector<int32_t> rank(kPlaces);
        std::iota(rank.begin(), rank.end(), 0);
        {   // the place of one that a card holds goes by its age, however often the card uses it
            FilePlaces held;
            CHECK(held.open(s, err) && held.fill(rank, err));
            const int32_t three = 3;
            for (int i = 0; i < 64; ++i) held.used(0, &three, 1);
            std::vector<int32_t> others(kPlaces - 1);
            std::iota(others.begin(), others.end(), 0);
            CHECK(visit(held, pack, 1, others) == kPlaces - 1);
            CHECK(visit(held, pack, 0, {three}) == 1);
        }
        CHECK(pool.fill(rank, err));
        const auto spec_of = [&](int l, int e) { return pack.spec.experts[(size_t) (l * kExperts + e)]; };
        const auto fill = [&](int l, int e, uint8_t* at) {
            std::memcpy(at, pack.data.data() + spec_of(l, e).off, (size_t) spec_of(l, e).bytes);
        };
        const auto missing = [&](int l) {
            int e = 0;
            while (e < kExperts && pool.holds(l, e)) ++e;
            return e;
        };
        const auto use_often = [&](int l, int32_t e) {
            for (int i = 0; i < 64; ++i) pool.used(l, &e, 1);
        };
        const auto next_place = [&](int l, int32_t e) {   // where a read of an expert without a place goes
            const uint8_t* host = nullptr;
            uint8_t landed = 0;
            CHECK(pool.visit(l, &e, 1, &host, &landed) == 1 && pool.await(&landed, true, err) == 1 && pack.same(l, e, host));
            return (uintptr_t) host / 4096;
        };

        // one worth less than every place takes none; used on the card since, it does
        CHECK(visit(pool, pack, 0, rank) == 0);
        pool.leave();
        CHECK(pool.take_for(1, 9) == nullptr && pool.take_for(0, 3) == nullptr);
        CHECK(visit(pool, pack, 0, rank) == 0);   // (no place was lost)
        CHECK(pool.visit(1, nullptr, 0, nullptr, nullptr) == 0);
        const int32_t nine = 9;
        use_often(1, nine);
        uint8_t* at = pool.take_for(1, nine);
        CHECK(at != nullptr && !pool.holds(1, nine));
        if (at == nullptr) return 1;
        fill(1, nine, at);
        CHECK(pool.counts().came_home == 0);
        pool.arrived(1, nine, at);
        CHECK(pool.counts().came_home == 1 && pool.holds(1, nine) && pool.take_for(1, nine) == nullptr);
        CHECK(visit(pool, pack, 1, {nine}) == 0);

        // asked for before it is there: read from the file, and no visit gets the place or writes into it
        const int32_t five = 5;
        use_often(1, five);
        at = pool.take_for(1, five);
        CHECK(at != nullptr);
        if (at == nullptr) return 1;
        const size_t bytes = (size_t) spec_of(1, five).bytes;
        std::memset(at, 0xAA, bytes);
        CHECK(visit(pool, pack, 1, {five}) == 1);
        for (int w = 0; w < 40; ++w) CHECK(visit(pool, pack, w % kLayers, some(rng, 1 + (int) (rng() % kExperts))) >= 0);
        CHECK(visit(pool, pack, 1, {five}) >= 0 && pool.holds(1, five));
        CHECK((size_t) std::count(at, at + bytes, (uint8_t) 0xAA) == bytes);
        pool.arrived(1, five, at);   // it has a place: this one is free, and goes next
        CHECK(pool.counts().came_home == 1);
        CHECK(visit(pool, pack, 1, {five}) == 0);
        CHECK(next_place(0, missing(0)) == (uintptr_t) at / 4096);

        // given up: the same
        const int32_t gone = missing(1);
        use_often(1, gone);
        at = pool.take_for(1, gone);
        CHECK(at != nullptr && !pool.holds(1, gone));
        if (at == nullptr) return 1;
        pool.gave_up(at);
        CHECK(!pool.holds(1, gone) && next_place(1, gone) == (uintptr_t) at / 4096);

        // most places stay the visits', and the ones under way do not go back to the system
        std::vector<std::pair<int32_t, uint8_t*>> coming;
        std::vector<int32_t> left;
        for (int32_t e = 0; e < kExperts; ++e) {
            if (pool.holds(1, e)) continue;
            use_often(1, e);
            if (uint8_t* const p = pool.take_for(1, e)) {
                fill(1, e, p);
                coming.push_back({e, p});
                left.push_back(e);
            }
        }
        CHECK((int) coming.size() == kPlaces / 4);
        const uint64_t floor = 1ull << 30;
        pool.follow_ram(floor + (64ull << 20), floor, 1000);
        CHECK(pool.counts().shut == kPlaces - FilePlaces::kLeast);
        std::vector<int32_t> all(kExperts);
        std::iota(all.begin(), all.end(), 0);
        CHECK(visit(pool, pack, 0, all) >= 0);
        for (const auto& [e, p] : coming) pool.arrived(1, e, p);
        CHECK(pool.counts().came_home == 1 + kPlaces / 4);
        CHECK(visit(pool, pack, 1, left) == 0);

        // all of it at once: experts come home on another thread while visits run and places close and open
        std::atomic<bool> stop{false};
        std::thread home([&] {
            std::mt19937 r(5);
            while (!stop.load()) {
                const int l = (int) (r() % kLayers), e = (int) (r() % kExperts);
                uint8_t* const p = pool.take_for(l, e);
                if (p == nullptr) continue;
                std::memset(p, 0x55, (size_t) spec_of(l, e).bytes);
                std::this_thread::yield();
                fill(l, e, p);
                if (r() % 5 == 0) pool.gave_up(p);
                else pool.arrived(l, e, p);
            }
        });
        int64_t now = 10000;
        for (int w = 0; w < 400; ++w) {
            const std::vector<int32_t> on_card = some(rng, 10);
            CHECK(visit(pool, pack, w % kLayers, some(rng, w % 10 == 9 ? kExperts : 1 + (int) (rng() % 30))) >= 0);
            pool.used(w % kLayers, on_card.data(), (int) on_card.size());
            now += basalt::platform::ElasticRam::kSteadyMs;
            if (w % 4 == 0) pool.follow_ram(w % 16 < 8 ? floor + (64ull << 20) : floor * 8, floor, now);
        }
        stop = true;
        home.join();
        CHECK(pool.counts().came_home > 1 + kPlaces / 4);
        for (int l = 0; l < kLayers; ++l) CHECK(visit(pool, pack, l, all) >= 0);
    }

    {   // an expert the file cannot give fails its own visit, copy or fill and nothing after them
        FilePlaces::Spec s = pack.spec;
        s.experts[7].off = pack.data.size() - 100;
        FilePlaces pool;
        CHECK(pool.open(s, err));
        CHECK(visit(pool, pack, 0, {3, 7, 9}) == -1);
        CHECK(visit(pool, pack, 0, {3, 9, 11}) >= 1);
        CHECK(visit(pool, pack, 0, {7}) == -1);
        std::vector<uint8_t> dst(60000);
        CHECK(!pool.copy(0, 7, dst.data(), false, err));
        CHECK(pool.copy(1, 7, dst.data(), false, err) && pack.same(1, 7, dst.data()));
        CHECK(!pool.fill({12, 7, 13}, err));
        CHECK(visit(pool, pack, 0, {12, 13}) == 0);
        // the pool ends with reads out
        std::vector<int32_t> last = some(rng, 40);
        std::vector<const uint8_t*> host(last.size());
        std::vector<uint8_t> landed(last.size());
        CHECK(pool.visit(1, last.data(), (int) last.size(), host.data(), landed.data()) > 0);
        pool.drive();
    }

    if (g_fail) return 1;
    std::printf("file_places_test: ok\n");
    return 0;
}
