// The searched block keys of the K/V archive's parts (part_pool.hpp) against a plain list of the same blocks: which are
// searched when there is no room for all (the newest, a part of a part too), their numbers, places and keys, and which of
// them are a conversation's candidates - none it holds itself, none a newer part holds too - while it grows and is taken
// back; a part of unknown tokens is always one.
#include "basalt/core/kv_tiers/part_pool.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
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

constexpr PartLayout kLayout{16, 3, 4};

uint16_t key_value(int64_t id, int64_t block, int64_t layer, int64_t d) {
    return (uint16_t) (id * 4096 + block * 16 + layer * 4 + d);
}

std::vector<uint64_t> chain_of(int64_t common, int32_t words, int64_t blocks) {   // `blocks`, the first `common` as every other's
    std::vector<int32_t> ids;
    for (int64_t j = 0; j < blocks * 4; ++j) ids.push_back((j < common * 4 ? 0 : words) * 10000 + (int32_t) j);
    std::vector<uint64_t> chain;
    extend_chain(chain, ids.data(), (int64_t) ids.size(), 4);
    return chain;
}

struct Block {
    int64_t id = 0, block = 0;
    uint64_t name = 0;   // 0: not known
};

std::vector<uint16_t> keys_of(int64_t id, int64_t first, int64_t end) {
    std::vector<uint16_t> k;
    for (int64_t l = 0; l < kLayout.layers; ++l)
        for (int64_t b = first; b < end; ++b)
            for (int64_t d = 0; d < kLayout.key_dim; ++d) k.push_back(key_value(id, b, l, d));
    return k;
}

int64_t keep(PartStore& s, int64_t first, int64_t end, const std::vector<uint64_t>& chain, int64_t want) {
    const int fd = basalt::platform::open_write_utf8(s.live_path());
    const std::vector<uint8_t> rec((size_t) end * kLayout.record_bytes, 1);
    CHECK(fd >= 0 && basalt::platform::pwrite_all(fd, rec.data(), rec.size(), 0));
    basalt::platform::close_fd(fd);
    int64_t id = 0;
    std::string why;
    CHECK(s.keep(first, end, chain, keys_of(want, first, end), id, why) && id == want);
    return id;
}

// the pool against the plain list of its blocks: the numbers, places, and the candidates beside `live`
void compare(PartPool& pool, const std::vector<Block>& all, const std::vector<uint64_t>& live, std::mt19937& rng) {
    CHECK(pool.blocks() == (int64_t) all.size());
    pool.beside(live);
    std::vector<int64_t> want;
    for (size_t i = 0; i < all.size(); ++i) {
        const auto is = [&](uint64_t name) { return all[i].name != 0 && name == all[i].name; };
        bool open = std::none_of(live.begin(), live.end(), is);
        for (size_t j = i + 1; j < all.size() && open; ++j) open = !is(all[j].name);
        if (open) want.push_back((int64_t) i);
    }
    CHECK(pool.candidates() == (int64_t) want.size());
    if (pool.candidates() != (int64_t) want.size()) return;
    std::vector<int64_t> open;
    for (const BlockRange& r : pool.open())
        for (int64_t n = r.first; n < r.end; ++n) open.push_back(n);
    CHECK(open == want);
    for (size_t i = 0; i < want.size(); ++i) {
        CHECK(pool.number((int64_t) i) == want[i]);
        const PartPool::Place at = pool.place(want[i]);
        const Block& b = all[(size_t) want[i]];
        CHECK(at.part->id == b.id && at.block == b.block);
        for (int64_t l = 0; l < kLayout.layers; ++l) CHECK(at.keys[l * at.stride + 1] == key_value(b.id, b.block, l, 1));
    }
    for (int k = 0; k < 20 && !want.empty(); ++k) {
        const int64_t i = (int64_t) (rng() % want.size()), n = 1 + (int64_t) (rng() % (want.size() - (size_t) i));
        const int64_t layer = (int64_t) (rng() % (uint32_t) kLayout.layers);
        std::vector<uint16_t> got((size_t) (n * kLayout.key_dim) + 1, 0xffff), right;
        pool.copy_keys(layer, i, n, got.data());
        for (int64_t j = i; j < i + n; ++j)
            for (int64_t d = 0; d < kLayout.key_dim; ++d)
                right.push_back(key_value(all[(size_t) want[(size_t) j]].id, all[(size_t) want[(size_t) j]].block, layer, d));
        right.push_back(0xffff);
        CHECK(got == right);
    }
}
}  // namespace

int main() {
    const std::string dir = basalt::platform::temp_dir() + "/part_pool_test_" + std::to_string(basalt::platform::process_id());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::string err;
    std::mt19937 rng(7);
    PartStore s;
    CHECK(s.open(dir, kLayout, 1ull << 30, err));
    PartPool pool;
    pool.init(kLayout.layers, kLayout.key_dim);
    pool.refresh(s, 100);
    CHECK(pool.blocks() == 0 && pool.candidates() == 0 && pool.open().empty());

    // four parts: two conversations with 20 blocks in common, both kept whole, one of unknown tokens, the ending of a third
    // branch
    const std::vector<uint64_t> a = chain_of(20, 1, 50), b = chain_of(20, 2, 45), c = chain_of(20, 3, 60);
    struct Kept {
        int64_t id, first, end;
        const std::vector<uint64_t>* chain;
    };
    std::vector<Kept> parts{{1, 0, 50, &a}, {2, 0, 30, nullptr}, {3, 0, 45, &b}, {4, 20, 60, &c}};
    for (const Kept& p : parts) keep(s, p.first, p.end, p.chain ? *p.chain : std::vector<uint64_t>{}, p.id);
    CHECK(s.parts().size() == 4);
    std::swap(parts[0], parts[1]);   // the order of use: the ending's, then those that hold its beginning
    std::rotate(parts.begin() + 1, parts.begin() + 3, parts.end());
    const auto listed = [&](int64_t most) {   // the newest blocks, the oldest first
        std::vector<Block> all;
        for (const Kept& p : parts)
            for (int64_t n = p.first; n < p.end; ++n) all.push_back({p.id, n, p.chain ? (*p.chain)[(size_t) n] : 0});
        if ((int64_t) all.size() > most) all.erase(all.begin(), all.end() - most);
        return all;
    };
    const auto beside_all = [&](int64_t most) {
        const std::vector<Block> all = listed(most);
        compare(pool, all, {}, rng);
        for (const auto* of : {&a, &b, &c})   // a conversation that grows along an earlier one, and is taken back
            for (const size_t n : {(size_t) 1, (size_t) 20, (size_t) 21, of->size(), (size_t) 33, (size_t) 5})
                compare(pool, all, std::vector<uint64_t>(of->begin(), of->begin() + (std::ptrdiff_t) n), rng);
        compare(pool, all, chain_of(0, 9, 70), rng);
    };
    for (const int64_t most : {1000, 165, 164, 130, 116, 115, 85, 84, 41, 40, 7, 1}) {
        pool.refresh(s, most);   // (fewer each time: from the keys in RAM)
        beside_all(most);
    }
    pool.refresh(s, 1000);       // and from the disk again
    beside_all(1000);
    pool.refresh(s, 90);
    pool.refresh(s, 140);
    beside_all(140);

    // one more part, its keys handed over: a conversation that goes on from the third branch
    const std::vector<uint64_t> d = chain_of(20, 3, 75);
    keep(s, 20, 75, d, 5);
    parts[1] = {5, 20, 75, &d};
    CHECK(s.parts().size() == 4);
    CHECK(basalt::platform::remove_file(dir + "/parts/part-5.pool"));   // (not read)
    pool.refresh(s, 100, 5, keys_of(5, 20, 75));
    beside_all(100);
    pool.refresh(s, 1000, 5, keys_of(5, 20, 75));
    beside_all(1000);
    CHECK(pool.unread() == 0);
    // keys that cannot be read: the part is left out and counted, the others are searched as before
    PartPool other;
    other.init(kLayout.layers, kLayout.key_dim);
    other.refresh(s, 1000);
    CHECK(other.unread() == 55 && other.blocks() == pool.blocks() - 55);
    keep(s, 0, 3, chain_of(0, 7, 3), 6);
    CHECK(basalt::platform::remove_file(dir + "/parts/part-6.pool"));   // the newest of all
    other.refresh(s, 1000);
    CHECK(other.unread() == 3);   // (the folder was read again: part 5 is none of its parts any more)
    other.refresh(s, 45);
    CHECK(other.unread() == 3 && other.blocks() == 45);
    s.close();
    std::filesystem::remove_all(dir, ec);
    if (failures == 0) std::printf("part_pool_test: ok\n");
    return failures == 0 ? 0 : 1;
}
