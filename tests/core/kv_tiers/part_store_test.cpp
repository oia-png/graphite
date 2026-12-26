// The parts folder of the K/V archive (part_store.hpp): a conversation kept from the live records file reads back its
// keys and records, parts of formats 1 and 2 read theirs where those formats put them, parts of another layout and cut
// parts are left out of the search but kept on disk, a part whose pool is cut is left out, ids go above every part file
// in the folder, the budget drops the unusable parts first and then the ones longest without use, a second store is
// refused while the first holds the folder, a fresh store reads the same parts back, the codec marks are written and
// checked (an unmarked part is not searched), and the live files of ended processes go while this process's stay until
// its exit. Then the token chains: a conversation that repeats, goes on from or branches off an earlier one is there
// once, whatever the order, and a run that ends between two steps leaves nothing double and nothing lost; no part holds
// records of another conversation, and the budget never takes a beginning from an ending that is still there.
#include "basalt/core/kv_tiers/part_store.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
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

constexpr PartLayout kLayout{16, 2, 4};   // 16-byte records, 2 layers, 4-wide keys

bool write_file(const std::string& path, const std::vector<uint8_t>& bytes) {
    const int fd = basalt::platform::open_write_utf8(path);
    if (fd < 0) return false;
    const bool ok = bytes.empty() || basalt::platform::pwrite_all(fd, bytes.data(), bytes.size(), 0);
    basalt::platform::close_fd(fd);
    return ok;
}

bool write_text(const std::string& path, const std::string& text) {
    return write_file(path, std::vector<uint8_t>(text.begin(), text.end()));
}

/// Records of blocks [first, end): record b holds the byte (b * 7 + j) & 255 at position j.
std::vector<uint8_t> records(int64_t first, int64_t end, int64_t lead_blocks) {
    std::vector<uint8_t> out((size_t) ((end - lead_blocks) * kLayout.record_bytes), 0);
    for (int64_t b = first; b < end; ++b)
        for (uint64_t j = 0; j < kLayout.record_bytes; ++j)
            out[(size_t) ((b - lead_blocks) * (int64_t) kLayout.record_bytes + (int64_t) j)] = (uint8_t) ((b * 7 + (int64_t) j) & 255);
    return out;
}

std::vector<uint16_t> keys_of(int64_t n_blocks, uint16_t seed) {
    std::vector<uint16_t> k((size_t) (n_blocks * kLayout.layers * kLayout.key_dim));
    for (size_t i = 0; i < k.size(); ++i) k[i] = (uint16_t) (seed + i);
    return k;
}

bool record_is(const uint8_t* r, int64_t b) {
    for (uint64_t j = 0; j < kLayout.record_bytes; ++j)
        if (r[j] != (uint8_t) ((b * 7 + (int64_t) j) & 255)) return false;
    return true;
}

// Conversations by their tokens. A talk is a run of (words, blocks): two talks have in common what their first runs have.
// A block's record and keys are made of its chain number, so every one of them says whose it is.
using Talk = std::vector<std::pair<int32_t, int64_t>>;
constexpr int64_t kCells = 4, kLeast = 4;

std::vector<uint64_t> chain_of(const Talk& talk) {
    std::vector<int32_t> ids;
    for (const auto& [words, blocks] : talk)
        for (int64_t j = 0; j < blocks * kCells; ++j) ids.push_back((int32_t) (words * 100000 + j));
    std::vector<uint64_t> chain;
    extend_chain(chain, ids.data(), (int64_t) ids.size() / 2, kCells);   // (in two steps, as a conversation grows)
    extend_chain(chain, ids.data(), (int64_t) ids.size(), kCells);
    return chain;
}

uint8_t record_byte(uint64_t name, uint64_t j) { return (uint8_t) ((name >> (8 * (j % 8))) + j); }
uint16_t key_value(uint64_t name, int64_t layer, int64_t d) { return (uint16_t) ((name >> (16 * (d % 4))) + (uint64_t) layer); }

/// Keeps the talk the way the tiers do, with `more` blocks of something else behind it in the live file. Returns the
/// part's id, 0 when nothing was kept.
int64_t keep_talk(PartStore& s, const Talk& talk, int64_t more = 0) {
    const std::vector<uint64_t> chain = chain_of(talk);
    const int64_t end = (int64_t) chain.size(), first = s.plan(chain, end);
    if (first == end) return 0;
    std::vector<uint8_t> rec;
    for (uint64_t name : chain)
        for (uint64_t j = 0; j < kLayout.record_bytes; ++j) rec.push_back(record_byte(name, j));
    rec.resize(rec.size() + (size_t) (more * (int64_t) kLayout.record_bytes), 0xee);
    CHECK(write_file(s.live_path(), rec));
    std::vector<uint16_t> keys;
    for (int64_t l = 0; l < kLayout.layers; ++l)
        for (int64_t b = first; b < end; ++b)
            for (int64_t d = 0; d < kLayout.key_dim; ++d) keys.push_back(key_value(chain[(size_t) b], l, d));
    int64_t id = 0;
    std::string why;
    CHECK(s.keep(first, end, chain, keys, id, why));
    return id;
}

/// How many parts hold each block of the talk: the fewest and the most, their records and keys all right.
std::pair<int, int> held(const PartStore& s, const Talk& talk) {
    const std::vector<uint64_t> chain = chain_of(talk);
    std::vector<int> n(chain.size(), 0);
    for (const PartInfo& p : s.parts()) {
        const BlockRange both = p.shared_with(chain);
        if (both.size() == 0) continue;
        std::vector<uint16_t> keys;
        CHECK(s.read_keys(p, both.first, both.end, keys));
        for (int64_t b = both.first; b < both.end; ++b) {
            ++n[(size_t) b];
            std::vector<uint8_t> rec(kLayout.record_bytes);
            CHECK(s.read_records(p, &b, 1, rec.data()));
            bool right = true;
            for (uint64_t j = 0; j < kLayout.record_bytes; ++j) right = right && rec[j] == record_byte(chain[(size_t) b], j);
            for (int64_t l = 0; l < kLayout.layers; ++l)
                for (int64_t d = 0; d < kLayout.key_dim; ++d)
                    right = right && keys[(size_t) ((l * both.size() + b - both.first) * kLayout.key_dim + d)] ==
                                         key_value(chain[(size_t) b], l, d);
            CHECK(right);
        }
    }
    return {*std::min_element(n.begin(), n.end()), *std::max_element(n.begin(), n.end())};
}
bool once(const PartStore& s, const Talk& talk) { return held(s, talk) == std::pair<int, int>(1, 1); }

uint64_t part_bytes(const std::string& dir) {
    uint64_t all = 0;
    for (const auto& f : std::filesystem::directory_iterator(dir + "/parts"))
        if (f.path().filename().string().rfind("part-", 0) == 0) all += f.file_size();
    return all;
}

int part_files(const std::string& dir) {
    int n = 0;
    for (const auto& f : std::filesystem::directory_iterator(dir + "/parts"))
        n += f.path().filename().string().rfind("part-", 0) == 0 ? 1 : 0;
    return n;
}
void copy_parts(const std::string& from, const std::string& to) {   // (those that are not there)
    std::filesystem::create_directories(to + "/parts");
    for (const auto& f : std::filesystem::directory_iterator(from + "/parts"))
        if (f.path().filename().string().rfind("part-", 0) == 0)
            std::filesystem::copy_file(f.path(), std::filesystem::path(to + "/parts") / f.path().filename(),
                                       std::filesystem::copy_options::skip_existing);
}
void make_old(const std::string& dir) {
    for (const auto& f : std::filesystem::directory_iterator(dir + "/parts"))
        std::filesystem::last_write_time(f.path(), std::filesystem::file_time_type::clock::now() - std::chrono::hours(1));
}

void chains() {
    const std::vector<uint64_t> a = chain_of({{1, 9}, {2, 4}}), b = chain_of({{1, 9}, {3, 6}});
    CHECK(a.size() == 13 && common_blocks(a, b) == 9 && common_blocks(a, a) == 13 && common_blocks(a, {}) == 0);
    CHECK(common_blocks(chain_of({{2, 4}}), chain_of({{1, 4}, {2, 4}})) == 0);   // the same words elsewhere: other blocks
    std::vector<uint64_t> part;
    const int32_t ids[7] = {1, 2, 3, 4, 5, 6, 7};
    extend_chain(part, ids, 7, kCells);
    CHECK(part.size() == 1);   // whole blocks only
    std::vector<BlockRange> r{{0, 10}, {20, 30}};
    cut_range(r, {5, 22});
    CHECK(r.size() == 2 && blocks_in(r) == 13 && r[0].end == 5 && r[1].first == 22);
    cut_range(r, {40, 30});
    cut_range(r, {0, 5});
    CHECK(r.size() == 1 && blocks_in(r) == 8);
}

void talks() {
    const std::string dir = basalt::platform::temp_dir() + "/part_store_talks_" + std::to_string(basalt::platform::process_id());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    PartLayout layout = kLayout;
    layout.codec = 7;
    layout.least = kLeast;
    std::string err;
    PartStore s;
    CHECK(s.open(dir, layout, 1ull << 30, err));
    constexpr int kFiles = 5;   // a part's files

    // the same conversation again, or the beginning of it: nothing new
    const Talk one{{1, 20}};
    CHECK(keep_talk(s, one) == 1 && once(s, one));
    CHECK(keep_talk(s, one) == 0 && keep_talk(s, {{1, 12}}) == 0);
    // it goes on: the longer one takes its place, files and all
    const Talk two{{1, 20}, {2, 10}};
    const int64_t id2 = keep_talk(s, two);
    CHECK(s.parts().size() == 1 && s.parts()[0].id == id2 && s.parts()[0].first == 0 && once(s, two));
    CHECK(part_files(dir) == kFiles);
    // the last answer asked again, where the old ending is not worth a part: the new variant takes its place
    const Talk three{{1, 20}, {2, 8}, {3, 20}};
    CHECK(keep_talk(s, three) != 0 && s.parts().size() == 1 && once(s, three));
    // a branch with an ending of its own: that ending alone, the part it left stays
    const Talk four{{1, 20}, {4, 30}};
    CHECK(keep_talk(s, four) != 0 && s.parts().size() == 2 && once(s, three) && once(s, four));
    CHECK(s.parts()[0].first == 20 && s.parts()[0].lead == 20 && s.parts()[1].first == 0);   // (its beginning is in use too)
    // the same with a short ending: the smaller share of the records is copied
    const Talk five{{1, 20}, {2, 8}, {3, 20}, {5, 6}};
    CHECK(keep_talk(s, five) != 0 && s.parts().size() == 2 && once(s, five) && once(s, four));
    const Talk six{{1, 20}, {2, 8}, {3, 20}, {6, 10}};
    const int64_t id6 = keep_talk(s, six);
    CHECK(s.parts().size() == 3 && once(s, six) && once(s, five) && once(s, four));
    CHECK(s.parts()[1].first == 48 && s.parts()[1].lead == 0);
    uint64_t sz = 0;
    CHECK(basalt::platform::file_size(dir + "/parts/part-" + std::to_string(id6) + ".kvtc", sz) && sz == 10 * kLayout.record_bytes);
    // an ending of its own not worth a part
    CHECK(keep_talk(s, {{1, 20}, {2, 8}, {3, 20}, {7, 2}}) == 0);
    // an ending goes on: only it is replaced
    const Talk seven{{1, 20}, {2, 8}, {3, 20}, {6, 10}, {8, 5}};
    CHECK(keep_talk(s, seven) != 0 && s.parts().size() == 3 && once(s, seven) && once(s, five) && once(s, four));
    CHECK(part_files(dir) == 3 * kFiles);
    // two talks apart have nothing to do with each other
    const Talk eight{{9, 12}};
    CHECK(keep_talk(s, eight) != 0 && s.parts().size() == 4 && once(s, eight));

    // a run that ended after a part was written and before the one it holds was deleted: the next reading does it
    std::filesystem::remove_all(dir + "-copy", ec);
    copy_parts(dir, dir + "-copy");
    const Talk nine{{9, 12}, {10, 7}};
    CHECK(keep_talk(s, nine, 30) != 0 && s.parts().size() == 4);
    copy_parts(dir + "-copy", dir);
    CHECK(part_files(dir) > 4 * kFiles);
    s.scan();
    CHECK(s.parts().size() == 4 && part_files(dir) == 4 * kFiles && once(s, nine) && once(s, seven));
    // one that ended before the meta, or in the middle of a deletion: its files are nobody's
    for (const char* ext : {".kvtc", ".pool", ".tokens", ".codec", ".meta.tmp"})
        CHECK(write_file(dir + "/parts/part-900" + ext, std::vector<uint8_t>(9, 1)));
    s.scan();
    CHECK(part_files(dir) == 5 * kFiles);
    make_old(dir);
    s.scan();
    CHECK(s.parts().size() == 4 && part_files(dir) == 4 * kFiles);

    // the order of use: the parts of a conversation that comes again are the last to go, its beginning after its ending,
    // after a restart too
    const auto last_is = [&](const PartStore& of, const Talk& talk) {
        return !of.parts().empty() && of.parts().back().shared_with(chain_of(talk)).size() > 0;
    };
    CHECK(last_is(s, nine));
    s.touch(chain_of(four));
    CHECK(last_is(s, four) && s.parts().size() == 4 && s.parts()[2].first == 20 && s.parts()[3].first == 0);
    s.close();
    PartStore t;
    CHECK(t.open(dir, layout, 1ull << 30, err));
    CHECK(last_is(t, four) && once(t, nine) && once(t, seven) && once(t, five));
    // over the budget the one longest without use goes, an ending; the conversation is kept again the next time
    const uint64_t all = part_bytes(dir);
    t.close();
    PartStore u;
    CHECK(u.open(dir, layout, all - 1, err));
    CHECK(u.parts().size() == 3 && held(u, seven) == (std::pair<int, int>(0, 1)) && once(u, five) && once(u, nine));
    CHECK(keep_talk(u, seven) != 0 && u.parts().size() == 3 && once(u, seven));
    u.close();

    // a part holds its own conversation's records and no more, whatever else the live file had in it
    std::filesystem::remove_all(dir, ec);
    PartStore x;
    CHECK(x.open(dir, layout, 1ull << 30, err));
    const auto record_blocks = [&](int64_t id) {
        uint64_t bytes = 0;
        CHECK(basalt::platform::file_size(dir + "/parts/part-" + std::to_string(id) + ".kvtc", bytes));
        return (int64_t) (bytes / kLayout.record_bytes);
    };
    const Talk book{{31, 8}, {32, 40}}, other{{33, 20}}, branch{{31, 8}, {34, 10}};
    CHECK(record_blocks(keep_talk(x, book, 17)) == 48 && once(x, book));
    CHECK(record_blocks(keep_talk(x, other)) == 20);
    const int64_t end3 = keep_talk(x, branch, 9);   // moved with the eight before its own, cut behind them
    CHECK(record_blocks(end3) == 18 && x.parts().size() == 3 && once(x, branch) && once(x, book));
    // the book is older than the other talk, but the branch goes on from it: the other talk goes first, then the branch's
    // ending, and the book last
    const auto after = [&](uint64_t budget) {
        PartStore y;
        CHECK(y.open(dir, layout, budget, err));
        const std::vector<bool> there{once(y, book), once(y, other), once(y, branch)};
        const size_t n = y.parts().size();
        y.close();
        return std::make_pair(n, there);
    };
    x.close();
    const uint64_t all_three = part_bytes(dir);
    CHECK(after(all_three - 1) == std::make_pair(size_t{2}, std::vector<bool>{true, false, true}));
    const uint64_t two_left = part_bytes(dir);
    CHECK(after(two_left - 1) == std::make_pair(size_t{1}, std::vector<bool>{true, false, false}));
    CHECK(after(part_bytes(dir) - 1).first == 0);
    // a conversation that has a little of a long part uses it, one that has only the first blocks of every talk does not
    CHECK(x.open(dir, layout, 1ull << 30, err));
    CHECK(keep_talk(x, book) != 0 && keep_talk(x, other) != 0 && last_is(x, other));
    x.touch(chain_of({{31, kLeast - 1}, {35, 50}}));
    CHECK(last_is(x, other));
    x.touch(chain_of({{31, kLeast}, {35, 50}}));
    CHECK(last_is(x, book));
    x.close();

    // tokens not known: kept as before, whole and each time; a part whose .tokens is gone is one of them
    std::filesystem::remove_all(dir, ec);
    PartStore v;
    CHECK(v.open(dir, layout, 1ull << 30, err));
    const int64_t kept = keep_talk(v, one);
    v.close();
    CHECK(basalt::platform::remove_file(dir + "/parts/part-" + std::to_string(kept) + ".tokens"));
    PartStore w;
    CHECK(w.open(dir, layout, 1ull << 30, err));
    CHECK(w.parts().size() == 1 && w.parts()[0].chain == nullptr);
    CHECK(keep_talk(w, one) != 0 && w.parts().size() == 2);
    CHECK(w.plan({}, 20) == 0);
    // an earlier build reads the first line of a meta: a part it cannot use, not one to delete as broken
    std::FILE* f = std::fopen((dir + "/parts/part-" + std::to_string(kept) + ".meta").c_str(), "r");
    char line[64] = {};
    CHECK(f != nullptr && std::fgets(line, sizeof line, f) != nullptr && std::string(line) == "0 0 0 0 0\n");
    if (f) std::fclose(f);
    w.close();
    std::filesystem::remove_all(dir, ec);
    std::filesystem::remove_all(dir + "-copy", ec);
}
}  // namespace

int main() {
    chains();
    talks();
    const std::string dir = basalt::platform::temp_dir() + "/part_store_test_" + std::to_string(basalt::platform::process_id());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::string err;

    PartStore s;
    CHECK(s.open(dir, kLayout, 1ull << 30, err));
    CHECK(s.parts().empty());
    {   // one engine per folder: a second store is refused while the first holds it
        PartStore other;
        CHECK(!other.open(dir, kLayout, 1ull << 30, err) && err.find("another engine") != std::string::npos);
    }

    // a conversation of 10 blocks kept from the live file
    CHECK(write_file(s.live_path(), records(0, 10, 0)));
    int64_t id = 0;
    const std::vector<uint16_t> k1 = keys_of(10, 100);
    CHECK(s.keep(0, 10, {}, k1, id, err));
    CHECK(id == 1);
    CHECK(s.parts().size() == 1);
    if (!s.parts().empty()) {
        const PartInfo p = s.parts()[0];
        CHECK(p.first == 0 && p.end == 10 && p.format == 3);
        std::vector<uint16_t> k;
        CHECK(s.read_keys(p, 0, 10, k) && k == k1);
        CHECK(s.read_keys(p, 3, 5, k) && k.size() == 16);
        for (int64_t i = 0; i < 16 && k.size() == 16; ++i) CHECK(k[(size_t) i] == k1[(size_t) ((i / 8 * 10 + 3) * 4 + i % 8)]);
        const int64_t want[3] = {0, 9, 6};
        std::vector<uint8_t> out(3 * kLayout.record_bytes);
        CHECK(s.read_records(p, want, 3, out.data()));
        for (int i = 0; i < 3; ++i) CHECK(record_is(out.data() + i * kLayout.record_bytes, want[i]));
        const int64_t outside = 10;
        CHECK(!s.read_records(p, &outside, 1, out.data()));
        CHECK(!s.read_keys(p, 5, 11, k));
    }

    // a format 2 part (records from its first block, no tokens)
    CHECK(write_file(dir + "/parts/part-3.kvtc", records(4, 10, 4)));
    CHECK(write_file(dir + "/parts/part-3.pool", std::vector<uint8_t>(6 * 2 * 4 * 2, 1)));
    CHECK(write_text(dir + "/parts/part-3.meta", "2 4 10 16 2 4 96 96\n"));
    // a format 1 part (records at absolute offsets, no sizes in its meta)
    CHECK(write_file(dir + "/parts/part-5.kvtc", records(2, 8, 0)));
    CHECK(write_file(dir + "/parts/part-5.pool", std::vector<uint8_t>(6 * 2 * 4 * 2, 1)));
    CHECK(write_text(dir + "/parts/part-5.meta", "2 8 16 2 4\n"));
    // another layout (record size 32): kept on disk, not searched
    CHECK(write_file(dir + "/parts/part-6.kvtc", std::vector<uint8_t>(64, 0)));
    CHECK(write_file(dir + "/parts/part-6.pool", std::vector<uint8_t>(32, 0)));
    CHECK(write_text(dir + "/parts/part-6.meta", "2 0 2 32 2 4 64 32\n"));
    // a format 2 part whose pool was cut
    CHECK(write_file(dir + "/parts/part-7.kvtc", records(0, 2, 0)));
    CHECK(write_file(dir + "/parts/part-7.pool", std::vector<uint8_t>(10, 0)));
    CHECK(write_text(dir + "/parts/part-7.meta", "2 0 2 16 2 4 32 32\n"));
    // a young leftover without a meta: may be another process's write, kept
    CHECK(write_file(dir + "/parts/part-9.pool", std::vector<uint8_t>(8, 0)));
    s.scan();
    CHECK(s.parts().size() == 3);   // part 1 and those of the earlier formats
    if (s.parts().size() == 3) {
        const PartInfo p3 = s.parts()[1], p5 = s.parts()[2];
        CHECK(p3.id == 3 && p3.format == 2 && p3.chain == nullptr);
        CHECK(p5.id == 5 && p5.format == 1 && p5.chain == nullptr);
        const int64_t b = 7;
        std::vector<uint8_t> out(kLayout.record_bytes);
        CHECK(s.read_records(p3, &b, 1, out.data()) && record_is(out.data(), 7));
        CHECK(s.read_records(p5, &b, 1, out.data()) && record_is(out.data(), 7));
    }
    uint64_t sz = 0;
    CHECK(basalt::platform::file_size(dir + "/parts/part-6.meta", sz));   // another layout stays
    CHECK(basalt::platform::file_size(dir + "/parts/part-9.pool", sz));   // a young leftover stays

    // the next id goes above every part file, the leftover's included
    CHECK(write_file(s.live_path(), records(0, 3, 0)));
    CHECK(s.keep(0, 3, {}, keys_of(3, 7), id, err));
    CHECK(id == 10);

    // a fresh store reads the same parts (once the first has let the folder go)
    s.close();
    PartStore t;
    CHECK(t.open(dir, kLayout, 1ull << 30, err));
    CHECK(t.parts().size() == 4);

    // over the budget: the unusable parts go first, then the oldest
    t.close();
    PartStore u;
    CHECK(u.open(dir, kLayout, 300, err));
    CHECK(!basalt::platform::file_size(dir + "/parts/part-6.meta", sz));   // another layout, unusable: gone
    CHECK(!basalt::platform::file_size(dir + "/parts/part-7.meta", sz));   // cut: gone
    CHECK(!u.parts().empty() && u.parts().back().id == 10);                // the newest stays

    // codec marks: a kept part is marked; an unmarked part (its codec unknown) and a part marked by another codec stay
    // on disk unsearched, and the budget deletes a part's mark with it
    {
        const std::string d2 = dir + "-marks";
        std::filesystem::remove_all(d2, ec);
        PartLayout lm = kLayout;
        lm.codec = 0xabcdef0123456789ull;
        PartStore m;
        CHECK(m.open(d2, lm, 1ull << 30, err));
        CHECK(write_file(m.live_path(), records(0, 4, 0)));
        CHECK(m.keep(0, 4, {}, keys_of(4, 3), id, err));
        std::FILE* fm = std::fopen((d2 + "/parts/part-" + std::to_string(id) + ".codec").c_str(), "r");
        char line[64] = {};
        CHECK(fm != nullptr && std::fgets(line, sizeof line, fm) != nullptr);
        if (fm) std::fclose(fm);
        CHECK(std::string(line) == "abcdef0123456789\n");
        // an unmarked part (written by a build before marks) and one marked by another codec
        CHECK(write_file(d2 + "/parts/part-20.kvtc", records(0, 2, 0)));
        CHECK(write_file(d2 + "/parts/part-20.pool", std::vector<uint8_t>(2 * 2 * 4 * 2, 0)));
        CHECK(write_text(d2 + "/parts/part-20.meta", "2 0 2 16 2 4 32 32\n"));
        CHECK(write_file(d2 + "/parts/part-21.kvtc", records(0, 2, 0)));
        CHECK(write_file(d2 + "/parts/part-21.pool", std::vector<uint8_t>(2 * 2 * 4 * 2, 0)));
        CHECK(write_text(d2 + "/parts/part-21.codec", "0000000000000001\n"));
        CHECK(write_text(d2 + "/parts/part-21.meta", "2 0 2 16 2 4 32 32\n"));
        m.scan();
        CHECK(m.parts().size() == 1);   // the kept part only
        CHECK(!basalt::platform::file_size(d2 + "/parts/part-20.codec", sz));  // unmarked: not adopted, no mark written
        CHECK(basalt::platform::file_size(d2 + "/parts/part-20.meta", sz));    // kept on disk, not searched
        CHECK(basalt::platform::file_size(d2 + "/parts/part-21.meta", sz));    // another codec: kept, not searched
        // a store without a codec reads every part of its layout and writes no mark
        m.close();
        PartStore n;
        CHECK(n.open(d2, kLayout, 1ull << 30, err));
        CHECK(n.parts().size() == 3);
        // over the budget the unsearchable part goes first, its mark with it
        n.close();
        PartStore o;
        CHECK(o.open(d2, lm, 100, err));
        CHECK(!basalt::platform::file_size(d2 + "/parts/part-21.codec", sz));
        CHECK(!basalt::platform::file_size(d2 + "/parts/part-21.meta", sz));
        std::filesystem::remove_all(d2, ec);
    }

    // live files: those of a process that has ended go at the next start, this process's own stay until its exit, and
    // an earlier build's unnamed live file stays while it is young
    {
        const std::string d3 = dir + "-live";
        std::filesystem::remove_all(d3, ec);
        std::filesystem::create_directories(d3, ec);
        CHECK(write_file(d3 + "/live-999999991.kvtc", std::vector<uint8_t>(8, 0)));
        CHECK(write_file(d3 + "/live-999999991-L3.bin", std::vector<uint8_t>(8, 0)));
        CHECK(write_file(live_records_path(d3), std::vector<uint8_t>(8, 0)));
        CHECK(write_file(live_layer_path(d3, 0), std::vector<uint8_t>(8, 0)));
        CHECK(write_file(d3 + "/kv-archive-L0.bin", std::vector<uint8_t>(8, 0)));
        CHECK(write_file(d3 + "/notes.txt", std::vector<uint8_t>(8, 0)));
        remove_stale_live_files(d3);
        CHECK(!basalt::platform::file_size(d3 + "/live-999999991.kvtc", sz));
        CHECK(!basalt::platform::file_size(d3 + "/live-999999991-L3.bin", sz));
        CHECK(basalt::platform::file_size(live_records_path(d3), sz));
        CHECK(basalt::platform::file_size(live_layer_path(d3, 0), sz));
        CHECK(basalt::platform::file_size(d3 + "/kv-archive-L0.bin", sz));   // young: may be a running old build's
        CHECK(basalt::platform::file_size(d3 + "/notes.txt", sz));           // not an archive file
        remove_own_live_files(d3);
        CHECK(!basalt::platform::file_size(live_records_path(d3), sz));
        CHECK(!basalt::platform::file_size(live_layer_path(d3, 0), sz));
        CHECK(basalt::platform::file_size(d3 + "/notes.txt", sz));
        std::filesystem::remove_all(d3, ec);
    }
    std::filesystem::remove_all(dir, ec);
    if (failures == 0) std::printf("part_store_test: ok\n");
    return failures == 0 ? 0 : 1;
}
