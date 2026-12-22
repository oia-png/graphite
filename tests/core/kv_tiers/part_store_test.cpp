// The parts folder of the K/V archive (part_store.hpp): a conversation kept from the live records file reads back its
// keys and records (format 2, records from the part's first block), a format 1 part reads its records at their
// absolute offsets, parts of another layout and cut parts are left out of the search but kept on disk, a part whose
// pool is cut is left out, ids go above every part file in the folder, the budget drops the unusable parts first and
// then the oldest, a second store is refused while the first holds the folder, a fresh store reads the same parts back,
// the codec marks are written and checked (an unmarked part is not searched), and the
// live files of ended processes go while this process's stay until its exit.
#include "basalt/core/kv_tiers/part_store.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <cstdio>
#include <cstdint>
#include <filesystem>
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
}  // namespace

int main() {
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

    // a conversation of blocks [4, 10) kept from the live file
    CHECK(write_file(s.live_path(), records(4, 10, 4)));
    int64_t id = 0;
    const std::vector<uint16_t> k1 = keys_of(6, 100);
    CHECK(s.keep(4, 10, k1, id, err));
    CHECK(id == 1);
    CHECK(s.parts().size() == 1);
    if (!s.parts().empty()) {
        const PartInfo p = s.parts()[0];
        CHECK(p.first == 4 && p.end == 10 && p.format == 2);
        std::vector<uint16_t> k;
        CHECK(s.read_keys(p, k) && k == k1);
        const int64_t want[3] = {4, 9, 6};
        std::vector<uint8_t> out(3 * kLayout.record_bytes);
        CHECK(s.read_records(p, want, 3, out.data()));
        for (int i = 0; i < 3; ++i) CHECK(record_is(out.data() + i * kLayout.record_bytes, want[i]));
        const int64_t outside = 10;
        CHECK(!s.read_records(p, &outside, 1, out.data()));
    }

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
    CHECK(s.parts().size() == 2);   // part 1 and the format 1 part 5
    if (s.parts().size() == 2) {
        const PartInfo p5 = s.parts()[1];
        CHECK(p5.id == 5 && p5.format == 1);
        const int64_t b = 7;
        std::vector<uint8_t> out(kLayout.record_bytes);
        CHECK(s.read_records(p5, &b, 1, out.data()) && record_is(out.data(), 7));
    }
    uint64_t sz = 0;
    CHECK(basalt::platform::file_size(dir + "/parts/part-6.meta", sz));   // another layout stays
    CHECK(basalt::platform::file_size(dir + "/parts/part-9.pool", sz));   // a young leftover stays

    // the next id goes above every part file, the leftover's included
    CHECK(write_file(s.live_path(), records(0, 3, 0)));
    CHECK(s.keep(0, 3, keys_of(3, 7), id, err));
    CHECK(id == 10);

    // a fresh store reads the same parts (once the first has let the folder go)
    s.close();
    PartStore t;
    CHECK(t.open(dir, kLayout, 1ull << 30, err));
    CHECK(t.parts().size() == 3);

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
        CHECK(m.keep(0, 4, keys_of(4, 3), id, err));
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
