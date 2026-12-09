// The parts folder of the K/V archive (part_store.hpp): a conversation kept from the live records file reads back its
// keys and records (format 2, records from the part's first block), a format 1 part reads its records at their
// absolute offsets, parts of another layout and cut parts are left out of the search but kept on disk, a part whose
// pool is cut is left out, ids go above every part file in the folder, the budget drops the unusable parts first and
// then the oldest, and a fresh store reads the same parts back.
#include "basalt/core/kv_archive/part_store.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

using namespace basalt::core::kv_archive;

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

    // a fresh store reads the same parts
    PartStore t;
    CHECK(t.open(dir, kLayout, 1ull << 30, err));
    CHECK(t.parts().size() == 3);

    // over the budget: the unusable parts go first, then the oldest
    PartStore u;
    CHECK(u.open(dir, kLayout, 300, err));
    CHECK(!basalt::platform::file_size(dir + "/parts/part-6.meta", sz));   // another layout, unusable: gone
    CHECK(!basalt::platform::file_size(dir + "/parts/part-7.meta", sz));   // cut: gone
    CHECK(!u.parts().empty() && u.parts().back().id == 10);                // the newest stays

    std::filesystem::remove_all(dir, ec);
    if (failures == 0) std::printf("part_store_test: ok\n");
    return failures == 0 ? 0 : 1;
}
