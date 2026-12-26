// The reads a magnifier's choice makes beside a decode window (record_reads.hpp): every piece lands where it should with no,
// one and many readers, out of a file still open for writing; a piece past the file's end fails alone, after a second try;
// a piece that fails once is read; cancel() returns when no read is under way, starts no queued one and takes none until
// clear(); the object is used again and again; stop() with queued pieces ends.
#include "basalt/core/kv_tiers/record_reads.hpp"
#include "basalt/platform/file.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

using namespace basalt::core::kv_tiers;
using Piece = RecordReads::Piece;

namespace {
int failures = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++failures;                                                       \
        }                                                                     \
    } while (0)

constexpr uint32_t kRec = 2304;
constexpr int kRecords = 600;

uint8_t value(int record, uint32_t byte) { return (uint8_t) (record * 31 + byte * 7 + (byte >> 8)); }

// pieces of one to five neighbouring records each, from `fd`
std::vector<Piece> pieces_of(int fd, std::vector<uint8_t>& out, int records) {
    out.assign((size_t) records * kRec, 0xee);
    std::vector<Piece> p;
    for (int r = 0; r < records;) {
        const int n = std::min(1 + r % 5, records - r);
        Piece q;
        q.fd = fd;
        q.off = (uint64_t) r * kRec;
        q.dst = out.data() + (size_t) r * kRec;
        q.bytes = (uint32_t) n * kRec;
        q.layer = 3;
        q.first = r;
        q.n = n;
        p.push_back(q);
        r += n;
    }
    return p;
}

bool right(const std::vector<uint8_t>& out, int records) {
    for (int r = 0; r < records; ++r)
        for (uint32_t b = 0; b < kRec; ++b)
            if (out[(size_t) r * kRec + b] != value(r, b)) return false;
    return true;
}

void reads(int fd, int threads) {
    RecordReads rr;
    CHECK(rr.start(threads));
    std::vector<uint8_t> out;
    for (int round = 0; round < 20; ++round) {
        rr.clear();
        const std::vector<Piece> p = pieces_of(fd, out, kRecords);
        const uint64_t before = rr.landed();
        const size_t half = p.size() / 2;   // the readers begin while more is on its way
        rr.add(p.data(), half);
        rr.add(p.data() + half, p.size() - half);
        rr.finish();
        CHECK(rr.failed().empty() && right(out, kRecords));
        CHECK(rr.landed() - before == p.size());
    }
    // a piece past the end among good ones
    rr.clear();
    std::vector<Piece> p = pieces_of(fd, out, kRecords);
    p[7].off = (uint64_t) kRecords * kRec - 100;
    p[7].layer = 9;
    rr.add(p.data(), p.size());
    rr.finish();
    CHECK(rr.failed().size() == 1 && rr.failed()[0].layer == 9 && rr.failed()[0].first == p[7].first &&
          rr.failed()[0].n == p[7].n);
    // nothing to do: at once
    rr.clear();
    rr.finish();
    CHECK(rr.failed().empty());
    rr.cancel();
    rr.finish();
}

void second_try() {
    std::atomic<int> calls{0}, first{0};
    RecordReads rr;
    CHECK(rr.start(4, [&](int, void* dst, uint64_t n, uint64_t off) {
        ++calls;
        if (off == 0 && first++ == 0) return false;   // the first piece fails once, the second always
        if (off == 64) return false;
        std::memset(dst, 5, (size_t) n);
        return true;
    }));
    std::vector<uint8_t> out(64 * 8, 0);
    std::vector<Piece> p(8);
    for (int i = 0; i < 8; ++i) p[(size_t) i] = {1, (uint64_t) i * 64, out.data() + i * 64, 64, 0, i, 1};
    rr.clear();
    rr.add(p.data(), p.size());
    rr.finish();
    CHECK(calls.load() == 10);   // eight pieces, two of them twice
    CHECK(rr.failed().size() == 1 && rr.failed()[0].first == 1);
    CHECK(out[0] == 5 && out[64] == 0 && out[128] == 5);
}

void cancel() {
    std::atomic<bool> hold{true};
    std::atomic<int> begun{0}, ended{0};
    RecordReads rr;
    CHECK(rr.start(3, [&](int, void*, uint64_t, uint64_t) {
        ++begun;
        while (hold.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        ++ended;
        return true;
    }));
    std::vector<uint8_t> out(100 * 64);
    std::vector<Piece> p(100);
    for (int i = 0; i < 100; ++i) p[(size_t) i] = {1, (uint64_t) i * 64, out.data() + i * 64, 64, 0, i, 1};
    rr.clear();
    rr.add(p.data(), p.size());
    while (begun.load() < 3) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    std::thread release([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        CHECK(ended.load() == 0);
        hold = false;
    });
    rr.cancel();
    CHECK(begun.load() == 3 && ended.load() == 3);   // those under way ended, no queued one began
    release.join();
    rr.add(p.data(), p.size());   // whoever has not heard of it yet
    rr.finish();
    CHECK(begun.load() == 3);
    rr.clear();
    rr.add(p.data(), p.size());
    rr.finish();
    CHECK(begun.load() == 103 && ended.load() == 103);
    // the end with pieces still queued: those under way are waited for, the rest is not read
    hold = true;
    rr.clear();
    rr.add(p.data(), p.size());
    while (begun.load() < 106) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    std::thread later([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        hold = false;
    });
    rr.stop();
    later.join();
    CHECK(begun.load() == 106 && ended.load() == 106);
    rr.stop();   // a second time: nothing
    CHECK(rr.start(1));   // and it can begin again
}
}  // namespace

int main() {
    std::error_code ec;
    const std::filesystem::path path = std::filesystem::temp_directory_path(ec) / "record_reads_test.bin";
    std::FILE* f = std::fopen(path.string().c_str(), "w+b");
    if (f == nullptr) {
        std::fprintf(stderr, "cannot create %s\n", path.string().c_str());
        return 2;
    }
    std::vector<uint8_t> rec(kRec);
    for (int r = 0; r < kRecords; ++r) {
        for (uint32_t b = 0; b < kRec; ++b) rec[b] = value(r, b);
        std::fwrite(rec.data(), 1, rec.size(), f);
    }
    CHECK(std::fflush(f) == 0);   // still open for writing, as the tiers' files are
    const int fd = basalt::platform::open_fd_utf8(path.string());
    CHECK(fd >= 0);
    for (int threads : {0, 1, 15}) reads(fd, threads);
    second_try();
    cancel();
    basalt::platform::close_fd(fd);
    std::fclose(f);
    std::filesystem::remove(path, ec);
    if (failures == 0) std::printf("record_reads_test: ok\n");
    return failures == 0 ? 0 : 1;
}
