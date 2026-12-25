// tests/core/file_reads_test.cpp - FileReads lands every blob byte for byte, whatever its alignment (no GPU).
#include "basalt/core/file_reads.hpp"

#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifndef BASALT_TEST_TMPDIR
#define BASALT_TEST_TMPDIR "."
#endif

static int g_fail = 0;
#define CHECK(c)                                                       \
    do {                                                               \
        if (!(c)) {                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                  \
        }                                                              \
    } while (0)

using basalt::core::FileReads;

int main() {
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/file_reads_test.bin";
    constexpr size_t kBytes = (9u << 20) + 12345;   // not a multiple of the alignment: the last blob ends mid-page
    std::vector<uint8_t> data(kBytes);
    std::mt19937 rng(7);
    for (uint8_t& b : data) b = (uint8_t) rng();
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        CHECK(f && std::fwrite(data.data(), 1, data.size(), f) == data.size());
        if (f) std::fclose(f);
    }
    const int fd = basalt::platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    FileReads reads;
    std::string err;
    CHECK(reads.open(path, fd, err));
    std::printf("file_reads_test: %s\n", reads.unbuffered() ? "unbuffered" : "through the file cache");

    // blobs at aligned and unaligned offsets, shorter and longer than a piece, one ending at the end of the file
    const uint64_t offs[] = {0, 4096, 1, 4095, 123457, (3u << 20) - 7, kBytes - 2500000, kBytes - 777};
    const uint64_t lens[] = {4096, 1u << 20, 2500001, 10, (1u << 20) + 1, 3333333, 2500000, 777};
    for (int round = 0; round < 3; ++round) {
        std::vector<std::vector<uint8_t>> dst;
        std::vector<FileReads::Blob> blobs;
        for (size_t i = 0; i < sizeof(offs) / sizeof(offs[0]); ++i) dst.emplace_back(lens[i], 0);
        for (size_t i = 0; i < dst.size(); ++i) blobs.push_back({offs[i], lens[i], dst[i].data()});
        reads.start(blobs);
        CHECK(reads.busy());
        CHECK(reads.wait(err));
        CHECK(!reads.busy());
        for (size_t i = 0; i < dst.size(); ++i) CHECK(std::memcmp(dst[i].data(), data.data() + offs[i], lens[i]) == 0);
    }
    // a blob past the end of the file fails the batch, and the next batch works again
    std::vector<uint8_t> past(100);
    reads.start({{kBytes - 50, 100, past.data()}});
    CHECK(!reads.wait(err));
    std::vector<uint8_t> again(5000);
    reads.start({{10, 5000, again.data()}});
    CHECK(reads.wait(err));
    CHECK(std::memcmp(again.data(), data.data() + 10, 5000) == 0);
    CHECK(reads.wait(err));   // nothing out: returns at once

    // the same blobs read around the file cache, as a split stage or a peer tier sized by itself refills them (on
    // Windows too): the misaligned pieces go through the staging buffer and the last one is a short read at the end of
    // the file; by the stream's thread and by the caller
    for (const bool driven : {false, true}) {
        FileReads around;
        CHECK(around.open(path, fd, err, /*mapped_elsewhere=*/false, 0, 0, 0, driven));
        CHECK(around.is_open() && around.driven() == driven);
        std::printf("file_reads_test: refills %s\n", around.unbuffered() ? "unbuffered" : "through the file cache");
        std::vector<std::vector<uint8_t>> dst;
        std::vector<FileReads::Blob> blobs;
        for (size_t i = 0; i < sizeof(offs) / sizeof(offs[0]); ++i) dst.emplace_back(lens[i], 0);
        for (size_t i = 0; i < dst.size(); ++i) blobs.push_back({offs[i], lens[i], dst[i].data()});
        around.start(blobs);
        CHECK(around.wait(err));
        for (size_t i = 0; i < dst.size(); ++i) CHECK(std::memcmp(dst[i].data(), data.data() + offs[i], lens[i]) == 0);

        // a caller that owns the page ends around its destination: a blob that lies in its page as it does in the file's
        // lands in place, ends and all; one that lies elsewhere comes through the staging buffer and nothing beside it is
        // written; the pages next to either stay as they were
        for (const size_t shift : {(size_t) 0, (size_t) 100}) {
            constexpr size_t kPage = 4096;
            constexpr uint8_t kMark = 0xA5;
            std::vector<uint8_t*> room;
            std::vector<size_t> at, size;
            blobs.clear();
            for (size_t i = 0; i < dst.size(); ++i) {
                at.push_back(kPage + (offs[i] + shift) % kPage);
                size.push_back((at[i] + lens[i] + kPage - 1) / kPage * kPage + kPage);
                room.push_back((uint8_t*) basalt::platform::alloc_aligned(size[i], kPage));
                std::memset(room[i], kMark, size[i]);
                blobs.push_back({offs[i], lens[i], room[i] + at[i], /*around=*/true});
            }
            around.start(blobs);
            CHECK(around.wait(err));
            for (size_t i = 0; i < room.size(); ++i) {
                CHECK(std::memcmp(room[i] + at[i], data.data() + offs[i], lens[i]) == 0);
                const bool in_place = shift == 0 && around.unbuffered();
                const size_t from = in_place ? kPage : at[i], to = in_place ? size[i] - kPage : at[i] + lens[i];
                CHECK(std::all_of(room[i], room[i] + from, [](uint8_t b) { return b == kMark; }));
                CHECK(std::all_of(room[i] + to, room[i] + size[i], [](uint8_t b) { return b == kMark; }));
                if (in_place) CHECK(std::memcmp(room[i] + kPage, data.data() + (offs[i] - (at[i] - kPage)), at[i] - kPage) == 0);
                basalt::platform::free_aligned(room[i]);
            }
        }
    }

    // the direct path: 4096-aligned offsets, lengths and destinations land in place, no staging copy
    const std::string apath = std::string(BASALT_TEST_TMPDIR) + "/file_reads_test_aligned.bin";
    constexpr size_t kABytes = 6u << 20;   // a whole number of pages: every blob can go direct
    std::vector<uint8_t> adata(kABytes);
    for (uint8_t& b : adata) b = (uint8_t) rng();
    {
        std::FILE* f = std::fopen(apath.c_str(), "wb");
        CHECK(f && std::fwrite(adata.data(), 1, adata.size(), f) == adata.size());
        if (f) std::fclose(f);
    }
    const int afd = basalt::platform::open_fd_utf8(apath);
    CHECK(afd >= 0);
    FileReads areads;
    CHECK(areads.open(apath, afd, err, /*mapped_elsewhere=*/false));   // direct on Windows too
    const uint64_t aoffs[] = {0, 4096, 1u << 20, kABytes - (2u << 20)};
    const uint64_t alens[] = {4096, (1u << 20) + 4096, 2u << 20, 2u << 20};   // multiples of 4096; the last ends at EOF
    std::vector<uint8_t*> adst;
    for (size_t i = 0; i < sizeof(alens) / sizeof(alens[0]); ++i)
        adst.push_back((uint8_t*) basalt::platform::alloc_aligned(alens[i], 4096));
    std::vector<FileReads::Blob> ablobs;
    for (size_t i = 0; i < adst.size(); ++i) ablobs.push_back({aoffs[i], alens[i], adst[i]});
    areads.start(ablobs);
    CHECK(areads.wait(err));
    for (size_t i = 0; i < adst.size(); ++i) {
        CHECK(std::memcmp(adst[i], adata.data() + aoffs[i], alens[i]) == 0);
        basalt::platform::free_aligned(adst[i]);
    }
    // a direct candidate past the end of the file fails the batch, and the next batch works again
    uint8_t* past_al = (uint8_t*) basalt::platform::alloc_aligned(8192, 4096);
    areads.start({{kABytes - 4096, 8192, past_al}});
    CHECK(!areads.wait(err));
    basalt::platform::free_aligned(past_al);
    uint8_t* again_al = (uint8_t*) basalt::platform::alloc_aligned(4096, 4096);
    areads.start({{0, 4096, again_al}});
    CHECK(areads.wait(err));
    CHECK(std::memcmp(again_al, adata.data(), 4096) == 0);
    basalt::platform::free_aligned(again_al);
    // an empty batch completes at once
    areads.start({});
    CHECK(areads.wait(err));

    // the stream: blobs queued in the later lane, then urgent ones; each lands whole with its ticket, a hurried one too,
    // and a dropped one that had not started is never written (direct and through the cache)
    FileReads dreads;   // ... and by the caller's own turns
    CHECK(dreads.open(apath, afd, err, /*mapped_elsewhere=*/false, 0, 0, 0, /*driven=*/true));
    for (FileReads* r : {&reads, &areads, &dreads}) {
        const bool al = r != &reads;
        const std::vector<uint8_t>& src = al ? adata : data;
        const uint64_t piece = 1u << 20;
        std::vector<uint8_t*> dst;
        std::vector<uint64_t> tk, off;
        for (int i = 0; i < 5; ++i) {   // later: four pieces each where the file has room
            const uint64_t o = al ? (uint64_t) (i % 2) * piece : (uint64_t) i * 1000 + 3;
            off.push_back(o);
            dst.push_back((uint8_t*) basalt::platform::alloc_aligned(2 * piece, 4096));
            std::memset(dst.back(), 0, 2 * piece);
            tk.push_back(r->submit({o, 2 * piece, dst.back()}, false));
        }
        for (int i = 0; i < 2; ++i) {   // urgent
            const uint64_t o = al ? (uint64_t) (i + 2) * piece : (uint64_t) i * 777 + 11;
            off.push_back(o);
            dst.push_back((uint8_t*) basalt::platform::alloc_aligned(2 * piece, 4096));
            std::memset(dst.back(), 0, 2 * piece);
            tk.push_back(r->submit({o, 2 * piece, dst.back()}, true));
        }
        r->hurry(tk[4]);
        const bool dropped = r->drop(tk[3]);   // dropped only when it had not started
        for (int i : {5, 6, 4}) {
            CHECK(r->wait_for(tk[(size_t) i], err));
            CHECK(r->landed(tk[(size_t) i]));
            CHECK(std::memcmp(dst[(size_t) i], src.data() + off[(size_t) i], 2 * piece) == 0);
        }
        for (size_t i = 0; i < dst.size(); ++i) {
            CHECK(r->wait_for(tk[i], err));   // (a dropped one at once)
            CHECK(r->landed(tk[i]));
            if (i == 3 && dropped) {
                bool zero = true;
                for (uint64_t b = 0; b < 2 * piece && zero; ++b) zero = dst[i][b] == 0;
                CHECK(zero);
            } else {
                CHECK(std::memcmp(dst[i], src.data() + off[i], 2 * piece) == 0);
            }
            basalt::platform::free_aligned(dst[i]);
        }
        std::printf("file_reads_test: stream %s, the later blob %s\n", r == &dreads ? "driven" : al ? "direct" : "cached",
                    dropped ? "dropped" : "already reading");
    }
    CHECK(reads.blobs_read() > 0 && reads.bytes_read() > 0);

    // a caller that works on its blobs as they land: each wait returns with at least one more, whose bytes are all there
    // at that moment, until none is left; a blob already in place (ticket 0) counts at once, one with no place (kNone)
    // never; at several depths and piece sizes, the odd one rounded down to the alignment
    struct Case {
        int depth;
        uint32_t piece, want;
    };
    const Case cases[] = {{0, 0, FileReads::kPiece}, {4, 65536, 65536}, {2, 100000, 98304}, {1, 1, 4096}, {32, 1u << 30, FileReads::kMaxPiece},
                          {3, FileReads::kMaxPiece, FileReads::kMaxPiece}};
    for (const auto& [depth, piece, want_piece] : cases) for (const bool driven : {false, true}) {
        FileReads r;
        CHECK(r.open(apath, afd, err, /*mapped_elsewhere=*/false, depth, piece, 0, driven));
        CHECK(r.piece() == want_piece);
        CHECK(r.depth() == std::min<int>(depth > 0 ? depth : FileReads::kMaxDepth, (int) (FileReads::kMaxFlight / want_piece)));
        constexpr int kN = 6;
        constexpr uint64_t kBlob = 816 * 1024;   // no whole number of the larger pieces
        std::vector<uint8_t*> dst;
        std::vector<uint64_t> tk;
        for (int i = 0; i < kN; ++i) {
            dst.push_back((uint8_t*) basalt::platform::alloc_aligned(kBlob, 4096));
            std::memset(dst.back(), 0, kBlob);
            tk.push_back(r.submit({(uint64_t) i * kBlob, kBlob, dst.back()}, i % 3 != 2));   // two of three urgent
        }
        tk.push_back(0);
        tk.push_back(FileReads::kNone);
        std::vector<uint8_t> in(tk.size(), 0), seen(tk.size(), 0);
        int total = 0;
        for (int got; (got = r.wait_some(tk.data(), (int) tk.size(), in.data(), false, err)) != 0;) {
            CHECK(got > 0);
            if (got < 0) break;
            total += got;
            for (int i = 0; i < kN; ++i) {
                if (!in[(size_t) i] || seen[(size_t) i]) continue;
                seen[(size_t) i] = 1;
                CHECK(r.landed(tk[(size_t) i]));
                CHECK(std::memcmp(dst[(size_t) i], adata.data() + (size_t) i * kBlob, kBlob) == 0);
            }
        }
        CHECK(total == kN + 1);
        CHECK(in[kN] == 1 && in[kN + 1] == 0);
        // all of them at once
        for (int i = 0; i < kN; ++i) tk[(size_t) i] = r.submit({(uint64_t) i * kBlob, kBlob, dst[(size_t) i]}, true);
        std::fill(in.begin(), in.end(), (uint8_t) 0);
        CHECK(r.wait_some(tk.data(), kN, in.data(), true, err) == kN);
        // one that cannot be read: the wait says so and keeps saying so until the caller settles that ticket
        const uint64_t bad = r.submit({kABytes - 4096, 8192, dst[0]}, false);
        const uint64_t pair[2] = {tk[1], bad};
        uint8_t mark[2] = {1, 0};
        CHECK(r.wait_some(pair, 2, mark, false, err) == -1);
        CHECK(r.state(bad) == FileReads::State::failed && !r.landed(bad));
        CHECK(!r.wait_for(bad, err));
        CHECK(r.wait_for(bad, err));
        for (uint8_t* d : dst) basalt::platform::free_aligned(d);
    }

    // the later lane holds back: with more of its bytes queued than it may have in flight, urgent blobs that come after
    // land before the queued ones are through, and a later blob whose turn has not come can still be taken back
    for (const bool driven : {false, true}) {
        FileReads r;
        CHECK(r.open(apath, afd, err, /*mapped_elsewhere=*/false, 0, 0, 0, driven));
        std::vector<uint8_t*> dst;
        std::vector<uint64_t> later;
        for (int i = 0; i < 16; ++i) {
            dst.push_back((uint8_t*) basalt::platform::alloc_aligned(2u << 20, 4096));
            later.push_back(r.submit({(uint64_t) (i % 3) << 21, 2u << 20, dst.back()}, false));
        }
        uint8_t* now = (uint8_t*) basalt::platform::alloc_aligned(1u << 20, 4096);
        const uint64_t t = r.submit({1u << 20, 1u << 20, now}, true);
        CHECK(r.wait_for(t, err));
        CHECK(std::memcmp(now, adata.data() + (1u << 20), 1u << 20) == 0);
        int back = 0;
        for (const uint64_t l : later) back += r.drop(l);
        for (const uint64_t l : later) CHECK(r.wait_for(l, err));
        std::printf("file_reads_test: %d of 16 later blobs taken back behind an urgent one\n", back);
        for (uint8_t* d : dst) basalt::platform::free_aligned(d);
        basalt::platform::free_aligned(now);
    }

    // a driven stream: a turn without waiting sends the pieces out, and later turns alone bring the blob in; several
    // threads at once, each with blobs of its own, take each other's pieces in; the file opened again in between
    {
        FileReads r;
        CHECK(r.open(apath, afd, err, /*mapped_elsewhere=*/false, 6, 256u << 10, 0, /*driven=*/true));
        uint8_t* one = (uint8_t*) basalt::platform::alloc_aligned(2u << 20, 4096);
        const uint64_t t = r.submit({1u << 20, 2u << 20, one}, true);
        CHECK(r.state(t) == FileReads::State::reading);
        for (int i = 0; i < 100000000 && !r.landed(t); ++i) r.drive();
        CHECK(r.landed(t) && std::memcmp(one, adata.data() + (1u << 20), 2u << 20) == 0);
        basalt::platform::free_aligned(one);
        r.reopen();
        CHECK(r.is_open() && r.unbuffered());
        std::vector<std::thread> callers;
        std::atomic<int> bad{0};
        for (int c = 0; c < 4; ++c)
            callers.emplace_back([&, c] {
                std::mt19937 rr(100 + c);
                std::vector<uint8_t*> d;
                for (int i = 0; i < 3; ++i) d.push_back((uint8_t*) basalt::platform::alloc_aligned(1u << 20, 4096));
                for (int turn = 0; turn < 60; ++turn) {
                    uint64_t tk[3], at[3], len[3];
                    for (int i = 0; i < 3; ++i) {
                        // whole pages, or a run that starts and ends inside them (through a staging buffer)
                        const bool odd = rr() % 3 == 0;
                        at[i] = odd ? rr() % (kABytes - (1u << 20)) : rr() % ((kABytes >> 12) - 256) << 12;
                        len[i] = odd ? 1 + rr() % (1u << 20) : (1 + rr() % 256) << 12;
                        tk[i] = r.submit({at[i], len[i], d[(size_t) i]}, i != 2);
                    }
                    uint8_t in[3] = {};
                    std::string e;
                    if (r.wait_some(tk, 3, in, turn % 2 == 0, e) <= 0) ++bad;
                    for (int i = 0; i < 3; ++i) {
                        if (!r.wait_for(tk[i], e)) ++bad;
                        if (std::memcmp(d[(size_t) i], adata.data() + at[i], len[i]) != 0) ++bad;
                    }
                }
                for (uint8_t* p : d) basalt::platform::free_aligned(p);
            });
        for (std::thread& c : callers) c.join();
        CHECK(bad == 0);
        std::printf("file_reads_test: driven by four threads, %lld blobs\n", (long long) r.blobs_read());
    }

    // a thread that took its reads in here before and now spins on something else does not keep them from another
    {
        FileReads r;
        CHECK(r.open(apath, afd, err, /*mapped_elsewhere=*/false, 0, 0, 0, /*driven=*/true));
        uint8_t* first = (uint8_t*) basalt::platform::alloc_aligned(1u << 20, 4096);
        uint8_t* second = (uint8_t*) basalt::platform::alloc_aligned(1u << 20, 4096);
        std::atomic<int> step{0};
        std::thread busy([&] {
            std::string e;
            step = r.wait_for(r.submit({0, 1u << 20, first}, true), e) ? 1 : 2;
            while (step != 3) basalt::platform::cpu_relax();
        });
        while (step == 0) std::this_thread::yield();
        CHECK(step == 1);
        const uint64_t t = r.submit({1u << 20, 1u << 20, second}, true);
        const auto t0 = std::chrono::steady_clock::now();
        while (!r.landed(t) && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5)) r.drive();
        CHECK(r.landed(t) && std::memcmp(second, adata.data() + (1u << 20), 1u << 20) == 0);
        step = 3;
        busy.join();
        CHECK(r.wait_for(t, err));
        basalt::platform::free_aligned(first);
        basalt::platform::free_aligned(second);
    }

    basalt::platform::close_fd(afd);
    std::remove(apath.c_str());
    basalt::platform::close_fd(fd);
    std::remove(path.c_str());
    if (g_fail) return 1;
    std::printf("file_reads_test: ok\n");
    return 0;
}
