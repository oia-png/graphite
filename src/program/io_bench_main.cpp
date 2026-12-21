// src/program/io_bench_main.cpp - basalt-io-bench FILE: the drive's rate for expert-sized random reads, the way an SSD
// expert tier would issue them (docs/design/expert-lookahead.md): unbuffered, asynchronous (platform::DirectFile), blobs
// of a pack's experts section at random, split in pieces like core::FileReads, at several depths in turn; then the
// latency of a lone read after the drive sat idle. Reads only. Run it with nothing else on the drive.
#include "basalt/core/model_format.hpp"
#include "basalt/platform/direct_file.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace pf = basalt::platform;
namespace core = basalt::core;

constexpr uint64_t kAlign = pf::DirectFile::alignment();

struct Options {
    std::string path, section = "experts";
    uint64_t offset = 0, bytes = 0;   // an explicit region instead of the section
    uint64_t blob = 1769488;          // Qwen4-35B-A3B's routed expert
    std::vector<int> depths = {8, 16, 32, 64};
    double seconds = 60;
    uint32_t piece = 1u << 20;
    double idle_s = 5;
    int idle_reads = 5;
    uint64_t seed = 1;
};

std::vector<int> parse_list(const char* s) {
    std::vector<int> out;
    for (const char* p = s; *p;) {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) break;
        out.push_back((int) v);
        p = *end == ',' ? end + 1 : end;
    }
    return out;
}

void usage() {
    std::printf(
        "basalt-io-bench FILE [options]: random expert-sized unbuffered reads at several depths\n"
        "  --section NAME   the pack's section to read (default experts)\n"
        "  --offset B --bytes B   a region of FILE instead (any file)\n"
        "  --blob B         bytes of one read target, an expert blob (default 1769488, Qwen4-35B-A3B)\n"
        "  --depths A,B,..  reads in flight, in turn (default 8,16,32,64)\n"
        "  --seconds S      per depth (default 60)\n"
        "  --piece-kib K    a blob's pieces, each one read (default 1024, as the engine's file reads)\n"
        "  --idle-s S --idle-reads N   lone reads after S seconds idle (default 5, 5)\n");
}

/// The section `name` of a one-file pack (or part 1's own): its offset and bytes.
bool find_section(const std::string& path, const std::string& name, uint64_t& off, uint64_t& bytes, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { err = "cannot read " + path; return false; }
    core::FileHeader h{};
    bool ok = std::fread(&h, sizeof h, 1, f) == 1 && std::memcmp(h.magic, core::kModelMagic, 8) == 0 &&
              h.n_sections <= core::kMaxSections;
    std::vector<core::SectionEntry> s(ok ? h.n_sections : 0);
    ok = ok && std::fread(s.data(), sizeof(core::SectionEntry), s.size(), f) == s.size();
    std::fclose(f);
    if (!ok) { err = path + " is not a .basalt pack (give --offset and --bytes)"; return false; }
    for (const core::SectionEntry& e : s) {
        if (std::strncmp(e.name, name.c_str(), sizeof e.name) != 0) continue;
        if (e.part != h.part) { err = "section " + name + " lives in part " + std::to_string(e.part + 1) + " of the pack"; return false; }
        off = e.offset;
        bytes = e.bytes;
        return true;
    }
    err = path + " has no section " + name;
    return false;
}

struct Blob {
    uint8_t* buf = nullptr;
    int left = 0;          // pieces in flight
    double t0 = 0;
    bool busy = false;
};

double pctile(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t) (p * (double) (v.size() - 1) + 0.5))];
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "basalt-io-bench: %s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { usage(); return 0; }
        else if (a == "--section") o.section = val();
        else if (a == "--offset") o.offset = std::strtoull(val(), nullptr, 10);
        else if (a == "--bytes") o.bytes = std::strtoull(val(), nullptr, 10);
        else if (a == "--blob") o.blob = std::strtoull(val(), nullptr, 10);
        else if (a == "--depths") o.depths = parse_list(val());
        else if (a == "--seconds") o.seconds = std::atof(val());
        else if (a == "--piece-kib") o.piece = (uint32_t) std::atoi(val()) * 1024u;
        else if (a == "--idle-s") o.idle_s = std::atof(val());
        else if (a == "--idle-reads") o.idle_reads = std::atoi(val());
        else if (a == "--seed") o.seed = std::strtoull(val(), nullptr, 10);
        else if (!a.empty() && a[0] == '-') { std::fprintf(stderr, "basalt-io-bench: unknown option %s\n", a.c_str()); return 2; }
        else o.path = a;
    }
    if (o.path.empty() || o.blob == 0 || o.depths.empty() || o.piece < kAlign || o.piece % kAlign != 0) { usage(); return 2; }
    std::string err;
    uint64_t off = o.offset, bytes = o.bytes;
    if (bytes == 0 && !find_section(o.path, o.section, off, bytes, err)) { std::fprintf(stderr, "basalt-io-bench: %s\n", err.c_str()); return 1; }
    const uint64_t n_blobs = bytes / o.blob;
    if (n_blobs < 2) { std::fprintf(stderr, "basalt-io-bench: the region holds fewer than two blobs\n"); return 1; }
    pf::DirectFile f;
    if (!f.open(o.path, err, 0, /*mapped_elsewhere=*/false)) { std::fprintf(stderr, "basalt-io-bench: %s\n", err.c_str()); return 1; }
    std::printf("basalt-io-bench %s\n  region %.2f GiB at %llu, %llu blobs of %llu B, pieces of %u KiB, %s\n", o.path.c_str(),
                (double) bytes / 1073741824.0, (unsigned long long) off, (unsigned long long) n_blobs,
                (unsigned long long) o.blob, o.piece / 1024, f.bypasses_cache() ? "unbuffered" : "THROUGH THE FILE CACHE");
    const uint64_t span = o.blob + 2 * kAlign;   // a blob rounded out to whole pages on both ends
    std::mt19937_64 rng(o.seed);
    std::uniform_int_distribution<uint64_t> pick(0, n_blobs - 1);

    // one blob: its aligned range in pieces, tags blob * 4096 + piece
    auto submit_blob = [&](int slot, Blob& b) -> bool {
        const uint64_t start = off + pick(rng) * o.blob;
        const uint64_t a0 = start / kAlign * kAlign;
        const uint64_t a1 = (start + o.blob + kAlign - 1) / kAlign * kAlign;
        b.left = 0;
        b.t0 = pf::now_us();
        b.busy = true;
        for (uint64_t p = a0; p < a1; p += o.piece) {
            const uint32_t len = (uint32_t) std::min<uint64_t>(o.piece, a1 - p);
            if (!f.submit(p, b.buf + (p - a0), len, (uint64_t) slot * 4096 + (uint64_t) b.left, err)) return false;
            ++b.left;
        }
        return true;
    };

    for (int depth : o.depths) {
        if (depth < 1) continue;
        // depth counts pieces in flight; a blob holds ceil(span / piece) of them
        const int per_blob = (int) ((span + o.piece - 1) / o.piece);
        const int slots = std::max(1, depth / per_blob + (depth % per_blob ? 1 : 0));
        std::vector<Blob> blobs((size_t) slots);
        for (Blob& b : blobs) b.buf = (uint8_t*) pf::DirectFile::alloc_aligned((size_t) span);
        std::vector<double> lat, per_s;
        const double t_begin = pf::now_us();
        double bucket_t = t_begin, bucket_bytes = 0, total = 0;
        int busy = 0;
        bool failed = false;
        for (int s = 0; s < slots && !failed; ++s) {
            failed = !submit_blob(s, blobs[(size_t) s]);
            ++busy;
        }
        std::vector<pf::Completion> c(256);
        while (!failed && busy > 0) {
            const int n = f.wait(c.data(), (int) c.size(), 1000);
            const double now = pf::now_us();
            for (int i = 0; i < n; ++i) {
                if (c[(size_t) i].tag == pf::DirectFile::WAKE_TAG) continue;
                if (!c[(size_t) i].ok) {
                    std::fprintf(stderr, "basalt-io-bench: a read failed: %s\n", pf::os_error_text(c[(size_t) i].os_error).c_str());
                    failed = true;
                    break;
                }
                Blob& b = blobs[(size_t) (c[(size_t) i].tag / 4096)];
                bucket_bytes += (double) c[(size_t) i].bytes;
                total += (double) c[(size_t) i].bytes;
                if (--b.left > 0) continue;
                lat.push_back(now - b.t0);
                b.busy = false;
                --busy;
                if (now - t_begin < o.seconds * 1e6) {
                    if (!submit_blob((int) (&b - blobs.data()), b)) { failed = true; break; }
                    ++busy;
                }
            }
            while (now - bucket_t >= 1e6) {
                per_s.push_back(bucket_bytes / (now - bucket_t) / 1e3);   // GB/s over the bucket (bytes a us / 1e3)
                bucket_t = now;
                bucket_bytes = 0;
            }
        }
        const double secs = (pf::now_us() - t_begin) / 1e6;
        for (Blob& b : blobs) pf::DirectFile::free_aligned(b.buf);
        if (failed) return 1;
        double last10 = 0;
        const size_t nl = std::min<size_t>(10, per_s.size());
        for (size_t i = per_s.size() - nl; i < per_s.size(); ++i) last10 += per_s[i];
        std::printf("  depth %3d (%d blobs): %.2f GB/s over %.0f s; per second min %.2f median %.2f max %.2f, last 10 s %.2f; "
                    "blob latency p50 %.2f ms p99 %.2f ms; %zu blobs\n",
                    depth, slots, total / secs / 1e9, secs, per_s.empty() ? 0.0 : *std::min_element(per_s.begin(), per_s.end()),
                    pctile(per_s, 0.5), per_s.empty() ? 0.0 : *std::max_element(per_s.begin(), per_s.end()),
                    nl > 0 ? last10 / (double) nl : 0.0, pctile(lat, 0.5) / 1e3, pctile(lat, 0.99) / 1e3, lat.size());
        std::fflush(stdout);
    }

    // lone reads: back to back, then each after the drive sat idle
    {
        Blob b;
        b.buf = (uint8_t*) pf::DirectFile::alloc_aligned((size_t) span);
        std::vector<pf::Completion> c(64);
        auto one = [&]() -> double {
            if (!submit_blob(0, b)) return -1;
            while (b.left > 0) {
                const int n = f.wait(c.data(), (int) c.size(), 5000);
                for (int i = 0; i < n; ++i)
                    if (c[(size_t) i].tag != pf::DirectFile::WAKE_TAG) --b.left;
            }
            return (pf::now_us() - b.t0) / 1e3;
        };
        std::vector<double> warm, idle;
        for (int i = 0; i < 20; ++i) warm.push_back(one());
        for (int i = 0; i < o.idle_reads; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds((int) (o.idle_s * 1000)));
            idle.push_back(one());
        }
        pf::DirectFile::free_aligned(b.buf);
        std::printf("  one blob at a time: %.2f ms median of 20 back to back; after %.0f s idle:", pctile(warm, 0.5), o.idle_s);
        for (double ms : idle) std::printf(" %.2f", ms);
        std::printf(" ms\n");
    }
    return 0;
}
