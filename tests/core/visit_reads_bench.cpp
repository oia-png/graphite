// tests/core/visit_reads_bench.cpp - how long a layer visit waits for its file experts, beside a pool that reads RAM and
// spins between its batches as the expert pool does: read by the thread of core::FileReads, or by the visit's own turns
// (its `driven`), in pieces of several sizes.
//   visit_reads_bench PACK OFFSET BLOB COUNT [ROUNDS] [POOL THREADS] [BLOBS A BATCH READS, 0: IT ONLY SPINS] [idle]
// `idle`: what a drive left idle between the visits costs the next one, and what small reads in between change.
#include "basalt/core/file_reads.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/cpu.hpp"
#include "basalt/platform/direct_file.hpp"

#include <algorithm>
#include <atomic>
#include <memory>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace pf = basalt::platform;

namespace {

// The pool: every batch reads `bytes` of a buffer larger than the caches, split between pinned threads that spin between.
struct Pool {
    std::vector<uint64_t> ram;
    std::vector<std::thread> threads;
    std::atomic<uint32_t> epoch{0}, done{0};
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> sink{0};
    size_t batch = 0;
    int n = 0;

    void open(int n_threads, size_t batch_bytes) {
        n = n_threads;
        batch = batch_bytes / 8;
        ram.assign((size_t) 512 << 17, 1);   // 512 MiB
        const auto topo = pf::detect_cpu_topology(true);
        for (int i = 0; i < n; ++i) {
            threads.emplace_back([this, i] { run(i); });
            if (i < (int) topo.worker_cores.size()) (void) pf::pin_thread_to_cpus(threads.back(), {topo.worker_cores[(size_t) i]});
        }
    }
    void run(int i) {
        uint32_t seen = 0;
        for (;;) {
            uint32_t e;
            while ((e = epoch.load(std::memory_order_acquire)) == seen) {
                if (stop.load(std::memory_order_relaxed)) return;
                pf::cpu_relax();
            }
            seen = e;
            const size_t slice = batch / (size_t) n, at = batch > 0 ? ((size_t) e * batch) % (ram.size() - batch) + slice * (size_t) i : 0;
            uint64_t sum = 0;
            for (size_t k = at; k < at + slice; ++k) sum += ram[k];
            sink.fetch_add(sum, std::memory_order_relaxed);
            done.fetch_add(1, std::memory_order_release);
        }
    }
    void start() {
        done.store(0, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_release);
    }
    void finish() const {
        while (done.load(std::memory_order_acquire) < (uint32_t) n) pf::cpu_relax();
    }
    ~Pool() {
        stop.store(true);
        for (std::thread& t : threads) t.join();
    }
};

double pctile(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t) (p * (double) (v.size() - 1) + 0.5))];
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: visit_reads_bench PACK OFFSET BLOB COUNT [ROUNDS] [POOL THREADS] [BLOBS A BATCH READS]\n");
        return 2;
    }
    const std::string path = argv[1];
    const uint64_t off = std::strtoull(argv[2], nullptr, 10), blob = std::strtoull(argv[3], nullptr, 10), count = std::strtoull(argv[4], nullptr, 10);
    const int rounds = argc > 5 ? std::atoi(argv[5]) : 100, n_pool = argc > 6 ? std::atoi(argv[6]) : 15, batch = argc > 7 ? std::atoi(argv[7]) : 8;
    constexpr int kMost = 4;   // file experts of one visit
    if (off % pf::DirectFile::alignment() != 0 || blob % pf::DirectFile::alignment() != 0 || count < 16) return 2;

    std::string err;
    uint8_t* places = (uint8_t*) pf::DirectFile::alloc_aligned((size_t) blob * kMost);
    if (places == nullptr) return 1;
    Pool pool;
    if (n_pool > 0) pool.open(n_pool, (size_t) blob * (size_t) batch);

    struct Arm {
        const char* name;
        uint32_t piece;
        bool driven;
        int gap_us, poke_us;   // from one visit to the next; a small read this often meanwhile (0: none)
        std::unique_ptr<basalt::core::FileReads> reads;
        std::vector<double> span[kMost + 1], batch_ms, wait[kMost + 1];
    };
    std::vector<Arm> arms;
    const auto add = [&](const char* name, uint32_t kib, bool driven, int gap_us, int poke_us) {
        Arm a{name, kib << 10, driven, gap_us, poke_us, std::make_unique<basalt::core::FileReads>(), {}, {}, {}};
        if (!a.reads->open(path, -1, err, /*mapped_elsewhere=*/false, 0, a.piece, 0, driven)) return false;
        arms.push_back(std::move(a));
        return true;
    };
    bool opened = true;
    if (argc > 8 && std::string(argv[8]) == "idle") {
        for (const int gap : {1000, 4000, 10000}) opened = opened && add("idle", 512, true, gap, 0);
        for (const int poke : {1000, 300, 100}) opened = opened && add("poked", 512, true, 4000, poke);
    } else {
        for (const bool driven : {false, true})
            for (const uint32_t kib : {1024u, 512u, 256u}) opened = opened && add(driven ? "own turns" : "its thread", kib, driven, 1200, 0);
    }
    if (!opened) {
        std::fprintf(stderr, "visit_reads_bench: %s\n", err.c_str());
        return 1;
    }
    uint8_t* small = (uint8_t*) pf::DirectFile::alloc_aligned(4096);
    if (small == nullptr) return 1;
    std::mt19937_64 rng(7);
    for (int r = 0; r < rounds; ++r)
        for (int k = 1; k <= kMost; ++k)
            for (Arm& a : arms) {
                uint64_t tickets[kMost];
                uint8_t landed[kMost] = {};
                for (double from = pf::now_us(), last = from; pf::now_us() - from < a.gap_us;) {   // the idle time before the visit
                    if (a.poke_us > 0 && pf::now_us() - last >= a.poke_us) {
                        const uint64_t t = a.reads->submit({off + rng() % (count * blob / 4096) * 4096, 4096, small}, true);
                        if (!a.reads->wait_for(t, err)) return 1;
                        last = pf::now_us();
                    }
                    pf::cpu_relax();
                }
                const double t0 = pf::now_us();
                for (int i = 0; i < k; ++i) tickets[i] = a.reads->submit({off + rng() % count * blob, blob, places + (size_t) i * blob}, true);
                if (n_pool > 0) pool.start();
                a.reads->drive();
                if (n_pool > 0) pool.finish();
                const double t1 = pf::now_us();
                if (a.reads->wait_some(tickets, k, landed, true, err) < 0) return 1;
                const double t2 = pf::now_us();
                a.span[k].push_back((t2 - t0) / 1000);
                a.wait[k].push_back((t2 - t1) / 1000);
                a.batch_ms.push_back((t1 - t0) / 1000);
                for (int gap = 0; gap < 2 && n_pool > 0; ++gap) {   // two visits without a read
                    pool.start();
                    pool.finish();
                }
            }
    std::printf("visit_reads_bench: %d rounds, %d pool threads, %d blobs a batch; ms from the submit until all landed: median (90%%), mean wait after the pool's batch\n",
                rounds, n_pool, batch);
    for (const Arm& a : arms) {
        std::printf("  %-10s %4u KiB, %5d us apart, a small read every %4d", a.name, a.piece >> 10, a.gap_us, a.poke_us);
        for (int k = 1; k <= kMost; ++k) {
            double mean = 0;
            for (const double x : a.wait[k]) mean += x / (double) a.wait[k].size();
            std::printf("  %d: %.2f (%.2f) wait %.2f", k, pctile(a.span[k], 0.5), pctile(a.span[k], 0.9), mean);
        }
        std::printf("  batch %.2f (%.2f)\n", pctile(a.batch_ms, 0.5), pctile(a.batch_ms, 0.9));
    }
    arms.clear();
    pf::DirectFile::free_aligned(small);
    pf::DirectFile::free_aligned(places);
    return 0;
}
