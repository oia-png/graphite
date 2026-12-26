// tests/kernels/moe_bell_parity.cpp - a window's experts off the card (kernels/moe_bell.hpp) against a host that answers the
// bell: a layer with such a pair rings once with its rows, its choices and the inputs of the rows that need them, the merge
// takes the host's rows bit for bit and leaves the card's, a layer without one never rings; the pairs a second card or the
// bus pass computes stay out of the host's rows; an aborted bell releases every wait. Then the hand-off alone (handoff): the
// host checks each payload the moment it acquires the ring, before any CUDA call that would wait for the card.
#include "basalt/kernels/moe_bell.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace basalt::kernels;

int g_fail = 0;

void expect(bool ok, const std::string& what) {
    if (ok) return;
    if (++g_fail <= 20) std::printf("FAIL %s\n", what.c_str());
}

template <class T>
T* device(size_t n, int fill = 0) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(n * sizeof(T), 16));
    cudaMemset(p, fill, std::max<size_t>(n * sizeof(T), 16));
    return p;
}
template <class T>
struct Mapped {   // host memory the card reads and writes in place
    T* h = nullptr;
    T* d = nullptr;
    explicit Mapped(size_t n) {
        cudaHostAlloc((void**) &h, n * sizeof(T), cudaHostAllocMapped | cudaHostAllocPortable);
        cudaHostGetDevicePointer((void**) &d, h, 0);
        std::memset((void*) h, 0, n * sizeof(T));
    }
    ~Mapped() { cudaFreeHost(h); }
};

constexpr int kExperts = 64, kLayers = 5, kGroups = 3;

struct Case {
    int rows, k, width;
    bool scaled, early, warm;
    int off;            // of 100 experts, those off the card
    bool peer, bus;     // some of them a second card's; some computed from bus copies
};

// What the host saw at one ring.
struct Visit {
    int layer = 0, rows = 0;
    uint32_t ticket = 0, mode = 0;
    std::vector<int32_t> ids;
    std::vector<float> x;
};

// The host's answer for a pair: a function of the row it was given and of the expert.
float answer(float x, int e) { return x * (float) (e + 3) + 0.25f; }

void run(const Case& c, cudaStream_t s) {
    const std::string name = std::to_string(c.rows) + " rows x " + std::to_string(c.k) + ", width " + std::to_string(c.width) +
                             (c.scaled ? ", scaled" : "") + (c.early ? ", early" : "") + (c.peer ? ", beside a second card" : "") +
                             (c.bus ? ", with the bus" : "") + ", " + std::to_string(c.off) + "% off the card";
    const int n = c.rows * c.k, W = c.width;
    std::mt19937 rng((unsigned) (n * 31 + W + c.off * 7 + c.early));
    Mapped<MoeBell> bell(1);
    Mapped<float> x_m((size_t) c.rows * W), host((size_t) n * W);
    Mapped<int32_t> ids_m((size_t) n);
    uint32_t* const seq = device<uint32_t>(1);
    std::vector<float> scale((size_t) W, 1.f);
    if (c.scaled)
        for (float& v : scale) v = (float) (rng() % 1000) / 500.f;
    float* const d_scale = device<float>((size_t) W);
    cudaMemcpy(d_scale, scale.data(), scale.size() * 4, cudaMemcpyHostToDevice);

    // the layers: which experts are on the card (a non-zero address), at a second card, their rows and choices
    std::vector<std::vector<unsigned long long>> tab(kLayers);
    std::vector<std::vector<uint8_t>> has(kLayers);
    std::vector<std::vector<int32_t>> ids(kLayers);
    std::vector<std::vector<float>> x(kLayers);
    unsigned long long* const d_tab = device<unsigned long long>((size_t) kLayers * kExperts);
    uint8_t* const d_has = device<uint8_t>((size_t) kLayers * kExperts);
    int32_t* const d_ids = device<int32_t>((size_t) kLayers * n);
    float* const d_x = device<float>((size_t) kLayers * c.rows * W);
    float* const d_out = device<float>((size_t) kLayers * n * W, 0x41);   // the card's own rows, already there
    float card_row = 0;
    std::memset(&card_row, 0x41, 4);
    for (int l = 0; l < kLayers; ++l) {
        tab[l].resize(kExperts);
        has[l].assign(kExperts, 0);
        for (int e = 0; e < kExperts; ++e) {
            const bool off = l != 2 && (int) (rng() % 100) < c.off;   // (layer 2: every expert on the card)
            tab[l][e] = off ? 0 : 0x1000u + (unsigned) e;
            has[l][e] = off && c.peer && rng() % 3 == 0;
        }
        ids[l].resize((size_t) n);
        for (int i = 0; i < n; ++i) ids[l][i] = rng() % 16 == 0 ? -1 : (int32_t) (rng() % kExperts);
        x[l].resize((size_t) c.rows * W);
        for (float& v : x[l]) v = (float) ((int) (rng() % 4001) - 2000) / 300.f;
        cudaMemcpy(d_tab + (size_t) l * kExperts, tab[l].data(), kExperts * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(d_has + (size_t) l * kExperts, has[l].data(), kExperts, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ids + (size_t) l * n, ids[l].data(), (size_t) n * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_x + (size_t) l * c.rows * W, x[l].data(), x[l].size() * 4, cudaMemcpyHostToDevice);
    }
    const auto off_card = [&](int l, int i) { return ids[l][i] >= 0 && !tab[l][ids[l][i]]; };
    const auto at_peer = [&](int l, int i) { return ids[l][i] >= 0 && has[l][ids[l][i]] != 0; };
    const auto hosts = [&](int l, int i) { return off_card(l, i) && !at_peer(l, i); };

    // the second card's rows and flags, raised before the window: its part of the exchange has its own test
    unsigned long long* const flags = device<unsigned long long>(3 * kPeerFlagStride);
    float* const d_back = device<float>((size_t) n * W);
    Mapped<int32_t> lost(1);
    std::vector<float> back((size_t) n * W);
    for (size_t i = 0; i < back.size(); ++i) back[i] = (float) (i % 977);
    cudaMemcpy(d_back, back.data(), back.size() * 4, cudaMemcpyHostToDevice);

    // the bus: the plan's arrays, and what the pass leaves on the card
    Mapped<MoeBusPlan> plan(1);
    Mapped<unsigned long long> h_ptr(kBusSlots);
    Mapped<int32_t> h_start(kBusSlots + 1), h_dst((size_t) n), h_tok((size_t) n);
    Mapped<uint8_t> bus_pair((size_t) n);
    Mapped<uint32_t> landed(1);
    MoeBusWires w;
    w.gate = device<uint32_t>(1);
    w.plan = plan.d, w.h_ptr = h_ptr.d, w.h_start = h_start.d, w.h_dst = h_dst.d, w.h_tok = h_tok.d, w.h_pair = bus_pair.d;
    w.landed = landed.d;
    w.ptr = device<unsigned long long>(kBusSlots);
    w.start = device<int32_t>(kBusSlots + 2);
    w.n_groups = device<int32_t>(1);
    w.dst = device<int32_t>((size_t) n);
    w.tok = device<int32_t>((size_t) n);
    int32_t* const took = device<int32_t>((size_t) kLayers * (1 + kBusSlots + 1 + 2 * (size_t) n));   // each layer's plan, kept

    std::vector<Visit> visits;
    std::atomic<bool> stop{false};
    std::thread server([&] {
        std::atomic_ref<uint32_t> ring(bell.h->ring), ticket(bell.h->ticket), done(bell.h->done);
        while (!stop.load()) {
            const uint32_t r = ring.load(std::memory_order_acquire);
            if (!r) continue;
            Visit v;
            v.ticket = ticket.load();
            v.mode = r & 0xffu;
            v.layer = (int) (r >> 8 & 0xffu);
            v.rows = (int) (r >> 16);
            ring.store(0);
            v.ids.assign(ids_m.h, ids_m.h + (size_t) v.rows * c.k);
            v.x.assign(x_m.h, x_m.h + (size_t) v.rows * W);
            int groups = 0, entries = 0;
            for (int i = 0; i < v.rows * c.k; ++i) bus_pair.h[i] = 0;
            if (c.bus)   // the first pairs off the card, one a group, from the bus
                for (int i = 0; i < v.rows * c.k && groups < kGroups; ++i)
                    if (v.ids[i] >= 0 && !tab[v.layer][v.ids[i]]) {
                        h_ptr.h[groups] = 0x5000u + (unsigned) (v.layer * 100 + i);
                        h_start.h[groups++] = entries;
                        h_dst.h[entries] = i;
                        h_tok.h[entries++] = i / c.k;
                        bus_pair.h[i] = 1;
                    }
            h_start.h[groups] = entries;
            plan.h->groups = (uint32_t) groups;
            plan.h->entries = (uint32_t) entries;
            std::atomic_ref<uint32_t>(plan.h->decided).store(v.ticket, std::memory_order_release);
            for (int i = 0; i < v.rows * c.k; ++i)
                if (v.ids[i] >= 0 && !tab[v.layer][v.ids[i]])
                    for (int j = 0; j < W; ++j) host.h[(size_t) i * W + j] = answer(v.x[(size_t) (i / c.k) * W + j], v.ids[i]);
            std::atomic_ref<uint32_t>(landed.h[0]).store(v.ticket, std::memory_order_release);
            done.store(v.ticket, std::memory_order_release);
            visits.push_back(std::move(v));
        }
    });
    for (int l = 0; l < kLayers; ++l) {
        const unsigned long long* const t = d_tab + (size_t) l * kExperts;
        MoeRing ring;
        ring.scale = c.scaled ? d_scale : nullptr;
        ring.early = c.early;
        ring.peer_has = c.peer ? d_has + (size_t) l * kExperts : nullptr;
        ring.gate = c.bus ? w.gate : nullptr;
        moe_ring(d_ids + (size_t) l * n, c.rows, c.k, t, d_x + (size_t) l * c.rows * W, W, l, x_m.d, ids_m.d, bell.d, seq, s, ring);
        if (c.bus) {
            moe_bus_take(w, bell.d, s);
            int32_t* const keep = took + (size_t) l * (1 + kBusSlots + 1 + 2 * (size_t) n);
            cudaMemcpyAsync(keep, w.n_groups, 4, cudaMemcpyDeviceToDevice, s);
            cudaMemcpyAsync(keep + 1, w.start, (kBusSlots + 1) * 4, cudaMemcpyDeviceToDevice, s);
            cudaMemcpyAsync(keep + kBusSlots + 2, w.dst, (size_t) n * 4, cudaMemcpyDeviceToDevice, s);
            cudaMemcpyAsync(keep + kBusSlots + 2 + n, w.tok, (size_t) n * 4, cudaMemcpyDeviceToDevice, s);
        }
        MoeMerge merge;
        merge.early = c.early;
        if (c.warm) merge.warm = d_x, merge.warm_bytes = (size_t) c.rows * W * 4;
        merge.bus_pair = c.bus ? bus_pair.d : nullptr;
        if (c.peer) {
            merge.link.sent = flags;
            merge.link.done = flags + kPeerFlagStride;
            merge.link.rows = d_back;
            merge.link.has = d_has + (size_t) l * kExperts;
            merge.link.lost = lost.d;
        }
        moe_merge(d_ids + (size_t) l * n, c.rows, c.k, t, host.d, d_out + (size_t) l * n * W, W, bell.d, seq, s, merge);
    }
    expect(cudaStreamSynchronize(s) == cudaSuccess, name + ": the window runs");
    stop.store(true);
    server.join();

    size_t at = 0;
    std::vector<float> out((size_t) n * W);
    std::vector<int32_t> plan_h(1 + kBusSlots + 1 + 2 * (size_t) n);
    for (int l = 0; l < kLayers; ++l) {
        bool any = false;
        for (int i = 0; i < n; ++i) any = any || hosts(l, i);
        cudaMemcpy(out.data(), d_out + (size_t) l * n * W, out.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(plan_h.data(), took + (size_t) l * plan_h.size(), plan_h.size() * 4, cudaMemcpyDeviceToHost);
        const Visit* const v = any && at < visits.size() ? &visits[at] : nullptr;
        std::vector<uint8_t> by_bus((size_t) n, 0);
        if (any) {
            expect(v != nullptr, name + ": a layer with a pair off the card rings");
            if (!v) continue;
            expect(v->layer == l && v->rows == c.rows && v->mode == 1u && v->ticket == (uint32_t) ++at,
                   name + ": the ring names its layer and rows, its ticket is the next");
            bool same = true, rows_ok = true;
            for (int i = 0; i < n; ++i) same = same && v->ids[i] == (at_peer(l, i) ? -1 : ids[l][i]);
            for (int r = 0; r < c.rows; ++r) {
                bool need = false;
                for (int i = r * c.k; i < (r + 1) * c.k; ++i) need = need || hosts(l, i);
                for (int j = 0; j < W && need; ++j) rows_ok = rows_ok && v->x[(size_t) r * W + j] == x[l][(size_t) r * W + j] * scale[j];
            }
            expect(same, name + ": the choices reach the host");
            expect(rows_ok, name + ": the rows with a pair off the card reach the host");
        }
        if (c.bus) {   // the plan the host chose, or none where the layer did not ring
            int groups = 0;
            for (int i = 0; i < n && groups < kGroups && any; ++i)
                if (hosts(l, i)) by_bus[(size_t) i] = 1, ++groups;
            bool ok = plan_h[0] == groups;
            for (int i = 0, g = 0; i < n && ok; ++i)
                if (by_bus[(size_t) i]) {
                    ok = plan_h[1 + g] == g && plan_h[kBusSlots + 2 + g] == i && plan_h[kBusSlots + 2 + n + g] == i / c.k;
                    ++g;
                }
            expect(ok, name + ": the bus pass takes the host's plan");
        }
        int wrong = 0;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < W; ++j) {
                const float want = hosts(l, i) && !by_bus[(size_t) i] ? answer(x[l][(size_t) (i / c.k) * W + j] * scale[j], ids[l][i])
                                   : off_card(l, i) && at_peer(l, i) ? back[(size_t) i * W + j]
                                                                     : card_row;
                wrong += std::memcmp(&out[(size_t) i * W + j], &want, 4) != 0;
            }
        expect(wrong == 0, name + ": layer " + std::to_string(l) + ": " + std::to_string(wrong) + " values differ");
    }
    expect(at == visits.size(), name + ": a layer without a pair off the card never rings");

    // an aborted bell: the ring stays silent and the merge leaves the rows, at once
    bell.h->abort = 1;
    if (c.off > 0 && !c.peer) {
        moe_ring(d_ids, c.rows, c.k, d_tab, d_x, W, 0, x_m.d, ids_m.d, bell.d, seq, s);
        moe_merge(d_ids, c.rows, c.k, d_tab, host.d, d_out, W, bell.d, seq, s);
        expect(cudaStreamSynchronize(s) == cudaSuccess && bell.h->ring == 0, name + ": an aborted bell releases the window");
    }
    for (void* p : {(void*) seq, (void*) d_scale, (void*) d_tab, (void*) d_has, (void*) d_ids, (void*) d_x, (void*) d_out, (void*) flags,
                    (void*) d_back, (void*) w.gate, (void*) w.ptr, (void*) w.start, (void*) w.n_groups, (void*) w.dst, (void*) w.tok,
                    (void*) took})
        cudaFree(p);
}

// Rings one after another, their payload read as the doorbell's thread reads it: every value of the rows the ring names must be
// there once the ring is acquired, the rows without a pair off the card untouched, over a wrap of the ticket. Then the merge of
// a few of a window's pairs at an aligned and a shifted address, and a visit nobody answers, which an abort ends.
void handoff(int W, bool scaled, cudaStream_t s) {
    const std::string name = "hand-off, width " + std::to_string(W) + (scaled ? ", scaled" : "");
    constexpr int K = 10, R = kBellRows, kPairs = 4 * K, kVisits = 64;
    const size_t values = (size_t) std::max(R, kPairs) * W + 1;
    Mapped<MoeBell> bell(1);
    Mapped<float> x_m(values);
    Mapped<int32_t> ids_m((size_t) R * K);
    std::atomic_ref<uint32_t> ring(bell.h->ring), ticket(bell.h->ticket), done(bell.h->done);
    std::mt19937 rng((unsigned) W);
    std::vector<float> x((size_t) 2 * R * W + 1), scale((size_t) W, 1.f);
    for (float& v : x) v = (float) ((int) (rng() % 4001) - 2000) / 300.f;
    if (scaled)
        for (float& v : scale) v = (float) (rng() % 1000) / 500.f;
    // expert 0 is on the card, 1 and 2 are not; every third row has the first one alone
    std::vector<int32_t> ids((size_t) 2 * R * K, 0);
    for (int i = 0; i < 2 * R * K; ++i)
        if (i / K % R % 3 != 1) ids[(size_t) i] = i / (R * K) + 1;
    const unsigned long long tab[3] = {1, 0, 0};
    const uint32_t last = UINT32_MAX;   // the first ring's ticket wraps to 1
    float* const d_x = device<float>(x.size());
    float* const d_scale = device<float>((size_t) W);
    int32_t* const d_ids = device<int32_t>(ids.size());
    unsigned long long* const d_tab = device<unsigned long long>(3);
    uint32_t* const seq = device<uint32_t>(1);
    uint32_t* const gate = device<uint32_t>(1);
    float* const d_out = device<float>(values);
    cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_scale, scale.data(), scale.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tab, tab, sizeof tab, cudaMemcpyHostToDevice);
    cudaMemcpy(seq, &last, 4, cudaMemcpyHostToDevice);
    const auto publish = [&](int rows, int layer, int row0) {
        MoeRing how;
        how.scale = scaled ? d_scale : nullptr;
        how.gate = gate;
        moe_ring(d_ids + (size_t) row0 * K, rows, K, d_tab, d_x + (size_t) row0 * W, W, layer, x_m.d, ids_m.d, bell.d, seq, s, how);
    };
    const auto gate_is = [&](uint32_t want) {
        uint32_t g = ~want;
        return cudaMemcpy(&g, gate, 4, cudaMemcpyDeviceToHost) == cudaSuccess && g == want;
    };
    publish(1, 0, 1);   // a row of the card's own experts: nothing to send
    expect(cudaStreamSynchronize(s) == cudaSuccess && !ring.load() && !ticket.load() && gate_is(0), name + ": the card's own rows never ring");
    int late = 0;
    for (int v = 0; v < kVisits; ++v) {   // each visit changes every value the host reads
        const int rows = v < kVisits / 2 ? 4 : R, row0 = v % 2 * R;
        std::fill_n(x_m.h, (size_t) rows * W, -2.f);
        std::fill_n(ids_m.h, (size_t) rows * K, -1);
        publish(rows, v, row0);
        (void) cudaStreamQuery(s);   // a driver that queues launches submits this one; nothing waits for it
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!ring.load(std::memory_order_acquire))
            if (std::chrono::steady_clock::now() > end) throw std::runtime_error(name + ": no ring");
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < W; ++c)
                late += x_m.h[(size_t) r * W + c] != (r % 3 == 1 ? -2.f : x[(size_t) (row0 + r) * W + c] * scale[(size_t) c]);
        late += !std::equal(ids_m.h, ids_m.h + (size_t) rows * K, ids.data() + (size_t) row0 * K);
        late += ring.load() != (1u | (uint32_t) v << 8 | (uint32_t) rows << 16);
        late += ticket.load(std::memory_order_relaxed) != (uint32_t) v + 1;
        ring.store(0, std::memory_order_relaxed);
        done.store((uint32_t) v + 1, std::memory_order_release);
    }
    expect(late == 0, name + ": " + std::to_string(late) + " values were not there when the ring was acquired");
    expect(gate_is((uint32_t) kVisits), name + ": the gate holds the ticket");

    // the merge reads its rows from the same mapped memory: only the host's pairs may change
    std::copy_n(x.data(), (size_t) kPairs * W + 1, x_m.h);
    for (const int n : {1, 4, 16, kPairs}) {
        std::vector<int32_t> pick((size_t) kPairs);
        for (int i = 0; i < kPairs; ++i) pick[(size_t) i] = i * 17 % kPairs < n;
        cudaMemcpy(d_ids, pick.data(), pick.size() * 4, cudaMemcpyHostToDevice);
        for (const int shift : {0, 1}) {
            std::vector<float> want((size_t) kPairs * W + 1, -2.f), got(want.size());
            cudaMemcpy(d_out, want.data(), want.size() * 4, cudaMemcpyHostToDevice);
            for (int i = 0; i < kPairs; ++i)
                if (pick[(size_t) i]) std::copy_n(x_m.h + (size_t) i * W + shift, W, want.data() + (size_t) i * W + shift);
            const auto merge = [&] { moe_merge(d_ids, 4, K, d_tab, x_m.d + shift, d_out + shift, W, bell.d, seq, s); };
            merge();
            cudaStreamSynchronize(s);
            if (!shift) {
                constexpr int kRuns = 200;
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < kRuns; ++i) merge();
                cudaStreamSynchronize(s);
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kRuns;
                std::printf("bench moe_merge %d host pairs x %d: %.2f us, %.2f GB/s\n", n, W, us, n * W * 4 / (us * 1000.0));
            }
            cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost);
            expect(std::memcmp(got.data(), want.data(), got.size() * 4) == 0,
                   name + ": the merge of " + std::to_string(n) + " pairs" + (shift ? ", shifted" : ""));
        }
    }

    // a visit nobody answers: the abort releases its merge, and the ring after it leaves the payload and the ticket alone
    cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
    publish(4, 3, 0);
    expect(cudaStreamSynchronize(s) == cudaSuccess && ring.load() != 0, name + ": the visit left unanswered");
    std::atomic_ref<uint32_t>(bell.h->abort).store(1, std::memory_order_release);
    moe_merge(d_ids, 4, K, d_tab, x_m.d, d_out, W, bell.d, seq, s);
    publish(4, 5, R);
    expect(cudaStreamSynchronize(s) == cudaSuccess && ticket.load() == (uint32_t) kVisits + 1 && ring.load() == (1u | 3u << 8 | 4u << 16) &&
               gate_is(0) && std::equal(ids_m.h, ids_m.h + 4 * K, ids.data()),
           name + ": an aborted bell keeps the visit before it");
    bool kept = true;
    for (int c = 0; c < W; ++c) kept = kept && x_m.h[c] == x[(size_t) c] * scale[(size_t) c];
    expect(kept, name + ": an aborted bell keeps the rows before it");
    for (void* p : {(void*) d_x, (void*) d_scale, (void*) d_ids, (void*) d_tab, (void*) seq, (void*) gate, (void*) d_out}) cudaFree(p);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::printf("moe_bell_parity: no GPU, skipped\n");
        return 77;
    }
    cudaStream_t s = nullptr;
    cudaStreamCreate(&s);
    int cases = 0;
    try {
        for (const Case& c : {Case{1, 10, 1024, false, false, true, 50, false, false}, Case{4, 10, 1024, false, false, true, 90, false, false},
                              Case{16, 8, 2560, true, true, false, 40, false, false}, Case{3, 8, 256, true, false, false, 5, false, false},
                              Case{33, 16, 768, false, true, true, 60, false, false}, Case{128, 16, 512, false, false, true, 30, false, false},
                              Case{16, 8, 1024, false, false, false, 0, false, false}, Case{8, 10, 1024, false, false, true, 70, true, false},
                              Case{4, 10, 1024, false, false, true, 70, false, true}, Case{1, 10, 1024, false, false, false, 100, false, true}}) {
            run(c, s);
            ++cases;
        }
        handoff(768, false, s);
        handoff(1024, false, s);
        handoff(2816, true, s);
        handoff(300, true, s);   // (not whole stripes of the kernel's threads)
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        ++g_fail;
    }
    cudaStreamDestroy(s);
    std::printf(g_fail ? "moe_bell_parity: %d failed\n" : "moe_bell_parity: all passed (%d windows of %d layers)\n", g_fail ? g_fail : cases,
                kLayers);
    return g_fail ? 1 : 0;
}
