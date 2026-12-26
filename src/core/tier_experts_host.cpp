// src/core/tier_experts_host.cpp - core::TierExperts, the doorbell's thread: a layer's experts off the card on the CPU pool,
// the file's read while the pool computes the RAM ones.
#include "tier_experts_impl.hpp"

#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/cpu.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace basalt::core {
namespace cpu = kernels::cpu;

namespace {
// The doorbell's thread spins this long after its last visit or window, then naps a step at a time until the next.
constexpr std::chrono::milliseconds kSpin{20}, kNap{1};
}  // namespace

void TierExperts::Impl::fail(const std::string& why, bool read) {
    {
        std::lock_guard<std::mutex> lk(err_mu);
        lost_read = read && (error.empty() || lost_read);
        if (error.empty()) error = why;
    }
    basalt::log::error(area.c_str(), "experts off the card: %s", why.c_str());
    std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
}

// The window that lost a read is over once a session heard of it: the bell opens again for the next one. Until then its
// kernels ring and wait no more (MoeBell::abort). All of them end first, for one that still waited once the word is cleared
// would wait for good, and so does the visit this class's thread is in.
void TierExperts::Impl::reopen() {
    {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!lost_read || !told) return;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) return;   // (the caller tells of the lost read again)
    std::atomic_ref<uint32_t> ring(bell->ring), ticket(bell->ticket), fin(bell->done);
    while (ring.load(std::memory_order_acquire) != 0 || fin.load(std::memory_order_acquire) != ticket.load(std::memory_order_relaxed))
        std::this_thread::yield();
    log_rows = 0;     // nobody kept a row of it
    near.done();
    tables = false;   // the places of its lost reads hold no expert (ExpertTier::settle)
    {
        std::lock_guard<std::mutex> lk(tier_mu);
        tier->forget_visit();
    }
    std::lock_guard<std::mutex> lk(err_mu);
    error.clear();
    lost_read = told = false;
    std::atomic_ref<uint32_t>(bell->abort).store(0, std::memory_order_release);
}

// On the doorbell's thread: the pool computes the layer's pairs off the card, each expert's rows in jobs of up to
// cpu::MAXT, into the mapped rows of their pairs.
void TierExperts::Impl::run(int layer, int rows, bool peer_only, uint32_t ticket) {
    const int n = rows * k;
    const size_t base = (size_t) layer * n_expert;
    // the layer's RAM places stay as they are while the pool reads them (learn's file reads wait)
    std::unique_lock<std::mutex> layer_lk(layer_mu[(size_t) layer], std::defer_lock);
    if (race_lock) layer_lk.lock();
    // the second card's pairs first: it computes them from the same rows while the pool does the RAM ones
    PeerExperts* peer = tier->peer_for(layer);
    bool peer_on = false;
    if (peer) {
        for (int p = 0; p < n; ++p) {
            const int e = ids_m[p];
            kind[p] = e >= 0 && e < n_expert && on_peer[base + e] ? 2 : 0;
            peer_on = peer_on || kind[p] == 2;
        }
        std::string err;
        if (peer_on && !peer->launch_layout(layer, layout[(size_t) layer], x_m, ids_m, rows, k, kind.data(), err, out_m)) {
            fail("the second card: " + err);
            return;
        }
    }
    if (ahead_per > 0 && !peer_only) {   // the experts a read ahead has brought in since are RAM experts from here on
        int nf = 0;
        for (int p = 0; p < n; ++p) {
            const int e = ids_m[p];
            if (e < 0 || e >= n_expert || on_card[base + e] || on_peer[base + e] || blob[base + e]) continue;
            if (std::find(want.begin(), want.begin() + nf, e) == want.begin() + nf) want[(size_t) nf++] = e;
        }
        std::lock_guard<std::mutex> lk(tier_mu);
        tier->take_ahead(layer, want.data(), nf, want_host.data());
        for (int i = 0; i < nf; ++i) {
            if (!want_host[(size_t) i]) continue;
            const size_t o = base + (size_t) want[(size_t) i];
            blob[o] = want_host[(size_t) i];
            home[o] = tier->place_of(layer, want[(size_t) i]);
            in_ram[o] = 1;
            registered[o] = tier->ram_registered(layer, want[(size_t) i]);
        }
    }
    std::fill(job_of.begin(), job_of.end(), -1);
    std::fill(quant.begin(), quant.end(), 0);
    const bool bus_layer = bus_on && !peer_only;
    int ng = 0, m = 0;
    if (bus_layer) {
        // the layer's distinct experts the pool would compute from RAM places (job_of their index for now), then the
        // bus's share of them in groups: group g is order[g], its entries in pair order
        int nu = 0;
        for (int p = 0; p < n; ++p) {
            const int e = ids_m[p];
            bus_pair[p] = 0;
            if (e < 0 || e >= n_expert || on_card[base + e] || on_peer[base + e] || !in_ram[base + e]) continue;
            int& u = job_of[(size_t) e];
            if (u < 0) {
                u = nu;
                uniq[(size_t) nu] = e;
                cnt[(size_t) nu++] = 0;
            }
            ++cnt[(size_t) u];
        }
        ng = nu > 0 ? choose(rows, nu) : 0;
        for (int g = 0; g < ng; ++g) {
            bus_start[g] = m;
            m += cnt[(size_t) order[(size_t) g]];
            cnt[(size_t) order[(size_t) g]] = -1 - g;
        }
        bus_start[ng] = m;
        for (int g = 0; g < ng; ++g) fill[(size_t) g] = bus_start[g];
        for (int p = 0; p < n; ++p) {
            const int e = ids_m[p];
            if (e < 0 || e >= n_expert || job_of[(size_t) e] < 0) continue;
            const int c = cnt[(size_t) job_of[(size_t) e]];
            if (c >= 0) continue;
            const int at = fill[(size_t) (-1 - c)]++;
            bus_dst[at] = p;
            bus_tok[at] = p / k;
            bus_pair[p] = 1;
        }
        std::fill(job_of.begin(), job_of.end(), -1);
    }
    int nj = 0, nw = 0, all_pairs = 0, card_pairs = 0, cpu_pairs = 0, file_pairs = 0, file_jobs = 0, bus_pairs = 0;
    for (int p = 0; p < n; ++p) {
        const int e = ids_m[p], r = p / k;
        if (e < 0 || e >= n_expert) continue;
        ++all_pairs;
        card_pairs += on_card[base + e];
        if (peer_only || on_card[base + e] || on_peer[base + e]) continue;
        if (bus_layer && bus_pair[p]) {
            ++bus_pairs;
            continue;
        }
        int& j = job_of[(size_t) e];
        // An expert's pairs all go the way its first one went: a prompt's next window may write the tables meanwhile.
        const uint8_t* const from = j >= 0 ? jobs[(size_t) j].blob : j <= -2 ? nullptr
                                  : std::atomic_ref<const uint8_t*>(blob[base + e]).load(std::memory_order_acquire);
        if (!from) {   // only the file holds it: read at this visit, its jobs once the read lands
            if (j == -1) {
                j = -2 - nw;
                want[(size_t) nw++] = e;
            }
            quant[(size_t) r] = 1;
            ++cpu_pairs;
            ++file_pairs;
            continue;
        }
        if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
            j = nj++;
            jobs[(size_t) j] = cpu::ExpertJobMulti{};
            jobs[(size_t) j].blob = from;
            file_jobs += !in_ram[base + e];
            if (by_units) {
                jobs[(size_t) j].units = tier->place_units(home[base + e]);
                n_unit_jobs += jobs[(size_t) j].units != 0;
                if (!tier->place_turned(home[base + e])) tier->turn_later((int32_t) (base + (size_t) e));
            }
        }
        cpu::ExpertJobMulti& job = jobs[(size_t) j];
        job.nact[job.nt] = acts + (size_t) r * act_stride;
        job.out[job.nt++] = out_m + (size_t) p * width;
        quant[(size_t) r] = 1;
        ++cpu_pairs;
        file_pairs += !in_ram[base + e];
    }
    const cpu::NativeFmt& f = tier->fmt(layer);
    for (int r = 0; r < rows; ++r)
        if (quant[(size_t) r]) cpu::native_quant_act(f, x_m + (size_t) r * width, acts + (size_t) r * act_stride);
    const auto t0 = std::chrono::steady_clock::now();
    const cpu::ExpertPool::WorkerTimes w0 = tier->pool()->worker_totals();
    int nv = 0;   // the visit's distinct experts: their places and slots stay while it runs
    const bool ahead = ahead_per > 0 && !peer_only && layer + 1 < learn_layers;
    if (nw > 0 || ng > 0 || ahead)
        for (int p = 0; p < n; ++p) {
            const int e = ids_m[p];
            if (e < 0 || e >= n_expert) continue;
            bool seen = false;
            for (int i = 0; i < nv && !seen; ++i) seen = in_use[(size_t) i] == e;
            if (!seen) in_use[(size_t) nv++] = e;
        }
    if (nw > 0) {   // the reads first: they land while the pool computes the RAM experts
        std::lock_guard<std::mutex> lk(tier_mu);
        read_t0 = std::chrono::steady_clock::now();
        read_lock_ms += std::chrono::duration<double, std::milli>(read_t0 - t0).count();
        n_read += tier->read_visit(layer, want.data(), nw, in_use.data(), nv, want_host.data());
        drop_evicted();
        note_places(layer, nw);
    }
    if (ahead && !routes.on()) {   // then the next layers' predicted file experts, behind them
        std::lock_guard<std::mutex> lk(tier_mu);
        for (int d = 1; d <= ahead_layers && layer + d < learn_layers; ++d) {
            const int np = tier->predict_reads(layer + d, ahead_per, ahead_ids.data());
            if (np <= 0) continue;
            n_ahead += tier->read_ahead(layer + d, ahead_ids.data(), np, layer, in_use.data(), nv);
            drop_evicted();   // (the next call forgets whose places this one took)
        }
    }
    const bool pooled = nj > 0 && tier->pool()->start_split_multi_native(f, jobs.data(), nj);
    if (nw > 0) {
        tier->drive_reads();
        read_issue_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    if (ahead && routes.on() && rows <= kAheadRows) look_ahead(layer, rows, nv);
    if (bus_layer) {   // the copies while the pool works, the ticket behind them, then the plan for the card's bus pass
        if (ng > 0) copy_bus(layer, ng, nv, ticket);
        bus_plan->groups = (uint32_t) ng;
        bus_plan->entries = (uint32_t) (ng > 0 ? m : 0);
        std::atomic_ref<uint32_t>(bus_plan->decided).store(ticket, std::memory_order_release);
    }
    if (pooled) tier->pool()->finish_split_multi_native();
    if (bus_layer && ng > 0 && pooled) {   // the pool joined: a bus still copying says its share was too big, an idle one too small
        const cudaError_t q = cudaEventQuery(bus_ev);
        if (q == cudaSuccess || q == cudaErrorNotReady) {
            const int reg = policy::bus_regime(rows);
            if (bus_fixed < 0)
                bus_share[reg] = policy::update_bus_share(bus_share[reg], q == cudaErrorNotReady, bus_obs[reg]++);
            ++n_observed;
            n_busy += q == cudaErrorNotReady;
        } else {
            (void) cudaGetLastError();
        }
    }
    const int read_jobs = nw > 0 ? compute_read(layer, n, nw, f, bus_layer && ng > 0) : 0;
    if (nan_check && !peer_only) check_rows(layer, rows, ticket);
    // the copies read the RAM places: they are done before the visit ends (the card waits for them before this layer's
    // merge anyway)
    if (bus_layer && ng > 0 && cudaEventSynchronize(bus_ev) != cudaSuccess)
        fail(std::string("bus copy: ") + cudaGetErrorString(cudaGetLastError()));
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (by_units && !peer_only && nw == 0 && tier_mu.try_lock()) {   // (a visit that reads turns places while it waits)
        tier->turn_one();
        tier_mu.unlock();
    }
    if (!peer_only) {
        n_pairs += all_pairs;
        n_card += card_pairs;
        n_bus_pairs += bus_pairs;
        n_cpu_pairs += cpu_pairs;
        n_file_pairs += file_pairs;
        const int reg = tier->ram_registered(layer) ? 1 : 0;
        PoolStat* ram_only = file_jobs + read_jobs == 0 ? &by_ram[reg] : nullptr;
        // (a mapped file expert is a job of its own at one row; a read one is one of the visit's nw)
        PoolStat* by_files = rows == 1 ? &by_file[std::min(file_jobs + nw, 2)] : nullptr;
        const cpu::ExpertPool::WorkerTimes w1 = tier->pool()->worker_totals();
        if (nj + read_jobs > 0)
            for (PoolStat* s : {&by_rows[std::min(rows, 5) - 1], &by_reg[reg], ram_only, by_files}) {
                if (!s) continue;
                ++s->visits;
                s->jobs += nj + read_jobs;
                s->pairs += cpu_pairs;
                s->file_jobs += file_jobs + read_jobs;
                s->bytes += (double) (nj + read_jobs) * (double) blob_bytes[(size_t) layer];
                s->ms += ms;
                s->wake += w1.wake_ms - w0.wake_ms;
                s->busy += w1.busy_ms - w0.busy_ms;
                s->tail += w1.tail_ms - w0.tail_ms;
            }
    }
    std::string err;
    if (peer_on && !peer->finish(out_m, err)) fail("the second card: " + err);
}

// The visit's `nw` file experts (want), from the places read_visit gave them once their reads land: all of them in one
// pool batch, or with on_landing the ones there so far while the drive reads the others. While places run out (the
// visit's experts hold the others), the ones left get places in another round, after the pool computed the ones
// before and the bus copied its own (`bus`: bus_ev is behind them). The jobs it ran.
int TierExperts::Impl::compute_read(int layer, int n, int nw, const cpu::NativeFmt& f, bool bus) {
    std::fill(want_done.begin(), want_done.begin() + nw, (uint8_t) 0);
    int ran = 0, left = nw, nr = nw, out = 0;   // left: not computed; nr: the round's experts, out: those of them with a place
    for (int w = 0; w < nw; ++w) {
        round_w[(size_t) w] = w;
        out += want_host[(size_t) w] != nullptr;
    }
    std::fill(round_in.begin(), round_in.begin() + nr, (uint8_t) 0);
    ++n_read_visits;
    while (left > 0) {
        if (out == 0) {   // places for the ones left: the experts computed so far may give theirs
            nr = 0;
            for (int w = 0; w < nw; ++w)
                if (!want_done[(size_t) w]) {
                    round_w[(size_t) nr] = w;
                    in_use[(size_t) nr++] = want[(size_t) w];
                }
            if (bus && cudaEventSynchronize(bus_ev) != cudaSuccess) {
                fail(std::string("bus copy: ") + cudaGetErrorString(cudaGetLastError()));
                return ran;
            }
            std::lock_guard<std::mutex> lk(tier_mu);
            read_t0 = std::chrono::steady_clock::now();
            n_read += tier->read_visit(layer, in_use.data(), nr, in_use.data(), nr, want_host.data() + nw);
            drop_evicted();
            for (int i = 0; i < nr; ++i) {
                want_host[(size_t) round_w[(size_t) i]] = want_host[(size_t) (nw + i)];
                out += want_host[(size_t) (nw + i)] != nullptr;
            }
            note_places(layer, nw);
            std::fill(round_in.begin(), round_in.begin() + nr, (uint8_t) 0);
            ++n_rounds;
            if (out == 0) {
                fail("no RAM place for a file expert of layer " + std::to_string(layer));
                return ran;
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::string err;
        bool turning = false;   // (the learner may hold the lock for its lookups: then a later wait does it)
        if (by_units && tier_mu.try_lock()) {
            turning = tier->turn_start();
            tier_mu.unlock();
            n_turns += turning;
        }
        const int got = tier->await_visit(round_in.data(), /*all=*/!on_landing, err);
        if (turning) tier->turn_stop();
        if (got <= 0) {
            fail(got < 0 ? err : "a file expert's read is lost at layer " + std::to_string(layer), /*read=*/got < 0);
            return ran;
        }
        const auto t1 = std::chrono::steady_clock::now();
        read_wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        out -= got;
        if (out == 0) read_span_ms += std::chrono::duration<double, std::milli>(t1 - read_t0).count();
        // the experts that landed and are not computed yet: their jobs
        std::fill(want_job.begin(), want_job.begin() + nw, -2);
        for (int i = 0; i < nr; ++i)
            if (round_in[(size_t) i] && !want_done[(size_t) round_w[(size_t) i]]) {
                want_job[(size_t) round_w[(size_t) i]] = -1;
                want_done[(size_t) round_w[(size_t) i]] = 1;
                --left;
            }
        int nj = 0;
        for (int p = 0; p < n; ++p) {
            const int e = ids_m[p];
            if (e < 0 || e >= n_expert || job_of[(size_t) e] > -2) continue;
            const int w = -2 - job_of[(size_t) e];
            if (want_job[(size_t) w] == -2) continue;
            int& j = want_job[(size_t) w];
            if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
                j = nj++;
                jobs[(size_t) j] = cpu::ExpertJobMulti{};
                jobs[(size_t) j].blob = want_host[(size_t) w];
                if (by_units) {
                    jobs[(size_t) j].units = tier->place_units(want_place[(size_t) w]);
                    n_unit_jobs += jobs[(size_t) j].units != 0;
                }
            }
            cpu::ExpertJobMulti& job = jobs[(size_t) j];
            job.nact[job.nt] = acts + (size_t) (p / k) * act_stride;
            job.out[job.nt++] = out_m + (size_t) p * width;
        }
        if (tier->pool()->start_split_multi_native(f, jobs.data(), nj)) tier->pool()->finish_split_multi_native();
        for (int w = 0; w < nw && by_units; ++w)
            if (want_job[(size_t) w] >= 0) tier->turn_later((int32_t) ((size_t) layer * n_expert + (size_t) want[(size_t) w]));
        ran += nj;
        ++n_read_batches;
    }
    return ran;
}

// The file experts the next visits are likely to choose, by the learned routers on this visit's rows: their reads queue
// behind the visit's own while the pool works. `nv`: the visit's distinct experts (in_use), whose places stay.
void TierExperts::Impl::look_ahead(int layer, int rows, int nv) {
    const auto t0 = std::chrono::steady_clock::now();
    for (int d = 1; d <= std::min(ahead_layers, routes.distances()) && layer + d < learn_layers; ++d) {
        const size_t base = (size_t) (layer + d) * n_expert;
        for (int e = 0; e < n_expert; ++e) ahead_have[(size_t) e] = on_card[base + e] || on_peer[base + e] || blob[base + e];
        const int np = routes.guess(layer, d, x_m, rows, ahead_chance, ahead_have.data(), ahead_per, ahead_ids.data());
        if (np == 0) continue;
        std::lock_guard<std::mutex> lk(tier_mu);
        n_ahead += tier->read_ahead(layer + d, ahead_ids.data(), np, layer, in_use.data(), nv);
        drop_evicted();
    }
    ++n_looks;
    look_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// The places of the visit's `nw` file experts (under tier_mu). Not all of them were read just now: a window's tables are
// written while the one before still runs, so an expert its visits brought in counts as the file's here, and its place may
// have turned since, or turn while this visit waits: how its bytes lie is asked when its job is made.
void TierExperts::Impl::note_places(int layer, int nw) {
    for (int w = 0; w < nw && by_units; ++w) want_place[(size_t) w] = tier->place_of(layer, want[(size_t) w]);
}

// The experts whose places the last read_visit took, of any layer: a later visit of this window reads them again
// (under tier_mu).
void TierExperts::Impl::drop_evicted() {
    for (const int32_t o : tier->visit_evicted()) {
        blob[(size_t) o] = nullptr;
        home[(size_t) o] = -1;
        in_ram[(size_t) o] = 0;
        registered[(size_t) o] = 0;
    }
}

void TierExperts::Impl::serve() {
    // Stay off the main device: switching away from it can block behind a launch waiting for our merge.
    if (auto* peer = tier->peer()) {
        if (const cudaError_t ce = cudaSetDevice(peer->device()); ce != cudaSuccess) {
            fail(std::string("selecting the peer: ") + cudaGetErrorString(ce));
            return;
        }
    }
    std::atomic_ref<uint32_t> ring(bell->ring), ticket(bell->ticket), fin(bell->done);
    auto busy = std::chrono::steady_clock::now();
    uint32_t seen = wakes.load(std::memory_order_relaxed), spins = 0;
    for (;;) {
        if (const uint32_t w = ring.load(std::memory_order_acquire)) {
            const uint32_t visit = ticket.load(std::memory_order_relaxed);
            ring.store(0, std::memory_order_relaxed);
            run((int) (w >> 8 & 0xffu), (int) (w >> 16), (w & 2u) != 0, visit);
            fin.store(visit, std::memory_order_release);
            busy = std::chrono::steady_clock::now();
            continue;
        }
        if (stop.load(std::memory_order_relaxed)) return;
        basalt::platform::cpu_relax();
        if ((++spins & 63u) != 0) continue;
        const auto now = std::chrono::steady_clock::now();
        if (const uint32_t wk = wakes.load(std::memory_order_acquire); wk != seen) {
            seen = wk;
            busy = now;
        }
        if (now - busy < kSpin) continue;
        std::unique_lock<std::mutex> lk(nap_mu);
        napping.store(true, std::memory_order_seq_cst);
        nap_cv.wait_for(lk, kNap, [&] {
            return wakes.load(std::memory_order_seq_cst) != seen || stop.load(std::memory_order_relaxed) ||
                   ring.load(std::memory_order_acquire) != 0;
        });
        napping.store(false, std::memory_order_relaxed);
    }
}

void TierExperts::Impl::wake() {
    wakes.fetch_add(1, std::memory_order_seq_cst);
    if (napping.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> lk(nap_mu);
        nap_cv.notify_one();
    }
}

TierExperts::Impl::~Impl() {
    if (trace) std::fclose(trace);
    if (rtap) {
        rtap->close();
        rtap->release();
    }
    if (server.joinable()) {
        std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
        stop.store(true, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(nap_mu);
            nap_cv.notify_all();
        }
        server.join();
    }
    report();
    if (bus_stream) cudaStreamSynchronize(bus_stream);
    if (bus_ev) cudaEventDestroy(bus_ev);
    if (bus_stream) cudaStreamDestroy(bus_stream);
    if (bus_slots) cudaFree(bus_slots);
    if (bus_dev) cudaFree(bus_dev);
    for (void* q : {(void*) bus_host, (void*) bus_flags, (void*) staging})
        if (q) cudaFreeHost(q);
    for (cudaEvent_t e : done_ev)
        if (e) cudaEventDestroy(e);
    if (seq) cudaFree(seq);
    if (d_tab) cudaFree(d_tab);
    if (log_done) cudaEventDestroy(log_done);
    if (d_log) cudaFree(d_log);
    for (void* p : {(void*) bell, (void*) x_m, (void*) ids_m, (void*) h_tab, (void*) h_log, (void*) tap_x_h})
        if (p) cudaFreeHost(p);
    if (tap_x_dev) cudaFree(tap_x_dev);
    if (acts) platform::free_aligned(acts);
}

void TierExperts::Impl::report() const {
    if (const PlaceTime& t = place_time; t.windows > 0) {
        const double n = (double) t.windows;
        basalt::log::info(area.c_str(), "expert tables: rebuilt before %lld of %lld decode windows, %.1f ms in all (%.4f ms a rebuild of "
                          "%zu places, %.4f ms at most, %.4f ms a window); the look whether to %.4f ms a window, the copies' "
                          "landing before it %.4f ms",
                          (long long) t.walks, (long long) t.windows, t.walk_ms, t.walks > 0 ? t.walk_ms / (double) t.walks : 0.0, tab_n(),
                          t.most_ms, t.walk_ms / n, t.look_ms / n, t.land_ms / n);
    }
    if (n_pairs <= 0) return;
    const auto pct = [&](int64_t x) { return 100.0 * (double) x / (double) n_pairs; };
    basalt::log::info(area.c_str(), "doorbell: %lld pairs: %.1f%% on the card, %.1f%% the pool's (file %.1f%%)",
                      (long long) n_pairs, pct(n_card), pct(n_cpu_pairs), pct(n_file_pairs));
    if (bus_on)
        basalt::log::info(area.c_str(),
                          "expert bus: %lld experts (%.1f%% of the pairs) over the bus, %.1f GB, at %lld layer visits; %lld into "
                          "slots given way, %lld into the bus's own, %lld staged; share %.0f%% / %.0f%%, the bus still busy at "
                          "%lld of %lld pool joins",
                          (long long) n_bus, n_pairs > 0 ? 100.0 * (double) n_bus_pairs / (double) n_pairs : 0.0,
                          (double) bus_bytes / 1e9, (long long) n_bus_layers, (long long) n_claimed, (long long) n_own,
                          (long long) n_staged, 100.0 * bus_share[0], 100.0 * bus_share[1], (long long) n_busy,
                          (long long) n_observed);
    if (n_read_visits > 0)
        basalt::log::info(area.c_str(), "doorbell reads: %lld file experts read at %lld layer visits with any (%.2f a "
                          "visit, %lld extra rounds, %.2f pool batches a visit); out %.3f ms after a visit's start (%.3f ms for "
                          "the tier's lock), it waited %.3f ms for them, %.3f ms from their start until it met them landed, "
                          "%.2f GB/s",
                          (long long) n_read, (long long) n_read_visits, (double) n_read / (double) n_read_visits,
                          (long long) n_rounds, (double) n_read_batches / (double) n_read_visits,
                          read_issue_ms / (double) n_read_visits, read_lock_ms / (double) n_read_visits,
                          read_wait_ms / (double) n_read_visits, read_span_ms / (double) n_read_visits,
                          read_span_ms > 0 ? (double) n_read * (double) blob_bytes[0] / 1e6 / read_span_ms : 0.0);
    if (by_units)
        basalt::log::info(area.c_str(), "down matrices by hidden unit: %lld pool jobs; places turned beside %lld waits for reads",
                          (long long) n_unit_jobs, (long long) n_turns);
    if (near.on())
        basalt::log::info(area.c_str(), "near misses: the ages of %lld rows noted", (long long) near.noted());
    if (n_looks > 0)
        basalt::log::info(area.c_str(), "reads ahead: %lld experts asked for at %lld looks of %.3f ms", (long long) n_ahead,
                          (long long) n_looks, look_ms / (double) n_looks);
    static const char* kRows[5] = {"1 row", "2 rows", "3 rows", "4 rows", "5+ rows"};
    static const char* kKind[7] = {"pageable RAM layers", "registered RAM layers", "no file expert, pageable RAM layers",
                                   "no file expert, registered RAM layers", "1 row, no file expert", "1 row, 1 file expert",
                                   "1 row, 2+ file experts"};
    for (int i = 0; i < 12; ++i) {
        const PoolStat& s = i < 5 ? by_rows[i] : i < 7 ? by_reg[i - 5] : i < 9 ? by_ram[i - 7] : by_file[i - 9];
        if (s.visits == 0) continue;
        const double v = (double) s.visits;
        basalt::log::info(area.c_str(), "pool, %s: %lld layer batches, %.2f jobs and %.2f pairs a batch (file %.2f), "
                          "%.3f ms a batch (%.0f ms in all), %.1f GB/s of whole blobs; the workers a batch, summed: wake-up %.3f ms, busy "
                          "%.3f ms, idle tail %.3f ms",
                          i < 5 ? kRows[i] : kKind[i - 5], (long long) s.visits,
                          (double) s.jobs / v, (double) s.pairs / v, (double) s.file_jobs / v, s.ms / v, s.ms,
                          s.ms > 0 ? s.bytes / 1e6 / s.ms : 0.0, s.wake / v, s.busy / v, s.tail / v);
    }
}

void TierExperts::Impl::check_rows(int layer, int rows, uint32_t ticket) {
    const int n = rows * k;
    const size_t base = (size_t) layer * n_expert;
    if (!nan_in_seen)
        for (int i = 0; i < rows * width; ++i)
            if (!std::isfinite(x_m[i])) {
                nan_in_seen = true;
                basalt::log::warn(area.c_str(), "nan-check: layer %d's expert input row %d is not finite (visit %u): "
                                  "it came in from the layers before", layer, i / width, ticket);
                break;
            }
    if (nan_out_seen || nan_in_seen) return;
    for (int p = 0; p < n; ++p) {
        const int e = ids_m[p];
        if (e < 0 || e >= n_expert || on_card[base + e] || on_peer[base + e]) continue;
        const float* o = out_m + (size_t) p * width;
        int bad = -1;
        for (int c = 0; c < width && bad < 0; ++c)
            if (!std::isfinite(o[c])) bad = c;
        if (bad < 0) continue;
        nan_out_seen = true;
        const uint8_t* b = blob[base + e];
        std::string cmp = "not compared";
        std::vector<uint8_t> held((size_t) blob_bytes[(size_t) layer]);
        if (b && by_units) b = tier->read_host(layer, e, held.data()) ? held.data() : nullptr;
        if (b && !pack_path.empty()) {
            std::vector<uint8_t> f((size_t) blob_bytes[(size_t) layer]);
            const int fd = platform::open_fd_utf8(pack_path);
            if (fd >= 0 && platform::pread_all(fd, f.data(), f.size(), blob_off[base + e])) {
                size_t diff = 0, first = f.size();
                for (size_t i = 0; i < f.size(); ++i)
                    if (f[i] != b[i]) {
                        ++diff;
                        if (first == f.size()) first = i;
                    }
                cmp = diff == 0 ? "the host bytes equal the pack's"
                                : std::to_string(diff) + " bytes differ from the pack's, the first at " + std::to_string(first);
            }
            if (fd >= 0) platform::close_fd(fd);
        }
        basalt::log::warn(area.c_str(), "nan-check: layer %d expert %d (pair %d, row %d, column %d) computed by the pool is "
                          "not finite (visit %u; host bytes %s, a RAM place %d, registered %d): %s", layer, e, p, p / k, bad, ticket,
                          b ? "set" : "null", (int) in_ram[base + e], (int) registered[base + e], cmp.c_str());
        return;
    }
}

}  // namespace basalt::core
