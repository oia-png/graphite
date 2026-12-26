// src/core/tier_experts.cpp - core::TierExperts: the tables of a window, the choices it leaves for the tier to learn, and what a
// model's windows call (basalt/core/tier_experts.hpp).
#include "tier_experts_impl.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>

namespace basalt::core {
namespace cpu = kernels::cpu;

namespace {
RouteGate tap_gate(kernels::RouterGate g) {
    return g == kernels::RouterGate::Sigmoid ? RouteGate::Sigmoid
           : g == kernels::RouterGate::SqrtSoftplus ? RouteGate::SqrtSoftplus : RouteGate::Softmax;
}
}  // namespace

// The tier's placement into the tables; false when an expert has no place at all.
bool TierExperts::Impl::place(cudaStream_t stream, std::string& err) {
    bool changed = !tables;
    tables = false;   // a failed rebuild or upload must force a full write on retry
    for (int l = 0; l < n_layers; ++l) {
        const size_t base = (size_t) l * n_expert;
        for (int e = 0; e < n_expert; ++e) {
            const ExpertTier::Source s = tier->locate(l, e);
            unsigned long long t = 0;
            const uint8_t* hb = nullptr;
            if (s.dev) t = (unsigned long long) s.dev;
            else if (!s.peer && !(hb = tier->host_blob(l, e)) && !tier->visit_reads()) {   // (visits read the file's)
                err = name + ": expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place";
                return false;
            }
            changed = changed || h_tab[base + e] != t;
            if (pd) pd->set(l, e, s.dev ? nullptr : s.peer);
            h_tab[base + e] = t;
            on_card[base + e] = t != 0;
            on_peer[base + e] = !s.dev && s.peer;
            const unsigned long long r = on_peer[base + e] ? 0 : 1;
            changed = changed || h_tab[tab_n() + base + e] != r;
            h_tab[tab_n() + base + e] = r;
            // (the visits of the window before may still read these: the blob last, once the rest is true of it)
            home[base + e] = tier->place_of(l, e);
            in_ram[base + e] = hb && hb == s.pinned;
            registered[base + e] = in_ram[base + e] && tier->ram_registered(l, e);
            std::atomic_ref<const uint8_t*>(blob[base + e]).store(hb, std::memory_order_release);
        }
    }
    if (pd && !pd->push(stream, stream == nullptr, err)) return false;
    if (changed) {
        const cudaError_t ce = cudaMemcpyAsync(d_tab, h_tab, 2 * tab_n() * sizeof(unsigned long long),
                                                cudaMemcpyHostToDevice, stream);
        if (ce != cudaSuccess) {
            err = name + ": expert tables: " + cudaGetErrorString(ce);
            return false;
        }
    }
    remember();
    tables = true;
    return true;
}

// The copies the window before carried land and the tables take them. That window may still run (a prompt's windows
// follow each other unsynced): its copies wait for its merges, the merges for the doorbell's visits, and a visit that
// reads file experts takes tier_mu, so the merges are awaited before the lock.
bool TierExperts::Impl::ready(cudaStream_t stream, std::string& err, bool window) {
    if (tier->visit_reads()) {
        int moving = -1;
        {
            std::lock_guard<std::mutex> lk(tier_mu);
            moving = tier->deepest_moving();
        }
        if (moving >= 0 && !await_merge(moving, err)) return false;
    }
    std::lock_guard<std::mutex> lk(tier_mu);
    using Clock = std::chrono::steady_clock;
    const bool timed = window && place_time.on;
    const auto now = [&] { return timed ? Clock::now() : Clock::time_point{}; };
    const auto ms = [](Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
    const auto t0 = now();
    tier->settle();
    const auto t1 = now();
    const bool same = window && tables && unchanged();   // the tables are what the last rebuild left
    const auto t2 = now();
    const bool ok = same || place(stream, err);
    if (timed) {
        const double walk = same ? 0.0 : ms(Clock::now() - t2);
        ++place_time.windows;
        place_time.walks += !same;
        place_time.land_ms += ms(t1 - t0);
        place_time.look_ms += ms(t2 - t1);
        place_time.walk_ms += walk;
        place_time.most_ms = std::max(place_time.most_ms, walk);
    }
    return ok;
}

// The window in flight is past `layer`'s merge (never with tier_mu held: a visit before it may need the lock).
bool TierExperts::Impl::await_merge(int layer, std::string& err) {
    const cudaError_t ce = window_sync::host_sync(done_ev[(size_t) layer]);
    if (ce != cudaSuccess) err = "merge of layer " + std::to_string(layer) + ": " + cudaGetErrorString(ce);
    return ce == cudaSuccess;
}

void TierExperts::Impl::remember() {
    seen_res = tier->residency_table();
    seen_ram = tier->ram_table();
    seen_failed = tier->tier_failed();
    seen_arenas = tier->slot_arenas();
    const auto& ps = tier->peers();
    seen_peer.resize(ps.size());
    for (size_t i = 0; i < ps.size(); ++i) seen_peer[i] = ps[i]->residency();
}

// Whether the tier's tables are what the last rebuild read. A card slot's address is not among them, but the times slots
// were allocated are: those lent or given up and taken back (the prompt path, the image encoder, cache growth, sleep) may
// lie elsewhere.
bool TierExperts::Impl::unchanged() const {
    if (tier->tier_failed() != seen_failed || tier->slot_arenas() != seen_arenas || tier->residency_table() != seen_res ||
        tier->ram_table() != seen_ram)
        return false;
    const auto& ps = tier->peers();
    if (ps.size() != seen_peer.size()) return false;
    for (size_t i = 0; i < ps.size(); ++i)
        if (ps[i]->residency() != seen_peer[i]) return false;
    return true;
}

// The pending window's choices through the tier's lookups and promotions (their copies wait for the next window's
// merges, issue_copies).
bool TierExperts::Impl::learn(std::string& err) {
    if (log_rows <= 0) return true;
    // Consecutive prompt windows need not sync between launches. Wait only for the preceding read-back.
    if (const cudaError_t ce = window_sync::host_sync(log_done); ce != cudaSuccess) {
        err = std::string("choice log fence: ") + cudaGetErrorString(ce);
        return false;
    }
    const int n = log_rows * k;
    if (trace) {   // the kept rows' choices, as the lookups below see them
        for (int r = 0; r < log_rows; ++r) {
            if (!row_kept[(size_t) r]) continue;
            const uint8_t wr = (uint8_t) std::min(log_rows, 255);
            for (int l = 0; l < learn_layers; ++l)
                for (int j = 0; j < k; ++j)
                    trace_row[(size_t) l * k + j] = (int16_t) h_log[(size_t) l * pairs + (size_t) r * k + j];
            std::fwrite(&wr, 1, 1, trace);
            std::fwrite(trace_row.data(), sizeof(int16_t), trace_row.size(), trace);
        }
        std::fflush(trace);
    }
    if (rtap) {   // the window's router inputs and choices; its kept rows are the ones its sessions settled from row 0
        rtap->window(log_rows, tap_tokens.data(), 0, tap_x_h, h_log, rows_cap, nullptr);
        int kept = 0;
        while (kept < log_rows && row_kept[(size_t) kept]) ++kept;
        rtap->keep(kept);
    }
    {
        std::lock_guard<std::mutex> lk(tier_mu);
        tier->begin_token(log_rows);
    }
    std::unique_lock<std::mutex> tier_lk(tier_mu, std::defer_lock);
    for (int l = 0; l < learn_layers; ++l) {   // the MTP block's experts move with the main layers' only
        const int32_t* ids = h_log + (size_t) l * pairs;
        int nu = 0;
        for (int i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            if (e < 0) continue;
            bool seen = false;
            for (int j = 0; j < nu && !seen; ++j) seen = learn_uniq[j] == e;
            if (!seen) learn_uniq[nu++] = e;
        }
        if (nu == 0) continue;
        // the window running now may be computing this layer from its RAM places: the lookup's file reads take places
        // once that visit is done, and the experts whose places they take are read from the file from then on
        std::unique_lock<std::mutex> layer_lk(layer_mu[(size_t) l], std::defer_lock);
        if (race_lock) layer_lk.lock();
        tier_lk.lock();
        const size_t base = (size_t) l * n_expert;
        const int32_t* ram = tier->ram_table().data() + base;
        std::copy(ram, ram + n_expert, ram_before.begin());
        tier->stamps_of(l, learn_uniq.data(), nu, before.data());
        ExpertTier::Lookup lk;
        if (!tier->lookup(l, learn_uniq.data(), nu, lk, err)) return false;
        tier->promote(l, lk);
        tier->stamp_rows(l, ids, log_rows, k, row_kept.data(), learn_uniq.data(), nu, before.data());
        for (int r = 0; r < near.rows(); ++r)
            if (row_kept[(size_t) r]) near.note(*tier, l, r);
        ram = tier->ram_table().data() + base;
        for (int e = 0; e < n_expert && race_lock; ++e) {
            if (ram_before[(size_t) e] < 0 || ram[e] >= 0) continue;
            in_ram[base + (size_t) e] = 0;
            registered[base + (size_t) e] = 0;
            // (a place given up to a home leaving the card is written only behind this window's merge of the layer)
            if (const uint8_t* hb = tier->host_blob(l, e); hb && !on_card[base + (size_t) e] && !on_peer[base + (size_t) e])
                blob[base + (size_t) e] = hb;
        }
        tier_lk.unlock();
        tier->fill_stages();   // the promotions' bytes, without holding up a visit's reads
    }
    log_rows = 0;
    near.done();
    return true;
}

TierExperts::TierExperts() : impl_(std::make_unique<Impl>()) {}
TierExperts::~TierExperts() = default;

// Every router's selection bias [learn_layers][n_expert] read back; empty where the routers have none, false on an error.
bool TierExperts::Impl::biases(const TierExpertsSpec& s, std::vector<float>& bias) {
    bias.clear();
    if (std::none_of(s.routers.begin(), s.routers.end(), [](const TierExpertsSpec::Router& r) { return r.bias != nullptr; })) return true;
    bias.assign(s.routers.size() * (size_t) n_expert, 0.0f);
    for (size_t l = 0; l < s.routers.size(); ++l)
        if (s.routers[l].bias && cudaMemcpy(bias.data() + l * n_expert, s.routers[l].bias, (size_t) n_expert * sizeof(float),
                                            cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    return true;
}

// The reads ahead (--exp read-ahead=N): the predictors beside the pack, where there are any.
void TierExperts::Impl::open_ahead(const TierExpertsSpec& s) {
    ahead_per = std::max(0, (int) exp_flag("read-ahead", 0));
    ahead_layers = std::max(1, (int) exp_flag("ahead-layers", 2));
    ahead_ids.assign((size_t) std::max(ahead_per, 1), 0);
    if (ahead_per == 0) return;
    ahead_have.assign((size_t) n_expert, 0);
    ahead_chance = std::clamp((float) (exp_flag("ahead-chance", 50) / 100.0), 0.01f, 0.99f);
    const std::string path = std::filesystem::path(s.pack).replace_extension(".route-ahead").string();
    std::error_code ec;
    if (s.pack.empty() || s.routers.empty() || !std::filesystem::exists(path, ec)) {
        basalt::log::info(area.c_str(), "reads ahead: by the experts' use (no learned routers at %s)", path.c_str());
        return;
    }
    std::vector<float> bias;
    std::string why = "cannot read the biases";
    if (!biases(s, bias) || !routes.open(path, (uint32_t) learn_layers, (uint32_t) width, (uint32_t) n_expert, (uint32_t) k,
                                         bias.empty() ? nullptr : bias.data(), why))
        basalt::log::warn(area.c_str(), "reads ahead: by the experts' use: %s", why.c_str());
    else
        basalt::log::info(area.c_str(), "reads ahead: up to %d experts a visit for each of the next %d, chance %.0f%% or more, by %s",
                          ahead_per, std::min(ahead_layers, routes.distances()), 100.0 * (double) ahead_chance, path.c_str());
}

// The routers' logits, biases and ages for the near misses (TierExpertsSpec::near_misses).
bool TierExperts::Impl::open_near(const TierExpertsSpec& s, std::string& err) {
    if (!tier->visit_reads() || !s.near_misses) return true;
    NearMisses::Gates g;
    g.layers = learn_layers, g.n_expert = n_expert, g.n_embd = s.n_embd, g.k = k;
    g.gate = s.gate;
    for (const TierExpertsSpec::Router& r : s.routers) g.bias.push_back(r.bias);
    if (near.open(g, err)) return true;
    err = name + ": " + err;
    return false;
}

// The route trace and the route tap (--diag-route-tap DIR); what cannot be set up stays off with a warning.
void TierExperts::Impl::open_tap(const TierExpertsSpec& s) {
    const std::string& dir = diagnostics().route_tap;
    if (dir.empty()) return;
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(dir), ec);
    const std::string path = (std::filesystem::path(dir) / (name + "-ids.bin")).string();
    trace = basalt::platform::open_file_utf8(path, "ab");
    if (!trace) {
        basalt::log::warn(area.c_str(), "route trace: cannot open %s", path.c_str());
    } else {
        trace_row.assign((size_t) learn_layers * k, 0);
        std::fseek(trace, 0, SEEK_END);
        if (std::ftell(trace) == 0) {
            const uint32_t head[4] = {0x5344494Du, (uint32_t) learn_layers, (uint32_t) k, (uint32_t) n_expert};
            std::fwrite(head, sizeof head, 1, trace);   // "MIDS"
        }
        basalt::log::info(area.c_str(), "route trace: the kept rows' choices to %s", path.c_str());
    }
    if ((int) s.routers.size() != learn_layers ||
        std::any_of(s.routers.begin(), s.routers.end(), [](const TierExpertsSpec::Router& r) { return r.gate == nullptr; }))
        return;
    if (!(rtap = RouteTap::claim())) {
        basalt::log::warn(area.c_str(), "route tap: held elsewhere");
        return;
    }
    // the routers (BF16 [n_expert][n_embd]) and their selection biases, read back once
    RouteTap::Spec spec;
    spec.dir = dir;
    spec.model = name;
    spec.visits = learn_layers;
    spec.n_in = tap_in = s.n_embd;
    spec.n_expert = n_expert;
    spec.top_k = k;
    spec.gate = tap_gate(s.gate);
    spec.blob_bytes.assign(s.blob_bytes.begin(), s.blob_bytes.begin() + learn_layers);
    const size_t w = (size_t) n_expert * (size_t) s.n_embd;
    std::vector<uint16_t> routers((size_t) learn_layers * w);
    std::vector<float> bias;
    bool ok = biases(s, bias);
    spec.has_bias = !bias.empty();
    for (int l = 0; l < learn_layers && ok; ++l)
        ok = cudaMemcpy(routers.data() + (size_t) l * w, s.routers[(size_t) l].gate, w * sizeof(uint16_t), cudaMemcpyDeviceToHost) ==
             cudaSuccess;
    const size_t xb = (size_t) learn_layers * (size_t) rows_cap * (size_t) tap_in * sizeof(float);
    std::string why;
    if (!ok || cudaMalloc(&tap_x_dev, xb) != cudaSuccess || cudaHostAlloc((void**) &tap_x_h, xb, cudaHostAllocDefault) != cudaSuccess ||
        !rtap->open(spec, routers.data(), bias.empty() ? nullptr : bias.data(), why)) {
        (void) cudaGetLastError();
        basalt::log::warn(area.c_str(), "route tap off: %s", why.empty() ? "cannot set it up" : why.c_str());
        rtap->release();
        rtap = nullptr;
        return;
    }
    tap_tokens.assign((size_t) rows_cap, 0);
    basalt::log::info(area.c_str(), "route tap: the router inputs and choices of every window to %s", dir.c_str());
}

std::unique_ptr<TierExperts> TierExperts::make(const TierExpertsSpec& s, ExpertTier& tier, std::string& err) {
    if (s.rows < 1 || s.rows > kernels::kBellRows || s.top_k < 1 || s.rows * s.top_k > kernels::kBellPairs || s.n_layers < 1 ||
        s.n_layers > 0xff + 1 || tier.lookup_layers() > s.n_layers || s.layout.size() != (size_t) s.n_layers ||
        s.blob_bytes.size() != (size_t) s.n_layers || !s.host_rows || s.routers.size() > (size_t) tier.lookup_layers()) {
        err = s.name + ": the experts off the card do not fit this geometry";
        return nullptr;
    }
    if (tier.lookups_read() || tier.mixed_formats()) {
        err = s.name + (tier.lookups_read() ? ": the doorbell's lookups run a window late and cannot read the file"
                                            : ": the doorbell computes layers whose experts share one format");
        return nullptr;
    }
    std::unique_ptr<TierExperts> out(new TierExperts());
    Impl& p = *out->impl_;
    p.tier = &tier;
    p.area = s.area;
    p.name = s.name;
    p.n_layers = s.n_layers;
    p.learn_layers = tier.lookup_layers();
    p.n_expert = s.n_expert;
    p.k = s.top_k;
    p.width = s.width;
    p.rows_cap = s.rows;
    p.pairs = s.rows * s.top_k;
    p.layout = s.layout;
    p.blob_bytes = s.blob_bytes;
    for (const uint64_t b : s.blob_bytes) p.bus_slot = std::max<uint64_t>(p.bus_slot, (b + 255) / 256 * 256);
    const size_t pairs = (size_t) p.pairs, tab_n = p.tab_n();
    p.quant.assign((size_t) s.rows, 0);
    p.row_kept.assign((size_t) s.rows, 0);
    p.before.assign(pairs, {});
    p.kind.assign(pairs, 0);
    p.uniq.assign(pairs, 0);
    p.on_card.assign(tab_n, 0);
    p.on_peer.assign(tab_n, 0);
    p.blob.assign(tab_n, nullptr);
    p.in_ram.assign(tab_n, 0);
    p.home.assign(tab_n, -1);
    p.registered.assign(tab_n, 0);
    p.by_units = tier.by_units();
    p.layer_mu = std::make_unique<std::mutex[]>((size_t) s.n_layers);
    p.race_lock = exp_flag("race-lock", 1) > 0 && !tier.visit_reads();
    p.ram_before.assign((size_t) s.n_expert, -1);
    p.learn_uniq.assign(pairs, 0);
    p.cnt.assign(pairs, 0);
    p.fill.assign((size_t) kernels::kBusSlots, 0);
    p.order.assign(pairs, 0);
    p.want.assign(pairs, 0);
    p.on_landing = exp_flag("read-landed") > 0;
    p.place_time.on = exp_flag("place-time") > 0;
    p.round_w.assign(pairs, 0);
    p.round_in.assign(pairs, 0);
    p.in_use.assign(pairs, 0);
    p.want_host.assign(2 * pairs, nullptr);
    p.want_done.assign(pairs, 0);
    p.want_job.assign(pairs, -1);
    p.want_place.assign(pairs, -1);
    p.jobs.resize(pairs);
    p.job_of.assign((size_t) s.n_expert, -1);
    p.open_ahead(s);
    if (!p.open_near(s, err)) return nullptr;
    if ((p.nan_check = exp_flag("nan-check") > 0)) {
        p.pack_path = s.pack;
        p.blob_off.assign(tab_n, 0);
        for (int l = 0; l < s.n_layers; ++l)
            for (int e = 0; e < s.n_expert; ++e) p.blob_off[(size_t) l * s.n_expert + e] = tier.file_offset(l, e);
    }
    p.act_stride = tier.act_stride();
    p.acts = (uint8_t*) platform::alloc_aligned((size_t) s.rows * p.act_stride, 64);
    const unsigned mapped = cudaHostAllocMapped | cudaHostAllocPortable;
    if (!p.acts || cudaMalloc(&p.d_tab, 2 * tab_n * sizeof(unsigned long long)) != cudaSuccess ||
        cudaHostAlloc((void**) &p.h_tab, 2 * tab_n * sizeof(unsigned long long), cudaHostAllocDefault) != cudaSuccess ||
        cudaEventCreateWithFlags(&p.log_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaMalloc(&p.d_log, (size_t) p.n_layers * pairs * sizeof(int32_t)) != cudaSuccess ||
        cudaHostAlloc((void**) &p.h_log, (size_t) p.n_layers * pairs * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &p.bell, sizeof(kernels::MoeBell), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.bell_dev, p.bell, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.x_m, (size_t) s.rows * p.width * sizeof(float), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.x_dev, p.x_m, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.ids_m, pairs * sizeof(int32_t), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.ids_dev, p.ids_m, 0) != cudaSuccess || !(p.out_m = s.host_rows) ||
        cudaHostGetDevicePointer((void**) &p.out_dev, p.out_m, 0) != cudaSuccess ||
        cudaMalloc(&p.seq, sizeof(uint32_t)) != cudaSuccess || cudaMemset(p.seq, 0, sizeof(uint32_t)) != cudaSuccess) {
        cudaGetLastError();
        err = s.name + ": cannot set up the experts' tables and hand-off";
        return nullptr;
    }
    p.done_ev.assign((size_t) p.n_layers, nullptr);
    for (cudaEvent_t& e : p.done_ev)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = s.name + ": cannot create the experts' events";
            return nullptr;
        }
    std::memset(p.h_tab, 0, 2 * tab_n * sizeof(unsigned long long));
    *p.bell = kernels::MoeBell{};
    tier.settle();
    if (!tier.peers().empty() && s.card_to_card) {
        PeerDirect::Shape shape;
        shape.area = s.area, shape.name = s.name;
        shape.layers = p.learn_layers, shape.n_expert = s.n_expert, shape.top_k = s.top_k, shape.width = s.width;
        shape.layout = s.layout.front();
        std::string why;
        p.pd = PeerDirect::make(tier, shape, why);
        if (!p.pd) basalt::log::warn(s.area.c_str(), "peer exchange through the host: %s", why.c_str());
    }
    // --exp expert-bus=1: part of the experts off the card over the bus, computed on the card (not beside a second card,
    // whose device the doorbell's thread runs on)
    if (s.over_bus && exp_flag("expert-bus") > 0 && tier.peers().empty()) {
        p.bus_on = true;
        if (const double pct = exp_flag("bus-share", -1); pct >= 0) {
            p.bus_fixed = (float) (pct / 100.0);
            std::fill(std::begin(p.bus_share), std::end(p.bus_share), p.bus_fixed);
        }
        if (!p.open_bus(err)) return nullptr;
    }
    if (!p.place(nullptr, err) || cudaDeviceSynchronize() != cudaSuccess) {
        if (err.empty()) err = s.name + ": cannot write the expert tables";
        return nullptr;
    }
    p.off = s.moves || std::find(p.on_card.begin(), p.on_card.end(), (uint8_t) 0) != p.on_card.end();
    p.open_tap(s);
    if (p.off) {
        p.server = std::thread([&p] { p.serve(); });
        basalt::log::info(s.area.c_str(), "experts: the card's from its tables, the others through the doorbell (%d pool workers%s)",
                          tier.pool()->workers(), tier.peer() ? ", beside the second card's" : "");
    }
    return out;
}

bool TierExperts::off_card() const { return impl_->off; }
const unsigned long long* TierExperts::tab(int l) const { return impl_->d_tab + (size_t) l * impl_->n_expert; }
int32_t* TierExperts::choices(int l) const { return impl_->d_log + (size_t) l * impl_->pairs; }

bool TierExperts::begin_window(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (!p.off) return true;
    p.reopen();
    if (failed(err)) return false;
    p.wake();
    return p.ready(stream, err, true);
}

bool TierExperts::launch_peers(int rows, std::string& err) {
    Impl& p = *impl_;
    if (!p.pd || rows > kernels::kPeerRows) return true;
    if (failed(err) || !p.pd->post(rows, err)) return false;   // queued by a thread of its own while this one launches the window
    p.direct_on = true;
    return true;
}

void TierExperts::peer_send(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream) {
    Impl& p = *impl_;
    if (p.direct_on && l < p.pd->layers()) kernels::peer_send(p.pd->link(l), ids, x, rows, p.k, p.width, stream);
}

void TierExperts::ring(int l, int rows, const float* x, cudaStream_t stream, const float* scale, bool early) {
    Impl& p = *impl_;
    kernels::MoeRing how;
    how.scale = scale;
    how.peer_has = p.direct_on && l < p.pd->layers() ? p.pd->link(l).has : nullptr;
    how.gate = p.bus_on ? p.wires.gate : nullptr;
    how.early = early;
    kernels::moe_ring(choices(l), rows, p.k, tab(l), x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev, p.seq, stream, how);
}

bool TierExperts::bus() const { return impl_->bus_on; }

void TierExperts::bus_pass(int l, int rows, const void* exq, void* scratch, float* out, cudaStream_t stream) {
    Impl& p = *impl_;
    kernels::moe_bus_take(p.wires, p.bell_dev, stream);
    kernels::native_expert_grouped(p.layout[(size_t) l], p.wires.ptr, p.wires.start, p.wires.n_groups, p.wires.dst, p.wires.tok,
                                   kernels::kBusSlots, (int64_t) rows * p.k, exq, scratch, out, stream, kernels::kBusSlots / 2);
}

bool TierExperts::peer() const { return impl_->tier->peer() != nullptr; }

void TierExperts::ring_peer(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream) {
    Impl& p = *impl_;
    kernels::MoeRing how;
    how.peer_only = true;
    kernels::moe_ring(ids, rows, p.k, p.d_tab + p.tab_n() + (size_t) l * p.n_expert, x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev,
                      p.seq, stream, how);
}

void TierExperts::merge_peer(int l, int rows, const int32_t* ids, float* out, cudaStream_t stream) {
    Impl& p = *impl_;
    kernels::moe_merge(ids, rows, p.k, p.d_tab + p.tab_n() + (size_t) l * p.n_expert, p.out_dev, out, p.width, p.bell_dev, p.seq, stream);
}

void TierExperts::merge(int l, int rows, float* out, cudaStream_t stream, const void* warm, size_t warm_bytes, bool early) {
    Impl& p = *impl_;
    kernels::MoeMerge how;
    how.warm = warm;
    how.warm_bytes = warm_bytes;
    if (p.direct_on && l < p.pd->layers()) how.link = p.pd->link(l);
    how.bus_pair = p.bus_on ? p.bus_pair_dev : nullptr;
    how.early = early;
    kernels::moe_merge(choices(l), rows, p.k, tab(l), p.out_dev, out, p.width, p.bell_dev, p.seq, stream, how);
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cs);   // a captured window records the event as its own node
    if (const cudaError_t ce = cudaEventRecordWithFlags(p.done_ev[(size_t) l], stream,
                                                        cs == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault);
        ce != cudaSuccess)
        p.fail(std::string("merge event: ") + cudaGetErrorString(ce));
}

void TierExperts::issue_copies() {
    Impl& p = *impl_;
    if (!p.off) return;
    // the window before's choices, read while this window runs (its own log lands after its kernels, end_window)
    if (std::string err; !p.learn(err)) p.fail(err);
    for (int l = 0; l < p.n_layers; ++l) {
        // (a move to a second card waits on the host for the merge: before the lock, as in ready)
        if (p.tier->visit_reads() && p.tier->peer() != nullptr) {
            bool far = false;
            {
                std::lock_guard<std::mutex> lk(p.tier_mu);
                far = p.tier->moving_far(l);
            }
            if (std::string err; far && !p.await_merge(l, err)) p.fail(err);
        }
        std::lock_guard<std::mutex> lk(p.tier_mu);
        p.tier->issue_after(l, p.done_ev[(size_t) l]);
    }
}

void TierExperts::tap(int l, int rows, const float* x, cudaStream_t stream) {
    Impl& p = *impl_;
    if (!p.rtap || l < 0 || l >= p.learn_layers || rows > p.rows_cap) return;
    cudaMemcpyAsync(p.tap_x_dev + (size_t) l * p.rows_cap * p.tap_in, x, (size_t) rows * p.tap_in * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream);
}

float* TierExperts::near_logits(int l, int rows) {
    return impl_->near.logits(l, rows);
}

void TierExperts::end_window(int rows, cudaStream_t stream) {
    Impl& p = *impl_;
    if (!p.off) return;
    p.log_rows = rows;
    p.near.end_window(rows, stream);
    if (p.rtap)
        cudaMemcpyAsync(p.tap_x_h, p.tap_x_dev, (size_t) p.learn_layers * p.rows_cap * p.tap_in * sizeof(float),
                        cudaMemcpyDeviceToHost, stream);
    if (p.direct_on) {
        if (std::string e; !p.pd->settle(e)) p.fail(e);
        p.pd->end(stream);
        p.direct_on = false;
    }
    std::fill(p.row_kept.begin(), p.row_kept.end(), (uint8_t) 0);
    if (const cudaError_t ce = cudaMemcpyAsync(p.h_log, p.d_log, (size_t) p.n_layers * p.pairs * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, stream);
        ce != cudaSuccess)
        p.fail(std::string("choice log read-back: ") + cudaGetErrorString(ce));
    if (const cudaError_t ce = cudaEventRecord(p.log_done, stream); ce != cudaSuccess)
        p.fail(std::string("choice log event: ") + cudaGetErrorString(ce));
}

void TierExperts::settle_rows(int row0, int kept) {
    Impl& p = *impl_;
    if (!p.off || p.log_rows <= 0) return;
    for (int r = row0; r < row0 + kept && r < p.log_rows; ++r) p.row_kept[(size_t) r] = 1;
}

bool TierExperts::prompt_begin(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (!p.off) return true;
    p.reopen();
    if (failed(err)) return false;
    return p.ready(stream, err) && p.learn(err);
}

int64_t TierExperts::follow_ram(uint64_t wanted) {
    Impl& p = *impl_;
    if (!p.off || !p.tier || !p.tier->visit_reads()) return -1;
    std::lock_guard<std::mutex> lk(p.tier_mu);
    const int64_t gave = p.tier->follow_ram(wanted);
    p.drop_evicted();
    return gave;
}

bool TierExperts::failed(std::string& err) const {
    if (impl_->pd) {
        if (const int word = impl_->pd->lost(); word != 0) {
            const int layer = (word >> 8) - 1;   // the wait's number in the low byte, its layer plus one above it
            err = impl_->name + ": a wait for the second card gave up (wait " + std::to_string(word & 255) +
                  (layer >= 0 ? ", layer " + std::to_string(layer) : std::string()) + ")";
            return true;
        }
    }
    std::lock_guard<std::mutex> lk(impl_->err_mu);
    if (impl_->error.empty()) return false;
    err = impl_->name + ": experts off the card: " + impl_->error;
    impl_->told = true;
    return true;
}

}  // namespace basalt::core
