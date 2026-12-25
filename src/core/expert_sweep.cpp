// src/core/expert_sweep.cpp - a layer's experts brought to the card a group at a time, for a chunk of a prompt.
#include "basalt/core/expert_sweep.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/compiler.hpp"

#include <algorithm>
#include <chrono>

namespace basalt::core {
namespace {

constexpr uint64_t kPage = 4096;   // what the unbuffered reads land on

void spin() {
    for (int i = 0; i < 32; ++i) platform::cpu_relax();
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

ExpertSweep::~ExpertSweep() {
    close();
    for (std::unique_ptr<Buffer[]>* set : {&file_, &ram_})
        for (int i = 0; *set && i < (set == &file_ ? kFileBuffers : kRamBuffers); ++i)
            if ((*set)[(size_t) i].out) cudaEventDestroy((*set)[(size_t) i].out);
    for (int h = 0; h < 2; ++h) {
        if (in_[h]) cudaEventDestroy(in_[h]);
        if (done_[h]) cudaEventDestroy(done_[h]);
        if (copy_[h]) cudaStreamDestroy(copy_[h]);
    }
}

bool ExpertSweep::fits(const ExpertTier& tier) { return tier.peers().empty(); }

uint64_t ExpertSweep::turn_bytes(const ExpertTier& tier) {
    uint64_t most = 0;
    for (int l = 0; tier.by_units() && l < tier.layers(); ++l) most = std::max(most, tier.down_part(l).bytes);
    return (most + 255) / 256 * 256;
}

bool ExpertSweep::open(ExpertTier& tier, uint8_t* staging, int group, uint64_t slot, std::string& err, int first, uint64_t turn) {
    close();
    if (!fits(tier) || group < 1 || staging == nullptr) {
        err = "no sweep over these experts";
        return false;
    }
    if (!made_) {
        const auto event = [](cudaEvent_t* e) { return *e != nullptr || cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess; };
        bool ok = true;
        if (!file_) file_ = std::make_unique<Buffer[]>(kFileBuffers);
        if (!ram_) ram_ = std::make_unique<Buffer[]>(kRamBuffers);
        for (int i = 0; i < kFileBuffers; ++i) ok = ok && event(&file_[(size_t) i].out);
        for (int i = 0; i < kRamBuffers; ++i) ok = ok && event(&ram_[(size_t) i].out);
        for (int h = 0; h < 2; ++h)
            ok = ok && event(&in_[h]) && event(&done_[h]) &&
                 (copy_[h] != nullptr || cudaStreamCreateWithFlags(&copy_[h], cudaStreamNonBlocking) == cudaSuccess);
        if (!ok) {
            (void) cudaGetLastError();
            err = "cannot create the prompt's copy streams";
            return false;
        }
        made_ = true;
    }
    const uint64_t each = (slot + kPage - 1) / kPage * kPage;
    ram_n_ = (int) std::clamp<uint64_t>(kBufferBytes / each, kFileBuffers + kRamBatch, kFileBuffers + kRamBuffers) - kFileBuffers;
    if (cudaHostAlloc((void**) &pinned_, (size_t) ((uint64_t) (kFileBuffers + ram_n_) * each), cudaHostAllocDefault) != cudaSuccess) {
        (void) cudaGetLastError();
        pinned_ = nullptr;
        err = "cannot pin the prompt's buffers of the experts off the card";
        return false;
    }
    const auto reset = [&](Buffer& b, int i) {
        b.p = pinned_ + (size_t) i * each;
        b.state = Buffer::idle;
        b.load = kUnused;
    };
    for (int i = 0; i < kFileBuffers; ++i) reset(file_[(size_t) i], i);
    for (int i = 0; i < ram_n_; ++i) reset(ram_[(size_t) i], kFileBuffers + i);
    tier_ = &tier;
    staging_ = staging;
    group_ = group;
    slot_ = slot;
    turn_ = turn;
    for (auto& t : turns_) t.clear();
    layer_ = -1;
    next_ = first;   // its experts are read ahead at once
    ahead_ = 0;
    bad_copy_ = false;
    loads_.clear();
    groups_.clear();
    of_file_.clear();
    of_ram_.clear();
    file_at_ = ram_at_ = 0;
    totals_ = {};
    return true;
}

void ExpertSweep::close() {
    if (tier_ == nullptr) return;
    if (!jobs_.empty()) tier_->pool()->idle_stop();
    jobs_.clear();
    for (int i = 0; i < kFileBuffers; ++i) {
        std::string late;
        if (Buffer& b = file_[(size_t) i]; b.state == Buffer::filling && !tier_->file_reads().drop(b.ticket))
            (void) tier_->file_reads().wait_for(b.ticket, late);
    }
    for (cudaStream_t s : copy_) (void) cudaStreamSynchronize(s);
    cudaFreeHost(pinned_);
    pinned_ = nullptr;
    tier_ = nullptr;
}

bool ExpertSweep::from_file(int layer, int e) const {
    return tier_->locate(layer, e).dev == nullptr && tier_->host_blob(layer, e) == nullptr;
}

void ExpertSweep::drop(Buffer& b) {
    ++totals_.unused;
    b.load = kUnused;   // (a read that is out lands first)
    if (b.state == Buffer::full || (b.state == Buffer::filling && tier_->file_reads().drop(b.ticket))) b.state = Buffer::idle;
}

void ExpertSweep::plan(int layer, const int32_t* bounds, const uint8_t** addr) {
    const int ne = tier_->experts_per_layer();
    layer_ = layer;
    loads_.clear();
    groups_.clear();
    of_file_.clear();
    of_ram_.clear();
    file_at_ = ram_at_ = 0;
    int lo = 0, k = 0;
    for (int e = 0; e < ne; ++e) {
        addr[e] = nullptr;
        if (bounds[e + 1] <= bounds[e]) continue;
        const ExpertTier::Source s = tier_->locate(layer, e);
        if (s.dev) {
            addr[e] = s.dev;
            continue;
        }
        if (k == group_) {
            groups_.push_back({lo, e, k});
            lo = e;
            k = 0;
        }
        Load l;
        l.expert = e;
        l.group = (int32_t) groups_.size();
        l.to = staging_ + ((size_t) (l.group & 1) * (size_t) group_ + (size_t) k++) * slot_;
        addr[e] = l.to;
        (tier_->host_blob(layer, e) ? of_ram_ : of_file_).push_back((int32_t) loads_.size());   // (a mapped file is memory)
        loads_.push_back(l);
    }
    groups_.push_back({lo, ne, k});
    // What was read ahead goes to its load; an expert no row chose gives its buffer back. So does one with as many of the
    // layer's file experts before it as there are buffers: places may have gone back to the system since it was read
    // (follow_ram), their experts come first now, and buffers full of later groups' would leave none to read them into.
    const auto soon = of_file_.begin() + (std::ptrdiff_t) std::min(of_file_.size(), (size_t) kFileBuffers);
    for (int i = 0; i < kFileBuffers; ++i) {
        Buffer& b = file_[(size_t) i];
        if (b.load != kAhead || (b.state != Buffer::filling && b.state != Buffer::full)) continue;
        const auto it = b.layer != layer ? soon : std::find_if(of_file_.begin(), soon, [&](int32_t j) {
            return loads_[(size_t) j].expert == b.expert;
        });
        if (it == soon) {
            drop(b);
            continue;
        }
        b.load = *it;
        loads_[(size_t) *it].read = true;
    }
    next_ = -1;
    ahead_ = 0;
}

void ExpertSweep::send(Load& load, const uint8_t* from, uint32_t units) {
    const uint64_t bytes = tier_->expert_bytes(layer_, load.expert);
    const int h = load.group & 1;
    const auto part = [&](uint8_t* to, uint64_t lo, uint64_t hi) {
        if (hi > lo && cudaMemcpyAsync(to, from + lo, (size_t) (hi - lo), cudaMemcpyHostToDevice, copy_[h]) != cudaSuccess) bad_copy_ = true;
    };
    if (units == 0) {
        part(load.to, 0, bytes);
    } else {
        const ExpertTier::DownPart d = tier_->down_part(layer_);
        uint8_t* const by_unit = staging_ + 2 * (uint64_t) group_ * slot_ + kPage + (uint64_t) (load.to - staging_) / slot_ * turn_;
        part(load.to, 0, d.off);
        part(by_unit, d.off, d.off + d.bytes);
        part(load.to + d.off + d.bytes, d.off + d.bytes, bytes);
        turns_[h].push_back({by_unit, load.to + d.off, units});
        ++totals_.turned;
    }
    --groups_[(size_t) load.group].left;
}

bool ExpertSweep::serve_file(size_t launched, bool& moved, std::string& err) {
    FileReads& reads = tier_->file_reads();
    reads.drive();
    bool queued = false;
    for (int i = 0; i < kFileBuffers; ++i) {
        Buffer& b = file_[(size_t) i];
        if (b.state == Buffer::leaving && cudaEventQuery(b.out) != cudaErrorNotReady) b.state = Buffer::idle;
        if (b.state == Buffer::filling) {
            const FileReads::State s = reads.state(b.ticket);
            if (s == FileReads::State::failed) {
                b.state = Buffer::idle;
                return reads.wait_for(b.ticket, err);   // (says why)
            }
            if (s == FileReads::State::landed) {
                b.state = b.load == kUnused ? Buffer::idle : Buffer::full;
                moved = true;
            }
        }
        if (b.state == Buffer::full && b.load >= 0 && open_for(launched, loads_[(size_t) b.load])) {
            Load& l = loads_[(size_t) b.load];
            send(l, b.p);
            if (cudaEventRecord(b.out, copy_[l.group & 1]) != cudaSuccess) bad_copy_ = true;
            b.state = Buffer::leaving;
            ++totals_.file_experts;
            totals_.file_bytes += tier_->expert_bytes(layer_, l.expert);
            moved = true;
        }
        if (b.state != Buffer::idle) continue;
        // the next expert the file has: this layer's, in the groups' order, then the next layer's
        while (file_at_ < of_file_.size() && loads_[(size_t) of_file_[file_at_]].read) ++file_at_;
        if (file_at_ < of_file_.size()) {
            b.load = of_file_[file_at_++];
            loads_[(size_t) b.load].read = true;
            b.layer = layer_;
            b.expert = loads_[(size_t) b.load].expert;
        } else {
            while (next_ >= 0 && ahead_ < tier_->experts_per_layer() && !from_file(next_, ahead_)) ++ahead_;
            if (next_ < 0 || ahead_ >= tier_->experts_per_layer()) continue;
            b.load = kAhead;
            b.layer = next_;
            b.expert = ahead_++;
        }
        b.ticket = reads.submit({tier_->file_offset(b.layer, b.expert), tier_->expert_bytes(b.layer, b.expert), b.p}, /*urgent=*/true);
        b.state = Buffer::filling;
        queued = moved = true;
    }
    if (queued) reads.drive();
    return true;
}

void ExpertSweep::fill_job(void* ctx, int job, int, const std::atomic<bool>&) {
    ExpertSweep& s = *static_cast<ExpertSweep*>(ctx);
    Buffer& b = *s.jobs_[(size_t) job];
    (void) s.tier_->read_host(b.layer, b.expert, b.p);   // (its place cannot go while the layer is swept)
    b.filled.store(true, std::memory_order_release);
}

void ExpertSweep::serve_ram(size_t launched, bool& moved) {
    kernels::cpu::ExpertPool& pool = *tier_->pool();
    size_t left = 0;
    for (Buffer* b : jobs_) {
        if (b->state == Buffer::filling && b->filled.load(std::memory_order_acquire)) b->state = Buffer::full;
        left += b->state == Buffer::filling;
    }
    if (!jobs_.empty() && left == 0) {
        pool.idle_stop();
        jobs_.clear();
        moved = true;
    }
    for (int i = 0; i < ram_n_; ++i) {
        Buffer& b = ram_[(size_t) i];
        if (b.state == Buffer::leaving && cudaEventQuery(b.out) != cudaErrorNotReady) b.state = Buffer::idle;
        if (b.state != Buffer::full || !open_for(launched, loads_[(size_t) b.load])) continue;
        Load& l = loads_[(size_t) b.load];
        send(l, b.p);
        if (cudaEventRecord(b.out, copy_[l.group & 1]) != cudaSuccess) bad_copy_ = true;
        b.state = Buffer::leaving;
        moved = true;
    }
    // the next experts: from a page-locked place the card copies by itself, the others go through a buffer, a batch of them at
    // a time (one of a few would hold the workers up for as long)
    if (!jobs_.empty()) return;
    const int batch = std::min(kRamBatch, ram_n_ / 2);   // (the others are on their way to the card meanwhile)
    int idle = 0;
    for (int i = 0; i < ram_n_; ++i) idle += ram_[(size_t) i].state == Buffer::idle;
    if (idle < batch && (size_t) idle < of_ram_.size() - ram_at_) return;
    int at = 0;
    for (; ram_at_ < of_ram_.size(); ++ram_at_) {
        Load& l = loads_[(size_t) of_ram_[ram_at_]];
        const int32_t place = tier_->place_of(layer_, l.expert);
        const uint32_t units = place < 0 || !tier_->by_units() ? 0 : tier_->place_units(place);
        if (tier_->ram_registered(layer_, l.expert) && (units == 0 || turn_ > 0)) {   // (false for a mapped file's)
            if (!open_for(launched, l)) break;
            send(l, tier_->pinned_blob(layer_, l.expert), units);
        } else {
            while (at < ram_n_ && ram_[(size_t) at].state != Buffer::idle) ++at;
            if (at == ram_n_ || (int) jobs_.size() == batch) break;
            Buffer& b = ram_[(size_t) at];
            b.load = of_ram_[ram_at_];
            b.layer = layer_;
            b.expert = l.expert;
            b.filled.store(false, std::memory_order_relaxed);
            b.state = Buffer::filling;
            jobs_.push_back(&b);
        }
        ++totals_.ram_experts;
        totals_.ram_bytes += tier_->expert_bytes(layer_, l.expert);
        moved = true;
    }
    if (jobs_.empty()) return;
    if (pool.workers() > 1) {
        pool.idle_start(&ExpertSweep::fill_job, this, (int) jobs_.size());
    } else {   // no worker takes work between batches
        for (int j = 0; j < (int) jobs_.size(); ++j) fill_job(this, j, 1, std::atomic<bool>{false});
    }
}

bool ExpertSweep::wait(cudaEvent_t ev, std::string& err) {
    for (;;) {
        const cudaError_t ce = cudaEventQuery(ev);
        if (ce == cudaSuccess) return true;
        if (ce != cudaErrorNotReady) {
            err = std::string("the prompt failed on the card: ") + cudaGetErrorString(ce);
            return false;
        }
        bool moved = false;
        if (!serve_file(0, moved, err)) return false;
        if (!moved) spin();
    }
}

bool ExpertSweep::run(cudaStream_t st, int next, const std::function<void(int e0, int e1)>& products, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    next_ = next;
    ahead_ = 0;
    size_t launched = 0;
    bool ok = true;
    while (ok && launched < groups_.size()) {
        bool moved = false;
        ok = serve_file(launched, moved, err);
        if (!ok) break;
        serve_ram(launched, moved);
        for (; launched < groups_.size() && groups_[launched].left == 0; ++launched) {
            const Group& g = groups_[launched];
            const int h = (int) (launched & 1);
            const auto note = [&](cudaError_t ce) { bad_copy_ = bad_copy_ || ce != cudaSuccess; };
            if (auto& t = turns_[h]; !t.empty()) {
                const ExpertTier::DownPart d = tier_->down_part(layer_);
                note(kernels::mxfp4_units_to_rows(t.data(), (int) t.size(), d.n_ff, d.n_out, copy_[h]));
                t.clear();
            }
            note(cudaEventRecord(in_[h], copy_[h]));
            note(cudaStreamWaitEvent(st, in_[h], 0));
            products(g.lo, g.hi);
            note(cudaEventRecord(done_[h], st));   // the half is free for the group after the next one
            note(cudaStreamWaitEvent(copy_[h], done_[h], 0));
            moved = true;
        }
        if (bad_copy_) {
            err = "a copy of an expert to the card failed";
            ok = false;
        }
        if (!moved) spin();
    }
    if (!jobs_.empty()) {   // (only after a failure)
        tier_->pool()->idle_stop();
        jobs_.clear();
    }
    totals_.wait_ms += ms_since(t0);
    return ok;
}

}  // namespace basalt::core
