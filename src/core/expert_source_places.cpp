// src/core/expert_source_places.cpp - the experts only the file holds, read by the engine itself: core::FilePlaces in place
// of the mapping (expert_source.hpp).
#include "basalt/core/diag.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/core/file_places.hpp"
#include "basalt/core/host_plan.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <thread>
#include <utility>

namespace basalt::core {

namespace {
constexpr uint64_t kPage = 4096;
}  // namespace

/// Page-locked buffers, one an expert: it is read or copied into one, and goes to the card from there. A buffer takes the
/// next expert once that copy is over.
struct FileExpertSource::CardRing {
    static constexpr size_t kBuffers = 16;
    struct Buffer {
        uint8_t* at = nullptr;
        cudaEvent_t copied = nullptr;   // behind its last copy
        uint64_t ticket = 0;            // the read that fills it, 0 when the bytes are there
        void* dst = nullptr;            // where they go; null once that copy is queued
        cudaStream_t stream = nullptr;
        size_t skip = 0, bytes = 0;
    };
    std::array<Buffer, kBuffers> buffers;
    size_t next = 0;
    FilePlaces* places = nullptr;
    std::mutex mu;

    bool open(FilePlaces& from, size_t bytes, std::string& err) {
        places = &from;
        for (Buffer& b : buffers) {
            cudaError_t e = host_alloc((void**) &b.at, bytes, cudaHostAllocDefault);
            if (e == cudaSuccess) e = cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming);
            if (e != cudaSuccess) {
                err = std::string("the file experts' buffers for the card: ") + cudaGetErrorString(e);
                return false;
            }
        }
        return true;
    }
    ~CardRing() {
        std::string err;
        for (Buffer& b : buffers) {
            if (b.dst != nullptr && b.ticket != 0) (void) places->copied(b.ticket, err);
            if (b.copied != nullptr) {
                (void) cudaEventSynchronize(b.copied);
                (void) cudaEventDestroy(b.copied);
            }
            if (b.at != nullptr) (void) cudaFreeHost(b.at);
        }
    }
    /// Its expert's bytes are there: their copy is queued.
    bool send(Buffer& b, std::string& err) {
        void* const dst = std::exchange(b.dst, nullptr);
        if (dst == nullptr) return true;
        if (b.ticket != 0 && !places->copied(b.ticket, err)) return false;
        cudaError_t e = cudaMemcpyAsync(dst, b.at + b.skip, b.bytes, cudaMemcpyHostToDevice, b.stream);
        if (e == cudaSuccess) e = cudaEventRecord(b.copied, b.stream);
        if (e != cudaSuccess) err = std::string("copying an expert to the card: ") + cudaGetErrorString(e);
        return e == cudaSuccess;
    }
};

/// The way back: page-locked buffers that experts leaving the card are copied into, and the thread that carries them on into
/// their places, which the driver does not know.
struct FileExpertSource::HomeRing {
    static constexpr uint64_t kRoom = 128ull << 20;       ///< the buffers' bytes, but for the fewest
    static constexpr uint64_t kFewest = 4, kMost = 64;
    struct Buffer {
        uint8_t* at = nullptr;
        cudaEvent_t copied = nullptr;   // behind the copy out of the slot
        uint8_t* place = nullptr;       // FilePlaces::take_for's
        int layer = 0, expert = 0;
        size_t bytes = 0;
    };
    std::vector<Buffer> buffers;
    std::vector<Buffer*> free;          // under mu
    std::deque<Buffer*> out;            // ... in the order of their copies
    bool quit = false;                  // ...
    std::mutex mu;
    std::condition_variable cv;
    FilePlaces* places = nullptr;
    std::thread thread;

    bool open(FilePlaces& to, uint64_t bytes, std::string& err) {
        places = &to;
        int device = 0;
        cudaError_t e = cudaGetDevice(&device);
        buffers.resize((size_t) std::clamp(kRoom / bytes, kFewest, kMost));
        for (Buffer& b : buffers) {
            if (e == cudaSuccess) e = host_alloc((void**) &b.at, (size_t) bytes, cudaHostAllocDefault);
            if (e == cudaSuccess) e = cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming | cudaEventBlockingSync);
            free.push_back(&b);
        }
        if (e != cudaSuccess) {
            err = std::string("the buffers for experts leaving the card: ") + cudaGetErrorString(e);
            (void) cudaGetLastError();
            return false;
        }
        thread = std::thread([this, device] { run(device); });
        return true;
    }
    ~HomeRing() {
        if (thread.joinable()) {   // it carries home what is out first: a copy may still write into its buffer
            {
                std::lock_guard<std::mutex> g(mu);
                quit = true;
            }
            cv.notify_one();
            thread.join();
        }
        for (Buffer& b : buffers) {
            if (b.copied != nullptr) (void) cudaEventDestroy(b.copied);
            if (b.at != nullptr) (void) cudaFreeHost(b.at);
        }
    }
    void run(int device) {
        (void) cudaSetDevice(device);
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [this] { return quit || !out.empty(); });
            if (out.empty()) return;
            Buffer* const b = out.front();
            out.pop_front();
            lk.unlock();
            if (const cudaError_t e = cudaEventSynchronize(b->copied); e == cudaSuccess) {
                std::memcpy(b->place, b->at, b->bytes);
                places->arrived(b->layer, b->expert, b->place);
            } else {
                places->gave_up(b->place);
                basalt::log::warn("basalt", "an expert leaving the card stays in the file: %s", cudaGetErrorString(e));
            }
            lk.lock();
            free.push_back(b);
        }
    }
    /// False when every buffer is out.
    bool send(int layer, int expert, const void* slot, size_t bytes, cudaStream_t stream) {
        Buffer* b = nullptr;
        {
            std::lock_guard<std::mutex> g(mu);
            if (free.empty()) return false;
            b = free.back();
            free.pop_back();
        }
        b->layer = layer;
        b->expert = expert;
        b->bytes = bytes;
        b->place = places->take_for(layer, expert);
        bool sent = false;
        if (b->place != nullptr) {
            cudaError_t e = cudaMemcpyAsync(b->at, slot, bytes, cudaMemcpyDeviceToHost, stream);
            if (e == cudaSuccess) e = cudaEventRecord(b->copied, stream);
            sent = e == cudaSuccess;
            if (!sent) {
                (void) cudaStreamSynchronize(stream);   // (nothing writes into the buffer any more)
                (void) cudaGetLastError();
                places->gave_up(b->place);
                basalt::log::warn("basalt", "an expert leaving the card stays in the file: %s", cudaGetErrorString(e));
            }
        }
        {
            std::lock_guard<std::mutex> g(mu);
            if (sent) out.push_back(b);
            else free.push_back(b);
        }
        if (sent) cv.notify_one();
        return true;
    }
};

bool FileExpertSource::file_only(int64_t layer, int64_t expert) const {
    return places_ != nullptr && layer >= 0 && expert >= 0 && layer < n_layers_ && expert < n_expert_ &&
           !in_copy((size_t) layer * (size_t) n_expert_ + (size_t) expert);
}

bool FileExpertSource::open_places(uint64_t room, const std::vector<std::pair<int32_t, int32_t>>& rank,
                                   const std::function<bool(int32_t, int32_t)>& on_card, std::string& err) {
    if (base_ == nullptr || places_ != nullptr) {
        err = "the experts' file is not open";
        return false;
    }
    FilePlaces::Spec spec;
    spec.area = "basalt";
    spec.path = path_;
    spec.n_layers = (int) n_layers_;
    spec.n_expert = (int) n_expert_;
    spec.keep_use = (int) exp_flag("keep-use", spec.keep_use);
    spec.depth = (int) exp_flag("read-depth", spec.depth);
    spec.piece = (uint32_t) exp_flag("read-piece", (double) (spec.piece >> 10)) << 10;
    spec.from_card = exp_flag("card-home", 1) != 0;   // --exp card-home=0: what the card gives up is read again
    spec.experts.resize((size_t) blobs_);
    std::vector<uint8_t> left((size_t) blobs_, 0);   // the experts only the file holds
    int64_t n_left = 0;
    uint64_t largest = 0;
    for (int64_t l = 0; l < n_layers_; ++l)
        for (int64_t e = 0; e < n_expert_; ++e) {
            const size_t i = (size_t) l * (size_t) n_expert_ + (size_t) e;
            spec.experts[i] = {file_off_ + blob_off_at(l, e), blob_bytes_at(l, e)};
            largest = std::max(largest, spec.experts[i].bytes);
            left[i] = !in_copy(i) && !on_card((int32_t) l, (int32_t) e);
            n_left += left[i];
        }
    const uint64_t each = (largest + 2 * kPage - 2) / kPage * kPage;   // (wherever in a page an expert begins)
    if (places_most_ > 0) room = std::min(room, places_most_ - std::min(places_most_, resident_bytes()));
    spec.room = std::min(room, (uint64_t) n_left * each);
    if (FilePlaces::places_in(spec, spec.room) < std::min<int64_t>(FilePlaces::kLeast, n_left) || n_left == 0) {
        err = n_left == 0 ? "no expert is left in the file" : "no room for the file experts' RAM places";
        if (n_left > 0) platform::ram_guard_reclaim_view(base_, mapped_bytes_);
        return false;
    }
    std::vector<int32_t> first;
    first.reserve((size_t) n_left);
    const auto take = [&](int64_t l, int64_t e) {
        if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) return;
        const size_t i = (size_t) l * (size_t) n_expert_ + (size_t) e;
        if (std::exchange(left[i], (uint8_t) 0)) first.push_back((int32_t) i);
    };
    for (const auto& [l, e] : rank) take(l, e);
    for (int64_t l = 0; l < n_layers_; ++l)
        for (int64_t e = 0; e < n_expert_; ++e) take(l, e);

    const auto t0 = std::chrono::steady_clock::now();
    const bool from_card = spec.from_card;
    auto places = std::make_unique<FilePlaces>();
    auto ring = std::make_shared<CardRing>();
    {
        std::lock_guard<std::mutex> g(advise_mu_);
        end_view();
    }
    if (!places->open(std::move(spec), err) || !ring->open(*places, (size_t) (each + kPage), err) || !places->fill(first, err)) {
        ring.reset();
        places.reset();
        if (std::string map_err; !map(map_err)) err += "; " + map_err;
        else platform::ram_guard_reclaim_view(base_, mapped_bytes_);   // (as finish_complement leaves it)
        return false;
    }
    places_ = std::move(places);
    ring_ = std::move(ring);
    if (from_card) {
        home_ = std::make_shared<HomeRing>();
        if (std::string herr; !home_->open(*places_, largest, herr)) {
            home_.reset();
            basalt::log::warn("basalt", "%s: they are read from the file again", herr.c_str());
        }
    }
    basalt::log::info("basalt", "%lld experts are only in the file: %lld RAM places (%.2f GiB) for them, filled in %.1f s, read %s",
                      (long long) n_left, (long long) places_->places(), (double) places_->bytes() / 1073741824.0,
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), places_->how());
    if (home_)
        basalt::log::info("basalt", "experts that leave the card take RAM places again, through %zu page-locked buffers",
                          home_->buffers.size());
    return true;
}

bool FileExpertSource::queue_card_copy(int64_t layer, int64_t expert, void* dst, void* stream, std::string& err) {
    if (!file_only(layer, expert)) return ExpertSource::queue_card_copy(layer, expert, dst, stream, err);
    if (dst == nullptr) {
        err = "expert " + std::to_string(expert) + " of layer " + std::to_string(layer) + " has no slot on the card";
        return false;
    }
    std::lock_guard<std::mutex> g(ring_->mu);
    CardRing::Buffer& b = ring_->buffers[ring_->next++ % CardRing::kBuffers];
    if (!ring_->send(b, err)) return false;
    if (const cudaError_t e = cudaEventSynchronize(b.copied); e != cudaSuccess) {
        err = std::string("copying an expert to the card: ") + cudaGetErrorString(e);
        return false;
    }
    b.skip = (size_t) ((file_off_ + blob_off_at(layer, expert)) % kPage);
    b.bytes = (size_t) blob_bytes_at(layer, expert);
    b.dst = dst;
    b.stream = (cudaStream_t) stream;
    b.ticket = places_->start_copy((int) layer, (int) expert, b.at + b.skip, /*around=*/true);
    return b.ticket != 0 || ring_->send(b, err);
}

bool FileExpertSource::flush_card_copies(std::string& err) {
    if (!ring_) return true;
    std::lock_guard<std::mutex> g(ring_->mu);
    bool ok = true;
    for (size_t i = 0; i < CardRing::kBuffers; ++i)
        ok = ring_->send(ring_->buffers[(ring_->next + i) % CardRing::kBuffers], err) && ok;
    return ok;
}

bool FileExpertSource::bring_home(int64_t layer, int64_t expert, const void* slot, void* stream) {
    if (!home_ || slot == nullptr || !file_only(layer, expert)) return true;
    return home_->send((int) layer, (int) expert, slot, (size_t) blob_bytes_at(layer, expert), (cudaStream_t) stream);
}

uint64_t FileExpertSource::release(int64_t layer, int64_t expert) {
    if (places_) places_->let_go((int) layer, (int) expert);
    return 0;
}

int64_t FileExpertSource::file_reads() const {
    return file_reads_.load(std::memory_order_relaxed) + (places_ ? places_->counts().read : 0);
}

int64_t FileExpertSource::ram_reads() const {
    return ram_reads_.load(std::memory_order_relaxed) + (places_ ? places_->counts().served : 0);
}

uint64_t FileExpertSource::file_read_bytes() const {
    uint64_t bytes = file_read_bytes_.load(std::memory_order_relaxed);
    if (places_) {
        const FilePlaces::Counts c = places_->counts();
        bytes += c.read_bytes + c.copied_bytes;
    }
    return bytes;
}

}  // namespace basalt::core
