// src/core/elastic_array.cpp - see elastic_array.hpp.
#include "basalt/core/elastic_array.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>

namespace basalt::core {

namespace {
// The new bytes are zero before any other stream can read them.
bool clear_extent(void* data, uint64_t bytes, bool& idle, cudaStream_t stream = nullptr) {
    const cudaError_t clear = cudaMemsetAsync(data, 0, bytes, stream);
    idle = cudaStreamSynchronize(stream) == cudaSuccess;
    return clear == cudaSuccess && idle;
}
}  // namespace

ElasticArray::~ElasticArray() {
    if (!base_) return;
    const OnDevice on_device(device_);
    if (plain_) {
        cudaFree(base_);
        return;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) return;
    for (const Extent& e : extents_) {
        if (reservoir_) {
            if (vmm::unmap_only(base_ + e.off, e.bytes)) reservoir_->give(e.handle);
        } else {
            vmm::unmap(base_ + e.off, e.bytes, e.handle);
        }
    }
    for (const Extent& e : islands_) vmm::unmap(base_ + e.off, e.bytes, e.handle);   // islands are the array's own
    if (!borrowed_) vmm::release_range(base_, reserved_);
}

bool ElasticArray::open(uint64_t bytes, std::string& err, uint32_t step_granules, bool step_extents) {
    if (bytes == 0) bytes = 1;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    if (vmm::supported()) {
        constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
        const uint64_t g = vmm::granularity();
        if (g > 0 && bytes <= kMax - (g - 1)) {
            const uint64_t mult = step_granules > 0 ? (uint64_t) step_granules : 1;
            const uint64_t step = g <= kMax / mult ? g * mult : g;
            const uint64_t res = (bytes + g - 1) / g * g;
            if (uint8_t* va = vmm::reserve(res, g); va != nullptr) {   // on a granule, so a segment can be another array's
                device_ = dev;
                gran_ = g;
                step_ = step;
                step_extents_ = step_extents;
                reserved_ = res;
                base_ = va;
                return true;
            }
        }
    }
    void* p = nullptr;
    if (cudaMalloc(&p, (size_t) bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "out of device memory for the array";
        return false;
    }
    bool idle = false;
    if (!clear_extent(p, bytes, idle)) {
        if (idle) cudaFree(p);
        (void) cudaGetLastError();
        err = "cannot initialize the array";
        return false;
    }
    device_ = dev;
    base_ = (uint8_t*) p;
    reserved_ = backed_ = bytes;
    plain_ = true;
    return true;
}

bool ElasticArray::open_at(uint8_t* base, uint64_t bytes, std::string& err, uint32_t step_granules) {
    const uint64_t g = vmm::supported() ? vmm::granularity() : 0;
    if (base_ != nullptr || g == 0 || base == nullptr || (uint64_t) (uintptr_t) base % g != 0 || bytes == 0 || bytes % g != 0) {
        err = "a borrowed range takes virtual memory management and whole granules from a granule";
        return false;
    }
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    const uint64_t mult = step_granules > 0 ? (uint64_t) step_granules : 1;
    device_ = dev;
    gran_ = g;
    step_ = g <= std::numeric_limits<uint64_t>::max() / mult ? g * mult : g;
    reserved_ = bytes;
    base_ = base;
    borrowed_ = true;
    return true;
}

uint64_t ElasticArray::span(uint64_t bytes) const {
    if (!base_ || plain_ || gran_ == 0 || step_ == 0 || bytes == 0 || bytes > reserved_) return 0;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t rounded = bytes <= kMax - (step_ - 1) ? (bytes + step_ - 1) / step_ * step_ : reserved_;
    return std::min(reserved_, rounded);
}

uint64_t ElasticArray::growth(uint64_t bytes) const {
    if (bytes <= backed_) return 0;
    const uint64_t target = span(bytes);
    return target > backed_ ? target - backed_ : 0;
}

bool ElasticArray::ensure(uint64_t bytes, uint64_t keep_free, std::string& err, void* stream, KvReservoir* reservoir) {
    out_of_memory_ = false;
    if (unusable_) {
        err = "the array's backing is uncertain";
        return false;
    }
    if (bytes <= backed_) return true;
    if (bytes > reserved_) {
        err = "the array is full";
        return false;
    }
    const uint64_t n = growth(bytes);
    if (n == 0) return true;
    const OnDevice on_device(device_);
    const uint64_t want = backed_ + n;
    if (extents_.empty()) front_ = backed_;
    // the first extent decides where the array's pages come from until it holds none again: its extents are all the
    // reservoir's one-granule pages or all its own mappings
    if (extents_.empty()) reservoir_ = reservoir != nullptr && reservoir->active() && reservoir->granule() == gran_ ? reservoir : nullptr;
    if (reservoir_) return ensure_paged(n, keep_free, err, stream, *reservoir_);
    if (keep_free > 0) {
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!device_memory(-1, free_b, total_b, why)) {
            err = "cannot read the free device memory: " + why;
            return false;
        }
        if (keep_free > free_b || n > free_b - keep_free) {
            err = "the VRAM reserve of " + std::to_string(keep_free >> 20) + " MiB stays free";
            return false;
        }
    }
    while (backed_ < want) {   // what a failed step leaves backed stays
        const uint64_t m = step_extents_ ? std::min(step_, want - backed_) : want - backed_;
        if (!map_extent(backed_, m, false, err, stream)) return false;
        backed_ += m;
    }
    return true;
}

bool ElasticArray::map_extent(uint64_t off, uint64_t n, bool at_front, std::string& err, void* stream) {
    const auto record = [&](unsigned long long h) {
        if (at_front) extents_.insert(extents_.begin(), Extent{off, n, h});
        else extents_.push_back(Extent{off, n, h});
    };
    const unsigned long long h = vmm::map(base_ + off, n, &out_of_memory_);
    if (!h) {   // any failure but a clean out-of-memory may leave the range mapped untracked
        unusable_ = !out_of_memory_;
        err = out_of_memory_ ? "out of device memory for the array" : "the array's new backing could not be mapped";
        return false;
    }
    bool idle = false;
    if (!clear_extent(base_ + off, n, idle, (cudaStream_t) stream)) {
        // not idle: the range stays mapped and recorded (the destructor unmaps it), though outside [front_, backed_)
        if (!idle) record(h);
        unusable_ = !idle || !vmm::unmap(base_ + off, n, h);
        err = "cannot initialize the array's new backing";
        return false;
    }
    record(h);
    return true;
}

bool ElasticArray::ensure_paged(uint64_t n, uint64_t keep_free, std::string& err, void* stream, KvReservoir& res) {
    const uint64_t pages = n / gran_;
    if (keep_free > 0) {   // only the pages the floor cannot give are new device memory
        const uint64_t fresh = pages > res.free_pages() ? (pages - res.free_pages()) * gran_ : 0;
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (fresh > 0) {
            if (!device_memory(-1, free_b, total_b, why)) {
                err = "cannot read the free device memory: " + why;
                return false;
            }
            if (keep_free > free_b || fresh > free_b - keep_free) {
                err = "the VRAM reserve of " + std::to_string(keep_free >> 20) + " MiB stays free";
                return false;
            }
        }
    }
    const uint64_t start = backed_;
    const size_t first = extents_.size();
    const auto undo = [&] {   // the pages mapped so far go back; the extents past `first` are this call's
        while (extents_.size() > first) {
            const Extent& e = extents_.back();
            if (!vmm::unmap_only(base_ + e.off, e.bytes)) {   // still mapped: its record stays and its page is not given back
                unusable_ = true;
                return;
            }
            res.give(e.handle);
            extents_.pop_back();
        }
    };
    for (uint64_t i = 0; i < pages; ++i) {
        const unsigned long long h = res.take(&out_of_memory_);
        if (!h) {
            undo();
            err = out_of_memory_ ? "out of device memory for the array" : "the array's new backing could not be created";
            return false;
        }
        if (!vmm::map_handle(base_ + start + i * gran_, gran_, h)) {
            res.give(h);
            undo();
            unusable_ = true;   // a failed map may leave the range in an unknown state
            err = "the array's new backing could not be mapped";
            return false;
        }
        extents_.push_back({start + i * gran_, gran_, h});
    }
    bool idle = false;
    if (!clear_extent(base_ + start, n, idle, (cudaStream_t) stream)) {
        if (!idle) unusable_ = true;   // work may still touch the pages: they stay mapped and recorded
        else undo();
        err = "cannot initialize the array's new backing";
        return false;
    }
    backed_ = start + n;
    return true;
}

// An extent of extents_ unmapped: its page back to the reservoir when the array's pages are the reservoir's.
bool ElasticArray::drop_extent(const Extent& e) {
    if (reservoir_) {
        if (!vmm::unmap_only(base_ + e.off, e.bytes)) return false;
        reservoir_->give(e.handle);
        return true;
    }
    return vmm::unmap(base_ + e.off, e.bytes, e.handle);
}

uint64_t ElasticArray::front_growth(uint64_t bytes) const {
    if (!base_ || plain_ || step_ == 0) return 0;
    const uint64_t lo = bytes / step_ * step_;
    return lo < front_ ? front_ - lo : 0;
}

bool ElasticArray::map_island(uint64_t off, uint64_t n, std::string& err) {
    out_of_memory_ = false;
    if (unusable_ || plain_ || !base_ || gran_ == 0) {
        err = "the array has no virtual memory to map an island";
        return false;
    }
    if (n == 0 || off % gran_ || n % gran_ || off + n > front_) {
        err = "an island must be whole granules below the front";
        return false;
    }
    for (const Extent& e : islands_)
        if (off < e.off + e.bytes && e.off < off + n) {
            err = "the island overlaps another";
            return false;
        }
    const OnDevice on_device(device_);
    const unsigned long long h = vmm::map(base_ + off, n, &out_of_memory_);
    if (!h) {
        unusable_ = !out_of_memory_;
        err = out_of_memory_ ? "out of device memory for an island" : "an island could not be mapped";
        return false;
    }
    islands_.push_back(Extent{off, n, h});
    return true;
}

uint64_t ElasticArray::unmap_island(uint64_t off) {
    for (size_t i = 0; i < islands_.size(); ++i) {
        if (islands_[i].off != off) continue;
        const OnDevice on_device(device_);
        if (cudaDeviceSynchronize() != cudaSuccess || !vmm::unmap(base_ + islands_[i].off, islands_[i].bytes, islands_[i].handle)) {
            unusable_ = true;   // its record goes: the range is not mapped again
            islands_.erase(islands_.begin() + (ptrdiff_t) i);
            return 0;
        }
        const uint64_t n = islands_[i].bytes;
        islands_.erase(islands_.begin() + (ptrdiff_t) i);
        return n;
    }
    return 0;
}

uint64_t ElasticArray::drop_islands() {
    uint64_t n = 0;
    while (!islands_.empty()) n += unmap_island(islands_.back().off);   // a failed one is dropped from the records too
    return n;
}

uint64_t ElasticArray::island_bytes() const {
    uint64_t n = 0;
    for (const Extent& e : islands_) n += e.bytes;
    return n;
}

void ElasticArray::start_at(uint64_t bytes) {
    if (unusable_ || plain_ || !base_ || step_ == 0 || !extents_.empty() || !islands_.empty()) return;
    front_ = backed_ = std::min(bytes, reserved_) / step_ * step_;
}

bool ElasticArray::restore_front(uint64_t bytes, std::string& err, void* stream) {
    out_of_memory_ = false;
    if (unusable_) {
        err = "the array's backing is uncertain";
        return false;
    }
    if (front_growth(bytes) == 0) return true;
    if (!islands_.empty()) {   // the run maps down over them: the caller drops them first
        err = "islands lie below the front";
        return false;
    }
    const OnDevice on_device(device_);
    const uint64_t lo = bytes / step_ * step_;
    while (reservoir_ && front_ > lo) {   // the reservoir's pages, one granule each
        const uint64_t at = front_ - gran_;
        const unsigned long long h = reservoir_->take(&out_of_memory_);
        if (!h) {
            err = out_of_memory_ ? "out of device memory for the array" : "the array's new backing could not be created";
            return false;
        }
        if (!vmm::map_handle(base_ + at, gran_, h)) {
            reservoir_->give(h);
            unusable_ = true;   // a failed map may leave the range in an unknown state
            err = "the array's new backing could not be mapped";
            return false;
        }
        bool idle = false;
        if (!clear_extent(base_ + at, gran_, idle, (cudaStream_t) stream)) {
            if (idle && vmm::unmap_only(base_ + at, gran_)) {
                reservoir_->give(h);
            } else {   // still mapped: recorded for the destructor, its page not given back
                extents_.insert(extents_.begin(), Extent{at, gran_, h});
                unusable_ = true;
            }
            err = "cannot initialize the array's new backing";
            return false;
        }
        extents_.insert(extents_.begin(), Extent{at, gran_, h});
        front_ = at;
    }
    while (front_ > lo) {   // downwards from the front, so what a failed step leaves backed is one run
        const uint64_t at = step_extents_ ? std::max(lo, (front_ - 1) / step_ * step_) : lo;
        if (!map_extent(at, front_ - at, true, err, stream)) return false;
        front_ = at;
    }
    return true;
}

void ElasticArray::release_front(uint64_t bytes) {
    if (unusable_ || plain_ || !base_ || extents_.empty() || extents_.front().off + extents_.front().bytes > bytes) return;
    const OnDevice on_device(device_);
    if (cudaDeviceSynchronize() != cudaSuccess) {   // a reader may still use what would go
        unusable_ = true;
        return;
    }
    size_t n = 0;
    while (n < extents_.size() && extents_[n].off + extents_[n].bytes <= bytes) {
        if (!drop_extent(extents_[n])) {   // its record stays: the range is not reused
            unusable_ = true;
            break;
        }
        ++n;
    }
    extents_.erase(extents_.begin(), extents_.begin() + (ptrdiff_t) n);
    front_ = extents_.empty() ? backed_ : extents_.front().off;
}

void ElasticArray::trim(uint64_t bytes, KvReservoir*) {
    if (unusable_ || plain_ || !base_) return;
    if (!extents_.empty() && extents_.back().off >= bytes) {
        const OnDevice on_device(device_);
        if (cudaDeviceSynchronize() != cudaSuccess) {   // a reader may still use what would go
            unusable_ = true;
            return;
        }
        while (!extents_.empty() && extents_.back().off >= bytes) {
            if (!drop_extent(extents_.back())) {   // its record stays: the range is not reused
                unusable_ = true;
                return;
            }
            extents_.pop_back();
        }
    }
    if (extents_.empty() && !islands_.empty()) drop_islands();   // no run left above them: nothing of theirs is read again
    if (extents_.empty()) {   // nothing is backed: the next grow starts where the trim ends (0 unless a front was released)
        front_ = backed_ = std::min(front_, step_ ? bytes / step_ * step_ : 0);
        return;
    }
    backed_ = std::min(backed_, extents_.back().off + extents_.back().bytes);
}

}  // namespace basalt::core
