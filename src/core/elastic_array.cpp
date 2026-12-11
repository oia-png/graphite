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
    for (const Extent& e : extents_) vmm::unmap(base_ + e.off, e.bytes, e.handle);
    for (const Extent& e : islands_) vmm::unmap(base_ + e.off, e.bytes, e.handle);
    vmm::release_range(base_, reserved_);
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
            if (uint8_t* va = vmm::reserve(res); va != nullptr) {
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

uint64_t ElasticArray::growth(uint64_t bytes) const {
    if (!base_ || plain_ || gran_ == 0 || step_ == 0 || bytes <= backed_ || bytes > reserved_) return 0;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t rounded = bytes <= kMax - (step_ - 1) ? (bytes + step_ - 1) / step_ * step_ : reserved_;
    const uint64_t target = std::min(reserved_, rounded);
    return target > backed_ ? target - backed_ : 0;
}

bool ElasticArray::ensure(uint64_t bytes, uint64_t keep_free, std::string& err, void* stream) {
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
    if (extents_.empty()) front_ = backed_;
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
        const Extent& e = extents_[n];
        if (!vmm::unmap(base_ + e.off, e.bytes, e.handle)) {   // its record stays: the range is not reused
            unusable_ = true;
            break;
        }
        ++n;
    }
    extents_.erase(extents_.begin(), extents_.begin() + (ptrdiff_t) n);
    front_ = extents_.empty() ? backed_ : extents_.front().off;
}

void ElasticArray::trim(uint64_t bytes) {
    if (unusable_ || plain_ || !base_) return;
    if (!extents_.empty() && extents_.back().off >= bytes) {
        const OnDevice on_device(device_);
        if (cudaDeviceSynchronize() != cudaSuccess) {   // a reader may still use what would go
            unusable_ = true;
            return;
        }
        while (!extents_.empty() && extents_.back().off >= bytes) {
            const Extent& e = extents_.back();
            if (!vmm::unmap(base_ + e.off, e.bytes, e.handle)) {   // its record stays: the range is not reused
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
