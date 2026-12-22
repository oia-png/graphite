// include/basalt/core/elastic_array.hpp - a device array that reserves its whole address range up front and backs it with
// physical memory as it is used. The address never moves, so kernel arguments and captured graphs stay valid.
#pragma once

#include "basalt/core/kv_reservoir.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

class ElasticArray {
public:
    ElasticArray() = default;
    ~ElasticArray();
    ElasticArray(const ElasticArray&) = delete;
    ElasticArray& operator=(const ElasticArray&) = delete;

    /// Reserves `bytes` of address space; a grow maps whole steps of `step_granules` allocation granules. Without virtual
    /// memory management the whole array is allocated at once. `step_extents`: each step is an allocation of its own, so
    /// release_front can give the array's first steps back one by one (the K/V archive's far tier).
    bool open(uint64_t bytes, std::string& err, uint32_t step_granules = 4, bool step_extents = false);
    /// The array on `bytes` of a range another array reserved, from `base` (whole granules from a granule; needs virtual
    /// memory management): this array backs and gives back its bytes there and never releases the range, which outlives it.
    bool open_at(uint8_t* base, uint64_t bytes, std::string& err, uint32_t step_granules = 4);
    /// Backs at least the first `bytes` bytes (rounded up to the allocation granularity; the new bytes are zeroed, on
    /// `stream`, which this waits for: null is the legacy stream, whose work queues behind whatever else runs on the card).
    /// False with `err` when the device has no memory for them with `keep_free` left; what was backed stays.
    /// With an active `reservoir` (a held KV floor) the new bytes are backed by its pages, one granule each: the floor's free
    /// pages first (no device memory is asked for), new ones above it (those need `keep_free` left free). An array that
    /// has backing keeps the source of its first bytes (the reservoir, or its own mappings) until a trim leaves it none.
    bool ensure(uint64_t bytes, uint64_t keep_free, std::string& err, void* stream = nullptr, KvReservoir* reservoir = nullptr);
    /// The device bytes ensure(bytes) would back beyond what is backed now (its rounding included); 0 when it backs nothing.
    uint64_t growth(uint64_t bytes) const;
    /// The device bytes ensure(bytes) backs from nothing (its rounding included), whatever is backed now; 0 for a plain
    /// array, which is backed whole from open.
    uint64_t span(uint64_t bytes) const;
    /// Gives back the whole allocations that lie past `bytes` (the device is synchronised first); the address range stays.
    /// Nothing is released when the device cannot be confirmed idle or the array's backing is uncertain.
    /// With an active `reservoir` the pages go back to it (the floor first, the driver above it).
    void trim(uint64_t bytes, KvReservoir* reservoir = nullptr);
    /// Gives back the whole allocations that lie before `bytes` (the device is synchronised first): the bytes before
    /// front() are not backed any more. The allocation that holds `bytes` and everything after it stay.
    void release_front(uint64_t bytes);
    /// With nothing backed: the next grow starts at `bytes` rounded down to a step, and the bytes before it stay unbacked
    /// (they are a released front's). Nothing changes while anything is backed.
    void start_at(uint64_t bytes);
    /// Backs the bytes from `bytes` (rounded down to a step) up to front() again, zeroed on `stream`, from where the array's
    /// pages come (its reservoir, or its own mappings). False with `err`.
    bool restore_front(uint64_t bytes, std::string& err, void* stream = nullptr);
    /// The device bytes restore_front(bytes) would back.
    uint64_t front_growth(uint64_t bytes) const;
    /// An island: [off, off + n) below front(), backed as an allocation of its own and not cleared (the far tier's
    /// magnifier fills it). off and n whole granules, clear of the other islands. False with `err`.
    bool map_island(uint64_t off, uint64_t n, std::string& err);
    /// The island at `off` given back (the device synchronised first); its bytes (0: none there).
    uint64_t unmap_island(uint64_t off);
    /// Every island given back; their bytes.
    uint64_t drop_islands();
    uint64_t island_bytes() const;
    /// The allocation granularity (0 without virtual memory management).
    uint64_t granule() const { return plain_ ? 0 : gran_; }
    /// False once a new extent's map, clear or release could not be confirmed: the array is not grown or trimmed again.
    bool usable() const { return !unusable_; }
    /// The last ensure failed only because the device lacked the memory (nothing was mapped).
    bool out_of_memory() const { return out_of_memory_; }
    uint8_t* data() const { return base_; }
    /// The end of the backed bytes: they are [front(), backed()), and front() is 0 until release_front.
    uint64_t backed() const { return backed_; }
    uint64_t front() const { return front_; }
    /// The device bytes the array maps.
    uint64_t mapped() const { return backed_ - front_; }
    uint64_t capacity() const { return reserved_; }
    /// The array is one whole allocation (no virtual memory management): backed and zeroed from open, never trimmed.
    bool plain() const { return plain_; }

private:
    bool ensure_paged(uint64_t n, uint64_t keep_free, std::string& err, void* stream, KvReservoir& reservoir);
    struct Extent {
        uint64_t off, bytes;
        unsigned long long handle;
    };
    bool drop_extent(const Extent& e);
    uint8_t* base_ = nullptr;
    uint64_t reserved_ = 0, backed_ = 0, front_ = 0, gran_ = 0, step_ = 0;
    bool step_extents_ = false;
    // Maps and clears [off, off + n) as one allocation, recorded at the back or the front of extents_.
    bool map_extent(uint64_t off, uint64_t n, bool at_front, std::string& err, void* stream);
    int device_ = -1;
    bool unusable_ = false;   // a map, clear or release could not be confirmed: the range's backing is not known
    bool out_of_memory_ = false;
    bool plain_ = false;   // one cudaMalloc, no virtual memory
    bool borrowed_ = false;   // the range is another array's (open_at): it is not released here
    std::vector<Extent> extents_;
    std::vector<Extent> islands_;   // allocations below front_, outside [front_, backed_)
    KvReservoir* reservoir_ = nullptr;   // the source of extents_' pages (one granule each); null: its own mappings
};

}  // namespace basalt::core
