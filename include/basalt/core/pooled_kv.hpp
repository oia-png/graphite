// include/basalt/core/pooled_kv.hpp - a session's per-position caches backed from a model's KV pool (kv_pool.hpp): each cache
// reserves the address range of the whole context (ElasticArray) and maps it as the conversation grows, so kernels, cache
// addresses and captured graphs are those of contiguous caches and a row's bits do not change. A session's fixed regions
// (add_fixed) come from the same pool while it holds any position, so an idle slot costs nothing. The shared piece a model's
// session builds its ModelSession::kv_back / kv_trim / kv_bytes on.
#pragma once

#include "basalt/core/elastic_array.hpp"
#include "basalt/core/kv_pool.hpp"
#include "basalt/core/kv_floor.hpp"
#include "basalt/core/kv_reservoir.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {

/// The pool a model's sessions share, and the lock over it: a prompt read on a worker thread backs its cells beside the
/// serving thread's.
struct SharedKvPool {
    KvPool pool;
    std::mutex mu;
    /// The pages the sessions' growth takes from (kv_reservoir.hpp): empty unless a floor is held.
    KvReservoir reservoir;
    /// The floor asked on this card (--kv-pool full|N; 0: none) and the room the start leaves it (hold_kv_floor).
    int64_t floor_asked = 0;
    KvFloorCard floor_card;
    /// The pages of one conversation of the whole context on this card, set when a floor is held (ExpertTierSpec::kv_floor_one_conv).
    uint64_t floor_one_conv = 0;
    /// Makes the reservoir the page source of the current device's sessions before the floor is held, for a model whose
    /// sessions back positions while it loads (KvReservoir::open). False with `err` without virtual memory management.
    bool open_reservoir(std::string& err);
    /// Holds `bytes` of the current device as the floor (--kv-pool full|N): before any session backs a position, or after
    /// open_reservoir, the pages its sessions took since counting toward it. False with `err` when the driver has no virtual
    /// memory management or the card cannot give them.
    bool hold_floor(uint64_t bytes, std::string& err);
};

/// Holds a model's KV floor on the current device (--kv-pool full|N; core/kv_floor.hpp) as `shape` lays it out on the card,
/// out of the pool's `budget` and what the card has free (the pages an opened reservoir already has counted in) beyond
/// `shape.after`, what the start still places on it once the floor is held (kv_floor_room). A floor past that room is
/// refused with the numbers and the largest count of tokens that fits (the floor is never cut to what fits). With `defer`
/// it is not refused here: nothing is held, the start goes on and check_kv_floors refuses it once the slots are made, the
/// count it names counting their buffers too (a model whose cards hold one floor each names the count every card fits).
bool hold_kv_floor(SharedKvPool& shared, int64_t floor, const KvFloorShape& shape, uint64_t budget, std::string& err, bool defer = false);

/// Once a model's pool budgets are final (the slots' own buffers placed): every card's floor must fit its room at the hold
/// and its budget less `unmapped`, the bytes the sessions count beside their pages there. Refused (kv_floor_refusal) with the
/// first card short and the largest count of tokens every card fits. Reads the plans hold_kv_floor kept with `defer`, then
/// drops them (they read the start's state).
struct KvFloorCheck {
    SharedKvPool* shared = nullptr;
    uint64_t unmapped = 0;
};
bool check_kv_floors(const std::vector<KvFloorCheck>& cards, std::string& err);

/// Bytes [at, at + n) of a cache's cells laid end to end (`row` bytes a cell) between host memory and the card, where cell c
/// lives at dev + c * cs (cs 0: end to end there too). Synchronous.
bool cells_copy(uint8_t* host, uint8_t* dev, size_t at, size_t n, size_t row, int64_t cs, bool to_host);

/// The most device bytes an add_rows range of `per_position` bytes a position takes for a conversation of `positions`
/// positions with `window` of them kept on the card (PooledKv::keep_window; 0: all), allocation rounding included.
uint64_t rows_on_card(uint64_t per_position, int64_t positions, int64_t window);

class PooledKv {
public:
    /// A cache of `per_cell` bytes a position over `cells` positions, reserved on the current device and backed on demand;
    /// its fixed address (null with `err` when the range cannot be reserved).
    void* add(uint64_t per_cell, int64_t cells, std::string& err, bool step_extents = false);
    /// Caches of `per_cell[i]` bytes a position over `cells` positions in one range, a position's cells side by side (each
    /// at a 16-byte offset): cache i's cell p at at[i] + p * stride. The range maps whole allocation granules as the
    /// conversation grows, so a sequence's cells cost one granule of every stride x granule positions, not a granule of
    /// every cache. A range of fewer cells than the context (a sliding window's ring, cell p % cells) maps at most its
    /// cells. Returns the stride, 0 with `err` when the range cannot be reserved.
    /// `step_extents`: the range maps each step as an allocation of its own (release_front gives back whole steps).
    int64_t add_cells(const std::vector<uint64_t>& per_cell, int64_t cells, std::vector<void*>& at, std::string& err,
                      bool step_extents = false);
    /// add_cells for rows a kernel reads by their positions, a few of the past at a time (a sparse attention's keys and
    /// values): with keep_window they may leave the card.
    int64_t add_rows(const std::vector<uint64_t>& per_cell, int64_t cells, std::vector<void*>& at, std::string& err);
    /// A cache of its own, `per_cell` bytes a position end to end, that kernels read whole (an indexer's keys): set_aside may
    /// put it into page-locked host memory for a while. Its fixed address (null with `err`).
    void* add_whole(uint64_t per_cell, int64_t cells, std::string& err);
    /// Every add_whole cache leaves the card (whole steps, now and as the conversation grows), or comes back to it with
    /// `keep_free` device bytes left free, at the same addresses: a long prompt takes their room and copies each to the card
    /// when it reads it (fetch). False with `err` when a part could not move; it stays where it was. No work on the card
    /// touches them meanwhile. They stay counted in the pool, since they come back: only the card's memory is lent.
    bool set_aside(bool aside, SharedKvPool& shared, std::string& err, uint64_t keep_free = 0);
    /// The device bytes set_aside(false) would map.
    uint64_t aside_bytes() const;
    /// Bytes [off, off + n) of the backed range that starts at `range` to the card's `dst` on `stream`. Asynchronous.
    /// False with `err`.
    bool fetch(const void* range, void* dst, uint64_t off, uint64_t n, void* stream, std::string& err) const;
    /// Of the add_rows ranges the newest `positions` positions stay on the card (whole steps, 0: all of them): as the
    /// conversation grows, the ones before them lie in page-locked host memory at the same addresses, where kernels read and
    /// write them over the card's link with the same bits. Before the first back(). A held KV floor keeps them on the card.
    void keep_window(int64_t positions) { window_ = positions; }
    /// The host bytes behind those ranges, and what back(positions) would add to them.
    uint64_t host_bytes() const;
    uint64_t host_growth(int64_t positions) const;
    /// Bytes [off, off + n) of the backed range that starts at `range` (add, add_cells, add_rows) to or from host memory,
    /// wherever they lie. Synchronous; no work on the card touches them meanwhile.
    bool copy(const void* range, uint8_t* host, uint64_t off, uint64_t n, bool to_host) const;
    /// The stride of the first add_cells range (0: none).
    int64_t stride() const { return stride_; }
    /// A region of `bytes` (a session's recurrent state and window buffers) backed whole while any position is: by the
    /// first back(), given back by trim(0). Its fixed address (null with `err`).
    void* add_fixed(uint64_t bytes, std::string& err);
    /// The first `positions` positions of every cache backed from `shared` (new pages zeroed on `stream`), each map leaving
    /// `keep_free` device bytes free. False with nothing counted when the pool is short (`refused`) or a map failed (`err`).
    bool back(int64_t positions, SharedKvPool& shared, void* stream, bool& refused, std::string& err, uint64_t keep_free = 0);
    /// Every cache past `positions` given back to `shared` (the device is synchronised first: ElasticArray::trim).
    void trim(int64_t positions, SharedKvPool& shared);
    /// The per-position caches' allocations wholly before `positions` given back to `shared` (the K/V archive's far tier:
    /// those positions live as coded pages); the fixed regions stay. The device is synchronised first.
    void release_front(int64_t positions, SharedKvPool& shared);
    /// The per-position caches backed again from `positions` (rounded down to a step) up to their front, zeroed on
    /// `stream`; false with nothing counted when the pool is short (`refused`) or a map failed (`err`).
    bool restore_front(int64_t positions, SharedKvPool& shared, void* stream, bool& refused, std::string& err);
    /// The first position every per-position cache backs (0 until release_front).
    int64_t front() const;
    /// Every per-position cache unmapped (the fixed regions stay): the next back maps cells from position `from` (rounded
    /// down to a step), the positions before it a released front's.
    void drop_cells(SharedKvPool& shared, int64_t from = 0);
    /// The far tier's magnifier: positions [pos, pos + n) below front() backed again, an island of each per-position
    /// cache (whole granules of each), taken from `shared`, not cleared. False with nothing counted when the pool is short
    /// (`refused`) or a map failed (`err`).
    bool map_island(int64_t pos, int64_t n, SharedKvPool& shared, bool& refused, std::string& err);
    /// The island at `pos` given back to `shared` (the device synchronised first).
    void unmap_island(int64_t pos, SharedKvPool& shared);
    /// Every island given back.
    void drop_islands(SharedKvPool& shared);
    /// The allocation granularity of the per-position caches (0: no virtual memory, no islands).
    uint64_t granule() const;
    bool empty() const { return arrays_.empty(); }
    int64_t backed() const { return backed_; }
    /// The device bytes the caches map now.
    uint64_t backing() const;
    /// ... of them the per-position caches (the fixed regions left out).
    uint64_t cell_backing() const;
    /// One position's bytes across the caches.
    uint64_t position_bytes() const;
    /// The fixed regions' bytes (backed once anything is).
    uint64_t fixed_bytes() const;
    /// Bytes the session takes from the pool's budget while it backs anything, beyond what it maps: device memory it
    /// allocates otherwise meanwhile (its own window graphs, given back with trim(0)).
    void set_unmapped(uint64_t bytes) { unmapped_ = bytes; }
    /// The device bytes back(1) maps from nothing: the fixed regions and one allocation step of every cache.
    uint64_t least_backing() const;
    /// The device bytes back(positions) would map beyond what is mapped now (allocation rounding included).
    uint64_t growth(int64_t positions) const;
    /// The device bytes of pages a session maps to back `positions` positions from nothing, allocation rounding included: its
    /// caches' cells and fixed regions, without the unmapped bytes (set_unmapped) that are not pages, whatever is backed now.
    /// 0 without virtual memory management, where the caches are allocated whole when they are made.
    uint64_t pages_growth(int64_t positions) const;
    /// False once a cache's map, clear or release could not be confirmed (ElasticArray::usable).
    bool usable() const;
    /// The last back() failed only because the device lacked the memory (nothing was mapped by the failing cache).
    bool out_of_memory() const;
    /// The last back() failed for want of page-locked host memory (ElasticArray::host_short).
    bool host_short() const { return host_short_; }

private:
    // The bytes of array i that belong in host memory when the conversation has `positions` positions.
    uint64_t host_part(size_t i, int64_t positions) const;
    // The pool's bytes array i holds now, and those it holds once `bytes` of it are backed: the card's, and an add_whole
    // one's wherever they lie.
    uint64_t held(size_t i) const;
    uint64_t due(size_t i, uint64_t bytes, uint64_t host_before) const;
    std::vector<std::unique_ptr<ElasticArray>> arrays_;
    std::vector<uint64_t> cell_, fixed_;   // per array: its bytes a position, or (cell 0) its whole bytes
    std::vector<uint8_t> rows_;            // per array: 1 an add_rows range, 2 an add_whole one
    bool aside_ = false, host_short_ = false;
    int64_t backed_ = 0, stride_ = 0, window_ = 0;
    uint64_t unmapped_ = 0;
    bool held_ = false;   // the fixed regions and unmapped_ are taken from the pool (backed_ may be 0 when a trim into a
                          // released front left no cell backed)
};

}  // namespace basalt::core
