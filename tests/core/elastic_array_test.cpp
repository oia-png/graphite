// core::ElasticArray: growing by steps keeps every byte already backed at its address, zeroes the new bytes, and `growth`
// names exactly what a grow maps; a trim followed by a grow zeroes again; a grow or a session's back that fails part way
// gives back what it mapped; a released front comes back and a run may start past it; a front moved to host memory keeps its
// addresses and bytes, for the CPU's copies and for a kernel. Needs a CUDA device; skips (77) without one.
#include "basalt/core/elastic_array.hpp"
#include "basalt/core/kv_reservoir.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/region_copy.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++fails;
    }
}

// the bytes [from, to) of the array, read back
std::vector<uint8_t> read(const basalt::core::ElasticArray& a, uint64_t from, uint64_t to) {
    std::vector<uint8_t> h(to - from);
    if (cudaMemcpy(h.data(), a.data() + from, h.size(), cudaMemcpyDeviceToHost) != cudaSuccess) h.clear();
    return h;
}

uint8_t pattern(uint64_t i) { return (uint8_t) (i * 131u + 7u); }
uint8_t other(uint64_t i) { return (uint8_t) (i * 37u + (i >> 12) + 3u); }

// `n` bytes at `at` as a kernel reads them, and `bytes` written there by one: whatever memory lies behind the addresses
std::vector<uint8_t> kernel_reads(uint8_t* at, uint64_t n) {
    std::vector<uint8_t> h(n);
    void* d = nullptr;
    if (n == 0 || cudaMalloc(&d, n) != cudaSuccess) return {};
    const bool ok = basalt::core::regions_gather({{at, n}}, (uint8_t*) d, nullptr) == cudaSuccess &&
                    cudaDeviceSynchronize() == cudaSuccess && cudaMemcpy(h.data(), d, n, cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaFree(d);
    if (!ok) h.clear();
    return h;
}
bool kernel_writes(uint8_t* at, const std::vector<uint8_t>& bytes) {
    void* d = nullptr;
    if (cudaMalloc(&d, bytes.size()) != cudaSuccess) return false;
    const bool ok = cudaMemcpy(d, bytes.data(), bytes.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                    basalt::core::regions_scatter({{at, bytes.size()}}, (const uint8_t*) d, nullptr) == cudaSuccess &&
                    cudaDeviceSynchronize() == cudaSuccess;
    cudaFree(d);
    return ok;
}
bool all_zero(const std::vector<uint8_t>& v) {
    for (const uint8_t b : v)
        if (b != 0) return false;
    return !v.empty();
}

// The first steps of an array in host memory: the same bytes at the same addresses, read and written there by kernels.
void front_in_host_memory(uint64_t gran) {
    const uint64_t step = gran * 4;
    basalt::core::ElasticArray a;
    std::string err;
    check(a.open(step * 8, err, 4, true) && a.ensure(step * 4, 0, err), "an array of step extents");
    uint8_t* const base = a.data();
    std::vector<uint8_t> want(step * 4);
    for (uint64_t i = 0; i < want.size(); ++i) want[i] = pattern(i);
    check(kernel_writes(base, want), "write a pattern");
    const uint64_t before = step * 2 + 5;   // two whole steps and a bit of the third
    check(a.steps_before(before) == step * 2, "whole steps count");
    check(a.on_card(step * 4, before) == step * 2 && a.host_growth(step * 4, before) == step * 2, "what a move leaves and takes");
    check(a.front_to_host(before, err), "the front moves: " + err);
    check(a.data() == base && a.backed() == step * 4 && a.front() == 0, "the range is as it was");
    check(a.host_bytes() == step * 2 && a.mapped() == step * 2, "two steps in host memory");
    check(kernel_reads(base, want.size()) == want, "a kernel reads the same bytes");
    std::vector<uint8_t> h(want.size());
    check(a.copy(h.data(), 0, h.size(), true) && h == want, "the CPU copies the same bytes");
    check(a.front_to_host(before, err) && a.host_bytes() == step * 2, "a second move has nothing to do");

    // a kernel writes across the border, and the CPU does
    std::vector<uint8_t> mark(step + 64);
    for (uint64_t i = 0; i < mark.size(); ++i) mark[i] = other(i);
    const uint64_t at = step * 2 - step / 2;
    check(kernel_writes(base + at, mark), "a kernel writes across the border");
    std::copy(mark.begin(), mark.end(), want.begin() + (ptrdiff_t) at);
    check(kernel_reads(base, want.size()) == want, "and reads it back");
    check(a.copy(mark.data(), step - 16, mark.size(), false), "the CPU writes into both kinds");
    std::copy(mark.begin(), mark.end(), want.begin() + (ptrdiff_t) (step - 16));
    check(kernel_reads(base, want.size()) == want, "and a kernel reads it");
    check(!a.copy(h.data(), step * 3, step * 2, true), "a copy past the backed bytes is refused");

    // a stream's copy to the card from both kinds, and the front back on the card: the same bytes
    uint8_t* near = nullptr;
    check(cudaMalloc((void**) &near, step * 3) == cudaSuccess && a.fetch(near, step / 2 + 4, step * 3, nullptr, err), "a copy to the card: " + err);
    check(kernel_reads(near, step * 3) == std::vector<uint8_t>(want.begin() + (ptrdiff_t) (step / 2 + 4), want.begin() + (ptrdiff_t) (step / 2 + 4 + step * 3)),
          "its bytes come from both kinds");
    check(!a.fetch(near, step * 2, step * 2 + 1, nullptr, err), "a copy past the backed bytes is refused");
    cudaFree(near);
    check(!a.to_card(1ull << 60, err) && a.host_bytes() == step * 2 && a.usable(), "a reserve the card cannot keep: nothing moves");
    check(a.to_card(0, err) && a.host_bytes() == 0 && a.mapped() == step * 4 && a.data() == base, "back on the card: " + err);
    check(kernel_reads(base, want.size()) == want, "with the same bytes");
    check(a.front_to_host(before, err) && a.host_bytes() == step * 2 && kernel_reads(base, want.size()) == want, "and away again: " + err);

    // a growth whose first new steps lie before the host's end: they come zeroed, from host memory at once
    check(a.on_card(step * 7, step * 5) == step * 2 && a.host_growth(step * 7, step * 5) == step * 3, "a growth's two parts");
    check(a.front_to_host(step * 5, err) && a.ensure(step * 7, 0, err, nullptr, nullptr, step * 5), "grow with a host part: " + err);
    check(a.host_bytes() == step * 5 && a.mapped() == step * 2, "five steps in host memory, two on the card");
    want.resize(step * 4);
    check(kernel_reads(base, step * 4) == want && all_zero(kernel_reads(base + step * 4, step * 3)), "the old bytes, then zeros");

    // a trim into the host's part, and a growth that stays on the card
    a.trim(step * 3);
    check(a.backed() == step * 3 && a.host_bytes() == step * 3 && a.mapped() == 0, "a trim gives host memory back");
    check(a.on_card(step * 5, 0) == step * 2 && a.host_growth(step * 5, 0) == 0, "a step in host memory stays there");
    check(a.ensure(step * 5, 0, err) && a.host_bytes() == step * 3 && a.mapped() == step * 2, "and the next ones are the card's");
    want.resize(step * 3);
    check(kernel_reads(base, step * 3) == want && all_zero(kernel_reads(base + step * 3, step * 2)), "the kept bytes, then zeros");
    a.trim(0);
    check(a.backed() == 0 && a.host_bytes() == 0 && a.mapped() == 0 && a.usable(), "everything given back");

    basalt::core::ElasticArray plain;
    check(plain.open(step * 2, err) && plain.ensure(step, 0, err) && !plain.front_to_host(step, err) && plain.usable(),
          "an array of one mapping keeps its bytes on the card");
}

// A conversation's rows with a window (PooledKv::keep_window): the card holds the newest, every row keeps its bytes, and the
// pool counts what the card maps.
void rows_with_a_window(uint64_t gran) {
    using namespace basalt::core;
    SharedKvPool shared;
    constexpr uint64_t kBudget = 1ull << 40;
    shared.pool.set_budget(kBudget);
    PooledKv pk;
    std::string err;
    std::vector<void*> rows, keys;
    const uint64_t per = gran / 32;   // a step is 128 positions
    const std::vector<uint64_t> sizes{per / 2 - 5, per / 2};
    constexpr int64_t kPositions = 2048, kWindow = 200;
    const int64_t rs = pk.add_rows(sizes, kPositions, rows, err), ks = pk.add_cells({64, 64}, kPositions, keys, err);
    check(rs == (int64_t) per && ks == 128 && rows.size() == 2 && keys.size() == 2, "a range of rows and one of keys: " + err);
    if (rs == 0 || ks == 0) return;
    pk.keep_window(kWindow);
    uint8_t *const r0 = (uint8_t*) rows[0], *const k0 = (uint8_t*) keys[0];
    check((uint8_t*) rows[1] == r0 + per / 2, "a position's rows side by side");
    const auto row_byte = [](int64_t p) { return (uint8_t) (p * 7 + 1); };
    const auto write = [&](int64_t from, int64_t to) {
        std::vector<uint8_t> r((size_t) ((to - from) * rs)), k((size_t) ((to - from) * ks));
        for (size_t i = 0; i < r.size(); ++i) r[i] = (uint8_t) (row_byte(from + (int64_t) i / rs) + i % 251);
        for (size_t i = 0; i < k.size(); ++i) k[i] = (uint8_t) (row_byte(from + (int64_t) i / ks) ^ (i % 127));
        return kernel_writes(r0 + from * rs, r) && kernel_writes(k0 + from * ks, k);
    };
    const auto seen = [&](int64_t to) { return std::pair{kernel_reads(r0, (uint64_t) (to * rs)), kernel_reads(k0, (uint64_t) (to * ks))}; };
    std::vector<uint8_t> all_r, all_k;   // the written positions, read back once they were written
    bool refused = false;
    int64_t have = 0;
    for (const int64_t to : {(int64_t) 100, (int64_t) 300, (int64_t) 500, (int64_t) 1000, (int64_t) 1010, (int64_t) 2048}) {
        const uint64_t ram = pk.host_growth(to), ram0 = pk.host_bytes(), more = pk.growth(to), card0 = pk.backing();
        check(pk.back(to, shared, nullptr, refused, err) && !refused, "back " + std::to_string(to) + " positions: " + err);
        check(pk.host_bytes() == ram0 + ram, "host_growth names what the host gave");
        check(pk.backing() <= card0 + more, "growth is at least what the card gave");
        check(shared.pool.free() == kBudget - pk.backing(), "the pool counts the card's bytes");
        check(pk.backing() <= rows_on_card(per, kPositions, kWindow) + (uint64_t) kPositions * 128 + gran, "the card holds the window and the keys");
        check(seen(have) == std::pair{all_r, all_k}, "every row keeps its bytes at " + std::to_string(to));
        check(all_zero(kernel_reads(r0 + have * rs, (uint64_t) ((to - have) * rs))), "the new rows are zero");
        check(write(have, to), "write the new positions");
        have = to;
        std::tie(all_r, all_k) = seen(have);
        check(!all_r.empty() && !all_zero(all_r), "read them back");
    }
    check(pk.host_bytes() >= (uint64_t) (kPositions - kWindow - 128) * per, "the rows before the window are in host memory");
    std::vector<uint8_t> h(all_r.size());
    check(pk.copy(r0, h.data(), 0, h.size(), true) && h == all_r, "a conversation's image, from both memories");
    check(!pk.copy(r0 + 1, h.data(), 0, 1, true), "a range that is not one of its own");
    // a rewind into the host's part and on again: the kept rows stay, the pool's count follows
    pk.trim(700, shared);
    check(pk.backed() == 700 && shared.pool.free() == kBudget - pk.backing(), "a rewind");
    check(pk.back(900, shared, nullptr, refused, err) && shared.pool.free() == kBudget - pk.backing(), "and on");
    all_r.resize((size_t) (700 * rs));
    check(kernel_reads(r0, all_r.size()) == all_r, "the kept rows are the same");
    pk.trim(0, shared);
    check(pk.backing() == 0 && pk.host_bytes() == 0 && shared.pool.free() == kBudget, "everything given back");
    // a whole conversation at once (a restored one): written from host memory into both
    check(pk.back(1500, shared, nullptr, refused, err), "back 1500 positions from nothing");
    check(pk.host_bytes() == (uint64_t) (1300 / 128 * 128) * per, "its rows before the window came from host memory");
    h.resize((size_t) (1500 * rs));
    check(pk.copy(r0, h.data(), 0, h.size(), false) && kernel_reads(r0, h.size()) == h, "an image goes back where it was");
    pk.trim(0, shared);
}

// A cache read whole (PooledKv::add_whole) set aside for a while and brought back, growing meanwhile: its bytes, and the pool's count.
void keys_set_aside(uint64_t gran) {
    constexpr uint64_t kBudget = 1ull << 40;
    basalt::core::SharedKvPool shared;
    shared.pool.set_budget(kBudget);
    basalt::core::PooledKv pk;
    std::string err;
    const uint64_t per = gran / 64;
    uint8_t* const a = (uint8_t*) pk.add(64, 1024, err);
    uint8_t* const k = (uint8_t*) pk.add_whole(per, 1024, err);
    check(a && k, "a cache and one read whole: " + err);
    if (!a || !k) return;
    bool refused = false;
    check(pk.back(300, shared, nullptr, refused, err), "back 300 positions: " + err);
    std::vector<uint8_t> want((size_t) (300 * per));
    for (size_t i = 0; i < want.size(); ++i) want[i] = (uint8_t) (i % 241 + i / 4096);
    check(kernel_writes(k, want), "write them");
    const uint64_t card = pk.backing();
    check(pk.set_aside(true, shared, err) && pk.host_bytes() == 5 * gran && pk.aside_bytes() == 5 * gran && pk.backing() == card - 5 * gran &&
              shared.pool.free() == kBudget - card, "every step of the one leaves the card, not the pool's count: " + err);
    const uint64_t ram = pk.host_growth(900), more = pk.growth(900);
    check(pk.back(900, shared, nullptr, refused, err) && pk.host_bytes() == 5 * gran + ram && pk.backing() + pk.aside_bytes() == card + more &&
              shared.pool.free() == kBudget - card - more, "it grows in host memory: " + err);
    check(kernel_reads(k, want.size()) == want && all_zero(kernel_reads(k + want.size(), 600 * per)), "the same bytes, then zeros");
    uint8_t* near = nullptr;
    check(cudaMalloc((void**) &near, want.size()) == cudaSuccess && pk.fetch(k, near, 0, want.size(), nullptr, err) && kernel_reads(near, want.size()) == want,
          "a copy to the card: " + err);
    check(!pk.fetch(k + 1, near, 0, 1, nullptr, err), "a range that is not one of its own");
    cudaFree(near);
    check(!pk.set_aside(false, shared, err, 1ull << 60) && shared.pool.free() == kBudget - card - more, "no room on the card: the count holds");
    check(pk.set_aside(false, shared, err) && pk.aside_bytes() == 0 && pk.host_bytes() == 0 && shared.pool.free() == kBudget - pk.backing(),
          "back on the card: " + err);
    check(kernel_reads(k, want.size()) == want, "with its bytes");
    check(pk.back(1024, shared, nullptr, refused, err) && pk.host_bytes() == 0, "and it grows there");
    pk.trim(0, shared);
    check(pk.backing() == 0 && shared.pool.free() == kBudget, "everything given back");
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0 || !basalt::core::vmm::supported()) {
        cudaGetLastError();
        std::puts("no CUDA device with virtual memory management: skipped");
        return 77;
    }
    using basalt::core::ElasticArray;
    const uint64_t gran = basalt::core::vmm::granularity();
    const uint64_t step = gran * 4;
    ElasticArray a;
    std::string err;
    check(a.open(step * 12 + 12345, err), "open reserves the range");
    check(a.backed() == 0 && a.capacity() >= step * 12 + 12345, "nothing is backed after open");
    check(a.growth(1) == step && a.growth(step) == step && a.growth(step + 1) == 2 * step, "growth rounds up to whole steps");
    check(a.growth(a.capacity() + 1) == 0, "growth of more than the range is 0 (ensure refuses it)");
    check(a.ensure(step / 3, 0, err) && a.backed() == step, "the first ensure backs one step");
    check(a.growth(step / 3) == 0, "growth of what is backed is 0");
    uint8_t* const base = a.data();
    std::vector<uint8_t> want(step);
    for (uint64_t i = 0; i < step; ++i) want[i] = pattern(i);
    check(cudaMemcpy(base, want.data(), step, cudaMemcpyHostToDevice) == cudaSuccess, "write a pattern into the backed bytes");
    // grow past each step boundary: the old bytes stay where they were, the new ones are zero, the address does not move
    for (int k = 2; k <= 9; ++k) {
        const uint64_t ask = step * (uint64_t) (k - 1) + 1;
        const uint64_t g = a.growth(ask), before = a.backed();
        check(a.ensure(ask, 0, err), "ensure past a step boundary");
        check(a.backed() == before + g && a.backed() == step * (uint64_t) k, "growth named what the ensure mapped");
        check(a.data() == base, "the address does not move");
        check(read(a, 0, before) == want, "the bytes backed before the grow are unchanged");
        const std::vector<uint8_t> fresh = read(a, before, a.backed());
        bool zero = !fresh.empty();
        for (uint8_t b : fresh) zero = zero && b == 0;
        check(zero, "the bytes a grow adds are zero");
        want.resize(a.backed(), (uint8_t) k);
        check(cudaMemcpy(base + before, want.data() + before, step, cudaMemcpyHostToDevice) == cudaSuccess, "write the new step");
    }
    check(a.span(step + 1) == 2 * step && a.growth(step + 1) == 0 && a.span(0) == 0, "span counts from nothing, growth from what is backed");
    // trim: whole steps past `bytes` go, the range stays; a grow again gives zeroed bytes at the same addresses
    a.trim(step * 3);
    want.resize(step * 3);
    check(a.backed() == step * 3 && a.data() == base, "trim keeps the steps up to the bytes asked");
    check(read(a, 0, step * 3) == want, "trim leaves the kept steps as they were");
    check(a.ensure(step * 6, 0, err) && a.backed() == step * 6, "a grow after a trim backs the range again");
    check(read(a, 0, step * 3) == want, "regrowth leaves the retained steps unchanged");
    const std::vector<uint8_t> again = read(a, step * 3, step * 6);
    bool zero = !again.empty();
    for (uint8_t b : again) zero = zero && b == 0;
    check(zero, "bytes backed again after a trim are zero");
    check(!a.ensure(a.capacity() + 1, 0, err), "an ensure past the range is refused");
    // with a KV floor held: the pages come from the reservoir (free VRAM does not move below the floor), are zeroed again on
    // reuse, and a trim gives them back to the floor first
    {
        using basalt::core::KvReservoir;
        const auto free_mib = [] { size_t f = 0, t = 0; cudaMemGetInfo(&f, &t); return (int64_t) (f >> 20); };
        uint64_t created = 0, released = 0;
        const basalt::core::PageSource pages{
            [&](uint64_t bytes, bool* oom) {
                const auto handle = basalt::core::vmm::create(bytes, oom);
                if (handle) ++created;
                return handle;
            },
            [&](unsigned long long handle) {
                basalt::core::vmm::release(handle);
                ++released;
            },
        };
        // A paging driver can move its global free-memory reading when an already-held page is mapped.
        const bool check_free_vram = !basalt::platform::gpu_memory_pages();
        KvReservoir res;
        ElasticArray b, c;
        check(res.hold(8 * gran, gran, pages, err) && created == 8, "the floor holds eight device pages");
        check(b.open(gran * 20, err, 1) && c.open(gran * 20, err, 1), "open two arrays");
        const int64_t f0 = check_free_vram ? free_mib() : 0;
        check(b.ensure(gran * 6, 0, err, nullptr, &res) && b.backed() == gran * 6 && res.free_pages() == 2, "an ensure takes the floor's pages");
        check(created == 8 && released == 0, "an ensure inside the floor does not allocate or release a device page");
        if (check_free_vram) check(std::llabs(free_mib() - f0) <= 8, "free VRAM does not move inside the floor");
        std::vector<uint8_t> ones(gran * 6, 0x5a);
        check(cudaMemcpy(b.data(), ones.data(), ones.size(), cudaMemcpyHostToDevice) == cudaSuccess, "write the pages");
        check(c.ensure(gran * 5, 0, err, nullptr, &res) && c.backed() == gran * 5 && res.owned_pages() == 11 && created == 11, "past the floor pages are created");
        b.trim(0, &res);
        check(b.backed() == 0 && res.owned_pages() == 8 && res.free_pages() == 3 && released == 3, "a trim releases the pages above the floor and keeps the rest");
        c.trim(0, &res);
        check(res.owned_pages() == 8 && res.free_pages() == 8 && released == 3, "the floor is whole again and never shrinks");
        check(b.ensure(gran * 6, 0, err, nullptr, &res) && created == 11 && released == 3, "regrow from the reused pages");
        const std::vector<uint8_t> z = read(b, 0, gran * 6);
        bool zeroed = !z.empty();
        for (uint8_t x : z) zeroed = zeroed && x == 0;
        check(zeroed, "reused pages are zeroed again");
    }
    // a page source that creates `left` pages, then fails as a card out of memory does
    int left = 0;
    basalt::core::PageSource scarce;
    scarce.create = [&left](uint64_t bytes, bool* oom) -> unsigned long long {
        if (left <= 0) {
            if (oom) *oom = true;
            return 0;
        }
        --left;
        return basalt::core::vmm::create(bytes, oom);
    };
    scarce.release = [](unsigned long long h) { basalt::core::vmm::release(h); };
    {   // a grow the reservoir cannot finish gives back every page it took and backs nothing
        basalt::core::KvReservoir res;
        ElasticArray d;
        check(res.open(gran, scarce) && d.open(gran * 8, err, 1), "open a reservoir that runs out and an array");
        left = 3;
        check(!d.ensure(gran * 5, 0, err, nullptr, &res) && d.out_of_memory(), "a grow past the pages the card gives fails");
        check(d.backed() == 0 && d.usable() && res.owned_pages() == 0, "the pages it took went back and were released");
        left = 8;
        check(d.ensure(gran * 5, 0, err, nullptr, &res) && d.backed() == gran * 5, "the grow succeeds once the pages come");
        d.trim(0, &res);
        check(res.owned_pages() == 0, "a trim releases them");
    }
    {   // a session's back that maps its first cache and fails on its second gives the first one's pages back, so nothing
        // stays pinned that a trim could not reach; pages_growth counts from nothing, growth from what is backed
        basalt::core::SharedKvPool shared;
        constexpr uint64_t kBudget = 1ull << 40;
        shared.pool.set_budget(kBudget);
        check(shared.reservoir.open(gran, scarce), "open the pool's reservoir");
        basalt::core::PooledKv pk;
        check(pk.add(gran, 64, err) != nullptr && pk.add(gran, 64, err) != nullptr, "two caches of a granule a position");
        left = 4;
        bool refused = false;
        check(!pk.back(4, shared, nullptr, refused, err) && refused, "the second cache cannot be mapped");
        check(pk.backed() == 0 && pk.backing() == 0, "the first cache gave its pages back");
        check(shared.pool.free() == kBudget && shared.reservoir.owned_pages() == 0, "the pool and the reservoir count nothing");
        left = 1 << 20;
        check(pk.back(4, shared, nullptr, refused, err) && pk.backing() == 8 * gran, "the back succeeds once the pages come");
        check(pk.pages_growth(4) == 8 * gran && pk.pages_growth(6) == 12 * gran, "pages_growth counts from nothing");
        check(pk.growth(6) == 4 * gran, "growth counts from what is backed");
        pk.trim(0, shared);
        check(pk.backing() == 0 && shared.pool.free() == kBudget && shared.reservoir.owned_pages() == 0, "trim(0) gives everything back");
    }
    // a released front brought back, and a run that starts past the first position, from the caches' own mappings and from a
    // held floor's pages
    for (const bool held : {false, true}) {
        const std::string of = held ? " (a held floor)" : "";
        basalt::core::SharedKvPool shared;
        constexpr uint64_t kBudget = 1ull << 40;
        shared.pool.set_budget(kBudget);
        if (held) check(shared.hold_floor(5 * gran, err), "hold a floor of five pages");
        basalt::core::PooledKv pk;
        uint8_t* cells = static_cast<uint8_t*>(pk.add(gran, 64, err, true));
        check(cells != nullptr, "a cache of a granule a position");
        if (!cells) continue;
        const auto holds = [&](int64_t cell, uint8_t value) {
            std::vector<uint8_t> h(gran);
            if (cudaMemcpy(h.data(), cells + (uint64_t) cell * gran, gran, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            for (const uint8_t b : h)
                if (b != value) return false;
            return true;
        };
        bool refused = false;
        check(pk.back(10, shared, nullptr, refused, err), "back ten positions" + of);
        for (int c = 0; c < 10; ++c) check(cudaMemset(cells + (uint64_t) c * gran, c + 1, gran) == cudaSuccess, "write a position" + of);
        pk.release_front(6, shared);
        check(pk.front() == 6 && pk.backing() == 4 * gran && shared.pool.free() == kBudget - 4 * gran, "the front goes back to the pool" + of);
        const bool back = pk.restore_front(3, shared, nullptr, refused, err);
        check(back && !refused, "the front comes back" + of);
        if (back) {
            check(pk.front() == 3 && pk.backing() == 7 * gran && shared.pool.free() == kBudget - 7 * gran, "and is counted" + of);
            bool zeros = true, kept = true;
            for (int c = 3; c < 6; ++c) zeros = zeros && holds(c, 0);
            for (int c = 6; c < 10; ++c) kept = kept && holds(c, (uint8_t) (c + 1));
            check(zeros, "its positions are zero" + of);
            check(kept, "the positions after it are unchanged" + of);
        }
        pk.drop_cells(shared, 20);
        check(pk.backing() == 0 && pk.backed() == 20 && shared.pool.free() == kBudget, "every cell dropped, the next run from 20" + of);
        check(pk.back(24, shared, nullptr, refused, err) && pk.front() == 20 && pk.backing() == 4 * gran, "back maps from there" + of);
        check(holds(20, 0) && holds(23, 0), "its positions are zero again" + of);
        pk.drop_cells(shared);
        check(pk.back(2, shared, nullptr, refused, err) && pk.front() == 0 && pk.backing() == 2 * gran, "and from the start again" + of);
        pk.trim(0, shared);
        check(pk.backing() == 0 && shared.pool.free() == kBudget, "trim(0) gives everything back" + of);
        if (held) check(shared.reservoir.owned_pages() == 5 && shared.reservoir.free_pages() == 5, "the floor is whole again");
    }
    if (basalt::core::vmm::host_granularity() > 0) {
        front_in_host_memory(gran);
        rows_with_a_window(gran);
        keys_set_aside(gran);
    } else {
        std::puts("no host memory at a device's addresses here: its cases skipped");
    }
    check(cudaGetLastError() == cudaSuccess, "no sticky error");
    std::printf(fails == 0 ? "elastic_array_test: ok\n" : "elastic_array_test: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
