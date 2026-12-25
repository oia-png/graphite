// src/core/tier_experts_bus.cpp - core::TierExperts, the experts sent over the bus into card slots (--exp expert-bus=1).
#include "tier_experts_impl.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::core {
using kernels::kBusSlots;
using kernels::MoeBusPlan;

// Which of the visit's `nu` distinct RAM experts (uniq, their pairs in cnt) the bus takes: the share the measured split
// gives, the ones with the most rows first (one copy serves all their rows), at most kBusSlots. order[0 .. the count)
// are they, in that order.
int TierExperts::Impl::choose(int rows, int nu) {
    for (int u = 0; u < nu; ++u) order[(size_t) u] = u;
    int left = bus_fixed >= 0 ? policy::fixed_bus_count(nu, bus_fixed)
                              : policy::adaptive_bus_count(nu, 0, bus_share[policy::bus_regime(rows)]);
    // a layer whose every expert goes over the bus pairs no pool batch with it, which measures nothing: now and then
    // one stays on the pool
    if (bus_fixed < 0 && nu >= 2 && left >= nu && (bus_probe++ & 31u) == 0) left = nu - 1;
    std::stable_sort(order.begin(), order.begin() + nu, [&](int a, int b) { return cnt[(size_t) a] > cnt[(size_t) b]; });
    return std::min(std::min(left, nu), kBusSlots);
}

// The bus's experts of the layer (groups 0 .. ng of order) to the card while the pool works: each into a slot the tier
// gives way, or into the bus's own slot g; a place not registered with the card through staging slot g. Then the
// ticket behind them.
void TierExperts::Impl::copy_bus(int layer, int ng, int nv, uint32_t ticket) {
    const size_t base = (size_t) layer * n_expert;
    const uint64_t bytes = blob_bytes[(size_t) layer];
    {
        std::lock_guard<std::mutex> lk(tier_mu);
        for (int g = 0; g < ng; ++g) {
            const int e = uniq[(size_t) order[(size_t) g]];
            const uint8_t* src = blob[base + (size_t) e];
            uint8_t* st = registered[base + (size_t) e] ? nullptr : staging + (size_t) g * bus_slot;
            const uint8_t* dst = tier->claim_now(layer, e, src, st, bus_stream, in_use.data(), nv);
            if (dst) {
                ++n_claimed;
            } else {
                if (st) {
                    std::memcpy(st, src, bytes);
                    src = st;
                }
                uint8_t* own = bus_slots + (size_t) g * bus_slot;
                if (cudaMemcpyAsync(own, src, bytes, cudaMemcpyHostToDevice, bus_stream) != cudaSuccess) {
                    fail(std::string("bus copy: ") + cudaGetErrorString(cudaGetLastError()));
                    return;
                }
                dst = own;
                ++n_own;
            }
            n_staged += st != nullptr;
            bus_ptr[g] = (unsigned long long) dst;
        }
    }
    uint32_t* flag = bus_flags + (bus_flag_i++ % kFlagRing);
    *flag = ticket;
    if (cudaMemcpyAsync(const_cast<uint32_t*>(wires.landed), flag, sizeof(uint32_t), cudaMemcpyHostToDevice, bus_stream) !=
            cudaSuccess ||
        cudaEventRecord(bus_ev, bus_stream) != cudaSuccess) {
        fail(std::string("bus copy: ") + cudaGetErrorString(cudaGetLastError()));
        return;
    }
    (void) cudaStreamQuery(bus_stream);   // submit the copies now
    n_bus += ng;
    ++n_bus_layers;
    bus_bytes += (uint64_t) ng * bytes;
}

// The bus's slots, staging, stream, plan (mapped) and the wires of its pass.
bool TierExperts::Impl::open_bus(std::string& err) {
    size_t dev_off = 0, host_off = 0;
    const auto take = [](size_t& off, size_t bytes) {
        const size_t at = off;
        off = (off + bytes + 255) & ~(size_t) 255;
        return at;
    };
    const size_t np = (size_t) pairs;
    const size_t d_gate = take(dev_off, 4), d_landed = take(dev_off, 4), d_ptr = take(dev_off, 8 * kBusSlots),
                 d_start = take(dev_off, 4 * (kBusSlots + 2)), d_ng = take(dev_off, 4), d_dst = take(dev_off, 4 * np),
                 d_tok = take(dev_off, 4 * np);
    const size_t h_plan = take(host_off, sizeof(MoeBusPlan)), h_ptr = take(host_off, 8 * kBusSlots),
                 h_start = take(host_off, 4 * (kBusSlots + 1)), h_dst = take(host_off, 4 * np),
                 h_tok = take(host_off, 4 * np), h_pair = take(host_off, np);
    int lo = 0, hi = 0;
    uint8_t* host_dev = nullptr;
    if (cudaMalloc(&bus_dev, dev_off) != cudaSuccess || cudaMemset(bus_dev, 0, dev_off) != cudaSuccess ||
        cudaHostAlloc((void**) &bus_host, host_off, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &host_dev, bus_host, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &bus_flags, kFlagRing * sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &staging, (size_t) kBusSlots * bus_slot, cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&bus_slots, (size_t) kBusSlots * bus_slot) != cudaSuccess ||
        cudaDeviceGetStreamPriorityRange(&lo, &hi) != cudaSuccess ||
        cudaStreamCreateWithPriority(&bus_stream, cudaStreamNonBlocking, hi) != cudaSuccess ||
        cudaEventCreateWithFlags(&bus_ev, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = name + ": cannot set up the expert bus";
        return false;
    }
    std::memset(bus_host, 0, host_off);
    uint8_t* d = static_cast<uint8_t*>(bus_dev);
    bus_plan = reinterpret_cast<MoeBusPlan*>(bus_host + h_plan);
    bus_ptr = reinterpret_cast<unsigned long long*>(bus_host + h_ptr);
    bus_start = reinterpret_cast<int32_t*>(bus_host + h_start);
    bus_dst = reinterpret_cast<int32_t*>(bus_host + h_dst);
    bus_tok = reinterpret_cast<int32_t*>(bus_host + h_tok);
    bus_pair = bus_host + h_pair;
    bus_pair_dev = host_dev + h_pair;
    wires.gate = reinterpret_cast<uint32_t*>(d + d_gate);
    wires.plan = reinterpret_cast<const MoeBusPlan*>(host_dev + h_plan);
    wires.h_ptr = reinterpret_cast<const unsigned long long*>(host_dev + h_ptr);
    wires.h_start = reinterpret_cast<const int32_t*>(host_dev + h_start);
    wires.h_dst = reinterpret_cast<const int32_t*>(host_dev + h_dst);
    wires.h_tok = reinterpret_cast<const int32_t*>(host_dev + h_tok);
    wires.h_pair = host_dev + h_pair;
    wires.landed = reinterpret_cast<const uint32_t*>(d + d_landed);
    wires.ptr = reinterpret_cast<unsigned long long*>(d + d_ptr);
    wires.start = reinterpret_cast<int32_t*>(d + d_start);
    wires.n_groups = reinterpret_cast<int32_t*>(d + d_ng);
    wires.dst = reinterpret_cast<int32_t*>(d + d_dst);
    wires.tok = reinterpret_cast<int32_t*>(d + d_tok);
    basalt::log::info(area.c_str(), "expert bus: %d slots of %.1f MiB on the card and as pinned staging", kBusSlots,
                      (double) bus_slot / 1048576.0);
    return true;
}

}  // namespace basalt::core
