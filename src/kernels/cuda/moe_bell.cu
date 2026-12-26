// src/kernels/cuda/moe_bell.cu - the experts off the card: the ring that hands a window's rows to the host, the merge that takes
// the host's rows back and the plan of the experts sent over the bus (basalt/kernels/moe_bell.hpp).
#include "basalt/kernels/moe_bell.hpp"

#include "basalt/kernels/doorbell.cuh"
#include "basalt/kernels/pdl.hpp"

#include "peer_flags.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

constexpr int kRingThreads = 256;
constexpr int kWarmBlocks = 64;   // a merge's L2-warming blocks
constexpr int kTogether = 4;      // values of a row a thread loads before it stores the first

// This thread's columns of a row, kRingThreads apart: the loads of up to kTogether of them go out together, then their
// stores, so a row of mapped memory costs a round trip a group and not one a column.
template <class Load, class Store>
__device__ __forceinline__ void move_row(int width, Load load, Store store) {
    for (int c0 = threadIdx.x; c0 < width; c0 += kTogether * kRingThreads) {
        float v[kTogether] = {};
#pragma unroll
        for (int i = 0; i < kTogether; ++i)
            if (c0 + i * kRingThreads < width) v[i] = load(c0 + i * kRingThreads);
#pragma unroll
        for (int i = 0; i < kTogether; ++i)
            if (c0 + i * kRingThreads < width) store(c0 + i * kRingThreads, v[i]);
    }
}

// One block: the rows with a pair off the card, then (when any) the ticket, the choices, those rows' inputs and the ring.
__global__ void __launch_bounds__(kRingThreads) moe_ring_kernel(const int32_t* __restrict__ ids, int rows, int k,
                                                                const unsigned long long* __restrict__ tab,
                                                                const float* __restrict__ x, const float* __restrict__ scale,
                                                                int width, int layer, float* x_m, int32_t* ids_m, MoeBell* bell,
                                                                uint32_t* seq, uint32_t mode, const uint8_t* __restrict__ has,
                                                                uint32_t* gate, bool early) {
    if (early) {   // (a plain launch leaves the kernel after it waiting for this one's end)
        pdl_wait();
        pdl_launch_dependents();
    }
    __shared__ uint32_t off_rows[kBellRows / 32], stopped;
    const int n = rows * k;
    if (threadIdx.x < kBellRows / 32) off_rows[threadIdx.x] = 0;
    int any = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += kRingThreads) {
        const int e = ids[i];
        if (e >= 0 && !tab[e] && !(has && has[e])) {   // (the peer card's pairs, where `has` says so, do not ring)
            atomicOr(&off_rows[i / k / 32], 1u << (i / k % 32));
            any = 1;
        }
    }
    if (!__syncthreads_or(any)) {
        if (gate && threadIdx.x == 0) *gate = 0;
        return;
    }
    uint32_t ticket = 0;
    if (threadIdx.x == 0) {
        ticket = *seq + 1;
        if (!ticket) ticket = 1;
        *seq = ticket;
    }
    if (threadIdx.x == 32) stopped = doorbell_load_acquire(&bell->abort);   // (another warp: the ticket does not wait for it)
    __syncthreads();
    if (gate && threadIdx.x == 0) *gate = stopped ? 0u : ticket;
    if (stopped) return;
    for (int i = threadIdx.x; i < n; i += kRingThreads) {
        const int e = ids[i];
        ids_m[i] = has && e >= 0 && has[e] ? -1 : e;   // the peer card's pairs are not the host's
    }
    for (int r = 0; r < rows; ++r) {
        if (!(off_rows[r / 32] >> (r % 32) & 1)) continue;
        const float* const src = x + (size_t) r * width;
        float* const dst = x_m + (size_t) r * width;
        move_row(width, [&](int c) { return scale ? src[c] * scale[c] : src[c]; }, [&](int c, float v) { dst[c] = v; });
    }
    if (threadIdx.x == 0) doorbell_store_relaxed(&bell->ticket, ticket);
    // The barrier orders every thread's stores before the first thread's release, and the release's system scope shows them
    // all to the host thread that acquires the ring: no thread needs a fence of its own.
    __syncthreads();
    if (threadIdx.x == 0) doorbell_store_release(&bell->ring, mode | (uint32_t) layer << 8 | (uint32_t) rows << 16);
}

// Block p: a pair off the card takes row p of the host's rows once its ticket is done; the card's pairs stay.
__global__ void __launch_bounds__(kRingThreads) moe_merge_kernel(const int32_t* __restrict__ ids,
                                                                 const unsigned long long* __restrict__ tab,
                                                                 const float* host_rows, float* __restrict__ out, int width,
                                                                 MoeBell* bell, const uint32_t* seq, int n,
                                                                 const char* warm, size_t warm_bytes, PeerLink link,
                                                                 const uint8_t* bus_pair, bool early) {
    if (early) {
        pdl_wait();
        pdl_launch_dependents();
    }
    const int p = blockIdx.x;
    if (p >= n) {   // a warming block: the next weights into L2 while a pair waits on the host
        int off = 0;
        for (int i = threadIdx.x; i < n; i += kRingThreads) off |= ids[i] >= 0 && !tab[ids[i]] && !(link.has && link.has[ids[i]]);
        if (!__syncthreads_or(off)) return;
        const size_t lines = warm_bytes / 128, per = (lines + gridDim.x - n - 1) / (gridDim.x - n);
        const size_t l0 = (size_t) (p - n) * per, l1 = l0 + per < lines ? l0 + per : lines;
        for (size_t l = l0 + threadIdx.x; l < l1; l += kRingThreads) asm volatile("prefetch.global.L2 [%0];" ::"l"(warm + l * 128));
        return;
    }
    const int e = ids[p];
    if (e < 0 || tab[e]) return;
    const bool peer = link.has != nullptr && link.has[e];   // the peer card's pair: its flag was waited for (peer_wait)
    __shared__ uint32_t taken;
    if (threadIdx.x == 0) {
        taken = peer ? load_flag(link.done) >= load_flag(link.sent) : doorbell_spin(&bell->done, *seq, &bell->abort, 8);
        // a pair the bus pass computed keeps its row (the host marked it before the ticket was done)
        if (taken && !peer && bus_pair && *(volatile const uint8_t*) (bus_pair + p)) taken = 0;
    }
    __syncthreads();
    if (!taken) return;
    const float* const src = (peer ? link.rows : host_rows) + (size_t) p * width;
    float* const o = out + (size_t) p * width;
    move_row(width, [&](int c) { return __ldcv(src + c); }, [&](int c, float v) { o[c] = v; });
}

// One block: the layer's bus plan from the host's mapped arrays to the card's, once the host decided and the copies landed.
__global__ void __launch_bounds__(kRingThreads) moe_bus_take_kernel(MoeBusWires w, MoeBell* bell) {
    __shared__ uint32_t n, m;
    if (threadIdx.x == 0) {
        n = 0;
        m = 0;
        const uint32_t t = *(volatile const uint32_t*) w.gate;
        if (t != 0 && doorbell_spin(&w.plan->decided, t, &bell->abort, 8)) {
            const uint32_t g = doorbell_load_relaxed(&w.plan->groups);
            if (g == 0 || doorbell_spin(w.landed, t, &bell->abort, 8)) {
                n = g < (uint32_t) kBusSlots ? g : (uint32_t) kBusSlots;
                m = n ? doorbell_load_relaxed(&w.plan->entries) : 0u;
            }
        }
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < n; i += kRingThreads) w.ptr[i] = *(volatile const unsigned long long*) (w.h_ptr + i);
    for (uint32_t i = threadIdx.x; i <= n; i += kRingThreads) w.start[i] = *(volatile const int32_t*) (w.h_start + i);
    for (uint32_t i = threadIdx.x; i < m; i += kRingThreads) {
        w.dst[i] = *(volatile const int32_t*) (w.h_dst + i);
        w.tok[i] = *(volatile const int32_t*) (w.h_tok + i);
    }
    if (threadIdx.x == 0) *w.n_groups = (int32_t) n;
}

}  // namespace

void moe_ring(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* x, int width, int layer,
              float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, void* stream, const MoeRing& how) {
    if (rows <= 0) return;
    if (rows > kBellRows || rows * k > kBellPairs || layer < 0 || layer > 0xff)
        throw std::runtime_error("moe_ring: rows, pairs or layer");
    const uint32_t mode = how.peer_only ? 3u : 1u;
    const uint8_t* const has = how.peer_only ? nullptr : how.peer_has;
    if (how.early)
        launch_pdl(moe_ring_kernel, dim3(1), dim3(kRingThreads), 0, (cudaStream_t) stream, ids, rows, k, tab, x, how.scale, width, layer,
                   x_m, ids_m, bell, seq, mode, has, how.gate, true);
    else
        moe_ring_kernel<<<1, kRingThreads, 0, (cudaStream_t) stream>>>(ids, rows, k, tab, x, how.scale, width, layer, x_m, ids_m, bell,
                                                                       seq, mode, has, how.gate, false);
    check("moe_ring");
}

void moe_merge(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* host_rows, float* out,
               int width, MoeBell* bell, const uint32_t* seq, void* stream, const MoeMerge& how) {
    if (rows <= 0) return;
    if (rows * k > kBellPairs) throw std::runtime_error("moe_merge: pairs");
    // The return buffer is shared by the layers: wait once on this stream even for a layer without peer picks, so the next
    // layer's copy cannot overwrite it while an earlier one is still in flight.
    if (how.link.has) peer_wait(how.link, stream, how.warm, how.warm_bytes);
    const int n = rows * k, warmers = how.warm && how.warm_bytes ? kWarmBlocks : 0;
    const char* const warm = static_cast<const char*>(how.warm);
    if (how.early)
        launch_pdl(moe_merge_kernel, dim3((unsigned) (n + warmers)), dim3(kRingThreads), 0, (cudaStream_t) stream, ids, tab, host_rows,
                   out, width, bell, seq, n, warm, how.warm_bytes, how.link, how.bus_pair, true);
    else
        moe_merge_kernel<<<(unsigned) (n + warmers), kRingThreads, 0, (cudaStream_t) stream>>>(
            ids, tab, host_rows, out, width, bell, seq, n, warm, how.warm_bytes, how.link, how.bus_pair, false);
    check("moe_merge");
}

void moe_bus_take(const MoeBusWires& w, MoeBell* bell, void* stream) {
    moe_bus_take_kernel<<<1, kRingThreads, 0, (cudaStream_t) stream>>>(w, bell);
    check("moe_bus_take");
}

}  // namespace basalt::kernels
