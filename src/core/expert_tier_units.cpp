// src/core/expert_tier_units.cpp - the RAM places whose down matrices are kept by hidden unit
// (basalt/kernels/cpu/mxfp4_units.hpp): how a place turns to units and back, and who leaves it alone meanwhile.
//
// A place turns in itself, a tile at a time, so its bytes are neither layout for a moment. What may read or write it then:
// the visits (the thread that turns: it stops first), the reads and the elastic places (that thread too), a promotion and a
// place given to an expert that leaves the card (they pass a turning place by) and a copy to the card (it reads a buffer).
#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/cpu/mxfp4_units.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>

namespace basalt::core {
namespace {

/// The calling thread's buffer of a tile.
uint8_t* tile_buffer(size_t bytes) {
    static thread_local std::vector<uint8_t> b;
    if (b.size() < bytes) b.resize(bytes);
    return b.data();
}

}  // namespace

void ExpertTier::open_units() {
    if (!s_.down_by_unit || !visit_ || lookups_read_) return;   // (a visit names the layout of each place it computes from)
    const kernels::cpu::NativeFmt* first = nullptr;
    bool fits = peers_.empty() && pool_->groups() == 0 && !free_stages_.empty();   // (a promotion copies from a buffer)
    for (int l = 0; l < n_layers_ && fits; ++l) {
        if (s_.layers[(size_t) l].blob_bytes == 0) continue;
        const kernels::cpu::NativeFmt& f = fmt_[(size_t) l];
        if (first == nullptr) first = &f;
        fits = !has_per_expert(l) && (ram_compact_.empty() || !ram_compact_[(size_t) l]) && kernels::cpu::native_units_fit(f) &&
               f.bytes == s_.layers[(size_t) l].blob_bytes && f.bytes == first->bytes && f.down_off == first->down_off;
    }
    if (!fits || first == nullptr) return;   // the product by rows, as everywhere else
    const int tiles = kernels::cpu::mxfp4_unit_tiles(first->n_embd);
    units_full_ = tiles >= 32 ? ~0u : (1u << tiles) - 1u;
    units_ = std::make_unique<std::atomic<uint32_t>[]>(place_owner_.size());
    turning_ = std::make_unique<std::atomic<uint8_t>[]>(place_owner_.size());
    turn_noted_.assign((size_t) n_layers_ * n_expert_, 0);
}

void ExpertTier::turn_tile(int32_t p, int tile, bool to_units, const std::atomic<bool>* stop) {
    const kernels::cpu::NativeFmt& f = fmt_[(size_t) (p / span_places_)];
    const size_t bytes = kernels::cpu::mxfp4_tile_bytes(f.n_ff);
    if (!kernels::cpu::mxfp4_turn_tile(place_ptr(p) + f.down_off, (int) f.n_ff, (int) f.n_embd, tile, to_units, tile_buffer(bytes), stop))
        return;
    if (to_units) units_[(size_t) p].fetch_or(1u << tile, std::memory_order_release);
    else units_[(size_t) p].fetch_and(~(1u << tile), std::memory_order_release);
}

void ExpertTier::turn_back(int32_t p) {
    for (uint32_t m = place_units(p), t = 0; m != 0; m >>= 1, ++t)
        if (m & 1u) turn_tile(p, (int) t, /*to_units=*/false, nullptr);
}

void ExpertTier::turn_later(int32_t o) {
    if (turn_noted_[(size_t) o]) return;
    turn_noted_[(size_t) o] = 1;
    turn_want_.push_back(o);
}

int32_t ExpertTier::next_turn(size_t& looks) {
    for (; looks > 0; --looks) {
        const int32_t o = turn_want_.front();
        turn_want_.pop_front();
        // still being read, or a read that failed: the visit that waits for it has to hear of it
        const bool filling = landing_[(size_t) o] != 0 && !reads_.landed(landing_[(size_t) o]);
        if (!filling) end_read(o, /*wait=*/false);
        const int32_t p = ram_idx_[(size_t) o];
        // it lost its place since, or was turned, or the card computes it now (a visit asks again once the card gives it up)
        if (p < 0 || place_owner_[(size_t) p] != o || place_turned(p) || res_[(size_t) o] >= 0) {
            turn_noted_[(size_t) o] = 0;
            continue;
        }
        // (its buffer may be filling, or the copy lands and its place goes to an expert that leaves the card)
        const auto moves = [&](const Pending& m) { return m.layer * n_expert_ + m.expert == o; };
        const bool busy = filling || std::any_of(pending_.begin(), pending_.end(), moves) ||
                          std::any_of(queue_.begin(), queue_.end(), [&](const Queued& q) { return moves(q.p); });
        if (busy) {
            turn_want_.push_back(o);
            continue;
        }
        --looks;
        return o;
    }
    return -1;
}

void ExpertTier::turn_one() {
    size_t looks = std::min<size_t>(turn_want_.size(), 8);
    const int32_t o = next_turn(looks);
    if (o < 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    turn_places({ram_idx_[(size_t) o]});
    turn_noted_[(size_t) o] = 0;
    ++turned_;
    turn_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

bool ExpertTier::turn_start() {
    constexpr size_t kMost = 96;   // tiles: more than the workers turn in one wait
    turn_jobs_.clear();
    turn_now_.clear();
    for (size_t looks = turn_want_.size(); turn_jobs_.size() < kMost;) {
        const int32_t o = next_turn(looks);
        if (o < 0) break;
        const int32_t p = ram_idx_[(size_t) o];
        turning_[(size_t) p].store(1, std::memory_order_release);
        turn_now_.emplace_back(o, p);
        for (uint32_t m = units_full_ & ~place_units(p), t = 0; m != 0; m >>= 1, ++t)
            if (m & 1u) turn_jobs_.push_back({p, (int) t});
    }
    if (turn_jobs_.empty()) return false;
    pool_->idle_start(
        [](void* ctx, int job, int, const std::atomic<bool>& stop) {
            ExpertTier& t = *static_cast<ExpertTier*>(ctx);
            const TurnJob j = t.turn_jobs_[(size_t) job];
            t.turn_tile(j.place, j.tile, /*to_units=*/true, &stop);
        },
        this, (int) turn_jobs_.size());
    return true;
}

void ExpertTier::turn_stop() {
    pool_->idle_stop();
    for (const auto& [o, p] : turn_now_) {
        if (place_turned(p)) {
            turn_noted_[(size_t) o] = 0;
            ++turned_;
        } else {
            turn_want_.push_front(o);
        }
        turning_[(size_t) p].store(0, std::memory_order_release);
    }
    turn_now_.clear();
}

void ExpertTier::turn_all() {
    if (!units_) return;
    settle();
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> places;
    for (int32_t p = 0; p < (int32_t) place_owner_.size(); ++p)
        if (place_owner_[(size_t) p] >= 0 && !place_turned(p)) places.push_back(p);
    turn_places(places);
    basalt::log::info(s_.area.c_str(), "RAM expert tier: the down matrices of %zu experts by hidden unit in %.2f s", places.size(),
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

void ExpertTier::turn_places(const std::vector<int32_t>& places, bool to_units) {
    if (!units_ || places.empty()) return;
    struct All {
        ExpertTier* tier;
        const std::vector<int32_t>& places;
        bool to_units;
        size_t tiles;
        std::atomic<size_t> next{0};
    } all{this, places, to_units, (size_t) std::bit_width(units_full_), {}};
    const kernels::cpu::ExpertPool::IdleFn run = [](void* ctx, int, int, const std::atomic<bool>&) {
        All& a = *static_cast<All*>(ctx);
        for (size_t i = 0; (i = a.next.fetch_add(1, std::memory_order_relaxed)) < a.places.size() * a.tiles;) {
            const int32_t p = a.places[i / a.tiles];
            const int t = (int) (i % a.tiles);
            if (p >= 0 && ((a.tier->place_units(p) >> t & 1u) != 0) != a.to_units) a.tier->turn_tile(p, t, a.to_units, nullptr);
        }
    };
    pool_->idle_start(run, &all);   // every worker and this thread take tiles until none is left
    static const std::atomic<bool> never{false};
    run(&all, 0, 1, never);
    pool_->idle_stop();
}

bool ExpertTier::read_host(int layer, int e, uint8_t* out) const {
    const uint8_t* b = host_blob(layer, e);
    if (b == nullptr) return false;
    if (units_ && pinned(layer, e)) kernels::cpu::native_blob_rows(fmt_[(size_t) layer], b, place_units(place_of(layer, e)), out);
    else std::memcpy(out, b, (size_t) blob_bytes_at(layer, e));
    return true;
}

ExpertTier::DownPart ExpertTier::down_part(int layer) const {
    const auto& f = fmt_[(size_t) layer];
    return {f.down_off, (uint64_t) f.n_embd * f.d_row, (int) f.n_ff, (int) f.n_embd};
}

}  // namespace basalt::core
