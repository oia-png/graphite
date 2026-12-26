// src/core/expert_tier_plan.cpp - the routed-expert tiers' sizing: the base and extra slots, what a prompt borrows and
// gives back, the regrowth, and the report.
#include "basalt/core/expert_tier.hpp"
#include "basalt/platform/file.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/exact_slots.hpp"
#include "basalt/core/route_report.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

void ExpertTier::recall(int layer, int64_t lo, int64_t n) {
    std::vector<int32_t> owners;
    for (int64_t s = lo; s < lo + n; ++s)
        if (owner_[(size_t) s] >= 0) owners.push_back(owner_[(size_t) s]);
    recall(layer, owners);
}

void ExpertTier::recall(int layer, const std::vector<int32_t>& experts) {
    if (recall_.empty()) recall_.resize((size_t) n_layers_);
    std::vector<int32_t>& r = recall_[(size_t) layer];
    for (const int32_t e : experts)
        if (std::find(r.begin(), r.end(), e) == r.end()) r.push_back(e);
    const size_t base = (size_t) layer * n_expert_;
    std::stable_sort(r.begin(), r.end(), [&](int32_t a, int32_t b) { return stamp_[base + a] > stamp_[base + b]; });
}

bool ExpertTier::recalled() const {
    for (const auto& r : recall_)
        if (!r.empty()) return true;
    return false;
}

bool ExpertTier::bulk_place(int layer, int e) {
    if (bulk_submit_failed_ || !pinned(layer, e)) return false;
    const uint64_t bytes = blob_bytes_at(layer, e);
    ++tick_;
    uint64_t best = ~0ull;
    const int32_t slot = oldest_slot(layer, /*homes_too=*/false, best, bytes);
    if (slot < 0 || owner_[(size_t) slot] >= 0) return false;
    bulk_pending_.push_back({layer, e, slot});
    owner_[(size_t) slot] = e;
    busy_[(size_t) slot] = 1;
    if (layer < lookup_layers()) stamp_[(size_t) layer * n_expert_ + e] = tick_;   // (the others stay in the profile's order)
    if (bulk_later_) return true;
    if (units_) turn_back(place_of(layer, e));   // the copy reads the place itself
    return bulk_copy(layer, e, slot);
}

bool ExpertTier::bulk_copy(int layer, int e, int32_t slot) {
    uint8_t* dst = const_cast<uint8_t*>(slot_ptr(slot));
    if (const cudaError_t ce = cudaMemcpyAsync(dst, blob_of(layer, e), blob_bytes_at(layer, e), cudaMemcpyHostToDevice, copy_stream_);
        ce != cudaSuccess) {
        basalt::log::error(s_.area.c_str(), "tier bulk copy: %s", cudaGetErrorString(ce));
        bulk_submit_failed_ = true;
        return false;
    }
    return true;
}

bool ExpertTier::base_ready() {
    if (base_zero_pending_) {
        if (const cudaError_t ce = cudaDeviceSynchronize(); ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier base zero sync: %s", cudaGetErrorString(ce));
            tier_failed_ = true;
        }
        base_zero_pending_ = false;
    }
    return !tier_failed_;
}

bool ExpertTier::finish_bulk() {
    const bool base_ok = base_ready();
    if (bulk_pending_.empty() && !ext_zero_pending_) return base_ok;
    const cudaError_t ce = cudaStreamSynchronize(copy_stream_);
    if (ce != cudaSuccess)
        basalt::log::error(s_.area.c_str(), "tier restore sync: %s", cudaGetErrorString(ce));
    const bool ok = base_ok && !bulk_submit_failed_ && ce == cudaSuccess;
    if (ok) {
        for (const BulkPending& b : bulk_pending_) {
            res_[(size_t) b.layer * n_expert_ + b.expert] = b.slot;
            busy_[(size_t) b.slot] = 0;
        }
    } else {
        // A submitted copy need not have landed. Keep the host source and recall entry, and retire the reservation.
        const int64_t nb = base_slots();
        for (const BulkPending& b : bulk_pending_) {
            recall(b.layer, b.slot, 1);
            owner_[(size_t) b.slot] = -1;
            busy_[(size_t) b.slot] = 0;
            // Empty slots within an arena retained after a failed copy must again contain finite zero padding.
            if (!ext_zero_pending_ || b.slot < nb) {
                if (const cudaError_t zero = cudaMemsetAsync(const_cast<uint8_t*>(slot_ptr(b.slot)), 0,
                        (size_t) slot_cap(b.layer, b.slot), copy_stream_); zero != cudaSuccess) {
                    basalt::log::error(s_.area.c_str(), "tier restore rollback zero: %s", cudaGetErrorString(zero));
                    tier_failed_ = true;
                }
            }
        }
        if (const cudaError_t drain = cudaStreamSynchronize(copy_stream_); drain != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier restore rollback sync: %s", cudaGetErrorString(drain));
            tier_failed_ = true;
        }
        if (ext_zero_pending_) {   // its zeroing was part of the failed batch; a later grow opens it again
            ext_.close();
            ext_cap_.clear();
            ext_per_layer_ = 0;
            owner_.resize((size_t) nb);
            busy_.resize((size_t) nb);
        }
    }
    bulk_pending_.clear();
    bulk_submit_failed_ = false;
    ext_zero_pending_ = false;
    return ok;
}

void ExpertTier::restore_enqueue(bool ranked_too) {
    if (recall_.empty()) recall_.resize((size_t) n_layers_);
    if (!base_ready()) return;   // cache_ may have been zeroed on stream 0, off copy_stream_
    const int64_t nb = base_slots();
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t lo = base_lo_[(size_t) l], xlo = nb + (int64_t) l * ext_per_layer_;
        int64_t empty = 0;
        for (int64_t s = lo; s < lo + live_n(l); ++s) empty += owner_[(size_t) s] < 0;
        for (int64_t s = xlo; ext_per_layer_ && s < xlo + ext_per_layer_; ++s) empty += owner_[(size_t) s] < 0;
        const auto held = [&](int e) {   // resident, or claimed and not landed yet
            if (res_[(size_t) l * n_expert_ + e] >= 0) return true;
            for (int64_t s = lo; s < lo + live_n(l); ++s)
                if (owner_[(size_t) s] == e) return true;
            for (int64_t s = xlo; ext_per_layer_ && s < xlo + ext_per_layer_; ++s)
                if (owner_[(size_t) s] == e) return true;
            return false;
        };
        const auto place = [&](int e) {
            if (!pinned(l, e) || held(e)) return true;
            if (!bulk_place(l, e)) return false;
            --empty;
            return true;
        };
        std::vector<int32_t>& r = recall_[(size_t) l];
        if (base_cap_.empty() && ext_cap_.empty()) {
            size_t used = 0;
            for (; used < r.size() && empty > 0; ++used)
                if (!place(r[used])) break;
            r.erase(r.begin(), r.begin() + (ptrdiff_t) used);
            for (int k = 0; ranked_too && k < n_expert_ && empty > 0; ++k)
                if (!place(ranked(l, k))) break;
        } else {
            // With multi-class VRAM slots, a larger expert may find no empty fitting slot while smaller empty slots remain:
            // never let restore() evict an already-resident expert; bulk_place only takes empty fitting slots.
            std::vector<int32_t> keep_rem;
            for (int32_t e : r) {
                if (!pinned(l, e) || held(e)) continue;
                if (empty <= 0 || !place(e)) keep_rem.push_back(e);
            }
            r = std::move(keep_rem);
            for (int k = 0; ranked_too && k < n_expert_ && empty > 0; ++k) {
                const int e = ranked(l, k);
                if (pinned(l, e) && !held(e)) (void) place(e);
            }
        }
    }
}

bool ExpertTier::restore(bool ranked_too) {
    if (!units_) {
        restore_enqueue(ranked_too);
        return finish_bulk();
    }
    // the copies read rows from the places, and the pool computes from the hidden units once the card gives the experts up
    bulk_later_ = true;
    restore_enqueue(ranked_too);
    bulk_later_ = false;
    std::vector<int32_t> places;
    for (const BulkPending& b : bulk_pending_) places.push_back(place_of(b.layer, b.expert));
    turn_places(places, /*to_units=*/false);
    for (const BulkPending& b : bulk_pending_)
        if (!bulk_copy(b.layer, b.expert, b.slot)) break;
    const bool ok = finish_bulk();
    turn_places(places);
    return ok;
}

void ExpertTier::shrink() {
    if (ext_per_layer_ == 0) return;
    settle();
    const int64_t nb = base_slots();
    std::vector<int32_t> leaving;
    for (int64_t s = nb; s < (int64_t) owner_.size(); ++s)
        if (owner_[(size_t) s] >= 0) leaving.push_back((int32_t) ((s - nb) / ext_per_layer_) * n_expert_ + owner_[(size_t) s]);
    bring_home(std::move(leaving));
    for (int l = 0; l < n_layers_; ++l) recall(l, nb + (int64_t) l * ext_per_layer_, ext_per_layer_);
    for (int64_t s = nb; s < (int64_t) owner_.size(); ++s) {
        const int32_t o = owner_[(size_t) s];
        if (o >= 0) res_[(size_t) ((s - nb) / ext_per_layer_) * n_expert_ + o] = -1;
    }
    owner_.resize((size_t) nb);
    busy_.resize((size_t) nb);
    ext_.close();
    ext_cap_.clear();
    ext_per_layer_ = 0;
}

void ExpertTier::lend_all() {
    shrink();
    if (lent_per_layer_ > 0 || !cache_.valid() || homes_.main > 0) return;
    settle();
    std::vector<int32_t> leaving;
    for (size_t o = 0; o < res_.size(); ++o)
        if (res_[o] >= 0) leaving.push_back((int32_t) o);
    bring_home(std::move(leaving));
    for (int l = 0; l < n_layers_; ++l) recall(l, base_lo_[(size_t) l], live_n(l));
    std::fill(res_.begin(), res_.end(), -1);
    owner_.clear();
    busy_.clear();
    lent_per_layer_ = per_layer_;
    planned_per_layer_ = std::max(planned_per_layer_, per_layer_);
    per_layer_ = 0;
    set_base(0);
    phys_.clear();
    live_.clear();
    base_cap_.clear();
    cache_.close();
    close_fetch_scratch();
}

bool ExpertTier::reopen_base(int64_t n, std::string& err) {
    std::string e;
    if (!open_base(n, e)) {
        set_base(0);
        phys_.clear();
        live_.clear();
        base_cap_.clear();
        err = s_.name + ": the VRAM expert tier cannot take back its " + std::to_string(n) + " slots per layer: " + e;
        return false;
    }
    per_layer_ = n;
    lent_per_layer_ = 0;
    owner_.assign((size_t) base_slots(), -1);
    busy_.assign((size_t) base_slots(), 0);
    return true;
}

bool ExpertTier::open_base(int64_t per_layer, std::string& err) {
    set_base(per_layer);
    const int64_t nb = base_slots();
    std::vector<int32_t> order((size_t) nb);   // [place in the arena] its slot
    std::vector<int> layer_of((size_t) nb);
    std::vector<int64_t> k_of((size_t) nb);
    for (int l = 0; l < n_layers_; ++l)
        for (int64_t k = 0; k < base_n(l); ++k) {
            layer_of[(size_t) (base_lo_[(size_t) l] + k)] = l;
            k_of[(size_t) (base_lo_[(size_t) l] + k)] = k;
        }
    for (int64_t i = 0; i < nb; ++i) order[(size_t) i] = (int32_t) i;
    phys_.clear();
    live_.clear();
    base_cap_.clear();
    bool any_tiered = false;
    if (nb > 0) {
        std::vector<uint64_t> caps((size_t) nb, 0);
        std::vector<SlotClass> cls;
        struct SlotTag {
            uint64_t cap;
            int64_t j;
            int64_t m;
        };
        std::vector<SlotTag> tags;
        for (int l = 0; l < n_layers_; ++l) {
            const int64_t N = base_n(l);
            const uint64_t max_b = (s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256;
            plan_layer_classes(l, N, cls);
            if (cls.size() > 1 || (!cls.empty() && cls[0].cap < max_b)) any_tiered = true;
            // Interleave all capacity classes at rational positions j / m (largest cap first on ties, so slot 0 is
            // always max capacity) to preserve every class's ratio proportionally under VMM tail shrinking.
            tags.clear();
            tags.reserve((size_t) N);
            for (const SlotClass& sc : cls)
                for (int64_t j = 0; j < sc.count; ++j) tags.push_back({sc.cap, j, sc.count});
            std::sort(tags.begin(), tags.end(), [](const SlotTag& a, const SlotTag& b) {
                const int64_t lhs = a.j * b.m, rhs = b.j * a.m;
                return lhs != rhs ? lhs < rhs : a.cap > b.cap;
            });
            for (int64_t k = 0; k < N; ++k) caps[(size_t) (base_lo_[(size_t) l] + k)] = tags[(size_t) k].cap;
        }
        if (any_tiered) base_cap_ = std::move(caps);
    }
    const bool seg = s_.lend_segment > 0 && homes_.main == 0 && nb > 0 && core::vmm::supported();
    if (seg) {
        // The arena's tail goes first, so a lend takes the deepest slot of every layer in turn: the layers with the most
        // copies give up the most, down to a common level. The experts off the card then stay as even across the layers
        // as the copies allow, and a prompt's staging (two layers of the most off the card) stays small.
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            const int64_t ka = k_of[(size_t) a], kb = k_of[(size_t) b];
            return ka != kb ? ka < kb : layer_of[(size_t) a] < layer_of[(size_t) b];
        });
        phys_.resize((size_t) nb);
        for (int64_t i = 0; i < nb; ++i) phys_[(size_t) order[(size_t) i]] = (int32_t) i;
    }
    std::vector<int64_t> slot_bytes;
    slot_bytes.reserve((size_t) nb);
    for (int32_t s : order)
        slot_bytes.push_back((int64_t) (any_tiered ? base_cap_[(size_t) s] : s_.layers[(size_t) layer_of[(size_t) s]].blob_bytes));
    cache_.set_segment_bytes(seg ? (int64_t) s_.lend_segment : 0);
    if (!cache_.open_sized(slot_bytes, n_layers_, n_expert_, err)) {
        phys_.clear();
        base_cap_.clear();
        return false;
    }
    ++slot_arenas_;
    base_zero_pending_ = true;
    if (seg) count_live();
    return true;
}

// Each layer's base slots inside the mapped part of the arena: a prefix, since a layer's slots lie deeper the later they are.
void ExpertTier::count_live() {
    live_.assign((size_t) n_layers_, 0);
    const int64_t mapped = cache_.slots();
    for (int l = 0; l < n_layers_; ++l) {
        int64_t k = 0;
        while (k < base_n(l) && phys_[(size_t) (base_lo_[(size_t) l] + k)] < mapped) ++k;
        live_[(size_t) l] = k;
    }
}

int64_t ExpertTier::live_base() const {
    if (live_.empty()) return base_slots();
    int64_t n = 0;
    for (int64_t v : live_) n += v;
    return n;
}

void ExpertTier::keep_hottest(const std::vector<int64_t>& keep) {
    const int64_t nb = base_slots();
    std::vector<int32_t> held;
    std::vector<uint8_t> hot((size_t) n_expert_);
    // the layer's slots holding an expert, base then beside, the most recently used first
    const auto by_recency = [&](int l) {
        const size_t base = (size_t) l * n_expert_;
        const int64_t lo = base_lo_[(size_t) l];
        held.clear();
        for (int64_t s = lo; s < lo + live_n(l); ++s)
            if (owner_[(size_t) s] >= 0) held.push_back((int32_t) s);
        for (int64_t s = nb + (int64_t) l * ext_per_layer_; ext_per_layer_ && s < nb + (int64_t) (l + 1) * ext_per_layer_; ++s)
            if (owner_[(size_t) s] >= 0) held.push_back((int32_t) s);
        std::stable_sort(held.begin(), held.end(), [&](int32_t a, int32_t b) {
            const int ea = owner_[(size_t) a], eb = owner_[(size_t) b];
            const uint64_t sa = stamp_[base + ea], sb = stamp_[base + eb];
            return sa != sb ? sa > sb : ea < eb;
        });
    };
    // those of `held` that keep a slot, in `hot`: the first ones; with slots of several sizes the hottest feasible subset
    // matching [lo, lo + kept)'s capacity multiset (tightest fit)
    const auto choose = [&](int l, int64_t kept) {
        std::fill(hot.begin(), hot.end(), 0);
        if (base_cap_.empty()) {
            for (size_t i = 0; i < held.size() && (int64_t) i < kept; ++i) hot[(size_t) owner_[(size_t) held[i]]] = 1;
            return;
        }
        const int64_t lo = base_lo_[(size_t) l];
        std::vector<uint64_t> kcap;
        std::vector<int64_t> avail;
        for (int64_t s = lo; s < lo + kept; ++s) {
            const uint64_t c = slot_cap(l, (int32_t) s);
            auto it = std::lower_bound(kcap.begin(), kcap.end(), c);
            if (it != kcap.end() && *it == c) {
                ++avail[(size_t) (it - kcap.begin())];
            } else {
                const size_t pos = (size_t) (it - kcap.begin());
                kcap.insert(it, c);
                avail.insert(avail.begin() + (ptrdiff_t) pos, 1);
            }
        }
        for (const int32_t src : held) {
            const int e = owner_[(size_t) src];
            const uint64_t sz = blob_bytes_at(l, e);
            size_t pick = 0;
            while (pick < kcap.size() && (kcap[pick] < sz || avail[pick] == 0)) ++pick;
            if (pick == kcap.size()) continue;
            --avail[pick];
            hot[(size_t) e] = 1;
        }
    };
    std::vector<int32_t> leaving;
    for (int l = 0; l < n_layers_; ++l) {
        by_recency(l);
        choose(l, std::min(keep[(size_t) l], live_n(l)));
        for (const int32_t s : held)
            if (const int32_t e = owner_[(size_t) s]; !hot[(size_t) e]) leaving.push_back(l * n_expert_ + e);
    }
    bring_home(std::move(leaving));
    for (int l = 0; l < n_layers_; ++l) {
        const size_t base = (size_t) l * n_expert_;
        const int64_t lo = base_lo_[(size_t) l], kept = std::min(keep[(size_t) l], live_n(l));
        by_recency(l);
        std::vector<int32_t> had;   // the layer's experts, slot by slot in `held`: the moves below change the owners
        for (const int32_t s : held) had.push_back(owner_[(size_t) s]);
        choose(l, kept);
        if (base_cap_.empty()) {
            const size_t nh = std::min<size_t>(held.size(), (size_t) kept);
            // the hot ones outside the kept slots move into kept slots that hold none of them
            int64_t d = lo;
            for (size_t i = 0; i < nh; ++i) {
                const int32_t src = held[i];
                if (src >= lo && src < lo + kept) continue;
                while (owner_[(size_t) d] >= 0 && hot[(size_t) owner_[(size_t) d]]) ++d;
                const int e = owner_[(size_t) src];
                if (owner_[(size_t) d] >= 0) res_[base + owner_[(size_t) d]] = -1;
                cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr((int32_t) d)), slot_ptr(src), blob_bytes_at(l, e),
                                cudaMemcpyDeviceToDevice, copy_stream_);
                owner_[(size_t) d] = e;
                res_[base + e] = (int32_t) d;
                owner_[(size_t) src] = -1;
                ++d;
            }
        } else if (kept > 0) {
            // Multi-class capacity-safe keep: place outside hot experts (largest first) via tightest free kept slot or exact
            // BFS augmenting chain executed backwards on copy_stream_ (guaranteed feasible by Berge's Lemma).
            std::vector<int32_t> outside_hot;
            for (const int32_t src : held)
                if (hot[(size_t) owner_[(size_t) src]] && (src < lo || src >= lo + kept)) outside_hot.push_back(src);
            std::stable_sort(outside_hot.begin(), outside_hot.end(), [&](int32_t a, int32_t b) {
                return blob_bytes_at(l, owner_[(size_t) a]) > blob_bytes_at(l, owner_[(size_t) b]);
            });
            auto is_free_kept = [&](int64_t s) {
                const int32_t o = owner_[(size_t) s];
                return o < 0 || !hot[(size_t) o];
            };
            auto move_slot = [&](int32_t src, int32_t dst) {
                const int e = owner_[(size_t) src];
                if (owner_[(size_t) dst] >= 0) res_[base + owner_[(size_t) dst]] = -1;
                cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr(dst)), slot_ptr(src), blob_bytes_at(l, e),
                                cudaMemcpyDeviceToDevice, copy_stream_);
                owner_[(size_t) dst] = e;
                res_[base + e] = dst;
                owner_[(size_t) src] = -1;
            };
            std::vector<int64_t> parent((size_t) kept), q;
            q.reserve((size_t) kept);
            for (int32_t src : outside_hot) {
                const uint64_t sz = blob_bytes_at(l, owner_[(size_t) src]);
                int64_t direct = -1;
                uint64_t direct_cap = ~0ull;
                for (int64_t i = 0; i < kept; ++i) {
                    if (!is_free_kept(lo + i)) continue;
                    const uint64_t c = slot_cap(l, (int32_t) (lo + i));
                    if (c >= sz && c < direct_cap) {
                        direct = i;
                        direct_cap = c;
                    }
                }
                if (direct >= 0) {
                    move_slot(src, (int32_t) (lo + direct));
                    continue;
                }
                std::fill(parent.begin(), parent.end(), -2);
                q.clear();
                for (int64_t i = 0; i < kept; ++i) {
                    if (slot_cap(l, (int32_t) (lo + i)) >= sz) {
                        parent[(size_t) i] = -1;
                        q.push_back(i);
                    }
                }
                int64_t sink = -1;
                for (size_t head = 0; head < q.size() && sink < 0; ++head) {
                    const int64_t u = q[head];
                    const int32_t eu = owner_[(size_t) (lo + u)];
                    const uint64_t sz_u = blob_bytes_at(l, eu);
                    for (int64_t v = 0; v < kept; ++v) {
                        if (parent[(size_t) v] != -2 || slot_cap(l, (int32_t) (lo + v)) < sz_u) continue;
                        parent[(size_t) v] = u;
                        if (is_free_kept(lo + v)) {
                            sink = v;
                            break;
                        }
                        q.push_back(v);
                    }
                }
                if (sink >= 0) {
                    int64_t cur = sink;
                    while (parent[(size_t) cur] >= 0) {
                        const int64_t prev = parent[(size_t) cur];
                        move_slot((int32_t) (lo + prev), (int32_t) (lo + cur));
                        cur = prev;
                    }
                    move_slot(src, (int32_t) (lo + cur));
                }
            }
        }
        // the rest leave the card: those past the kept slots, and those whose kept slot a hotter one took
        auto drop = [&](int64_t s) {
            const int32_t o = owner_[(size_t) s];
            if (o >= 0 && res_[base + o] == (int32_t) s) res_[base + o] = -1;
            owner_[(size_t) s] = -1;
        };
        for (int64_t s = lo + kept; s < lo + live_n(l); ++s) drop(s);
        for (int64_t s = nb + (int64_t) l * ext_per_layer_; ext_per_layer_ && s < nb + (int64_t) (l + 1) * ext_per_layer_; ++s) drop(s);
        std::erase_if(had, [&](int32_t e) { return res_[base + (size_t) e] >= 0; });
        recall(l, had);
    }
    if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess)
        basalt::log::error(s_.area.c_str(), "tier keep sync: %s", cudaGetErrorString(ce));
}

bool ExpertTier::lend(uint64_t bytes) {
    if (!partial_lend() || lent_per_layer_ > 0 || !cache_.valid()) return false;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) return false;
    if (free_b >= bytes + free_floor_) return true;
    const uint64_t miss = bytes + free_floor_ - free_b;
    const uint64_t beside = ext_per_layer_ ? (uint64_t) ext_.bytes() : 0;
    const int64_t mapped = cache_.mapped_bytes();
    int64_t keep_b = mapped;
    if (miss > beside) {   // whole segments of the arena's tail
        const int64_t more = (int64_t) (miss - beside), seg = cache_.segment_bytes();
        if (more >= mapped || seg <= 0) return false;
        keep_b = (mapped - more) / seg * seg;
    }
    std::vector<int64_t> keep((size_t) n_layers_);
    const int64_t kept_slots = cache_.slots_within(keep_b);
    for (int l = 0; l < n_layers_; ++l) {
        int64_t k = 0;
        while (k < live_n(l) && phys_[(size_t) (base_lo_[(size_t) l] + k)] < kept_slots) ++k;
        keep[(size_t) l] = k;
    }
    settle();
    const int64_t had = slots();
    keep_hottest(keep);
    shrink();
    if (keep_b < mapped) {
        std::string e;
        const bool ok = cache_.shrink(keep_b, e);
        count_live();
        if (!ok) {
            basalt::log::warn(s_.area.c_str(), "VRAM expert tier could not lend its slots: %s", e.c_str());
            return false;
        }
    }
    basalt::log::info(s_.area.c_str(), "VRAM expert tier lends %.2f GiB: %lld of its %lld slots stay (their most recent experts)",
                      (double) (beside + (uint64_t) (mapped - cache_.mapped_bytes())) / 1073741824.0, (long long) slots(), (long long) had);
    return true;
}

// The slots a prompt borrowed come back at the size planned at the start, or as many as the card holds above the tier's
// room and the reserve when what the prompt left (caches that grew) takes some of theirs; a later reclaim opens the
// planned size again once it fits.
bool ExpertTier::reclaim(std::string& err, bool restore_lent, bool* no_room) {
    if (no_room) *no_room = false;
    if (tier_failed_) { err = s_.name + ": the VRAM expert tier could not be restored safely"; return false; }
    // A copies-only tier (homes_.main == 0) has no fixed homes that prompts must fit beside: prompts borrow/lend from
    // this arena directly, so reclaiming down to modules_ + free_floor_ keeps expert slots alive without starving CUDA
    // graph capture or kernel module loading when vram-reserve-mib is 0. On v8 tiered caches, once decode has started
    // (token_ > 0), modules and graphs are already resident, so 128 MiB of scratch headroom above free_floor_ suffices.
    const bool v8_tier = any_per_expert();
    const uint64_t mod_room = (v8_tier && token_ > 0) ? std::min<uint64_t>(modules_, 128ull << 20) : modules_;
    const uint64_t reclaim_room = homes_.main > 0 ? reserve_ : (mod_room > 0 ? std::min(reserve_, mod_room) : reserve_);
    if (partial_lend() && lent_per_layer_ == 0 && cache_.mapped_bytes() < cache_.full_bytes()) {   // a bounded lend: map the tail again
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!core::device_memory(-1, free_b, total_b, why)) {
            err = s_.name + ": cannot query the free device memory: " + why;
            return false;
        }
        const int64_t mapped = cache_.mapped_bytes(), lent = cache_.full_bytes() - mapped;
        const int64_t owed = std::max<int64_t>(0, lent - (int64_t) model_holds_);   // what the model does not hold itself
        const bool all = free_b >= free_floor_ + (uint64_t) lent, enough = owed == 0 || free_b >= free_floor_ + (uint64_t) owed;
        const uint64_t keep = (v8_tier && token_ > 0) ? std::max(free_floor_, reclaim_room) : (reclaim_room + free_floor_);
        const int64_t spare = free_b > keep ? (int64_t) (free_b - keep) : 0;
        std::string e;
        const bool ok = cache_.grow(all ? INT64_MAX : mapped + (enough ? std::max(owed, spare) : spare), e);
        count_live();
        if (!ok || !enough)
            basalt::log::warn(s_.area.c_str(), "VRAM expert tier takes back %.2f of its %.2f GiB lent (%lld MiB free)%s%s",
                              (double) (cache_.mapped_bytes() - mapped) / 1073741824.0, (double) lent / 1073741824.0, (long long) (free_b >> 20),
                              ok ? "" : ": ", e.c_str());
        if (restore_lent && !restore(false)) { err = s_.name + ": failed to restore the VRAM expert tier"; return false; }
        return true;
    }
    const bool tiered_copies = homes_.main == 0 && any_per_expert();
    if (lent_per_layer_ == 0 && per_layer_ > 0 && per_layer_ < planned_per_layer_) {
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (core::device_memory(-1, free_b, total_b, why)) {
            const uint64_t scratch_b = (uint64_t) fetch_scratch_banks_ * fetch_scratch_bank_bytes_;
            const uint64_t avail = free_b + (uint64_t) cache_.mapped_bytes() + scratch_b;
            const int64_t could = tiered_copies
                ? fit_tiered_slots(avail, reclaim_room, free_floor_, planned_per_layer_)
                : core::policy::reclaim_slots(avail, reclaim_room, free_floor_, one_each_, planned_per_layer_);
            if (could > per_layer_) lend_all();
        }
    }
    if (lent_per_layer_ == 0) {
        open_fetch_scratch(/*after_reclaim=*/true);
        return true;
    }
    const int64_t want = std::max(lent_per_layer_, planned_per_layer_);
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    const int64_t n = tiered_copies
        ? fit_tiered_slots(free_b, reclaim_room, free_floor_, want)
        : core::policy::reclaim_slots(free_b, reclaim_room, free_floor_, one_each_, want);
    if (n < 1) {
        if (no_room) *no_room = true;
        err = s_.name + ": the VRAM expert tier cannot take back any of its " + std::to_string(want) + " slots per layer (" +
              std::to_string(free_b >> 20) + " MiB free)";
        return false;
    }
    if (!reopen_base(n, err)) return false;
    open_fetch_scratch(/*after_reclaim=*/true);
    if (restore_lent && !restore(false)) { err = s_.name + ": failed to restore the VRAM expert tier"; return false; }
    if (n < want)
        basalt::log::warn(s_.area.c_str(), "VRAM expert tier takes back %lld of its %lld slots per layer (%lld MiB free)", (long long) n,
                          (long long) want, (long long) (free_b >> 20));
    return true;
}

// The start's one plan of the slots beside the base arena: read once, after everything else the start allocates, then
// held for good (a prompt's shrink and grow open the same size again). An exact --expert-cache the card cannot hold
// stops the start.
bool ExpertTier::plan_ext(std::string& err) {
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    const bool no_ext_source = homes_.main > 0 && cover_ == 0 && exact_per_layer_ <= 0;
    if (per_layer_ >= n_expert_ || !cache_.valid() || no_ext_source) {
        ext_n_ = 0;
    } else {
        const int64_t uniform_ext = core::policy::grow_slots(free_b, reserve_ + modules_, free_floor_, one_each_, per_layer_, n_expert_, cap_per_layer_);
        const int64_t limit = cap_per_layer_ >= 0 && cap_per_layer_ < n_expert_ ? cap_per_layer_ : n_expert_;
        const int64_t max_ext = std::max<int64_t>(0, limit - per_layer_);
        ext_n_ = any_per_expert()
            ? std::max(uniform_ext, fit_tiered_ext_slots(free_b, reserve_ + modules_, free_floor_, max_ext))
            : uniform_ext;
    }
    if (!core::policy::holds_exact(exact_per_layer_, per_layer_, ext_n_)) {
        err = core::exact_slots_refusal(s_.expert_cache, per_layer_ + ext_n_, " per layer", free_b,
                                        s_.vram_reserve_mib);
        return false;
    }
    grow_start();
    if (!grow_finish()) { err = s_.name + ": failed to grow the VRAM expert tier"; return false; }
    return true;
}

// An explicit new --vram-reserve-mib: the one place the size is planned again after the start.
bool ExpertTier::replan(int64_t mib, std::string& err) {
    if (tier_failed_) { err = s_.name + ": the VRAM expert tier could not be restored safely"; return false; }
    set_free_floor(mib);
    lend_all();
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    if (lent_per_layer_ > 0) {
        const int64_t n = (homes_.main == 0 && any_per_expert())
            ? fit_tiered_slots(free_b, reserve_, free_floor_, lent_per_layer_)
            : core::policy::reclaim_slots(free_b, reserve_, free_floor_, one_each_, lent_per_layer_);
        if (n >= 1 && !reopen_base(n, err)) return false;   // nothing fits above the new reserve: the slots stay lent
        if (n >= 1) {
            planned_per_layer_ = n;
            if (!restore(false)) { err = s_.name + ": failed to restore the VRAM expert tier"; return false; }
        }
        if (!core::device_memory(-1, free_b, total_b, why)) {
            err = s_.name + ": cannot query the free device memory: " + why;
            return false;
        }
    }
    const bool no_ext_source = homes_.main > 0 && cover_ == 0 && exact_per_layer_ <= 0;
    if (per_layer_ >= n_expert_ || !cache_.valid() || no_ext_source) {
        ext_n_ = 0;
    } else {
        const uint64_t room = reserve_ + (token_ > 0 ? 0 : modules_);
        const int64_t uniform_ext = core::policy::grow_slots(free_b, room, free_floor_, one_each_, per_layer_, n_expert_, cap_per_layer_);
        const int64_t limit = cap_per_layer_ >= 0 && cap_per_layer_ < n_expert_ ? cap_per_layer_ : n_expert_;
        const int64_t max_ext = std::max<int64_t>(0, limit - per_layer_);
        ext_n_ = any_per_expert() ? std::max(uniform_ext, fit_tiered_ext_slots(free_b, room, free_floor_, max_ext)) : uniform_ext;
    }
    grow_start();
    if (!grow_finish()) { err = s_.name + ": failed to grow the VRAM expert tier"; return false; }
    open_fetch_scratch(/*after_reclaim=*/token_ > 0);
    return true;
}

void ExpertTier::grow_start() {
    if (ext_per_layer_ > 0 || ext_n_ < 1 || per_layer_ >= n_expert_ || !cache_.valid() || !base_ready()) return;
    const int64_t n = ext_n_;
    std::vector<int64_t> slot_bytes;
    std::vector<uint64_t> caps;
    bool any_tiered = false;
    if (any_per_expert()) {
        std::vector<SlotClass> cls;
        for (int l = 0; l < n_layers_; ++l) {
            const uint64_t max_b = (s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256;
            plan_ext_classes(l, n, cls);
            if (cls.size() > 1 || (!cls.empty() && cls[0].cap < max_b)) any_tiered = true;
            for (const SlotClass& sc : cls)
                for (int64_t j = 0; j < sc.count; ++j) {
                    slot_bytes.push_back((int64_t) sc.cap);
                    caps.push_back(sc.cap);
                }
        }
    } else {
        for (int l = 0; l < n_layers_; ++l)
            for (int64_t s = 0; s < n; ++s) slot_bytes.push_back((int64_t) s_.layers[(size_t) l].blob_bytes);
    }
    std::string err;
    if (!ext_.open_sized(slot_bytes, n_layers_, n_expert_, err, copy_stream_)) {
        basalt::log::warn(s_.area.c_str(), "VRAM expert tier cannot take back its %lld slots per layer beside the prompt workspaces: %s",
                          (long long) n, err.c_str());
        return;
    }
    ++slot_arenas_;
    ext_zero_pending_ = true;
    ext_per_layer_ = n;
    ext_cap_ = any_tiered ? std::move(caps) : std::vector<uint64_t>{};
    owner_.resize((size_t) slot_total(), -1);
    busy_.resize((size_t) slot_total(), 0);
    basalt::log::info(s_.area.c_str(), "VRAM expert tier %lld of %d experts per layer (%lld beside the prompt workspaces)",
                 (long long) (per_layer_ + n), n_expert_, (long long) per_layer_);
    if (recalled()) {   // what a shrink or lend took off the card goes back first
        restore_enqueue(true);
        return;
    }
    seed_copies_enqueue(n, /*base_shares=*/false);
}

bool ExpertTier::grow_finish() { return finish_bulk(); }

void ExpertTier::grow() {
    grow_start();
    grow_finish();
}

bool ExpertTier::read_misses(int layer, const int32_t* ids, int k, bool* reading, std::string& err) {
    if (!await_reads(err)) return false;
    const size_t base = (size_t) layer * n_expert_;
    blobs_.clear();
    for (int i = 0; i < k; ++i) {
        reading[i] = false;
        const int e = ids[i];
        if (e < 0 || e >= n_expert_ || res_[base + e] >= 0 || pinned(layer, e) || (!peers_.empty() && peer_for(layer)->slot_ptr(layer, e))) {
            for (int j = 0; j < i; ++j) reading[i] = reading[i] || (reading[j] && ids[j] == e);
            continue;
        }
        const int v = core::policy::pick_victim(&ram_idx_[base], &stamp_[base], n_expert_, ids, k);
        if (v < 0) continue;   // every place holds one of `ids`: the CPU reads this one from the mapped file
        ram_idx_[base + e] = ram_idx_[base + v];
        ram_idx_[base + v] = -1;
        place_owner_[(size_t) ram_idx_[base + e]] = (int32_t) (base + (size_t) e);
        blobs_.push_back({blob_off_at(layer, e), blob_bytes_at(layer, e), place_ptr(ram_idx_[base + e])});
        reading[i] = true;
    }
    if (blobs_.empty()) return true;
    read_ += (int64_t) blobs_.size();
    reads_.start(blobs_);
    return true;
}

bool ExpertTier::await_reads(std::string& err) {
    bool ok = reads_.wait(err);
    if (!visit_tickets_.empty()) {
        std::vector<uint8_t> landed(visit_tickets_.size(), 0);
        ok = await_visit(landed.data(), /*all=*/true, err) >= 0 && ok;
    }
    return ok;
}

int ExpertTier::await_visit(uint8_t* landed, bool all, std::string& err) {
    const int got = reads_.wait_some(visit_tickets_.data(), (int) visit_tickets_.size(), landed, all, err);
    if (got < 0 || !visit_lost_.load(std::memory_order_acquire)) return got;
    err = "cannot read an expert from the pack";
    return -1;
}

void ExpertTier::forget_visit() {
    visit_tickets_.clear();
    visit_lost_.store(false, std::memory_order_release);
}

void ExpertTier::free_place(int32_t o) {
    const int32_t p = ram_idx_[(size_t) o];
    if (p < 0) return;
    ram_idx_[(size_t) o] = -1;
    place_owner_[(size_t) p] = -1;
}

bool ExpertTier::end_read(int32_t o, bool wait) {
    uint64_t& t = landing_[(size_t) o];
    if (t == 0) return true;
    if (!wait && reads_.state(t) == core::FileReads::State::reading) return false;
    std::string err;
    const uint64_t ticket = t;
    // wait_for forgets a failure once it has told it: a visit that waits for the same read hears of it before that
    uint8_t landed = 0;
    if (reads_.wait_some(&ticket, 1, &landed, /*all=*/true, err) < 0 &&
        std::find(visit_tickets_.begin(), visit_tickets_.end(), ticket) != visit_tickets_.end())
        visit_lost_.store(true, std::memory_order_release);
    const bool ok = reads_.wait_for(ticket, err);
    t = 0;
    if (ok) return true;
    basalt::log::warn(s_.area.c_str(), "%s: expert %d of layer %d stays in the file", err.c_str(), o % n_expert_, o / n_expert_);
    ahead_[(size_t) o] = 0;
    free_place(o);
    return true;
}

int ExpertTier::read_visit(int layer, const int32_t* want, int n, const int32_t* in_use, int n_use, const uint8_t** host) {
    return read_into(layer, want, n, layer, in_use, n_use, host, true);
}

int ExpertTier::read_ahead(int layer, const int32_t* ids, int n, int use_layer, const int32_t* in_use, int n_use) {
    if (!visit_) return 0;
    return read_into(layer, ids, n, use_layer, in_use, n_use, nullptr, false);
}

bool ExpertTier::reading_out(int layer, int e) const {
    if (landing_.empty()) return false;
    const uint64_t t = landing_[(size_t) layer * n_expert_ + (size_t) e];
    return t != 0 && !reads_.landed(t);   // (a failed read never fills it)
}

void ExpertTier::take_ahead(int layer, const int32_t* want, int n, const uint8_t** host) {
    std::fill(host, host + n, nullptr);
    if (!visit_) return;
    const size_t base = (size_t) layer * n_expert_;
    for (const int32_t o : landing_list_) {
        if (o / n_expert_ != layer || landing_[(size_t) o] == 0 || std::find(want, want + n, o % n_expert_) != want + n) continue;
        if (!reads_.drop(landing_[(size_t) o])) continue;   // (it is reading: it lands and may serve a later token)
        landing_[(size_t) o] = 0;
        ahead_[(size_t) o] = 0;
        ++ahead_back_;
        --read_;
        free_place(o);
    }
    for (int i = 0; i < n; ++i) {
        const int e = want[i];
        if (e < 0 || e >= n_expert_ || !end_read((int32_t) (base + (size_t) e), /*wait=*/false) || !pinned(layer, e)) continue;
        host[i] = ram_ptr(layer, e);
        if (ahead_[base + (size_t) e]) {
            ahead_[base + (size_t) e] = 0;
            ++ahead_used_;
        }
    }
}

int ExpertTier::predict_reads(int layer, int max, int32_t* out) const {
    if (!visit_ || max <= 0) return 0;
    const size_t base = (size_t) layer * n_expert_;
    const bool on_peer = !peers_.empty();
    std::vector<std::pair<uint32_t, int32_t>>& rank = ahead_rank_;
    rank.clear();
    for (int e = 0; e < n_expert_; ++e) {
        const size_t o = base + (size_t) e;
        if (ram_idx_[o] >= 0 || res_[o] >= 0 || (on_peer && peer_for(layer)->slot_ptr(layer, e))) continue;
        // the last window's experts first, then by lookups
        const uint32_t looks = looks_.empty() ? 0u : (uint32_t) looks_[o];
        const uint32_t last = stamp_[o] != 0 && stamp_[o] >= last_tick_[(size_t) layer] ? 1u : 0u;
        if (last == 0 && looks == 0) continue;
        rank.push_back({(last << 20) | looks, e});
    }
    const size_t m = std::min(rank.size(), (size_t) max);
    std::partial_sort(rank.begin(), rank.begin() + (ptrdiff_t) m, rank.end(),
                      [](const auto& x, const auto& y) { return x.first > y.first; });
    for (size_t i = 0; i < m; ++i) out[i] = rank[i].second;
    return (int) m;
}

void ExpertTier::mark_kept(int use_layer, const int32_t* in_use, int n_use) {
    // the reads still filling places: those places stay (the visit that needs one waits for it)
    size_t kept = 0;
    for (const int32_t o : landing_list_)
        if (!end_read(o, /*wait=*/false)) landing_list_[kept++] = o;
    landing_list_.resize(kept);
    keep_.assign((size_t) n_layers_ * (size_t) n_expert_, 0);
    for (int i = 0; i < n_use; ++i)
        if (in_use[i] >= 0 && in_use[i] < n_expert_) keep_[(size_t) use_layer * n_expert_ + (size_t) in_use[i]] = 1;
    for (const Pending& p : pending_) keep_[(size_t) p.layer * n_expert_ + (size_t) p.expert] = 1;
    for (const Queued& q : queue_) keep_[(size_t) q.p.layer * n_expert_ + (size_t) q.p.expert] = 1;
    for (const PeerMove& m : peer_moves_) keep_[(size_t) m.layer * n_expert_ + (size_t) m.in] = 1;
    for (const int32_t o : landing_list_) keep_[(size_t) o] = 1;
    for (size_t l = (size_t) lookup_layers(); l < recall_.size(); ++l)
        for (const int32_t e : recall_[l]) keep_[l * (size_t) n_expert_ + (size_t) e] = 1;
}

// A free place first, then one whose expert a card holds (the card computes it; its copy there is the one that counts), then
// by recency.
uint64_t ExpertTier::place_age(int32_t p) const {
    const int32_t o = place_owner_[(size_t) p];
    if (o < 0) return 0;
    const bool on_card = res_[(size_t) o] >= 0 ||
                         (!peers_.empty() && peer_for(o / n_expert_)->slot_ptr(o / n_expert_, o % n_expert_) != nullptr);
    return on_card && !s_.diag_card_places ? 1 : age_of((size_t) o) + 2;
}

void ExpertTier::near_misses(int layer, const uint8_t* ages) {
    const size_t base = (size_t) layer * n_expert_;
    for (int e = 0; e < n_expert_; ++e) {   // (a tick is a layer's lookup: a token is n_layers_ of them)
        const uint64_t ago = (uint64_t) ages[e] * (uint64_t) n_layers_;
        if (ages[e] != 0 && ages[e] != 255 && ago < tick_) worth_.near_miss(base + (size_t) e, tick_ - ago, tick_);
    }
}

void ExpertTier::shift_ram(uint64_t avail, uint64_t floor, int64_t now_ms) {
    const auto bytes_at = [&](int32_t p) { return s_.layers[(size_t) (p / span_places_)].blob_bytes; };
    uint64_t promised = 0;   // places taken again that no read has filled yet
    if (!shut_.empty())
        for (int32_t p = 0; p < (int32_t) place_owner_.size(); ++p)
            if (place_owner_[(size_t) p] == -1) promised += bytes_at(p);
    int64_t by = elastic_.step(avail, floor, promised, now_ms);
    if (s_.split_stage && s_.profile_layers > n_layers_)   // the other stages' tiers answer the same reading with their parts
        by = by / s_.profile_layers * n_layers_;
    if (by > 0 && !shut_.empty()) {
        uint64_t room = (uint64_t) by;
        int64_t took = 0;
        for (; !shut_.empty() && bytes_at(shut_.back()) <= room; ++took) {
            room -= bytes_at(shut_.back());
            place_owner_[(size_t) shut_.back()] = -1;
            shut_.pop_back();
        }
        reopened_ += took;
        if (took > 0)
            basalt::log::info(s_.area.c_str(), "RAM: %llu MiB free, %lld expert places taken again, %lld still given back",
                              (unsigned long long) (avail >> 20), (long long) took, (long long) shut_.size());
    }
    if (by >= 0) return;
    victims_.clear();
    for (int32_t p = 0; p < (int32_t) place_owner_.size(); ++p) {
        const int span = p / span_places_;
        const int32_t o = place_owner_[(size_t) p];
        if (o == -2 || (o >= 0 && keep_[(size_t) o]) || cuda_pinned(span)) continue;
        if (!ram_compact_.empty() && ram_compact_[(size_t) span]) continue;
        victims_.push_back(p);
    }
    std::sort(victims_.begin(), victims_.end(), [&](int32_t a, int32_t b) { return place_age(a) < place_age(b); });
    int64_t open = 0;
    for (const int32_t o : place_owner_) open += o != -2;
    // of the places that hold an expert of each size, as many stay as one lookup may ask for (a visit asks again for those that
    // found none)
    const int64_t least_fit = lookups_read_ ? most_picks() + 1 : std::max(s_.top_k, 1);
    std::vector<std::pair<uint64_t, int64_t>> fit;   // an expert's bytes, the open places as large
    for (const ExpertTierSpec::Layer& el : s_.layers)
        if (el.blob_bytes > 0 && std::none_of(fit.begin(), fit.end(), [&](const auto& f) { return f.first == el.blob_bytes; }))
            fit.push_back({el.blob_bytes, 0});
    for (int32_t p = 0; p < (int32_t) place_owner_.size(); ++p)
        for (auto& [bytes, places] : fit) places += place_owner_[(size_t) p] != -2 && bytes_at(p) >= bytes;
    const auto needed = [&](int32_t p) {
        return std::any_of(fit.begin(), fit.end(), [&](const auto& f) { return bytes_at(p) >= f.first && f.second <= least_fit; });
    };
    uint64_t back = 0;
    int64_t gave = 0;
    for (const int32_t p : victims_) {
        if (back >= (uint64_t) -by || open - gave <= least_places()) break;
        if (needed(p)) continue;
        const uint64_t n = platform::discard_pages(place_ptr(p), bytes_at(p));
        if (n == 0) continue;
        for (auto& [bytes, places] : fit) places -= bytes_at(p) >= bytes;
        if (const int32_t o = place_owner_[(size_t) p]; o >= 0) {
            ram_idx_[(size_t) o] = -1;
            evicted_.push_back(o);
            if (!ahead_.empty() && ahead_[(size_t) o]) {
                ahead_[(size_t) o] = 0;
                ++ahead_lost_;
            }
        }
        place_owner_[(size_t) p] = -2;
        shut_.push_back(p);
        back += n;
        ++gave;
    }
    shut_n_ += gave;
    if (gave > 0)
        basalt::log::info(s_.area.c_str(), "RAM low: %llu MiB free near the %llu MiB guard, %lld expert places (%llu MiB) given "
                          "back to the system", (unsigned long long) (avail >> 20), (unsigned long long) (floor >> 20),
                          (long long) gave, (unsigned long long) (back >> 20));
}

void ExpertTier::follow_ram(uint64_t avail, uint64_t floor, int64_t now_ms) {
    evicted_.clear();
    if (!visit_ || s_.diag_tier_frozen) return;
    if (cpu_batch_active_) finish_cpu();   // (its workers read places that may go)
    mark_kept(0, nullptr, 0);
    shift_ram(avail, floor, now_ms);
}

int ExpertTier::read_into(int layer, const int32_t* want, int n, int use_layer, const int32_t* in_use, int n_use,
                          const uint8_t** host, bool urgent) {
    if (host) std::fill(host, host + n, nullptr);
    if (urgent) {
        visit_tickets_.assign((size_t) n, core::FileReads::kNone);
        visit_lost_.store(false, std::memory_order_release);
    }
    const size_t base = (size_t) layer * n_expert_;
    evicted_.clear();
    // the places that stay: the visit's experts' (the pool reads them), every copy's source (a promotion queued behind
    // the window, a copy under way, a second card's move) and a place a read fills; of the others, a free place goes first,
    // then the least recently used expert's, of any layer whose places fit this one's experts (or of this layer alone, the
    // A/B)
    mark_kept(use_layer, in_use, n_use);
    if (urgent && visit_ && !s_.diag_tier_frozen) {
        uint64_t avail = 0, floor = 0;
        (void) platform::ram_guard_level(&avail, &floor);
        shift_ram(avail, floor, std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now().time_since_epoch()).count());
    }
    const bool on_peer = !peers_.empty();
    const auto readable = [&](int e) {   // only the file holds it
        return e >= 0 && e < n_expert_ && !pinned(layer, e) && res_[base + (size_t) e] < 0 &&
               !(on_peer && peer_for(layer)->slot_ptr(layer, e));
    };
    int need = 0;
    for (int i = 0; i < n; ++i) need += urgent ? want[i] >= 0 && want[i] < n_expert_ && !pinned(layer, want[i]) : readable(want[i]);
    victims_.clear();
    victim_age_.clear();
    if (visit_ && need > 0) {   // (one pass that keeps the `need` oldest: the visit's reads wait for it)
        const uint64_t stride = s_.layers[(size_t) layer].blob_bytes;
        for (int span = 0; span < n_layers_; ++span) {
            if ((s_.diag_layer_places && span != layer) || s_.layers[(size_t) span].blob_bytes < stride ||
                (!ram_compact_.empty() && ram_compact_[(size_t) span]))
                continue;
            for (int32_t p = span * span_places_; p < (span + 1) * span_places_; ++p) {
                const int32_t o = place_owner_[(size_t) p];
                if (o == -2 || (o >= 0 && keep_[(size_t) o])) continue;
                const uint64_t age = place_age(p);
                size_t i = victims_.size();
                if (i < (size_t) need) {
                    victims_.push_back(p);
                    victim_age_.push_back(age);
                } else if (age >= victim_age_[--i]) {
                    continue;
                }
                for (; i > 0 && victim_age_[i - 1] > age; --i) {
                    victims_[i] = victims_[i - 1];
                    victim_age_[i] = victim_age_[i - 1];
                }
                victims_[i] = p;
                victim_age_[i] = age;
            }
        }
        // a read ahead takes only a free place, one whose expert a card holds, or one no lookup of about the last two tokens
        // named (the experts the window in flight computes from RAM have the age of their use before it: their lookup is to
        // come)
        if (!urgent) {
            const uint64_t recent = tick_ > 2ull * (uint64_t) n_layers_ ? tick_ - 2ull * (uint64_t) n_layers_ : 0;
            size_t ok = 0;
            while (ok < victims_.size() && victim_age_[ok] < recent + 2) ++ok;
            victims_.resize(ok);
        }
    }
    size_t next = 0;
    int started = 0;
    for (int i = 0; i < n; ++i) {
        const int e = want[i];
        if (e < 0 || e >= n_expert_) continue;
        const size_t o_e = base + (size_t) e;
        if (pinned(layer, e)) {
            if (!urgent) continue;
            const uint64_t t = landing_.empty() ? 0 : landing_[o_e];
            if (t != 0) reads_.hurry(t);   // read ahead, not landed yet
            visit_tickets_[(size_t) i] = t;
            if (!ahead_.empty() && ahead_[o_e]) {
                ahead_[o_e] = 0;
                ++ahead_used_;
            }
            if (host) host[i] = ram_ptr(layer, e);
            continue;
        }
        if (!urgent && !readable(e)) continue;
        if (!visit_ || next >= victims_.size() || next >= (size_t) need) continue;
        const int32_t p = victims_[next++];
        if (const int32_t o = place_owner_[(size_t) p]; o >= 0) {
            ram_idx_[(size_t) o] = -1;
            evicted_.push_back(o);
            if (!ahead_.empty() && ahead_[(size_t) o]) {
                ahead_[(size_t) o] = 0;
                ++ahead_lost_;
            }
        }
        ram_idx_[o_e] = p;
        place_owner_[(size_t) p] = (int32_t) o_e;
        if (units_) units_[(size_t) p].store(0, std::memory_order_release);   // the file has rows
        stamp_[o_e] = tick_;
        const uint64_t t = reads_.submit({blob_off_at(layer, e), blob_bytes_at(layer, e), place_ptr(p)}, urgent);
        if (!landing_.empty()) {
            landing_[o_e] = t;
            landing_list_.push_back((int32_t) o_e);
        }
        if (urgent) {
            visit_tickets_[(size_t) i] = t;
        } else if (!ahead_.empty()) {
            ahead_[o_e] = 1;
            ++ahead_n_;
        }
        ++started;
        if (host) host[i] = ram_ptr(layer, e);
    }
    read_ += started;
    return started;
}

uint64_t ExpertTier::closed_wanted(uint64_t free_bytes) const {
    uint64_t closed = 0;
    const bool tiered_copies = homes_.main == 0 && any_per_expert();
    if (lent_per_layer_ > 0) {
        const int64_t want = std::max(lent_per_layer_, planned_per_layer_);
        closed += tiered_copies ? tiered_base_bytes(want) : (uint64_t) want * one_each_;
    } else if (partial_lend() && cache_.mapped_bytes() < cache_.full_bytes()) {
        const uint64_t lent = (uint64_t) (cache_.full_bytes() - cache_.mapped_bytes());
        closed += lent > model_holds_ ? lent - model_holds_ : 0;
    } else if (per_layer_ < planned_per_layer_) {
        closed += tiered_copies ? (tiered_base_bytes(planned_per_layer_) - tiered_base_bytes(per_layer_))
                                : (uint64_t) (planned_per_layer_ - per_layer_) * one_each_;
    }
    if (ext_per_layer_ == 0 && ext_n_ > 0)
        closed += any_per_expert() ? tiered_ext_bytes(ext_n_) : (uint64_t) ext_n_ * one_each_;
    if (closed == 0) return 0;
    return closed + free_floor_ > free_bytes ? closed + free_floor_ - free_bytes : 0;
}

void ExpertTier::set_free_floor(int64_t mib) { free_floor_ = mib < 0 ? start_floor_ : (uint64_t) mib << 20; }

void ExpertTier::verify() {
    settle();
    const int fd = platform::open_fd_utf8(s_.path);
    if (fd < 0) {
        basalt::log::error(s_.area.c_str(), "TIER verify: cannot open %s", s_.path.c_str());
        return;
    }
    std::vector<uint8_t> want, got;
    int64_t in_ram = 0, on_card = 0, bad = 0;
    const auto wrong = [&](int l, int e, const char* where) {
        if (++bad <= 8) basalt::log::error(s_.area.c_str(), "TIER verify: layer %d expert %d %s does not hold the pack's bytes", l, e, where);
    };
    for (int l = 0; l < n_layers_; ++l)
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = (size_t) l * n_expert_ + (size_t) e;
            if (ram_idx_[i] < 0 && res_[i] < 0) continue;
            const uint64_t n = blob_bytes_at(l, e);
            want.resize((size_t) n);
            got.resize((size_t) n);
            if (!platform::pread_all(fd, want.data(), n, blob_off_at(l, e))) {
                basalt::log::error(s_.area.c_str(), "TIER verify: cannot read layer %d expert %d", l, e);
                platform::close_fd(fd);
                return;
            }
            if (ram_idx_[i] >= 0) {
                ++in_ram;
                if (!read_host(l, e, got.data()) || std::memcmp(got.data(), want.data(), (size_t) n) != 0) wrong(l, e, "in RAM");
            }
            if (res_[i] >= 0) {
                ++on_card;
                if (cudaMemcpy(got.data(), slot_ptr(res_[i]), (size_t) n, cudaMemcpyDeviceToHost) != cudaSuccess ||
                    std::memcmp(got.data(), want.data(), (size_t) n) != 0)
                    wrong(l, e, "on the card");
            }
        }
    platform::close_fd(fd);
    basalt::log::info(s_.area.c_str(), "TIER verify: %lld RAM places and %lld card slots against the pack: %lld wrong", (long long) in_ram,
                      (long long) on_card, (long long) bad);
}

void ExpertTier::report(const char* tag) const {
    const int64_t n = hits_ + cpu_ + fetched_ + peer_hits_;
    if (n == 0) return;
    basalt::log::info(s_.area.c_str(), "TIER %s: %lld lookups: %.1f%% VRAM, %.1f%% second card, %.1f%% bus copy, %.1f%% CPU (file %.1f%%); promoted %lld, dropped %lld, bus %.0f%%/%.0f%%", tag,
                 (long long) n, 100.0 * (double) hits_ / (double) n, 100.0 * (double) peer_hits_ / (double) n, 100.0 * (double) fetched_ / (double) n,
                 100.0 * (double) cpu_ / (double) n, 100.0 * (double) file_hits_ / (double) n, (long long) promoted_, (long long) dropped_,
                 100.0 * (double) bus_share_[0].load(std::memory_order_relaxed),
                 100.0 * (double) bus_share_[1].load(std::memory_order_relaxed));
    if (const kernels::cpu::ExpertPool* pl = pool(); pl && pl->multi_bytes > 0) {
        const double ms = pl->ms_multi_gu + pl->ms_multi_down;
        basalt::log::info(s_.area.c_str(), "TIER %s: the CPU pool's batches: %.0f MB of whole blobs in %.1f ms, %.1f GB/s", tag,
                          (double) pl->multi_bytes / 1e6, ms, (double) pl->multi_bytes / 1e6 / (ms > 0 ? ms : 1e-9));
        for (const std::string& line : pl->worker_report())
            basalt::log::info(s_.area.c_str(), "TIER %s: the CPU pool's %s", tag, line.c_str());
    }
    if (staged_ + backs_ > 0)
        basalt::log::info(s_.area.c_str(), "TIER %s: %lld experts promoted through a pinned buffer, %lld back from the card "
                          "to a RAM place", tag, (long long) staged_, (long long) backs_);
    if (ahead_n_ > 0)
        basalt::log::info(s_.area.c_str(), "TIER %s: %lld experts read ahead: %lld used by a visit (%.0f%%), %lld taken back before "
                          "their reads started, %lld gave their places back unused", tag, (long long) ahead_n_, (long long) ahead_used_,
                          100.0 * (double) ahead_used_ / (double) ahead_n_, (long long) ahead_back_, (long long) ahead_lost_);
    if (claimed_now_ > 0)
        basalt::log::info(s_.area.c_str(), "TIER %s: %lld copies windows claimed for themselves", tag, (long long) claimed_now_);
    if (units_)
        basalt::log::info(s_.area.c_str(), "TIER %s: %lld RAM places turned by hidden unit beside the visits (%.0f ms of them waited for), "
                          "%lld waiting", tag, (long long) turned_, turn_ms_, (long long) turn_want_.size());
    if (shut_n_ > 0)
        basalt::log::info(s_.area.c_str(), "TIER %s: %lld RAM places given back to the system, %lld taken again", tag, (long long) shut_n_,
                          (long long) reopened_);
    if (reads_.is_open())
        basalt::log::info(s_.area.c_str(), "TIER %s: %lld experts read into the RAM tier (%s, depth %d, pieces of %u KiB): %.0f MB, "
                          "reading %.0f ms, %.2f GB/s while reading", tag, (long long) read_,
                          reads_.unbuffered() ? "unbuffered" : "through the file cache", reads_.depth(), reads_.piece() / 1024, (double) reads_.bytes_read() / 1e6, reads_.busy_ms(),
                          reads_.busy_ms() > 0 ? (double) reads_.bytes_read() / 1e6 / reads_.busy_ms() : 0.0);
    unsigned long long c[8] = {};
    if (route_counts_ != nullptr && basalt::core::device_copy(c, route_counts_, sizeof c, cudaMemcpyDeviceToHost) == cudaSuccess)
        for (const std::string& line : route_report(c, route_tail_skip_, route_prior_))
            basalt::log::info(s_.area.c_str(), "TIER %s: %s", tag, line.c_str());
    else
        cudaGetLastError();
}

}  // namespace basalt::core
