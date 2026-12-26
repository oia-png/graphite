// src/models/mistral5/session_state.cpp - a Mistral 5 session's memory from the model's KV pool (continuous.md): its cells
// (every cache's of a position side by side in one range) backed as the conversation grows, its state (one fixed region)
// with its first position; and the conversation's running state and cells for checkpoints and swap preemption.
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstdio>
#include <mutex>

namespace basalt::models::mistral5 {

namespace {
// A conversation image of this model's cells is their ranges' bytes as they lie: the one range, or the rows' and the keys'.
int cell_format(size_t ranges, size_t i) { return 0x4d35 + (int) (ranges > 1 ? 1 + i : 0); }
}

bool Session::ensure(int64_t positions, bool& refused, std::string& err) {
    refused = false;
    if (positions <= backed_) return true;
    if (positions > m_.context()) {
        err = "position " + std::to_string(positions - 1) + " is past the context of " + std::to_string(m_.context());
        return false;
    }
    core::SharedKvPool& pool = m_.kv_pool();
    {
        const std::lock_guard<std::mutex> lk(pool.mu);
        const uint64_t need = pk_.growth(positions);
        if (need > pool.pool.free()) {
            refused = true;
            err = "the KV pool has no room for " + std::to_string(positions) + " positions in this slot (" +
                  std::to_string(pool.pool.free() >> 20) + " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
            return false;
        }
    }
    // the card short of room: the tier's grown slots close, then it lends part of its copies, then all of them; what the
    // cells leave it takes back (a prompt's lend stays until the prompt ends)
    core::ExpertTier* const tier = m_.tier();
    if (const uint64_t ram = pk_.host_growth(positions); ram > 0) {   // rows leave the window: the experts' places make room
        (void) m_.experts()->follow_ram(ram);
        platform::RamRoom room = platform::ram_room(ram);
        if (positions - backed_ < PromptPath::kHomeChunk) room.floor = platform::ram_hard_floor(room.floor);   // an answer goes on while the guard lets it
        if (!room.has(ram)) {
            refused = true;
            err = "the RAM has no room for the attention rows of " + std::to_string(positions) + " positions before --kv-window (" +
                  std::to_string(room.avail >> 20) + " MiB available, " + std::to_string(room.floor >> 20) + " MiB stay free, " +
                  std::to_string(ram >> 20) + " MiB needed)";
            return false;
        }
    }
    bool lent = false;
    for (int attempt = 0;; ++attempt) {
        bool short_pool = false;
        std::string e;
        const uint64_t prompt_room = m_.prompt_room();   // read again each attempt: ending the prompt frees its buffers
        if (pk_.back(positions, pool, stream_, short_pool, e, tier->free_floor() + prompt_room)) break;
        bool pool_short = false;
        {
            const std::lock_guard<std::mutex> lk(pool.mu);
            pool_short = pk_.growth(positions) > pool.pool.free();
        }
        const bool ram_short = pk_.host_short() && pk_.usable();
        if (pool_short || ram_short || !pk_.usable()) {   // the pool or page-locked RAM is short (refused), or a map failed for another reason than room
            if (lent && pk_.usable() && !take_back(err)) return false;
            refused = pool_short || ram_short;
            err = "the caches cannot grow to " + std::to_string(positions) + " positions: " + e;
            return false;
        }
        if (tier->frozen() || attempt == 3) {
            if (lent && !take_back(err)) return false;
            refused = true;
            size_t fr = 0, tot = 0;
            if (core::gpu_mem_info(&fr, &tot) != cudaSuccess) (void) cudaGetLastError();
            err = "the caches cannot grow to " + std::to_string(positions) + " positions (" + std::to_string(pk_.growth(positions) >> 20) +
                  " MiB, " + std::to_string(fr >> 20) + " MiB free): " + e +
                  "; a smaller --max-context leaves more for the expert tier";
            return false;
        }
        if (!prompt_end(err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
        if (attempt == 0) {
            tier->shrink();
        } else if (attempt == 1 && tier->partial_lend() && tier->lend(pk_.growth(positions) + prompt_room)) {
            lent = true;
        } else {
            std::string r;
            if (lent && !tier->reclaim(r)) basalt::log::warn("basalt mistral5", "the expert tier: %s", r.c_str());
            tier->lend_all();
            lent = true;
            attempt = 2;
        }
        tier->settle();   // the slots given up are unmapped once their experts' copies landed
        if (!m_.experts()->prompt_begin(stream_, err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
    }
    backed_ = positions;
    return !lent || take_back(err);
}

model::Result Session::read_room(int64_t positions, int64_t rows) {
    std::string err;
    bool leave = keys_leave(positions, rows);
    if (leave && !keys_out(err)) return {model::Status::Error, "mistral5: " + err};
    if (!leave && !keys_aside_ && pk_.aside_bytes() > 0 && !(prompt_end(err) && keys_in(err) && take_back(err)))   // some had no room to return to
        return {model::Status::Error, "mistral5: " + err};
    model::Result r = ensured(positions);   // (may end an open path, which brings the keys back)
    if (!r.ok() && keys_aside_ && prompt_end(err)) {   // no RAM for them: the card may have the room
        leave = false;
        r = ensured(positions);
    }
    if (!r.ok()) return prompt_end(err) ? r : model::Result{model::Status::Error, "mistral5: " + err};
    if (leave && !keys_out(err)) return {model::Status::Error, "mistral5: " + err};
    if (keys_aside_) prompt_->on_room([this](std::string& e) { return keys_in(e); }, (uint64_t) kIdxRowBytes * (uint64_t) m_.context());
    return r;
}

bool Session::keys_out(std::string& err) {
    if (keys_aside_) return true;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the session stream failed";
        return false;
    }
    const uint64_t keys = key_bytes(g_, m_.kv_fmt(), m_.mtp() != nullptr) * (uint64_t) backed_;
    (void) m_.experts()->follow_ram(keys);
    if (!platform::ram_room(keys).has(keys)) return true;   // they stay on the card: a slower read
    keys_aside_ = true;
    if (std::string why; !pk_.set_aside(true, m_.kv_pool(), why)) {   // what stayed is read where it is
        basalt::log::warn("basalt mistral5", "a prompt's indexer keys did not all leave the card: %s", why.c_str());
        return pk_.usable() || (err = why, false);
    }
    return true;
}

bool Session::keys_in(std::string& err) {
    keys_aside_ = false;
    core::ExpertTier* const tier = m_.tier();
    const uint64_t need = pk_.aside_bytes();
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) (void) cudaGetLastError();
    if (free_b < tier->free_floor() + need) {
        (void) tier->lend(need);
        tier->settle();
    }
    if (std::string why; !pk_.set_aside(false, m_.kv_pool(), why, tier->free_floor())) {
        basalt::log::warn("basalt mistral5", "%llu MiB of indexer keys stay in RAM, answers are slower: %s",
                          (unsigned long long) (pk_.aside_bytes() >> 20), why.c_str());
        return pk_.usable() || (err = why, false);
    }
    return true;
}

// The tier's copies back where the card has room for them (they refill), its tables rebuilt.
bool Session::take_back(std::string& err) {
    core::ExpertTier* const tier = m_.tier();
    std::string r;
    if (!tier->reclaim(r, true))
        basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", r.c_str());
    return m_.experts()->prompt_begin(stream_, err) && cudaStreamSynchronize(stream_) == cudaSuccess;
}

model::Result Session::ensured(int64_t positions) {
    bool refused = false;
    std::string err;
    if (ensure(positions, refused, err)) return {};
    return {refused ? model::Status::Refused : model::Status::Error, "mistral5: " + err};
}

model::Result Session::kv_back(int64_t positions) { return ensured(positions); }

void Session::kv_trim(int64_t positions) {
    positions = std::max<int64_t>(positions, 0);
    if (positions >= backed_) return;
    cudaStreamSynchronize(stream_);
    pk_.trim(positions, m_.kv_pool());
    backed_ = positions;
    if (positions == 0) {   // the conversation left the card: the next starts at 0 or is restored
        stale_ = false;
        view_from(0);
    }
}

std::string Session::kv_pool_line() const {
    char line[200];
    const core::KvPool& p = m_.kv_pool().pool;
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %.0f MiB", (double) p.free() / 1048576.0,
                  (double) p.budget() / 1048576.0, (double) pk_.backing() / 1048576.0);
    const uint64_t ram = pk_.host_bytes();
    return ram == 0 ? std::string(line) : std::string(line) + " and " + std::to_string(ram >> 20) + " MiB of RAM";
}

// The running state: the DeltaProduct layers' kept states and convolution histories, and the MTP block's last final state.
// It is the state at the conversation's settled position: a save first moves the kept state on by the last window's
// kept rows.
size_t Session::running_bytes() const {
    const size_t conv = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
    return gs_floats_ * 4 + conv + (m_.mtp() ? (size_t) g_.n_embd * 4 : 0);
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (pos < 0) return {model::Status::Error, "mistral5: a negative checkpoint position"};
    std::string err;
    if (save) {
        if (stale_ || backed_ == 0 || from_ > 0) return {model::Status::Error, "mistral5: the conversation has no state to save"};
        if (!prompt_end(err) || !settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    } else if (model::Result r = ensured(std::max<int64_t>(backed_, std::max<int64_t>(pos, 1))); !r.ok()) {
        return r;
    }
    st.regions.push_back({gs_, gs_floats_ * 4});
    st.regions.push_back({gconv_, (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4});
    if (m_.mtp()) st.regions.push_back({h_last_, (size_t) g_.n_embd * 4});
    st.stream = stream_;
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    if (pos < 0) return {model::Status::Error, "mistral5: a negative restored position"};
    view_from(0);
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    win_pos_ = pos;
    win_rows_ = 0;
    mtp_next_ = m_.mtp() && pos > 0 ? pos - 1 : 0;
    head_rows_ = 0;
    stale_ = false;
    return {};
}

// A conversation that begins at `pos` in this one's caches: no row carries its position, so the moved view and an empty
// running state give the bits of a new session.
model::Result Session::fresh_from(int64_t pos) {
    if (pos < 0) {
        if (from_ > 0) stale_ = true;   // until the conversation's running state is back
        view_from(0);
        return {};
    }
    if (pos == 0 || from_ > 0) return {model::Status::Error, "mistral5: no conversation to read beside"};
    if (stale_) return stale();
    std::string err;
    if (!prompt_end(err) || !settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    view_from(pos);
    clear_states();
    head_rows_ = 0;
    return check(err) ? model::Result{} : model::Result{model::Status::Error, "mistral5: " + err};
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > backed_ || from_ > 0) return {model::Status::Error, "mistral5: positions that were never run"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    kv.clear();
    for (size_t i = 0; i < cells_.size(); ++i) {
        const Cells& c = cells_[i];
        core::ConversationKv k;
        k.format = cell_format(cells_.size(), i);
        k.page_size = 1;
        k.cells = positions;
        k.head_dim = c.stride;
        k.k.resize_for_overwrite((size_t) positions * (size_t) c.stride);
        if (!k.k.visit(0, k.k.size(), [&](uint8_t* p, size_t n, size_t at) { return pk_.copy(c.base, p, at, n, true); }))
            return {model::Status::Error, "mistral5: reading the cells back failed"};
        kv.push_back(std::move(k));
    }
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    bool same = kv.size() == cells_.size();
    for (size_t i = 0; same && i < cells_.size(); ++i)
        same = kv[i].format == cell_format(cells_.size(), i) && kv[i].cells == positions && kv[i].head_dim == cells_[i].stride &&
               kv[i].k.size() >= (size_t) positions * (size_t) cells_[i].stride;
    if (!same) return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) return r;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    for (size_t i = 0; i < cells_.size(); ++i)
        if (!kv[i].k.visit(0, (size_t) positions * (size_t) cells_[i].stride, [&](const uint8_t* p, size_t n, size_t at) {
                return pk_.copy(cells_[i].base, const_cast<uint8_t*>(p), at, n, false);
            }))
            return {model::Status::Error, "mistral5: writing the cells back failed"};
    return {};
}

}  // namespace basalt::models::mistral5
