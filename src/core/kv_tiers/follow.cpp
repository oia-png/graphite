// src/core/kv_tiers/follow.cpp - see follow.hpp.
#include "follow.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <exception>
#include <system_error>

namespace basalt::core::kv_tiers {
namespace {

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

template <class T>
bool pinned(T*& p, int64_t n) {
    return cudaHostAlloc((void**) &p, (size_t) std::max<int64_t>(n, 1) * sizeof(T), cudaHostAllocDefault) == cudaSuccess;
}
template <class T>
bool on_card(T*& p, int64_t n) {
    return cudaMalloc((void**) &p, (size_t) std::max<int64_t>(n, 1) * sizeof(T)) == cudaSuccess;
}

}  // namespace

Follow::Follow(const FollowSpec& spec, FollowScore score, int64_t page, int64_t most)
    : spec_(spec), score_(std::move(score)), page_(std::max<int64_t>(page, 1)), most_(std::max<int64_t>(most, 1)),
      slow_ms_(basalt::core::exp_flag("kv_follow_slow", 0)) {}

Follow::~Follow() { close(); }

Follow::Layer* Follow::at(int id) const {
    return id >= 0 && (size_t) id < layers_.size() ? layers_[(size_t) id].get() : nullptr;
}

AnswerRows Follow::rows(int id) const {
    const Layer* L = at(id);
    return L != nullptr ? AnswerRows{L->q, L->pos, (int) FollowRule::kKept} : AnswerRows{};
}

bool Follow::start(std::string& err) {
    if (worker_.joinable()) return true;
    if (cudaGetDevice(&device_) != cudaSuccess ||
        cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess ||
        !on_card(d_q_, FollowRule::kRows * spec_.row_dim) || !on_card(d_pairs_, 4 * most_)) {
        (void) cudaGetLastError();
        err = "K/V archive: no room for the magnifier following the answer";
        return false;
    }
    quit_ = false;
    const int readers = std::clamp((int) basalt::core::exp_flag("kv_follow_readers", 15), 0, 64);
    bool started = reads_.start(readers);
    if (started) try {
        worker_ = std::thread([this] { work(); });
    } catch (const std::system_error&) {
        started = false;
    }
    if (!started) err = "K/V archive: the threads of the magnifier following the answer cannot be started";
    return started;
}

bool Follow::add_layer(int id, int64_t blocks, uint64_t record_bytes, std::string& err) {
    if (id < 0) return false;
    if (!start(err)) {
        close();
        return false;
    }
    if ((size_t) id >= layers_.size()) layers_.resize((size_t) id + 1);
    auto L = std::make_unique<Layer>();
    L->id = id;
    L->blocks = blocks;
    L->record_bytes = record_bytes;
    Result& r = L->result;
    const bool ok = on_card(L->q, FollowRule::kKept * spec_.row_dim) && on_card(L->pos, FollowRule::kKept) &&
                    cudaMemset(L->pos, 0xff, (size_t) FollowRule::kKept * sizeof(int32_t)) == cudaSuccess &&
                    pinned(L->h_ids, FollowRule::kRows * spec_.cap) &&
                    pinned(L->h_best, FollowRule::kRows * spec_.best_cells) && pinned(L->h_width, FollowRule::kRows) &&
                    pinned(L->h_n_kv, FollowRule::kRows) && pinned(r.records, (int64_t) record_bytes) &&
                    pinned(r.slots, most_) && pinned(r.pairs, 4 * most_) &&
                    cudaEventCreateWithFlags(&L->scored, cudaEventDisableTiming | cudaEventBlockingSync) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        free_layer(*L);
        err = "K/V archive: no room for the rows and records of the magnifier following the answer";
        return false;
    }
    chooser_.init(blocks);
    layers_[(size_t) id] = std::move(L);
    return true;
}

void Follow::free_layer(Layer& L) {
    basalt::platform::close_fd(L.fd);
    L.fd = -1;
    cudaFree(L.q);
    cudaFree(L.pos);
    for (void* p : {(void*) L.h_ids, (void*) L.h_best, (void*) L.h_width, (void*) L.h_n_kv, (void*) L.result.records,
                    (void*) L.result.slots, (void*) L.result.pairs})
        if (p != nullptr) cudaFreeHost(p);
    if (L.scored != nullptr) cudaEventDestroy(L.scored);
}

void Follow::remove_layer(int id) {
    if (at(id) == nullptr) return;
    drop();
    free_layer(*at(id));
    layers_[(size_t) id].reset();
    if (std::all_of(layers_.begin(), layers_.end(), [](const auto& L) { return L == nullptr; })) close();
}

void Follow::forget_files() {
    for (auto& L : layers_)
        if (L) {
            basalt::platform::close_fd(L->fd);
            L->fd = -1;
        }
}

void Follow::close() {
    drop();
    {
        std::lock_guard<std::mutex> lock(mu_);
        quit_ = true;
    }
    wake_.notify_all();
    if (worker_.joinable()) worker_.join();
    reads_.stop();
    for (auto& L : layers_)
        if (L) free_layer(*L);
    layers_.clear();
    cudaFree(d_q_);
    cudaFree(d_pairs_);
    d_q_ = nullptr;
    d_pairs_ = nullptr;
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
    stream_ = nullptr;
}

bool Follow::ask(const std::vector<Source>& layers, int64_t at_pos, int64_t rows, int64_t zone, int64_t archived,
                 int64_t keep, const std::function<bool(void*, std::string&)>& settle, std::string& err) {
    t_ask_ = std::chrono::steady_clock::now();
    asked_.clear();
    results_.clear();
    reads_.clear();
    error_.clear();
    spent_ = {};
    at_ = at_pos;
    rows_ = rows;
    zone_ = zone;
    archived_ = archived;
    keep_ = keep;
    bool ok = !settle || settle(stream_, err);
    const int64_t dim = spec_.row_dim, first = at_pos - rows, from = first % FollowRule::kKept;
    const int64_t run = std::min(rows, FollowRule::kKept - from);   // the rows in the ring: up to its end, then from its start
    for (size_t i = 0; ok && i < layers.size(); ++i) {
        Layer* L = at(layers[i].id);
        if (L == nullptr) continue;
        L->src = layers[i];
        ok = cudaMemcpyAsync(d_q_, L->q + from * dim, (size_t) (run * dim) * sizeof(float), cudaMemcpyDeviceToDevice,
                             stream_) == cudaSuccess &&
             (run == rows || cudaMemcpyAsync(d_q_ + run * dim, L->q, (size_t) ((rows - run) * dim) * sizeof(float),
                                             cudaMemcpyDeviceToDevice, stream_) == cudaSuccess);
        if (!ok) break;
        FollowAsk a;
        a.layer = L->id;
        a.index = (int) asked_.size();
        a.keys = L->src.keys;
        a.key_dim = L->src.key_dim;
        a.q = d_q_;
        a.first = first;
        a.rows = rows;
        a.archived = archived;
        a.ids = L->h_ids;
        a.best = L->h_best;
        a.width = L->h_width;
        a.n_kv = L->h_n_kv;
        a.stream = stream_;
        L->best_cells = score_(a, err);
        ok = L->best_cells >= 0 && cudaEventRecord(L->scored, stream_) == cudaSuccess;
        asked_.push_back(L);
        results_.push_back(&L->result);
    }
    const cudaError_t e = cudaGetLastError();
    if (!ok || e != cudaSuccess) {
        if (err.empty()) err = std::string("magnifier: scoring the answer's rows failed: ") + cudaGetErrorString(e);
        (void) cudaStreamSynchronize(stream_);   // nothing writes into the buffers after this
        return false;
    }
    if (asked_.empty()) return true;
    (void) cudaStreamQuery(stream_);   // (sends the work to the card at once)
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = false;
        state_ = State::kAsked;
    }
    wake_.notify_all();
    return true;
}

void Follow::work() {
    (void) cudaSetDevice(device_);
    std::unique_lock<std::mutex> lock(mu_);
    for (;;) {
        wake_.wait(lock, [this] { return quit_ || state_ == State::kAsked; });
        if (state_ != State::kAsked) return;
        lock.unlock();
        std::string why;
        bool threw = false;
        try {
            (void) choose_all(why);
            reads_.finish();
            mark_lost();
        } catch (const std::exception& e) {
            why = std::string("magnifier: the choice failed: ") + e.what();
            reads_.cancel();
            chooser_.reset();
            threw = true;
        }
        spent_.ready = ms_since(t_ask_);
        lock.lock();
        error_ = std::move(why);
        threw_ = threw;
        state_ = State::kReady;
        ready_.notify_all();
    }
}

bool Follow::choose_all(std::string& err) {
    for (size_t i = 0; i < asked_.size(); ++i) {
        Layer& L = *asked_[i];
        if (slow_ms_ > 0) {
            dice_ = dice_ * 1664525u + 1013904223u;
            std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(slow_ms_ * (double) (dice_ >> 8) / (double) (1u << 24)));
        }
        if (stop_) return true;
        if (const cudaError_t e = cudaEventSynchronize(L.scored); e != cudaSuccess) {
            err = std::string("magnifier: scoring the answer's rows failed: ") + cudaGetErrorString(e);
            return false;
        }
        spent_.scored = ms_since(t_ask_);
        if (stop_) return true;
        const auto t0 = std::chrono::steady_clock::now();
        Result& r = L.result;
        r.rec = L.src.rec;
        ChoiceIn c;
        c.ids = L.h_ids;
        c.rows = rows_;
        c.stride = spec_.cap;
        c.width = L.h_width;
        c.n_kv = L.h_n_kv;
        c.best = L.best_cells > 0 ? L.h_best : nullptr;
        c.best_cells = L.best_cells;
        c.page = page_;
        c.zone = zone_;
        c.archived = std::min(archived_, L.blocks);
        c.keep = keep_;
        c.fresh = std::min<int64_t>(most_, r.rec > 0 ? (int64_t) (L.record_bytes / r.rec) : 0);
        c.ring = L.src.ring;
        chooser_.choose(*L.src.heat, c, r.choice);
        // its records, neighbours in one piece: the readers begin while the later layers are still being scored
        const std::vector<int32_t>& in = r.choice.in;
        r.lost.assign(in.size(), 0);
        pieces_.clear();
        if (!in.empty() && L.fd < 0) L.fd = basalt::platform::open_fd_utf8(L.src.path);
        for (size_t a = 0; a < in.size();) {
            size_t b = a + 1;
            while (b < in.size() && in[b] == in[b - 1] + 1 && (int64_t) (b - a) < RecordReads::kRun) ++b;
            RecordReads::Piece p;
            p.fd = L.fd;
            p.off = (uint64_t) ((int64_t) in[a] - L.src.first_block) * r.rec;
            p.dst = r.records + a * r.rec;
            p.bytes = (uint32_t) ((b - a) * r.rec);
            p.layer = (int32_t) i;
            p.first = (int32_t) a;
            p.n = (int32_t) (b - a);
            pieces_.push_back(p);
            a = b;
        }
        spent_.choosing += ms_since(t0);
        reads_.add(pieces_.data(), pieces_.size());
        layers_done_.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

void Follow::mark_lost() {
    for (const RecordReads::Piece& p : reads_.failed()) {
        std::vector<uint8_t>& lost = asked_[(size_t) p.layer]->result.lost;
        std::fill_n(lost.begin() + p.first, p.n, uint8_t{1});
    }
}

bool Follow::wait(double& late_ms, std::string& err) {
    late_ms = 0;
    if (state_ == State::kIdle) return true;
    const auto t0 = std::chrono::steady_clock::now();
    bool ok;
    {
        std::unique_lock<std::mutex> lock(mu_);
        const auto is_ready = [this] { return state_ == State::kReady; };
        if (!is_ready()) {
            basalt::core::progress_at("the magnifier's pages");
            // a drive that is slow beats as long as pieces arrive; one that hangs is the watchdog's
            for (uint64_t seen = moved(); !ready_.wait_for(lock, std::chrono::milliseconds(250), is_ready);)
                if (const uint64_t now = moved(); now != seen) {
                    basalt::core::progress_beat();
                    seen = now;
                }
            late_ms = ms_since(t0);
        }
        ok = error_.empty();
        if (!ok) err = error_;
    }
    if (ok) return true;
    drop();
    if (!threw_) return false;
    basalt::log::warn("basalt", "%s: this one is left out", err.c_str());   // the host's: the card and the ring are as they were
    err.clear();
    return true;
}

void Follow::done() { state_ = State::kIdle; }

void Follow::drop() {
    if (state_ == State::kIdle) return;
    stop_ = true;
    reads_.cancel();
    {
        std::unique_lock<std::mutex> lock(mu_);
        const auto is_ready = [this] { return state_ == State::kReady; };
        for (uint64_t seen = moved(); !ready_.wait_for(lock, std::chrono::milliseconds(250), is_ready);)
            if (const uint64_t now = moved(); now != seen) {
                basalt::core::progress_beat();
                seen = now;
            }
    }
    (void) cudaStreamSynchronize(stream_);   // the later layers' scores still go to the host's buffers
    state_ = State::kIdle;
}

}  // namespace basalt::core::kv_tiers
