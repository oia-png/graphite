// src/core/route_tap.cpp - the route tap's writer and reader (include/basalt/core/route_tap.hpp).
#include "basalt/core/route_tap.hpp"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <memory>

namespace basalt::core {
namespace {

constexpr uint64_t kQueueCap = 1ull << 30;   // the writer's backlog before windows are dropped

std::mutex g_claim_mu;

bool same_shape(const TapHeader& a, const TapHeader& b) {
    return std::memcmp(a.magic, b.magic, sizeof a.magic) == 0 && a.version == b.version && a.visits == b.visits &&
           a.n_in == b.n_in && a.n_expert == b.n_expert && a.top_k == b.top_k && a.gate == b.gate &&
           a.router_rows == b.router_rows && a.has_bias == b.has_bias;
}

}  // namespace

RouteTap* RouteTap::claim() {
    static std::unique_ptr<RouteTap> tap(new RouteTap());
    std::lock_guard<std::mutex> g(g_claim_mu);
    if (tap->claimed_) return nullptr;
    tap->claimed_ = true;
    return tap.get();
}

void RouteTap::release() {
    close();
    std::lock_guard<std::mutex> g(g_claim_mu);
    claimed_ = false;
}

bool RouteTap::open(const Spec& s, const uint16_t* routers, const float* bias, std::string& err) {
    if (is_open()) { err = "route tap: already open"; return false; }
    if (s.visits <= 0 || s.n_in <= 0 || s.n_expert <= 0 || s.top_k <= 0 || s.top_k > s.n_expert || s.visits > 4096 ||
        (int) s.blob_bytes.size() != s.visits || routers == nullptr || (s.has_bias && bias == nullptr)) {
        err = "route tap: the model's shape is not one the tap takes";
        return false;
    }
    s_ = s;
    std::memset(&h_, 0, sizeof h_);
    std::memcpy(h_.magic, kTapMagic, sizeof h_.magic);
    h_.version = 1;
    h_.visits = (uint32_t) s.visits;
    h_.n_in = (uint32_t) s.n_in;
    h_.n_expert = (uint32_t) s.n_expert;
    h_.top_k = (uint32_t) s.top_k;
    h_.gate = (uint32_t) s.gate;
    h_.router_rows = (uint32_t) (s.gate == RouteGate::SigmoidPair ? 2 * s.n_expert : s.n_expert);
    h_.has_bias = s.has_bias ? 1u : 0u;
    h_.renorm = s.renorm ? 1u : 0u;
    std::snprintf(h_.model, sizeof h_.model, "%s", s.model.c_str());
    rec_ = tap_record_bytes(h_);

    std::error_code ec;
    std::filesystem::create_directories(s.dir, ec);
    const std::filesystem::path dir(s.dir);
    const std::string rpath = (dir / "routers.bin").string();
    if (std::FILE* f = std::fopen(rpath.c_str(), "rb")) {   // a tap of an earlier start: the same model or nothing
        TapHeader have{};
        const bool read = std::fread(&have, sizeof have, 1, f) == 1;
        std::fclose(f);
        if (!read || !same_shape(have, h_)) {
            err = "route tap: " + rpath + " holds another model's tap (a new folder for this one)";
            return false;
        }
    } else {
        std::FILE* w = std::fopen(rpath.c_str(), "wb");
        if (w == nullptr) { err = "route tap: cannot write " + rpath; return false; }
        const uint64_t n_router = (uint64_t) h_.router_rows * h_.n_in;
        bool ok = std::fwrite(&h_, sizeof h_, 1, w) == 1 &&
                  std::fwrite(s.blob_bytes.data(), sizeof(uint64_t), s.blob_bytes.size(), w) == s.blob_bytes.size() &&
                  std::fwrite(routers, sizeof(uint16_t), (size_t) (n_router * h_.visits), w) == (size_t) (n_router * h_.visits);
        if (ok && s.has_bias)
            ok = std::fwrite(bias, sizeof(float), (size_t) h_.visits * h_.n_expert, w) == (size_t) h_.visits * h_.n_expert;
        ok = std::fclose(w) == 0 && ok;
        if (!ok) { err = "route tap: cannot write " + rpath; return false; }
    }
    const std::string path = (dir / "rows.bin").string();
    rows_ = std::fopen(path.c_str(), "ab");
    if (rows_ == nullptr) { err = "route tap: cannot write " + path; return false; }
    run_ = (uint32_t) std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch()).count();
    windows_ = 0;
    has_pending_ = false;
    quit_ = false;
    q_bytes_ = written_ = dropped_ = 0;
    try {
        thread_ = std::thread([this] { writer(); });
    } catch (const std::exception& e) {
        std::fclose(rows_);
        rows_ = nullptr;
        err = std::string("route tap: cannot start its writer: ") + e.what();
        return false;
    }
    return true;
}

void RouteTap::window(int T, const int32_t* tokens, int64_t pos0, const float* x, const int32_t* ids, int stride,
                      const int32_t* res) {
    if (!is_open() || T <= 0 || T > stride || T > 255) return;
    if (has_pending_) {   // the last window saw no keep: its rows go out as not known
        has_pending_ = false;
        queue(std::move(pending_));
    }
    const int V = (int) h_.visits, N = (int) h_.n_in, K = (int) h_.top_k, E = (int) h_.n_expert, CB = (E + 7) / 8;
    Window w;
    w.T = T;
    w.number = windows_++;
    w.pos0 = pos0;
    w.tokens.assign(tokens, tokens + T);
    w.bytes.assign((size_t) T * rec_, 0);
    std::vector<uint8_t> card((size_t) V * CB, 0);
    if (res != nullptr)
        for (int v = 0; v < V; ++v)
            for (int e = 0; e < E; ++e)
                if (res[(size_t) v * E + e] >= 0) card[(size_t) v * CB + (e >> 3)] |= (uint8_t) (1u << (e & 7));
    for (int t = 0; t < T; ++t) {
        uint8_t* r = w.bytes.data() + (size_t) t * rec_;
        RowHead hd{};
        hd.flags = res != nullptr ? 1u : 0u;
        std::memcpy(r, &hd, sizeof hd);
        uint8_t* px = r + sizeof(RowHead);
        uint8_t* pi = px + (size_t) V * N * 4;
        uint8_t* pc = pi + (size_t) V * K * 4;
        for (int v = 0; v < V; ++v) {
            std::memcpy(px + (size_t) v * N * 4, x + ((size_t) v * stride + t) * N, (size_t) N * 4);
            std::memcpy(pi + (size_t) v * K * 4, ids + ((size_t) v * stride + t) * K, (size_t) K * 4);
        }
        std::memcpy(pc, card.data(), card.size());
    }
    pending_ = std::move(w);
    has_pending_ = true;
}

void RouteTap::keep(int n_keep) {
    if (!has_pending_) return;
    has_pending_ = false;
    pending_.kept = n_keep;
    queue(std::move(pending_));
}

void RouteTap::queue(Window&& w) {
    {
        std::lock_guard<std::mutex> g(mu_);
        if (q_bytes_ + w.bytes.size() > kQueueCap) {
            dropped_ += (uint64_t) w.T;
            return;
        }
        q_bytes_ += w.bytes.size();
        q_.push_back(std::move(w));
    }
    cv_.notify_one();
}

void RouteTap::writer() {
    for (;;) {
        Window w;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return quit_ || !q_.empty(); });
            if (q_.empty()) return;   // quit with nothing left
            w = std::move(q_.front());
            q_.pop_front();
        }
        for (int t = 0; t < w.T; ++t) {
            RowHead hd{};
            uint8_t* r = w.bytes.data() + (size_t) t * rec_;
            std::memcpy(&hd, r, sizeof hd);
            hd.magic = kRowMagic;
            hd.run = run_;
            hd.window = w.number;
            hd.token = w.tokens[(size_t) t];
            hd.pos = w.pos0 + t;
            hd.row = (uint16_t) t;
            hd.rows = (uint8_t) w.T;
            hd.kept = w.kept < 0 ? (uint8_t) 255 : (uint8_t) (t < w.kept ? 1 : 0);
            std::memcpy(r, &hd, sizeof hd);
        }
        const bool ok = std::fwrite(w.bytes.data(), 1, w.bytes.size(), rows_) == w.bytes.size();
        std::fflush(rows_);
        std::lock_guard<std::mutex> g(mu_);
        q_bytes_ -= w.bytes.size();
        if (ok) written_ += (uint64_t) w.T;
        else dropped_ += (uint64_t) w.T;
    }
}

uint64_t RouteTap::rows_written() const {
    std::lock_guard<std::mutex> g(mu_);
    return written_;
}

uint64_t RouteTap::rows_dropped() const {
    std::lock_guard<std::mutex> g(mu_);
    return dropped_;
}

void RouteTap::close() {
    if (!is_open()) return;
    if (has_pending_) {
        has_pending_ = false;
        queue(std::move(pending_));
    }
    {
        std::lock_guard<std::mutex> g(mu_);
        quit_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    std::fclose(rows_);
    rows_ = nullptr;
}

// ---- the reader

bool RouteTapReader::open(const std::string& dir, std::string& err) {
    const std::filesystem::path d(dir);
    const std::string rpath = (d / "routers.bin").string();
    std::FILE* f = std::fopen(rpath.c_str(), "rb");
    if (f == nullptr) { err = "cannot read " + rpath; return false; }
    bool ok = std::fread(&h_, sizeof h_, 1, f) == 1 && std::memcmp(h_.magic, kTapMagic, sizeof h_.magic) == 0 &&
              h_.version == 1 && h_.visits > 0 && h_.n_in > 0 && h_.n_expert > 0 && h_.top_k > 0 &&
              h_.top_k <= h_.n_expert && h_.router_rows >= h_.n_expert;
    if (ok) {
        blob_.resize(h_.visits);
        ok = std::fread(blob_.data(), sizeof(uint64_t), blob_.size(), f) == blob_.size();
    }
    if (ok) {
        const size_t n = (size_t) h_.visits * h_.router_rows * h_.n_in;
        std::vector<uint16_t> bf(n);
        ok = std::fread(bf.data(), sizeof(uint16_t), n, f) == n;
        w_.resize(n);
        for (size_t i = 0; i < n && ok; ++i) {
            const uint32_t u = (uint32_t) bf[i] << 16;
            std::memcpy(&w_[i], &u, 4);
        }
    }
    if (ok && h_.has_bias) {
        b_.resize((size_t) h_.visits * h_.n_expert);
        ok = std::fread(b_.data(), sizeof(float), b_.size(), f) == b_.size();
    }
    std::fclose(f);
    if (!ok) { err = rpath + " is not a route tap's routers file"; return false; }
    const std::string path = (d / "rows.bin").string();
    f_ = std::fopen(path.c_str(), "rb");
    if (f_ == nullptr) { err = "cannot read " + path; return false; }
    return true;
}

bool RouteTapReader::next(Row& r) {
    if (f_ == nullptr) return false;
    const size_t V = h_.visits, N = h_.n_in, K = h_.top_k, CB = (h_.n_expert + 7) / 8;
    if (std::fread(&r.h, sizeof r.h, 1, f_) != 1 || r.h.magic != kRowMagic) return false;
    r.x.resize(V * N);
    r.ids.resize(V * K);
    r.card.resize(V * CB);
    if (std::fread(r.x.data(), 4, r.x.size(), f_) != r.x.size() || std::fread(r.ids.data(), 4, r.ids.size(), f_) != r.ids.size() ||
        std::fread(r.card.data(), 1, r.card.size(), f_) != r.card.size())
        return false;
    ++records_;
    return true;
}

RouteTapReader::~RouteTapReader() {
    if (f_ != nullptr) std::fclose(f_);
}

}  // namespace basalt::core
