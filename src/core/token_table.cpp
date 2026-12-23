// src/core/token_table.cpp - see include/basalt/core/token_table.hpp.
#include "basalt/core/token_table.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::core {

void TokenTable::whole(const uint16_t* dev, const uint16_t* host, int64_t rows, int64_t width) {
    close();
    dev_ = dev;
    host_ = host;
    rows_ = rows;
    width_ = width;
}

bool TokenTable::on_demand(const std::string& path, uint64_t off, int64_t rows, int64_t width, int keep, std::string& err) {
    close();
    keep = (int) std::min<int64_t>(std::max(keep, 1), rows);
    void *p = nullptr, *d = nullptr, *a = nullptr, *m = nullptr;
    constexpr unsigned kMapped = cudaHostAllocMapped | cudaHostAllocPortable;
    if (cudaHostAlloc(&p, (size_t) keep * (size_t) width * 2, kMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess || cudaHostAlloc(&a, (size_t) rows * 4, kMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&m, a, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        if (p) cudaFreeHost(p);
        if (a) cudaFreeHost(a);
        err = "cannot pin the token table's rows";
        return false;
    }
    pin_ = static_cast<uint16_t*>(p);
    dev_ = static_cast<const uint16_t*>(d);
    at_ = static_cast<int32_t*>(a);
    map_ = static_cast<const int32_t*>(m);
    std::fill(at_, at_ + rows, -1);
    for (cudaEvent_t& e : ev_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            close();
            err = "cannot create the token table's events";
            return false;
        }
    path_ = path;
    off_ = off;
    rows_ = rows;
    width_ = width;
    owner_.assign((size_t) keep, -1);
    used_.assign((size_t) keep, 0);
    prev_.resize((size_t) keep);
    next_.resize((size_t) keep);
    for (int i = 0; i < keep; ++i) prev_[(size_t) i] = i - 1, next_[(size_t) i] = i + 1 < keep ? i + 1 : -1;
    first_ = 0;
    last_ = keep - 1;
    return true;
}

void TokenTable::close() {
    if (pin_) {
        if (call_ > 0) (void) cudaDeviceSynchronize();   // a window out may still read them
        cudaFreeHost(pin_);
        cudaFreeHost(at_);
    }
    for (cudaEvent_t& e : ev_) {
        if (e) cudaEventDestroy(e);
        e = nullptr;
    }
    std::fill(ev_call_, ev_call_ + kCalls, uint64_t{0});
    reads_.reset();
    cached_ = false;
    pin_ = nullptr;
    dev_ = host_ = nullptr;
    at_ = nullptr;
    map_ = nullptr;
    rows_ = width_ = 0;
    owner_.clear();
    used_.clear();
    prev_.clear();
    next_.clear();
    first_ = last_ = -1;
    call_ = noted_ = through_ = 0;
    stream_ = nullptr;
}

void TokenTable::unlink(int32_t p) {
    const int32_t a = prev_[(size_t) p], b = next_[(size_t) p];
    (a >= 0 ? next_[(size_t) a] : first_) = b;
    (b >= 0 ? prev_[(size_t) b] : last_) = a;
}

void TokenTable::to_front(int32_t p) {
    if (p == first_) return;
    unlink(p);
    prev_[(size_t) p] = -1;
    next_[(size_t) p] = first_;
    if (first_ >= 0) prev_[(size_t) first_] = p;
    first_ = p;
    if (last_ < 0) last_ = p;
}

bool TokenTable::note_last(std::string& err) {
    if (call_ == noted_) return true;
    const size_t i = (size_t) (call_ % kCalls);
    if (ev_call_[i] > through_ && !finish(ev_call_[i], err)) return false;   // its event is about to mean another call
    if (cudaEventRecord(ev_[i], stream_) != cudaSuccess) {
        err = std::string("the token table's event: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    ev_call_[i] = call_;
    noted_ = call_;
    return true;
}

bool TokenTable::finish(uint64_t call, std::string& err) {
    for (int i = 0; i < kCalls; ++i) {
        if (ev_call_[i] <= through_ || ev_call_[i] > call) continue;
        if (cudaEventSynchronize(ev_[i]) != cudaSuccess) {
            err = std::string("waiting for a window before the token table's rows: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    through_ = std::max(through_, call);
    return true;
}

bool TokenTable::open_reads(std::string& err) {
    if (reads_) return true;
    reads_.emplace();
    const uint32_t piece = (uint32_t) (((uint64_t) width_ * 2 + 2 * 4096 - 1) / 4096 * 4096);   // a row and its ends in one read
    // (through the file cache a read may block the thread that issues it: the stream's own thread does)
    if (!reads_->open(path_, -1, err, /*mapped_elsewhere=*/cached_, FileReads::kMaxDepth, piece, 0, /*driven=*/!cached_)) {
        reads_.reset();
        return false;
    }
    return true;
}

bool TokenTable::first_rows(std::string& err) {
    if (!open_reads(err)) return false;
    const int32_t n = places();
    reads_->start({{off_, (uint64_t) n * (uint64_t) width_ * 2, reinterpret_cast<uint8_t*>(pin_)}});
    if (std::string why; !reads_->wait(why)) {
        err = "cannot read the token table's first rows from the pack";
        return false;
    }
    for (int32_t i = 0; i < n; ++i) owner_[(size_t) i] = at_[(size_t) i] = i;
    return true;
}

bool TokenTable::place(const int32_t* tokens, int n, int32_t* out, cudaStream_t stream, std::string& err) {
    if (!partial()) {
        std::copy(tokens, tokens + n, out);
        return true;
    }
    if (call_ == 0 && !first_rows(err)) return false;
    if (!note_last(err)) return false;
    ++call_;
    blobs_.clear();
    const uint64_t bytes = (uint64_t) width_ * 2;
    bool ok = true;
    for (int i = 0; i < n && ok; ++i) {
        const int64_t t = tokens[i];
        if (t < 0 || t >= rows_) {
            err = "token " + std::to_string(t) + " is out of the token table";
            ok = false;
            break;
        }
        int32_t p = at_[(size_t) t];
        if (p < 0) {
            p = last_;   // the place named longest ago
            if (used_[(size_t) p] == call_) {
                err = "a window names more rows of the token table than are kept (" + std::to_string(places()) + ")";
                ok = false;
                break;
            }
            if (used_[(size_t) p] > through_ && !(ok = finish(used_[(size_t) p], err))) break;
            if (const int32_t o = owner_[(size_t) p]; o >= 0) at_[(size_t) o] = -1;
            owner_[(size_t) p] = (int32_t) t;
            at_[(size_t) t] = p;
            blobs_.push_back({off_ + (uint64_t) t * bytes, bytes, reinterpret_cast<uint8_t*>(pin_ + (size_t) p * (size_t) width_)});
        }
        used_[(size_t) p] = call_;
        to_front(p);
        out[i] = p;
    }
    stream_ = stream;
    if (ok && !blobs_.empty() && (ok = open_reads(err))) {
        reads_->start(blobs_);
        if (std::string why; !(ok = reads_->wait(why))) err = "cannot read the token table's rows from the pack";
    }
    if (!ok) {   // a place without its row's bytes holds none
        for (const FileReads::Blob& b : blobs_) {
            const size_t p = (size_t) (reinterpret_cast<uint16_t*>(b.dst) - pin_) / (size_t) width_;
            if (owner_[p] >= 0) at_[(size_t) owner_[p]] = -1;
            owner_[p] = -1;
        }
        return false;
    }
    named_ += n;
    read_ += (int64_t) blobs_.size();
    return true;
}

bool TokenTable::row(int64_t token, uint16_t* out, std::string& err) {
    if (token < 0 || token >= rows_) {
        err = "token " + std::to_string(token) + " is out of the token table";
        return false;
    }
    const size_t w = (size_t) width_;
    if (host_) {
        std::memcpy(out, host_ + (size_t) token * w, w * 2);
        return true;
    }
    if (!partial()) {
        if (cudaMemcpy(out, dev_ + (size_t) token * w, w * 2, cudaMemcpyDeviceToHost) == cudaSuccess) return true;
        err = std::string("reading a row of the token table: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (const int32_t p = at_[(size_t) token]; p >= 0) {
        std::memcpy(out, pin_ + (size_t) p * w, w * 2);
        return true;
    }
    if (!open_reads(err)) return false;
    blobs_.assign(1, {off_ + (uint64_t) token * w * 2, w * 2, reinterpret_cast<uint8_t*>(out)});
    reads_->start(blobs_);
    if (std::string why; !reads_->wait(why)) {
        err = "cannot read a row of the token table from the pack";
        return false;
    }
    return true;
}

}  // namespace basalt::core
