// src/core/file_reads.cpp - expert blobs read from the pack into RAM places, off the caller's thread.
#include "basalt/core/file_reads.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace basalt::core {
namespace {

constexpr int kReaders = 8;              // threads issuing the reads
constexpr int kDrivenReaders = platform::DirectFile::kWorkersOnlyIssue ? 1 : kReaders;   // (a driven stream's callers issue them)
constexpr uint64_t kAlign = platform::DirectFile::alignment();
constexpr std::chrono::seconds kStuck{20};   // reads out that long without one landing: broken down
constexpr std::chrono::seconds kLong{2};     // nothing landed that long for one who waits: told of, the first kLongTold times
constexpr int kLongTold = 8;

}  // namespace

FileReads::~FileReads() {
    if (thread_.joinable()) {
        {
            std::lock_guard<std::mutex> g(mu_);
            quit_ = true;   // the reads out finish, the queued ones are left
        }
        cv_.notify_all();
        if (direct_.is_open()) direct_.wake();
        thread_.join();
    }
    direct_.close();
    if (own_fd_) platform::close_fd(fd_);
    platform::free_aligned(stage_);
}

void FileReads::reopen() {
    std::lock_guard<std::mutex> g(mu_);
    if (!is_open() || !jobs_.empty()) return;
    if (own_fd_) platform::close_fd(fd_);
    fd_ = -1;
    own_fd_ = true;
    direct_.close();
    std::string why;
    if (!direct_.open(path_, why, driven_ ? kDrivenReaders : kReaders, cached_))
        basalt::log::warn("basalt", "the pack is read through the file cache: %s", why.c_str());
}

bool FileReads::open(const std::string& path, int fd, std::string& err, bool mapped_elsewhere, int depth, uint32_t piece,
                     uint32_t later, bool driven) {
    path_ = path;
    fd_ = fd;
    cached_ = mapped_elsewhere;
    piece_ = piece > 0 ? std::max<uint32_t>(std::min(piece, kMaxPiece) / (uint32_t) kAlign, 1) * (uint32_t) kAlign : kPiece;
    // pieces in flight: dst-aligned pieces hold no staging buffer to wait behind
    depth_ = std::min({depth > 0 ? depth : kMaxDepth, kMaxDepth, (int) (kMaxFlight / piece_)});
    later_cap_ = std::max((int) ((later > 0 ? later : kLaterBytes) / piece_), 1);
    stage_bytes_ = (size_t) piece_ + kAlign;
    std::string why;
    if (direct_.open(path, why, driven ? kDrivenReaders : kReaders, mapped_elsewhere)) {
        stage_ = (uint8_t*) platform::alloc_aligned(stage_bytes_ * (size_t) depth_, kAlign);
        if (stage_ == nullptr) {
            err = "cannot allocate the file read buffers";
            return false;
        }
    } else {
        basalt::log::warn("basalt", "the pack is read through the file cache: %s", why.c_str());
    }
    driven_ = driven && direct_.is_open();
    if (driven_) return true;
    try {
        thread_ = std::thread([this] { run(); });
    } catch (const std::exception& e) {
        err = std::string("cannot start the file read thread: ") + e.what();
        return false;
    }
    return true;
}

uint64_t FileReads::submit(const Blob& blob, bool urgent) {
    uint64_t t = 0;
    {
        std::lock_guard<std::mutex> g(mu_);
        t = next_ticket_++;
        if (blob.bytes == 0) return t;   // nothing to read: landed
        Job j;
        j.b = blob;
        j.cursor = direct_.is_open() ? blob.off / kAlign * kAlign : blob.off;
        j.urgent = urgent;
        jobs_.emplace(t, j);
        lane_[urgent ? 0 : 1].push_back(t);
    }
    if (driven_) return t;
    cv_.notify_all();
    if (direct_.is_open()) direct_.wake();   // a reader waiting on its reads issues the new pieces now
    return t;
}

void FileReads::hurry(uint64_t ticket) {
    {
        std::lock_guard<std::mutex> g(mu_);
        const auto it = jobs_.find(ticket);
        if (it == jobs_.end() || it->second.urgent) return;
        it->second.urgent = true;   // its entry in the later lane is passed over from now on
        if (it->second.cursor < it->second.b.off + it->second.b.bytes) lane_[0].push_back(ticket);
    }
    if (driven_) return;
    cv_.notify_all();
    if (direct_.is_open()) direct_.wake();
}

bool FileReads::drop(uint64_t ticket) {
    std::lock_guard<std::mutex> g(mu_);
    const auto it = jobs_.find(ticket);
    if (it == jobs_.end() || it->second.started) return false;
    jobs_.erase(it);   // (its lane entry is passed over)
    return true;
}

FileReads::State FileReads::state(uint64_t ticket) const {
    std::lock_guard<std::mutex> g(mu_);
    if (ticket >= next_ticket_ || jobs_.count(ticket) != 0) return State::reading;
    return failed_.count(ticket) != 0 ? State::failed : State::landed;
}

template <class In>
void FileReads::await(Lock& lk, const In& in) {
    if (in()) return;
    if (!driven_) {
        landed_cv_.wait(lk, in);
        return;
    }
    clock::time_point at = clock::now(), last = at, moved = moved_;   // the last look at the reads; the last landing seen
    clock::duration still{0}, call{0};                                // the longest time without a landing, and between two looks
    for (;;) {
        turn(lk);
        const bool there = in();
        const clock::time_point now = clock::now();
        still = std::max(still, now - last);
        call = std::max(call, now - at);
        if (moved_ != moved) {   // (by this caller's turn or another's)
            moved = moved_;
            last = now;
        }
        at = now;
        if (there) break;
        lk.unlock();
        for (int i = 0; i < 16; ++i) platform::cpu_relax();
        lk.lock();
    }
    if (still >= kLong) held_up(still, call);
}

// The text stands still meanwhile, which looks like a fault of the engine.
void FileReads::held_up(clock::duration still, clock::duration call) {
    if (long_waits_++ >= kLongTold) return;
    basalt::log::warn("basalt", "no read of %s landed for %.1f s: the drive or another program held it up (%.1f s of it in one call)",
                      path_.c_str(), std::chrono::duration<double>(still).count(), std::chrono::duration<double>(call).count());
}

bool FileReads::wait_for(uint64_t ticket, std::string& err) {
    Lock lk(mu_);
    await(lk, [&] { return jobs_.find(ticket) == jobs_.end(); });
    if (failed_.erase(ticket) == 0) return true;
    err = "cannot read an expert from the pack";
    return false;
}

int FileReads::wait_some(const uint64_t* tickets, int n, uint8_t* landed, bool all, std::string& err) {
    Lock lk(mu_);
    await(lk, [&] {
        int in = 0, out = 0;
        for (int i = 0; i < n; ++i)
            if (!landed[i] && tickets[i] != kNone) ++(jobs_.count(tickets[i]) != 0 ? out : in);
        return out == 0 || (!all && in > 0);
    });
    int got = 0;
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        if (landed[i] || tickets[i] == kNone || jobs_.count(tickets[i]) != 0) continue;
        landed[i] = 1;
        ++got;
        ok = ok && failed_.count(tickets[i]) == 0;
    }
    if (ok) return got;
    err = "cannot read an expert from the pack";
    return -1;
}

void FileReads::start(const std::vector<Blob>& blobs) {
    batch_.clear();
    for (const Blob& b : blobs) batch_.push_back(submit(b, true));
    drive();
}

bool FileReads::wait(std::string& err) {
    bool ok = true;
    for (const uint64_t t : batch_) {
        std::string e;
        ok = wait_for(t, e) && ok;
    }
    batch_.clear();
    if (!ok) err = "cannot read an expert from the pack";
    return ok;
}

bool FileReads::next_piece(Piece& p) {
    const bool direct = direct_.is_open();
    for (int l = 0; l < 2; ++l) {
        std::deque<uint64_t>& lane = lane_[l];
        const bool later = l == 1;
        if (later && later_out_ >= later_cap_) return false;   // its pieces out land first (each looks here again)
        while (!lane.empty()) {
            const uint64_t t = lane.front();
            const auto it = jobs_.find(t);
            const uint64_t end = it == jobs_.end() ? 0 : it->second.b.off + it->second.b.bytes;
            // dropped, moved to the urgent lane, or every piece out already
            if (it == jobs_.end() || it->second.urgent == later || it->second.cursor >= end) {
                lane.pop_front();
                continue;
            }
            Job& j = it->second;
            j.started = true;
            ++j.left;
            later_out_ += later;
            if (!direct) {   // through the file cache: the blob in one read
                p = Piece{t, j.b.off, (uint32_t) 0, 0, (uint32_t) j.b.bytes, j.b.dst, false, later};
                j.cursor = end;
                lane.pop_front();
                return true;
            }
            const uint64_t at = j.cursor;
            const uint64_t lo = std::max(at, j.b.off), hi = std::min(at + piece_, end);
            const uint64_t stop = (hi + kAlign - 1) / kAlign * kAlign;
            uint8_t* dst = j.b.dst + (lo - j.b.off);
            // the O_DIRECT contract holds: land the piece in its slot, no staging copy
            const bool whole = j.b.around || (at == lo && stop == hi);
            const bool in_place = whole && (reinterpret_cast<uintptr_t>(dst) - (uintptr_t) (lo - at)) % kAlign == 0;
            p = Piece{t, at, (uint32_t) (stop - at), (uint32_t) (lo - at), (uint32_t) (hi - lo), dst, in_place, later};
            j.cursor = at + piece_;
            if (j.cursor >= end) lane.pop_front();
            return true;
        }
    }
    return false;
}

void FileReads::piece_done(const Piece& p, bool ok) {
    later_out_ -= p.later;
    const auto it = jobs_.find(p.ticket);
    if (it == jobs_.end()) return;
    Job& j = it->second;
    j.ok = j.ok && ok;
    if (--j.left != 0 || j.cursor < j.b.off + j.b.bytes) return;
    ++blobs_read_;
    bytes_read_ += j.b.bytes;
    if (!j.ok) failed_.insert(p.ticket);
    jobs_.erase(it);
    landed_cv_.notify_all();
}

bool FileReads::by_cache(const Piece& p, Lock& lk) {
    if (!driven_) lk.unlock();   // (the stream's thread alone comes here then)
    const clock::time_point from = clock::now();
    if (fd_ < 0) {
        fd_ = platform::open_fd_utf8(path_);
        own_fd_ = true;
    }
    const bool ok = fd_ >= 0 && platform::pread_all(fd_, p.dst, p.copy, p.at + p.skip);
    if (own_fd_ && direct_.is_open()) {   // a cached handle left open would slow every unbuffered read to come (DirectFile::open)
        platform::close_fd(fd_);
        fd_ = -1;
    }
    if (!driven_) {   // (await and drive time a driven stream's turns)
        const clock::duration took = clock::now() - from;
        lk.lock();
        if (took >= kLong) held_up(took, took);
    }
    return ok;
}

// A piece the unbuffered read will not take goes through the file cache, and its buffer takes the next one.
void FileReads::send_pieces(Lock& lk) {
    const bool idle = in_flight_ == 0;
    for (int buf = 0; buf < depth_ && !quit_;) {
        if (active_[buf]) {
            ++buf;
            continue;
        }
        Piece p;
        if (!next_piece(p)) break;
        uint8_t* into = p.direct ? p.dst - p.skip : stage_ + (size_t) buf * stage_bytes_;
        slot_[buf] = p;
        active_[buf] = true;
        ++in_flight_;
        std::string err;
        if (driven_ ? direct_.issue(p.at, into, p.length, (uint64_t) buf, err) : direct_.submit(p.at, into, p.length, (uint64_t) buf, err)) {
            ++buf;
            continue;
        }
        const bool ok = by_cache(p, lk);
        active_[buf] = false;
        --in_flight_;
        piece_done(p, ok);
    }
    if (idle && in_flight_ > 0) busy_from_ = moved_ = clock::now();
}

// A landed piece's wanted bytes are copied to their place unless it was read there; its buffer is free after that.
void FileReads::take_pieces(const platform::Completion* done, int n, Lock& lk) {
    const bool busy = in_flight_ > 0;
    for (int c = 0; c < n; ++c) {
        if (done[c].tag >= (uint64_t) depth_ || !active_[done[c].tag]) continue;   // (a wake)
        const int buf = (int) done[c].tag;
        const Piece p = slot_[buf];
        bool ok = done[c].ok && done[c].bytes >= p.skip + p.copy;   // (the file's last page comes short)
        if (!ok) {
            ok = by_cache(p, lk);
        } else if (!p.direct) {
            lk.unlock();
            std::memcpy(p.dst, stage_ + (size_t) buf * stage_bytes_ + p.skip, p.copy);
            lk.lock();
        }
        active_[buf] = false;
        --in_flight_;
        piece_done(p, ok);
    }
    moved_ = clock::now();
    if (busy && in_flight_ == 0) busy_us_ += std::chrono::duration_cast<std::chrono::microseconds>(moved_ - busy_from_).count();
}

// The pieces out and everything after them go through the file cache.
void FileReads::break_down(Lock& lk) {
    if (!driven_) lk.unlock();
    direct_.close();
    if (!driven_) lk.lock();
    for (int buf = 0; buf < depth_; ++buf) {
        if (!active_[buf]) continue;
        const Piece p = slot_[buf];
        const bool ok = by_cache(p, lk);
        active_[buf] = false;
        piece_done(p, ok);
    }
    in_flight_ = 0;
    busy_us_ += std::chrono::duration_cast<std::chrono::microseconds>(clock::now() - busy_from_).count();
}

void FileReads::drive() {
    if (!driven_) return;
    Lock lk(mu_);
    const clock::time_point from = clock::now();
    turn(lk);
    if (const clock::duration took = clock::now() - from; took >= kLong) held_up(took, took);
}

void FileReads::turn(Lock& lk) {
    if (in_flight_ > 0) {
        platform::Completion done[kMaxDepth];
        if (const int n = direct_.wait(done, depth_, 0); n > 0) take_pieces(done, n, lk);
        else if (clock::now() - moved_ > kStuck) break_down(lk);
    }
    if (direct_.is_open()) {
        send_pieces(lk);
        return;
    }
    for (Piece p; next_piece(p);) piece_done(p, by_cache(p, lk));
}

// The stream's own thread: up to depth_ pieces in flight, taken from the head of the lanes.
void FileReads::run() {
    platform::Completion done[kMaxDepth];
    Lock lk(mu_);
    for (;;) {
        const auto work = [&] { return quit_ || !lane_[0].empty() || !lane_[1].empty(); };
        if (!direct_.is_open()) {   // one blob at a time through the file cache
            Piece p;
            if (!quit_ && next_piece(p)) {
                const clock::time_point from = clock::now();
                const bool ok = by_cache(p, lk);
                busy_us_ += std::chrono::duration_cast<std::chrono::microseconds>(clock::now() - from).count();
                piece_done(p, ok);
                continue;
            }
            if (quit_) return;
            cv_.wait(lk, work);
            continue;
        }
        send_pieces(lk);
        if (in_flight_ == 0) {
            if (quit_) return;
            cv_.wait(lk, work);
            continue;
        }
        lk.unlock();
        const clock::time_point from = clock::now();
        const int n = direct_.wait(done, depth_, (int) std::chrono::milliseconds(kStuck).count());
        const clock::duration still = clock::now() - from;
        lk.lock();
        if (still >= kLong) held_up(still, still);
        if (n > 0) take_pieces(done, n, lk);
        else break_down(lk);
    }
}

}  // namespace basalt::core
