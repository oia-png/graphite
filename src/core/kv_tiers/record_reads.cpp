// src/core/kv_tiers/record_reads.cpp - see include/basalt/core/kv_tiers/record_reads.hpp.
#include "basalt/core/kv_tiers/record_reads.hpp"
#include "basalt/platform/cpu.hpp"
#include "basalt/platform/file.hpp"

#include <system_error>
#include <utility>

namespace basalt::core::kv_tiers {

bool RecordReads::start(int threads, ReadFn read) {
    stop();
    read_ = read ? std::move(read) : ReadFn(&basalt::platform::pread_all);
    quit_ = false;
    try {
        for (int i = 0; i < threads; ++i) threads_.emplace_back([this] { work(); });
    } catch (const std::system_error&) {
        stop();
        return false;
    }
    return true;
}

void RecordReads::stop() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        quit_ = true;
        next_ = pieces_.size();
    }
    more_.notify_all();
    for (std::thread& t : threads_) t.join();
    threads_.clear();
}

void RecordReads::clear() {
    std::lock_guard<std::mutex> lock(mu_);
    pieces_.clear();
    failed_.clear();
    next_ = 0;
    cancelled_ = false;
}

void RecordReads::add(const Piece* p, size_t n) {
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (cancelled_ || n == 0) return;
        pieces_.insert(pieces_.end(), p, p + n);
        failed_.reserve(pieces_.size());   // (a reader thread must not run out of memory)
    }
    more_.notify_all();
}

// Takes the next piece and reads it, `lock` open meanwhile.
void RecordReads::read_next(std::unique_lock<std::mutex>& lock) {
    const Piece p = pieces_[next_++];
    ++under_;
    lock.unlock();
    const bool ok = read_(p.fd, p.dst, p.bytes, p.off) || read_(p.fd, p.dst, p.bytes, p.off);
    landed_.fetch_add(1, std::memory_order_relaxed);
    lock.lock();
    if (!ok) failed_.push_back(p);
    if (--under_ == 0 && next_ >= pieces_.size()) idle_.notify_all();
}

void RecordReads::work() {
    (void) basalt::platform::lower_thread_priority();
    std::unique_lock<std::mutex> lock(mu_);
    for (;;) {
        more_.wait(lock, [this] { return quit_ || next_ < pieces_.size(); });
        if (quit_) return;
        read_next(lock);
    }
}

void RecordReads::finish() {
    std::unique_lock<std::mutex> lock(mu_);
    while (next_ < pieces_.size()) read_next(lock);
    idle_.wait(lock, [this] { return under_ == 0; });
}

void RecordReads::cancel() {
    std::unique_lock<std::mutex> lock(mu_);
    cancelled_ = true;
    next_ = pieces_.size();
    idle_.wait(lock, [this] { return under_ == 0; });
}

}  // namespace basalt::core::kv_tiers
