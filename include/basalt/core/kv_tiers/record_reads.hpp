// include/basalt/core/kv_tiers/record_reads.hpp - many small pieces of files read side by side by a few threads: the
// records a magnifier's choice brings back, read while a decode window runs (follow.hpp). Cached reads: a record written a
// moment ago is there, and one file may be open for writing beside them. Host only.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::core::kv_tiers {

class RecordReads {
public:
    static constexpr int64_t kRun = 64;   ///< the most records a caller puts into one piece

    /// `bytes` at `off` of `fd` into `dst`; `layer`, `first` and `n` are the caller's own, to know a failed piece by.
    struct Piece {
        int fd = -1;
        uint64_t off = 0;
        uint8_t* dst = nullptr;
        uint32_t bytes = 0;
        int32_t layer = 0, first = 0, n = 0;
    };
    using ReadFn = std::function<bool(int fd, void* dst, uint64_t n, uint64_t off)>;

    RecordReads() = default;
    ~RecordReads() { stop(); }
    RecordReads(const RecordReads&) = delete;
    RecordReads& operator=(const RecordReads&) = delete;

    /// `threads` readers (0: finish() reads everything itself), of a priority below the engine's own threads. `read`:
    /// platform::pread_all, or a test's. False when they cannot be started.
    bool start(int threads, ReadFn read = {});
    /// Ends the readers; what is still queued is not read.
    void stop();

    /// A new set of pieces; none may be under way.
    void clear();
    /// Queues pieces; readers begin at once. After a cancel() nothing is taken until the next clear().
    void add(const Piece* p, size_t n);
    /// The caller reads along until every piece is read, has failed or was cancelled.
    void finish();
    /// Forgets the queued pieces and returns when no read is under way.
    void cancel();

    /// The pieces that could not be read, each tried twice; after finish().
    const std::vector<Piece>& failed() const { return failed_; }
    /// Pieces done since the start, a sign of life for whoever waits.
    uint64_t landed() const { return landed_.load(std::memory_order_relaxed); }

private:
    void work();
    void read_next(std::unique_lock<std::mutex>& lock);

    std::mutex mu_;
    std::condition_variable more_, idle_;
    std::vector<std::thread> threads_;
    std::vector<Piece> pieces_, failed_;
    size_t next_ = 0;    // the first piece nobody has taken
    int under_ = 0;      // reads under way
    bool cancelled_ = false, quit_ = false;
    std::atomic<uint64_t> landed_{0};
    ReadFn read_;
};

}  // namespace basalt::core::kv_tiers
