// include/basalt/core/file_reads.hpp - expert blobs read from the pack into RAM places, off the caller's thread.
//
// A lookup that routes to experts only the file holds reads each one whole into a place of the RAM tier. The reads go
// through platform::DirectFile: an aligned piece lands straight in its slot, a misaligned one through a staging buffer,
// so the CPU never faults the file in a page at a time. Read around the OS file cache, the cache does not compete with
// the RAM tier for memory; on Windows, where the pack is also mapped, that is the tier's choice (see open). A file
// system that refuses unbuffered reads is read through the file cache instead.
//
// The reads are one stream: blobs queue in two lanes, the urgent one (a compute waits for them) ahead of the later one
// (reads ahead of need), and the reader keeps up to `depth` pieces in flight from the head of the lanes, so the disk
// never waits between batches. Each blob has a ticket: a caller waits for its own blobs, not for the stream.
#pragma once

#include "basalt/platform/direct_file.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace basalt::core {

class FileReads {
public:
    /// `bytes` of the file at `off` go to `dst`.
    struct Blob {
        uint64_t off = 0, bytes = 0;
        uint8_t* dst = nullptr;
    };

    FileReads() = default;
    ~FileReads();
    FileReads(const FileReads&) = delete;
    FileReads& operator=(const FileReads&) = delete;

    /// `path` is the file, `fd` a descriptor of it that reads through the file cache. `mapped_elsewhere` (the default):
    /// the process also maps the pack, so Windows reads it through the file cache, concurrently
    /// (platform::DirectFile::open); false reads it around the cache there too, which NTFS runs one read at a time, for a
    /// tier whose RAM is sized to what the machine has left.
    /// `depth`: unbuffered pieces in flight, 1 to kMaxDepth (0: the default).
    bool open(const std::string& path, int fd, std::string& err, bool mapped_elsewhere = true, int depth = 0);
    static constexpr int kMaxDepth = 32;
    int depth() const { return depth_; }
    /// What the reads did so far: blobs, bytes and the milliseconds the stream had a read out.
    int64_t blobs_read() const { return blobs_read_.load(std::memory_order_relaxed); }
    uint64_t bytes_read() const { return bytes_read_.load(std::memory_order_relaxed); }
    double busy_ms() const { return (double) busy_us_.load(std::memory_order_relaxed) / 1000.0; }
    bool is_open() const { return thread_.joinable(); }
    /// Whether the reads go around the file cache: on Windows only when opened with `mapped_elsewhere` false (the reads
    /// are asynchronous either way); a file that refused the direct open reads through `fd`.
    bool unbuffered() const { return direct_.bypasses_cache(); }

    /// Queues `blob` in the urgent lane or the later one; its ticket (never 0). The destination stays untouched by the
    /// caller until the blob has landed (or was dropped).
    uint64_t submit(const Blob& blob, bool urgent);
    /// A queued blob of the later lane moves to the urgent one (no effect once it is reading or landed).
    void hurry(uint64_t ticket);
    /// Takes back a blob that has not started reading: true when it will not be read (its destination is the caller's again).
    bool drop(uint64_t ticket);
    /// Whether the blob has landed (a failed one counts as landed; wait_for says it failed).
    bool landed(uint64_t ticket) const;
    /// Until the blob has landed; false (with `err`) when it could not be read.
    bool wait_for(uint64_t ticket, std::string& err);

    /// The batch form: starts reading `blobs` in the urgent lane (the previous batch was waited for).
    void start(const std::vector<Blob>& blobs);
    /// A blob already submitted joins the batch: wait waits for it too.
    void join(uint64_t ticket) { batch_.push_back(ticket); }
    /// Until every blob submitted has landed; false (with `err`) when one could not be read.
    bool drain(std::string& err);
    bool busy() const { return !batch_.empty(); }
    /// The batch has landed; false (with `err`) when a blob could not be read.
    bool wait(std::string& err);

private:
    struct Job {
        Blob b;
        uint64_t cursor = 0;      ///< the file offset of its next piece (aligned down), b.off + b.bytes once all are out
        uint32_t left = 0;        ///< its pieces out and not yet in place
        bool urgent = false, ok = true, started = false;
    };
    struct Piece {
        uint64_t ticket = 0;
        uint64_t at = 0;          ///< aligned file offset of the read
        uint32_t length = 0;      ///< aligned length of the read
        uint32_t skip = 0;        ///< bytes of the read before the wanted ones
        uint32_t copy = 0;        ///< wanted bytes
        uint8_t* dst = nullptr;
        bool direct = false;      ///< lands in dst without a staging copy (offset, length and dst are 4096-aligned)
    };
    void run();
    /// The next piece from the head of the lanes, under mu_; false when nothing is queued.
    bool next_piece(Piece& p);
    /// A piece is in place (ok or not), under mu_: its blob lands with its last one.
    void piece_done(const Piece& p, bool ok);
    /// Reads a piece's wanted bytes through the file cache (mu_ not held).
    bool by_cache(const Piece& p);

    platform::DirectFile direct_;
    int fd_ = -1;
    uint8_t* stage_ = nullptr;    ///< depth_ aligned buffers of one piece each
    int depth_ = kMaxDepth;
    std::atomic<int64_t> blobs_read_{0};
    std::atomic<uint64_t> bytes_read_{0};
    std::atomic<int64_t> busy_us_{0};
    std::thread thread_;
    mutable std::mutex mu_;
    std::condition_variable cv_;        ///< the reader: work queued or quit
    std::condition_variable landed_cv_; ///< the callers: a blob landed
    std::unordered_map<uint64_t, Job> jobs_;   ///< queued or reading
    std::deque<uint64_t> lane_[2];             ///< [0 urgent, 1 later] tickets with pieces still to go out
    std::unordered_set<uint64_t> failed_;      ///< landed without their bytes, until waited for
    uint64_t next_ticket_ = 1;
    bool quit_ = false;
    std::vector<uint64_t> batch_;              ///< caller side: the tickets of the batch out (start / wait)
};

}  // namespace basalt::core
