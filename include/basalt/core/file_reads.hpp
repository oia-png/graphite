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
// never waits between batches. A piece in flight cannot be called back, so the later lane holds only a few of them: an
// urgent blob that comes in waits behind those at most. The pieces go out in the order of the blobs, the first blob
// whole before the second, so the blobs of a batch land one after another where the depth is about one blob's pieces.
// Each blob has a ticket: a caller waits for its own blobs, or for the next of them to land, not for the stream.
//
// Who reads: a thread of the stream's own, or (open's `driven`) the callers themselves. A caller that waits for its blobs
// anyway then sends the pieces out and takes them in on its own thread, and no blob waits for a thread to wake up.
#pragma once

#include "basalt/platform/direct_file.hpp"

#include <atomic>
#include <chrono>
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
    /// `bytes` of the file at `off` go to `dst`. `around`: the caller's memory reaches from the page start below dst to the
    /// page end above dst + bytes and those ends may be written, so where dst lies in its page as `off` does in its own
    /// every piece lands in place, however the blob is aligned.
    struct Blob {
        uint64_t off = 0, bytes = 0;
        uint8_t* dst = nullptr;
        bool around = false;
    };

    FileReads() = default;
    ~FileReads();
    FileReads(const FileReads&) = delete;
    FileReads& operator=(const FileReads&) = delete;

    /// `path` is the file, `fd` a descriptor of it that reads through the file cache. `mapped_elsewhere` (the default):
    /// the process also maps the pack, so Windows reads it through the file cache, concurrently
    /// (platform::DirectFile::open); false reads it around the cache there too, which NTFS runs one read at a time, for a
    /// tier whose RAM is sized to what the machine has left.
    /// `depth`: unbuffered pieces in flight, 1 to kMaxDepth (0: the default) and kMaxFlight bytes at most. `piece`: the
    /// bytes of one, rounded down to the alignment, up to kMaxPiece (0: the default, kPiece). `later`: the later lane's bytes in
    /// flight (0: kLaterBytes).
    /// `driven`: the callers read, in drive() and in their waits (a file that refuses the asynchronous reads gets the
    /// thread all the same).
    bool open(const std::string& path, int fd, std::string& err, bool mapped_elsewhere = true, int depth = 0,
              uint32_t piece = 0, uint32_t later = 0, bool driven = false);
    /// Opens the file again, with no read queued or out: the caller closed its cached descriptors of the file (and `fd`,
    /// which is not used any more) since open(). NTFS completes the unbuffered reads of a file one at a time while its
    /// pages are cached, and drops them when it is opened unbuffered with no cached descriptor left; after that the
    /// reads run side by side. A piece that fails is still read through the file cache, by a descriptor opened then.
    void reopen();
    static constexpr int kMaxDepth = 32;
    static constexpr uint32_t kPiece = 1u << 20, kMaxPiece = 4u << 20;
    static constexpr uint64_t kMaxFlight = 32ull << 20;
    /// The later lane's bytes in flight (at least one piece): what an urgent blob may find ahead of it. The default.
    static constexpr uint32_t kLaterBytes = 2u << 20;
    int depth() const { return depth_; }
    uint32_t piece() const { return piece_; }
    /// What the reads did so far: blobs, bytes and the milliseconds the stream had a read out.
    int64_t blobs_read() const { return blobs_read_.load(std::memory_order_relaxed); }
    uint64_t bytes_read() const { return bytes_read_.load(std::memory_order_relaxed); }
    double busy_ms() const { return (double) busy_us_.load(std::memory_order_relaxed) / 1000.0; }
    bool is_open() const { return driven_ || thread_.joinable(); }
    bool driven() const { return driven_; }
    /// A driven stream's turn, by any thread: takes what landed and sends out what is queued, up to the depth. Never waits.
    void drive();
    /// Whether the reads go around the file cache: on Windows only when opened with `mapped_elsewhere` false (the reads
    /// are asynchronous either way); a file that refused the direct open reads through `fd`.
    bool unbuffered() const { return direct_.bypasses_cache(); }
    const char* how() const { return direct_.is_open() ? direct_.how() : "file cache"; }

    /// Queues `blob` in the urgent lane or the later one; its ticket (never 0). The destination stays untouched by the
    /// caller until the blob has landed (or was dropped). A driven stream reads it from the next drive() or wait on.
    uint64_t submit(const Blob& blob, bool urgent);
    /// A queued blob of the later lane moves to the urgent one (no effect once it is reading or landed).
    void hurry(uint64_t ticket);
    /// Takes back a blob that has not started reading: true when it will not be read (its destination is the caller's again).
    bool drop(uint64_t ticket);
    /// Whether the blob is still queued or reading; its bytes are all in place; or its read is over without them (until
    /// wait_for has told the caller).
    enum class State { reading, landed, failed };
    State state(uint64_t ticket) const;
    bool landed(uint64_t ticket) const { return state(ticket) == State::landed; }
    /// Until the blob has landed; false (with `err`) when it could not be read.
    bool wait_for(uint64_t ticket, std::string& err);
    /// Of the `n` blobs with these tickets (kNone: passed over) that `landed` does not mark yet: waits until one of them
    /// has landed, or every one with `all`, and marks all that have. The count marked now, 0 when none was left to wait
    /// for; -1 (with `err`) when one of them could not be read, which state() keeps saying.
    int wait_some(const uint64_t* tickets, int n, uint8_t* landed, bool all, std::string& err);
    static constexpr uint64_t kNone = ~0ull;

    /// The batch form: starts reading `blobs` in the urgent lane (the previous batch was waited for).
    void start(const std::vector<Blob>& blobs);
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
        bool direct = false;      ///< lands in place (from dst - skip on) without a staging copy
        bool later = false;       ///< went out from the later lane
    };
    using clock = std::chrono::steady_clock;
    using Lock = std::unique_lock<std::mutex>;
    void run();
    /// The next piece from the head of the lanes, under mu_; false when nothing is queued.
    bool next_piece(Piece& p);
    /// A piece is in place (ok or not), under mu_: its blob lands with its last one.
    void piece_done(const Piece& p, bool ok);
    /// Reads a piece's wanted bytes through the file cache: the stream's thread without the lock, a driven stream under it.
    bool by_cache(const Piece& p, Lock& lk);
    /// Under mu_: the free buffers take the next pieces; the pieces of `done` land; the asynchronous reads broke down, the
    /// pieces out go through the file cache; a driven stream's turn; until `in()` holds.
    void send_pieces(Lock& lk);
    void take_pieces(const platform::Completion* done, int n, Lock& lk);
    void break_down(Lock& lk);
    void turn(Lock& lk);
    template <class In>
    void await(Lock& lk, const In& in);
    /// Under mu_: no read landed for `still`, `call` of it inside one call to the system.
    void held_up(clock::duration still, clock::duration call);

    platform::DirectFile direct_;
    std::string path_;
    int fd_ = -1;                 ///< reads through the file cache; the caller's until reopen(), then opened on need
    bool own_fd_ = false;
    bool cached_ = true;          ///< open()'s `mapped_elsewhere`
    uint8_t* stage_ = nullptr;    ///< depth_ aligned buffers of one piece each
    size_t stage_bytes_ = 0;      ///< one buffer: a piece and the alignment its ends round out to
    int depth_ = kMaxDepth;
    uint32_t piece_ = kPiece;
    int later_cap_ = 1;           ///< pieces of the later lane in flight at most
    int later_out_ = 0;           ///< ... and now, under mu_
    bool driven_ = false;
    Piece slot_[kMaxDepth];       ///< [buffer] the piece out, under mu_
    bool active_[kMaxDepth] = {};
    int in_flight_ = 0;
    int long_waits_ = 0;          ///< times nothing landed for seconds, under mu_
    clock::time_point busy_from_{}, moved_{};   ///< the stream's first read out; the last one that landed
    std::atomic<int64_t> blobs_read_{0};
    std::atomic<uint64_t> bytes_read_{0};
    std::atomic<int64_t> busy_us_{0};
    std::thread thread_;
    mutable std::mutex mu_;
    std::condition_variable cv_;        ///< the reader: work queued or quit
    mutable std::condition_variable landed_cv_; ///< the callers: a blob landed
    std::unordered_map<uint64_t, Job> jobs_;   ///< queued or reading
    std::deque<uint64_t> lane_[2];             ///< [0 urgent, 1 later] tickets with pieces still to go out
    std::unordered_set<uint64_t> failed_;      ///< read without their bytes, until waited for
    uint64_t next_ticket_ = 1;
    bool quit_ = false;
    std::vector<uint64_t> batch_;              ///< caller side: the tickets of the batch out (start / wait)
};

}  // namespace basalt::core
