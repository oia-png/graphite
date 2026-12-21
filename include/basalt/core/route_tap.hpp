// include/basalt/core/route_tap.hpp - the route tap (--diag-route-tap DIR): what each decode row's MoE routers read and
// what they chose, for measuring how well a later layer's router predicts from an earlier layer's input
// (docs/design/expert-lookahead.md). A model copies its router inputs and choices out of the window; the tap writes them
// from its own thread. It changes timing, never results.
//
// DIR/routers.bin  TapHeader, u64 blob_bytes[visits], then every visit's router [router_rows][n_in] BF16, then every
//                  visit's selection bias f32[n_expert] when has_bias. Written once: a later start with the same model
//                  appends to rows.bin, another model's is refused.
// DIR/rows.bin     one record per row: RowHead, f32 x[visits][n_in], i32 ids[visits][top_k],
//                  u8 card[visits][(n_expert + 7) / 8] (bit e of a visit's bytes: expert e was on the card as the
//                  window looked it up). Flushed every window, so a killed engine loses at most the window in flight.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

/// The scoring rule of a router (docs/design/expert-lookahead.md, RouteRule): the selection is the top k of the gate's
/// score plus the selection-only bias, ties to the lower index; softmax ranks as its logits do.
enum class RouteGate : uint32_t { Softmax = 0, Sigmoid = 1, SqrtSoftplus = 2, SigmoidPair = 3 };

struct TapHeader {
    char magic[8];              ///< kTapMagic
    uint32_t version;           ///< 1
    uint32_t visits;            ///< MoE visits a token, in forward order
    uint32_t n_in;              ///< the width a router reads
    uint32_t n_expert;
    uint32_t top_k;
    uint32_t gate;              ///< RouteGate
    uint32_t router_rows;       ///< n_expert, or 2 * n_expert for SigmoidPair
    uint32_t has_bias;
    uint32_t renorm;            ///< the chosen weights are renormalized (no effect on the choice)
    uint32_t reserved[5];
    char model[64];
};
static_assert(sizeof(TapHeader) == 128, "the tap header is 128 bytes");

struct RowHead {
    uint32_t magic;             ///< kRowMagic
    uint32_t run;               ///< the start that wrote the row (one value per open)
    uint32_t window;            ///< the window's number in its run
    int32_t token;              ///< the row's input token
    int64_t pos;                ///< its position
    uint16_t row;               ///< its row in the window
    uint8_t rows;               ///< the window's rows
    uint8_t kept;               ///< 1 kept, 0 a rejected draft, 255 not known (no commit seen)
    uint32_t flags;             ///< bit 0: `card` holds the residency (else it is all zero, not known)
};
static_assert(sizeof(RowHead) == 32, "the row head is 32 bytes");

inline constexpr uint32_t kRowMagic = 0x31574F52u;   // "ROW1"
inline constexpr char kTapMagic[8] = {'R', 'T', 'A', 'P', 'v', '0', '0', '1'};

/// A record's bytes: its head, x, ids and card.
inline uint64_t tap_record_bytes(const TapHeader& h) {
    return sizeof(RowHead) + (uint64_t) h.visits * h.n_in * 4 + (uint64_t) h.visits * h.top_k * 4 +
           (uint64_t) h.visits * ((h.n_expert + 7) / 8);
}

class RouteTap {
public:
    struct Spec {
        std::string dir, model;
        int visits = 0, n_in = 0, n_expert = 0, top_k = 0;
        RouteGate gate = RouteGate::Softmax;
        bool has_bias = false, renorm = true;
        std::vector<uint64_t> blob_bytes;   ///< one per visit
    };

    /// The process's one tap, or null when a verifier already holds it (release gives it back, closed).
    static RouteTap* claim();
    void release();

    /// Opens DIR (made when missing). `routers` holds every visit's router as BF16 [router_rows][n_in] back to back and
    /// `bias` every visit's f32[n_expert] (null without has_bias): written to routers.bin, or compared with the one there.
    bool open(const Spec& s, const uint16_t* routers, const float* bias, std::string& err);
    bool is_open() const { return rows_ != nullptr; }

    /// A finished window of `T` rows: row t of visit v has its input at x[(v * stride + t) * n_in] and its choice at
    /// ids[(v * stride + t) * top_k]; `res` [visits][n_expert] is the card residency it ran with (>= 0: on the card), or
    /// null. Copied here: the caller's buffers are free once it returns. The window waits for its keep().
    void window(int T, const int32_t* tokens, int64_t pos0, const float* x, const int32_t* ids, int stride,
                const int32_t* res);
    /// The last window's first `n_keep` rows were kept; once per window (a later call finds nothing to mark).
    void keep(int n_keep);
    /// Rows written, and rows dropped because the writer fell more than 1 GiB behind.
    uint64_t rows_written() const;
    uint64_t rows_dropped() const;
    void close();
    ~RouteTap() { close(); }

private:
    struct Window {
        int T = 0, kept = -1;
        uint32_t number = 0;
        int64_t pos0 = 0;
        std::vector<int32_t> tokens;
        std::vector<uint8_t> bytes;   ///< T records, their heads filled by the writer
    };
    void writer();
    void queue(Window&& w);

    Spec s_;
    TapHeader h_{};
    uint64_t rec_ = 0;
    uint32_t run_ = 0, windows_ = 0;
    std::FILE* rows_ = nullptr;
    Window pending_;
    bool has_pending_ = false;
    bool claimed_ = false;
    std::thread thread_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Window> q_;
    uint64_t q_bytes_ = 0, written_ = 0, dropped_ = 0;
    bool quit_ = false;
};

/// Reads a tap folder back (basalt-route-eval, the tests).
class RouteTapReader {
public:
    struct Row {
        RowHead h{};
        std::vector<float> x;       ///< [visits][n_in]
        std::vector<int32_t> ids;   ///< [visits][top_k]
        std::vector<uint8_t> card;  ///< [visits][(n_expert + 7) / 8]
    };
    bool open(const std::string& dir, std::string& err);
    const TapHeader& header() const { return h_; }
    const std::vector<uint64_t>& blob_bytes() const { return blob_; }
    /// The routers widened to f32, [visits][router_rows][n_in], and the biases [visits][n_expert] (empty without).
    const std::vector<float>& routers() const { return w_; }
    const std::vector<float>& bias() const { return b_; }
    /// The next record; false at the end (a truncated last record ends the file too).
    bool next(Row& r);
    uint64_t records() const { return records_; }
    RouteTapReader() = default;
    RouteTapReader(const RouteTapReader&) = delete;
    RouteTapReader& operator=(const RouteTapReader&) = delete;
    ~RouteTapReader();

private:
    TapHeader h_{};
    std::vector<uint64_t> blob_;
    std::vector<float> w_, b_;
    std::FILE* f_ = nullptr;
    uint64_t records_ = 0;
};

/// Bit e of a visit's card bytes.
inline bool tap_on_card(const uint8_t* card_visit, int e) { return (card_visit[e >> 3] >> (e & 7)) & 1; }

}  // namespace basalt::core
