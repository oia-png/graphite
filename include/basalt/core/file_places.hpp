// include/basalt/core/file_places.hpp - RAM places for the experts only the pack holds, filled by the visits themselves.
//
// A model whose experts live in a cache on the card and in RAM (core::ExpertCache, core::FileExpertSource)
// leaves the rest of them in the file where the two are too small together. The RAM for those is one pool of places, for
// the experts of every layer. A layer's visit names the experts it computes from the file: one that still has a place is
// served from there, the others are read whole, around the file cache, into the places used longest ago, an expert used
// often keeping its place longer (core::policy::UseWorth). The visit's own thread reads them (core::FileReads, driven) and
// computes each as it lands.
//
// The places are ordinary memory and a place may go to another expert once the visit that used it is over, so none of them
// is ever the source of a copy a card makes later. Who needs an expert's bytes elsewhere takes them with copy(), on any
// thread. An expert that leaves the card may take a place too (take_for): its bytes come from there, not from the file.
// The pool follows the RAM other programs leave (platform::ElasticRam): places go back to the system before a
// request would have to stop, and are taken again later.
#pragma once

#include "basalt/core/file_reads.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/platform/memory.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {

class FilePlaces {
public:
    /// Where the file holds an expert.
    struct Expert {
        uint64_t off = 0, bytes = 0;
    };
    struct Spec {
        std::string area;               ///< the log's
        std::string path;
        int n_layers = 0, n_expert = 0;
        std::vector<Expert> experts;    ///< [layer * n_expert + expert]
        uint64_t room = 0;              ///< bytes of RAM for the places
        int keep_use = 32;              ///< policy::UseWorth
        int depth = 0;                  ///< the visits' stream: FileReads::open
        uint32_t piece = 512u << 10;
        bool from_card = false;         ///< the experts a card gives up take places (take_for)
    };
    static constexpr int kLeast = 64;   ///< fewer places than this are no pool

    FilePlaces() = default;
    ~FilePlaces();
    FilePlaces(const FilePlaces&) = delete;
    FilePlaces& operator=(const FilePlaces&) = delete;

    /// The places `room` bytes hold for experts of `spec`'s sizes, at most one for each.
    static int64_t places_in(const Spec& spec, uint64_t room);
    /// Takes the places' memory and opens the file. The process has no cached descriptor and no view of the file any more:
    /// NTFS would complete the reads one at a time (FileReads::reopen).
    bool open(Spec spec, std::string& err);
    bool is_open() const { return region_ != nullptr; }
    int64_t places() const { return (int64_t) owner_.size(); }
    uint64_t bytes() const { return (uint64_t) owner_.size() * stride_; }
    const char* how() const { return reads_.how(); }
    /// Where in the file the expert begins.
    uint64_t offset(int layer, int expert) const { return spec_.experts[(size_t) layer * (size_t) spec_.n_expert + (size_t) expert].off; }
    /// Reads the first of `rank` (layer * n_expert + expert, the most used first) into the places, as many as there are.
    bool fill(const std::vector<int32_t>& rank, std::string& err);

    /// A layer's visit, by one thread at a time: `want[0..n)` are the experts it computes from the pool, each once. host[i]
    /// is the place want[i] lies in or is being read into, nullptr when none was left for it: once the visit's others are
    /// computed it asks for the rest again, with `more`. landed[i]: it lies there whole already. The places the visit got
    /// stay its own until its next call or leave(). Returns the reads started; they go out with drive() and the waits.
    int visit(int layer, const int32_t* want, int n, const uint8_t** host, uint8_t* landed, bool more = false);
    /// Of the last visit call: waits until one more of its experts that `landed` does not mark lies whole in its place, or
    /// every one with `all`, and marks all that do. How many it marked, 0 when none was left; -1 (with `err`) when one
    /// could not be read.
    int await(uint8_t* landed, bool all, std::string& err);
    void drive() { reads_.drive(); }
    void leave();

    /// Brings an expert to `dst`, from its place or from the file; any thread, several at once. `around`: FileReads::Blob.
    bool copy(int layer, int expert, uint8_t* dst, bool around, std::string& err) {
        const uint64_t t = start_copy(layer, expert, dst, around);
        return t == 0 || copied(t, err);
    }
    /// The same in two halves, for one who brings several: 0 when the bytes lay in their place and are at `dst` now, else
    /// the ticket copied() waits for, and `dst` is the read's until then.
    uint64_t start_copy(int layer, int expert, uint8_t* dst, bool around);
    bool copied(uint64_t ticket, std::string& err) { return aside_.wait_for(ticket, err); }
    /// The expert is held elsewhere now: its place is free.
    void let_go(int layer, int expert);
    /// The last visit's layer also uses these experts, each once, which a card holds: it counts for the place one of them takes
    /// when it leaves the card. A place one still has goes by its age all the same. Nothing without Spec::from_card.
    void used(int layer, const int32_t* experts, int n);
    /// A place for an expert that leaves the card, which the caller fills with the expert's bytes, on any thread: a free one,
    /// else the one that goes next if its expert is worth less (UseWorth). nullptr when there is none, or when the expert lies
    /// in one already. Until arrived() or gave_up() the place is nobody's: no visit is served from it, none takes it, it does
    /// not go back to the system, and whoever wants the expert reads it from the file.
    uint8_t* take_for(int layer, int expert);
    /// The expert's bytes are all at `at`, take_for()'s: visits are served from there, unless one has read the expert since.
    void arrived(int layer, int expert, uint8_t* at);
    /// They will not come: the place is free.
    void gave_up(uint8_t* at);
    /// Whether the expert lies in a place, or is being read into one.
    bool holds(int layer, int expert) const;
    /// Gives places back to the system or takes them again, as the free RAM `avail` stands to the guard's `floor`; the
    /// visits do so by themselves. The places given back now. Without arguments: by the guard's own reading, for a model at
    /// rest (model::ModelSession::follow_ram).
    int64_t follow_ram(uint64_t avail, uint64_t floor, int64_t now_ms);
    int64_t follow_ram();

    struct Counts {
        int64_t served = 0;       ///< experts of visits that lay in their place
        int64_t read = 0;         ///< ... and that were read for them
        uint64_t read_bytes = 0;
        int64_t copied = 0;       ///< experts brought by copy()
        uint64_t copied_bytes = 0;   ///< ... of them from the file
        int64_t came_home = 0;    ///< experts back from the card (arrived)
        int64_t shut = 0;         ///< places given back to the system now
        double busy_ms = 0;       ///< the time the visits' stream had a read out
    };
    Counts counts() const;

private:
    static constexpr int32_t kFree = -1, kShut = -2, kComing = -3;   ///< owner_: no expert; the system's; take_for()'s
    static constexpr size_t kOldest = 256;             ///< places picked by age in one pass over all of them
    static uint64_t stride_of(const Spec& spec);
    uint8_t* place(int32_t p) const { return region_ + (uint64_t) p * stride_; }
    /// Where an expert lies in its place: as deep in a page as in the file, so that its reads land there directly.
    uint8_t* bytes_at(int32_t p, size_t o) const { return place(p) + spec_.experts[o].off % kPage; }
    // under mu_
    bool idle(int32_t p) const { return !in_visit_[(size_t) p] && holds_[(size_t) p] == 0 && ticket_[(size_t) p] == 0; }
    uint64_t age(int32_t p) const { return worth_.age((size_t) owner_[(size_t) p], last_[(size_t) owner_[(size_t) p]]); }
    void end_visit();
    void end_reads();        ///< the reads that are over: their places hold their experts, or are free when one failed
    void vacate(int32_t p);
    /// A place for another expert, taken from none whose age is `than` or more; -1 when there is none.
    int32_t take(uint64_t than = ~0ull);
    int32_t place_at(const uint8_t* at) const { return (int32_t) ((uint64_t) (at - region_) / stride_); }
    uint64_t put(int32_t p, size_t o);   ///< the expert's read into that place: its ticket
    void shift(uint64_t avail, uint64_t floor, int64_t now_ms);

    static constexpr uint64_t kPage = 4096;
    Spec spec_;
    uint64_t stride_ = 0;
    uint8_t* region_ = nullptr;
    FileReads reads_;                    ///< the visits' stream
    FileReads aside_;                    ///< copy()'s, with a thread of its own: its callers sleep
    mutable std::mutex mu_;
    std::vector<int32_t> owner_;         ///< [place] the expert it holds or is read for, kFree, kShut, kComing
    std::vector<uint64_t> ticket_;       ///< [place] the read that fills it, 0 once that is known to be over
    std::vector<uint16_t> holds_;        ///< [place] the copies being taken from it
    std::vector<uint8_t> in_visit_;      ///< [place] the visit under way uses it
    std::vector<int32_t> place_of_;      ///< [expert] its place, -1
    std::vector<uint64_t> last_;         ///< [expert] the tick of its last use
    size_t coming_ = 0;                  ///< the places take_for() gave whose bytes are not there yet
    policy::UseWorth worth_;
    uint64_t tick_ = 0;                  ///< a layer's visit
    std::vector<int32_t> free_, shut_, reading_, visit_places_;
    struct Aged {
        uint64_t age;
        int32_t place;
    };
    std::vector<Aged> oldest_;           ///< the oldest places at the last pass, from next_ on: still so where the age is the same
    size_t next_ = 0;
    std::vector<uint64_t> visit_tickets_;   ///< the visit thread's
    platform::ElasticRam elastic_;
    int64_t served_ = 0, read_ = 0, came_home_ = 0;
    uint64_t read_bytes_ = 0;
    std::atomic<int64_t> copied_{0};
    std::atomic<uint64_t> copied_bytes_{0};
};

}  // namespace basalt::core
