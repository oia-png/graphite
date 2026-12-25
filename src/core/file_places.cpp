// src/core/file_places.cpp - RAM places for the experts only the pack holds, filled by the visits themselves.
#include "basalt/core/file_places.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace basalt::core {

namespace {
int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

FilePlaces::~FilePlaces() {
    std::string err;
    for (const uint64_t t : ticket_)
        if (t != 0) (void) reads_.wait_for(t, err);   // nothing writes into the places any more
    platform::free_aligned(region_);
}

uint64_t FilePlaces::stride_of(const Spec& spec) {
    uint64_t most = 0;
    for (const Expert& e : spec.experts) most = std::max(most, e.off % kPage + e.bytes);
    return (most + kPage - 1) / kPage * kPage;
}

int64_t FilePlaces::places_in(const Spec& spec, uint64_t room) {
    const uint64_t stride = stride_of(spec);
    return stride == 0 ? 0 : (int64_t) std::min<uint64_t>(room / stride, spec.experts.size());
}

bool FilePlaces::open(Spec spec, std::string& err) {
    const size_t experts = (size_t) spec.n_layers * (size_t) spec.n_expert;
    const int64_t n = places_in(spec, spec.room);
    if (is_open() || experts == 0 || spec.experts.size() != experts || n < std::min<int64_t>(kLeast, (int64_t) experts)) {
        err = "no room for the file experts' RAM places";
        return false;
    }
    spec_ = std::move(spec);
    stride_ = stride_of(spec_);
    if (!reads_.open(spec_.path, -1, err, /*mapped_elsewhere=*/false, spec_.depth, spec_.piece, 0, /*driven=*/true) ||
        !aside_.open(spec_.path, -1, err, /*mapped_elsewhere=*/false))
        return false;
    region_ = (uint8_t*) platform::alloc_aligned((size_t) ((uint64_t) n * stride_), kPage);
    if (region_ == nullptr) {
        err = "cannot allocate the file experts' RAM places";
        return false;
    }
    owner_.assign((size_t) n, kFree);
    ticket_.assign((size_t) n, 0);
    holds_.assign((size_t) n, 0);
    in_visit_.assign((size_t) n, 0);
    place_of_.assign(experts, -1);
    last_.assign(experts, 0);
    worth_.open(experts, spec_.keep_use, spec_.n_layers);
    free_.resize((size_t) n);
    for (int64_t p = 0; p < n; ++p) free_[(size_t) p] = (int32_t) (n - 1 - p);   // (the first place goes first)
    return true;
}

bool FilePlaces::fill(const std::vector<int32_t>& rank, std::string& err) {
    std::vector<uint64_t> tickets;
    {
        std::lock_guard<std::mutex> g(mu_);
        end_reads();
        const size_t n = std::min(rank.size(), free_.size());
        tick_ += n;   // the first of them is the last that goes
        if (spec_.from_card) std::fill(last_.begin(), last_.end(), tick_);   // (the others are a card's: worth more)
        for (size_t i = 0; i < n; ++i) {
            const size_t o = (size_t) rank[i];
            if (o >= place_of_.size() || place_of_[o] >= 0) continue;
            last_[o] = tick_ - i;
            tickets.push_back(put(take(), o));
        }
    }
    std::vector<uint8_t> landed(tickets.size(), 0);
    const bool ok = reads_.wait_some(tickets.data(), (int) tickets.size(), landed.data(), /*all=*/true, err) >= 0;
    std::lock_guard<std::mutex> g(mu_);
    end_reads();
    return ok;
}

void FilePlaces::vacate(int32_t p) {
    if (const int32_t o = owner_[(size_t) p]; o >= 0) place_of_[(size_t) o] = -1;
    owner_[(size_t) p] = kFree;
}

uint64_t FilePlaces::put(int32_t p, size_t o) {
    const Expert& e = spec_.experts[o];
    owner_[(size_t) p] = (int32_t) o;
    place_of_[o] = p;
    ticket_[(size_t) p] = reads_.submit({e.off, e.bytes, bytes_at(p, o), /*around=*/true}, /*urgent=*/true);
    reading_.push_back(p);
    return ticket_[(size_t) p];
}

void FilePlaces::end_visit() {
    for (const int32_t p : visit_places_) in_visit_[(size_t) p] = 0;
    visit_places_.clear();
}

void FilePlaces::end_reads() {
    size_t left = 0;
    for (const int32_t p : reading_) {
        const FileReads::State s = reads_.state(ticket_[(size_t) p]);
        if (s == FileReads::State::reading) {
            reading_[left++] = p;
            continue;
        }
        if (s == FileReads::State::failed) {
            std::string err;
            (void) reads_.wait_for(ticket_[(size_t) p], err);
            const int32_t o = owner_[(size_t) p];
            basalt::log::warn(spec_.area.c_str(), "%s: expert %d of layer %d stays in the file", err.c_str(),
                              (int) (o % spec_.n_expert), (int) (o / spec_.n_expert));
            vacate(p);
            free_.push_back(p);
        }
        ticket_[(size_t) p] = 0;
    }
    reading_.resize(left);
}

// A free place, else the one used longest ago. The pass over all the places finds a number of them at once: one that was
// not used since is as old as it was, and every other has only become younger.
int32_t FilePlaces::take(uint64_t than) {
    if (!free_.empty()) {
        const int32_t p = free_.back();
        free_.pop_back();
        return p;
    }
    for (int pass = 0; pass < 2; ++pass) {
        while (next_ < oldest_.size()) {
            const Aged a = oldest_[next_];
            const bool still = owner_[(size_t) a.place] >= 0 && idle(a.place) && age(a.place) == a.age;
            if (still && a.age >= than) return -1;
            ++next_;
            if (!still) continue;
            vacate(a.place);
            return a.place;
        }
        if (pass > 0) break;
        oldest_.clear();
        next_ = 0;
        for (int32_t p = 0; p < (int32_t) owner_.size(); ++p)
            if (owner_[(size_t) p] >= 0 && idle(p)) oldest_.push_back({age(p), p});
        const auto older = [](const Aged& a, const Aged& b) { return a.age != b.age ? a.age < b.age : a.place < b.place; };
        if (oldest_.size() > kOldest) {
            std::nth_element(oldest_.begin(), oldest_.begin() + (ptrdiff_t) kOldest, oldest_.end(), older);
            oldest_.resize(kOldest);
        }
        std::sort(oldest_.begin(), oldest_.end(), older);
    }
    return -1;
}

int FilePlaces::visit(int layer, const int32_t* want, int n, const uint8_t** host, uint8_t* landed, bool more) {
    std::fill(host, host + n, nullptr);
    std::fill(landed, landed + n, (uint8_t) 0);
    visit_tickets_.assign((size_t) n, FileReads::kNone);
    const size_t base = (size_t) layer * (size_t) spec_.n_expert;
    uint64_t avail = 0, floor = 0;
    if (!more) (void) platform::ram_guard_level(&avail, &floor);
    std::lock_guard<std::mutex> g(mu_);
    end_visit();
    end_reads();
    if (!more) {
        ++tick_;
        shift(avail, floor, now_ms());
        for (int i = 0; i < n; ++i) {
            last_[base + (size_t) want[i]] = tick_;
            worth_.use(base + (size_t) want[i], tick_);
        }
    }
    const auto stay = [&](int i, int32_t p, uint64_t ticket) {
        in_visit_[(size_t) p] = 1;
        visit_places_.push_back(p);
        host[i] = bytes_at(p, base + (size_t) want[i]);
        visit_tickets_[(size_t) i] = ticket;
    };
    for (int i = 0; i < n; ++i) {   // the visit's own experts give no place to one another
        const int32_t p = place_of_[base + (size_t) want[i]];
        if (p < 0) continue;
        stay(i, p, ticket_[(size_t) p]);
        landed[i] = ticket_[(size_t) p] == 0;
        ++served_;
    }
    int started = 0;
    for (int i = 0; i < n; ++i) {
        const size_t o = base + (size_t) want[i];
        if (host[i] != nullptr) continue;
        const int32_t p = take();
        if (p < 0) break;
        stay(i, p, put(p, o));
        read_bytes_ += spec_.experts[o].bytes;
        ++started;
    }
    read_ += started;
    return started;
}

int FilePlaces::await(uint8_t* landed, bool all, std::string& err) {
    return reads_.wait_some(visit_tickets_.data(), (int) visit_tickets_.size(), landed, all, err);
}

void FilePlaces::leave() {
    std::lock_guard<std::mutex> g(mu_);
    end_visit();
}

uint64_t FilePlaces::start_copy(int layer, int expert, uint8_t* dst, bool around) {
    const size_t o = (size_t) layer * (size_t) spec_.n_expert + (size_t) expert;
    const Expert& e = spec_.experts[o];
    int32_t p = -1;
    {
        std::lock_guard<std::mutex> g(mu_);
        p = place_of_[o];
        if (p >= 0 && ticket_[(size_t) p] != 0 && !reads_.landed(ticket_[(size_t) p])) p = -1;   // (still being read)
        if (p >= 0) ++holds_[(size_t) p];
    }
    ++copied_;
    if (p >= 0) {
        std::memcpy(dst, bytes_at(p, o), (size_t) e.bytes);
        std::lock_guard<std::mutex> g(mu_);
        --holds_[(size_t) p];
        return 0;
    }
    copied_bytes_ += e.bytes;
    return aside_.submit({e.off, e.bytes, dst, around}, /*urgent=*/true);
}

void FilePlaces::let_go(int layer, int expert) {
    std::lock_guard<std::mutex> g(mu_);
    const int32_t p = place_of_[(size_t) layer * (size_t) spec_.n_expert + (size_t) expert];
    if (p < 0 || !idle(p)) return;   // (in use: it goes by its age)
    vacate(p);
    free_.push_back(p);
}

void FilePlaces::used(int layer, const int32_t* experts, int n) {
    if (!spec_.from_card || n <= 0) return;
    std::lock_guard<std::mutex> g(mu_);
    for (int i = 0; i < n; ++i) {
        const size_t o = (size_t) layer * (size_t) spec_.n_expert + (size_t) experts[i];
        if (place_of_[o] >= 0) continue;   // (the card serves it: its place may go)
        last_[o] = tick_;
        worth_.use(o, tick_);
    }
}

uint8_t* FilePlaces::take_for(int layer, int expert) {
    const size_t o = (size_t) layer * (size_t) spec_.n_expert + (size_t) expert;
    std::lock_guard<std::mutex> g(mu_);
    // (most of the places stay the visits': a layer may need as many as there are)
    if (!spec_.from_card || place_of_[o] >= 0 || coming_ >= (owner_.size() - shut_.size()) / 4) return nullptr;
    const int32_t p = take(worth_.age(o, last_[o]));
    if (p < 0) return nullptr;
    owner_[(size_t) p] = kComing;
    ++coming_;
    return bytes_at(p, o);
}

void FilePlaces::arrived(int layer, int expert, uint8_t* at) {
    const size_t o = (size_t) layer * (size_t) spec_.n_expert + (size_t) expert;
    if (std::lock_guard<std::mutex> g(mu_); place_of_[o] < 0) {
        const int32_t p = place_at(at);
        owner_[(size_t) p] = (int32_t) o;
        place_of_[o] = p;
        --coming_;
        ++came_home_;
        return;
    }
    gave_up(at);   // a visit read it meanwhile, or it left the card twice: it has a place
}

void FilePlaces::gave_up(uint8_t* at) {
    std::lock_guard<std::mutex> g(mu_);
    const int32_t p = place_at(at);
    owner_[(size_t) p] = kFree;
    free_.push_back(p);
    --coming_;
}

bool FilePlaces::holds(int layer, int expert) const {
    std::lock_guard<std::mutex> g(mu_);
    return place_of_[(size_t) layer * (size_t) spec_.n_expert + (size_t) expert] >= 0;
}

int64_t FilePlaces::follow_ram(uint64_t avail, uint64_t floor, int64_t now_ms) {
    std::lock_guard<std::mutex> g(mu_);
    end_reads();
    shift(avail, floor, now_ms);
    return (int64_t) shut_.size();
}

int64_t FilePlaces::follow_ram() {
    uint64_t avail = 0, floor = 0;
    (void) platform::ram_guard_level(&avail, &floor);
    return follow_ram(avail, floor, now_ms());
}

void FilePlaces::shift(uint64_t avail, uint64_t floor, int64_t now_ms) {
    const int64_t by = elastic_.step(avail, floor, (uint64_t) free_.size() * stride_, now_ms);
    const auto mib = [](uint64_t b) { return (unsigned long long) (b >> 20); };
    if (by > 0 && !shut_.empty()) {
        const size_t n = std::min(shut_.size(), (size_t) ((uint64_t) by / stride_));
        for (size_t i = 0; i < n; ++i) {
            owner_[(size_t) shut_.back()] = kFree;
            free_.push_back(shut_.back());
            shut_.pop_back();
        }
        if (n > 0)
            basalt::log::info(spec_.area.c_str(), "RAM: %llu MiB free, %zu places for file experts taken again, %zu still given back",
                              mib(avail), n, shut_.size());
    }
    if (by >= 0) return;
    uint64_t back = 0;
    size_t gave = 0;
    while (back < (uint64_t) -by && owner_.size() - shut_.size() > (size_t) kLeast) {
        const int32_t p = take();
        if (p < 0) break;
        const uint64_t n = platform::discard_pages(place(p), stride_);
        if (n == 0) {
            free_.push_back(p);
            break;
        }
        owner_[(size_t) p] = kShut;
        shut_.push_back(p);
        back += n;
        ++gave;
    }
    if (gave > 0)
        basalt::log::info(spec_.area.c_str(), "RAM low: %llu MiB free near the %llu MiB guard, %zu places for file experts (%llu "
                          "MiB) given back to the system", mib(avail), mib(floor), gave, mib(back));
}

FilePlaces::Counts FilePlaces::counts() const {
    Counts c;
    c.copied = copied_.load(std::memory_order_relaxed);
    c.copied_bytes = copied_bytes_.load(std::memory_order_relaxed);
    c.busy_ms = reads_.busy_ms();
    std::lock_guard<std::mutex> g(mu_);
    c.served = served_;
    c.read = read_;
    c.read_bytes = read_bytes_;
    c.came_home = came_home_;
    c.shut = (int64_t) shut_.size();
    return c;
}

}  // namespace basalt::core
