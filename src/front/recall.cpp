// src/front/recall.cpp - pages of a long conversation read again (recall.hpp).
#include "basalt/front/recall.hpp"

#include "basalt/front/tokens.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <set>

namespace basalt::front {
namespace {

constexpr uint32_t kPass = 246, kStep = kPass / 2;   // characters of a passage (about 64 tokens); one starts every half
constexpr int kPassTokens = 64;
constexpr uint32_t kGrow = 240;        // characters a side a passage grows by to the ends of its sentences
constexpr int kHops = 3;               // the question's words, then the words of what they found, twice
constexpr int kBeam = 3;               // passages of a hop whose words the next one asks for
constexpr int kRare = 32;              // ... those that stand at most so often
constexpr double kFade = 0.25;         // what a word counts once a passage chosen before has it
constexpr double kHeadWorth = 0.6;     // what another form of a word counts beside the word itself
constexpr size_t kCommon = 200;        // a word that stands at more than one place in kCommon tells nothing
constexpr int32_t kFew = 8;            // ... in a text built whole, which may be a few notes: and more often than this
constexpr size_t kAskHead = 1000, kAskTail = 3000;   // bytes of a long message that ask: its beginning and its end
constexpr int64_t kKeepBehind = 4096;  // tokens read behind an earlier user message that keep its pages
constexpr size_t kTalks = 2;           // conversations held
constexpr size_t kWalk = 1u << 19;     // places of the asked words one search walks in a text built whole
constexpr size_t kLook = 4096;         // ... its passages in which the words beyond that are looked up
constexpr uint64_t kMostText = 1ull << 31;   // bytes of a library: places and counts stay within 32 bits
constexpr size_t kShelves = 4096;      // messages whose passages of the library are held
constexpr size_t kNotes = 4096;        // messages whose notes are held
constexpr std::string_view kPagesHead = "From earlier in this conversation:\n";

constexpr uint64_t kFnv = 1469598103934665603ull, kFnvPrime = 1099511628211ull;
constexpr uint64_t kHeadSalt = 0x9E3779B97F4A7C15ull;
constexpr uint32_t kSkip = ~0u;

uint64_t mix(uint64_t h, uint32_t cp) {
    for (int i = 0; i < 4; ++i) h = (h ^ ((cp >> (8 * i)) & 0xffu)) * kFnvPrime;
    return h;
}

// A letter or digit in lower case; 0: ends a word; kSkip: neither (a combining mark).
uint32_t fold(uint32_t c) {
    if (c < 0x80) {
        if (c >= 'A' && c <= 'Z') return c + 32;
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ? c : 0;
    }
    if (c < 0xC0) return c == 0xAA || c == 0xB5 || c == 0xBA ? c : 0;
    if (c < 0x250) {
        if (c == 0xD7 || c == 0xF7) return 0;
        if (c < 0xDF) return c + 32;
        if (c < 0x100) return c;
        if (c == 0x178) return 0xFF;
        const bool odd_upper = (c >= 0x139 && c <= 0x148) || (c >= 0x179 && c <= 0x17E);
        if (c < 0x180) return (c & 1u) == (odd_upper ? 1u : 0u) && c != 0x138 && c != 0x149 && c != 0x17F ? c + 1 : c;
        return c;
    }
    if (c >= 0x300 && c < 0x370) return kSkip;
    if (c >= 0x370 && c < 0x400) {
        if (c == 0x37E || c == 0x387) return 0;
        if (c == 0x386) return 0x3AC;
        if (c >= 0x388 && c <= 0x38A) return c + 37;
        if (c == 0x38C) return 0x3CC;
        if (c == 0x38E || c == 0x38F) return c + 63;
        if (c >= 0x391 && c <= 0x3AB) return c + 32;
        return c == 0x3C2 ? 0x3C3 : c;
    }
    if (c >= 0x400 && c < 0x530) {
        if (c < 0x410) c += 80;
        else if (c < 0x430) c += 32;
        else if (c == 0x482) return 0;
        else if (c >= 0x483 && c <= 0x489) return kSkip;
        else if (c >= 0x4C1 && c <= 0x4CE) c += c & 1u;
        else if (c >= 0x460 && (c & 1u) == 0) c += 1;
        return c == 0x451 ? 0x435 : c;   // yo is written as ye as often as not
    }
    if (c >= 0x2000 && c < 0x2C00) return 0;     // punctuation, currency, arrows, mathematics, boxes, symbols
    if (c >= 0x3000 && c < 0x3040) return c == 0x3005 || c == 0x3007 ? c : 0;
    if (c >= 0xE000 && c < 0xF900) return 0;     // private use
    if (c >= 0xFE00 && c < 0xFE10) return kSkip;
    if (c >= 0xFE10 && c < 0xFE70) return 0;
    if (c >= 0xFF01 && c <= 0xFF5E) return fold(c - 0xFEE0);   // full width
    if (c >= 0xFF5F && c < 0xFF66) return 0;
    if (c >= 0xFFE0 && c < 0x10000) return 0;
    if (c >= 0x1F000 && c < 0x20000) return 0;   // pictures
    return c;
}

// Scripts written without spaces: a word cannot be told by its ends.
bool no_spaces(uint32_t c) {
    return (c >= 0x0E00 && c < 0x0F00) || (c >= 0x1000 && c < 0x10A0) || (c >= 0x1780 && c < 0x1800) ||
           (c >= 0x3005 && c < 0xA000) || (c >= 0xF900 && c < 0xFB00) || (c >= 0xFF66 && c < 0xFFA0) ||
           (c >= 0x20000 && c < 0x40000);
}

// The character at s[i], `n` its bytes; a byte that begins none stands for itself and ends a word.
uint32_t utf8(std::string_view s, size_t i, uint32_t& n) {
    const uint8_t b = (uint8_t) s[i];
    n = b < 0x80 ? 1 : b >= 0xC2 && b < 0xE0 ? 2 : b >= 0xE0 && b < 0xF0 ? 3 : b >= 0xF0 && b < 0xF5 ? 4 : 0;
    if (n == 1) return b;
    if (n == 0 || i + n > s.size()) {
        n = 1;
        return 0xFFFD;
    }
    uint32_t c = b & (n == 2 ? 0x1Fu : n == 3 ? 0x0Fu : 0x07u);
    for (uint32_t k = 1; k < n; ++k) {
        const uint8_t x = (uint8_t) s[i + k];
        if ((x & 0xC0) != 0x80) {
            n = 1;
            return 0xFFFD;
        }
        c = c << 6 | (x & 0x3Fu);
    }
    return c;
}

uint64_t hash_text(std::string_view s, uint64_t h) {
    for (const char c : s) h = (h ^ (uint8_t) c) * kFnvPrime;
    return h;
}

// UTF-8 text, a stray byte or two aside: not UTF-16, and not an 8-bit code page of another alphabet
bool is_text(std::string_view s) {
    if (s.substr(0, 2) == "\xFF\xFE" || s.substr(0, 2) == "\xFE\xFF") return false;
    size_t stray = 0;
    for (size_t i = 0; i < s.size();) {
        uint32_t n = 1;
        const uint32_t c = utf8(s, i, n);
        if (c == 0) return false;
        if (c == 0xFFFD && n == 1) ++stray;
        i += n;
    }
    return stray <= s.size() / 100;
}

// a tool's result, as a message of its own or written as the user's text
bool tells(const Json& m, const std::string& text) {
    const std::string role = m.get_string("role");
    return role == "tool" || (role == "user" && text.rfind("<tool_response>", 0) == 0);
}

// a user message a person wrote: not a later system or developer message a template takes as the user's (marked
// _system), and not a tool's result written as text
bool asks(const Json& m, const std::string& text) {
    return m.get_string("role") == "user" && !m.contains("_system") && !tells(m, text);
}

// a note in its file: the line begins with its line end, so one cut short spoils no other
std::string note_line(uint64_t key, const std::string& note) {
    Json line = Json::object();
    line["key"] = (int64_t) key;
    line["note"] = note;
    return '\n' + line.dump();
}

// bytes [a, b) on one line, spaces and line ends as one space
std::string one_line(const std::string& text, size_t a, size_t b) {
    std::string line;
    for (size_t k = a; k < b; ++k) {
        const char c = text[k];
        if (c == '\n' || c == '\r' || c == '\t' || c == ' ') {
            if (!line.empty() && line.back() != ' ') line += ' ';
        } else {
            line += c;
        }
    }
    return line;
}

// a message's text as the index holds it: its content, and the calls it makes
std::string text_of(const Json& m) {
    std::string out;
    const auto add = [&](const std::string& s) {
        if (s.empty()) return;
        if (!out.empty()) out += '\n';
        out += s;
    };
    if (const Json* c = m.get("content")) {
        if (c->is_string()) add(c->str());
        else if (c->is_array())
            for (const Json& p : c->items()) add(p.is_string() ? p.str() : p.get_string("text"));
    }
    if (const Json* calls = m.get("tool_calls"); calls && calls->is_array())
        for (const Json& c : calls->items()) add(c.dump());
    return out;
}

void put_before(Json& m, const std::string& pages) {
    Json* c = m.get("content");
    if (!c || c->is_null()) m["content"] = pages;
    else if (c->is_string()) c->str() = pages + c->str();
    else if (c->is_array()) {
        for (Json& p : c->items()) {
            if (Json* t = p.is_object() ? p.get("text") : nullptr; t && t->is_string()) {
                t->str() = pages + t->str();
                return;
            }
        }
        Json part = Json::object();
        part["type"] = "text";
        part["text"] = pages;
        c->items().insert(c->items().begin(), std::move(part));
    }
}

}  // namespace

template <class F>
void TextIndex::cut(std::string_view s, uint32_t byte, uint32_t& unit, uint32_t& sentence, F&& word) {
    uint64_t h = kFnv, head = 0;
    int letters = 0;
    uint32_t from = 0, to = 0, from_unit = 0, pair = 0, pair_byte = 0, pair_unit = 0;
    bool stop = false;   // a full stop behind the last word: a space makes it a sentence's end
    const auto close = [&] {
        if (letters > 0) word(h, letters >= kHead ? head ^ kHeadSalt : 0, byte + from, byte + to, from_unit, sentence);
        letters = 0;
    };
    for (size_t i = 0; i < s.size();) {
        uint32_t n = 1;
        const uint32_t cp = utf8(s, i, n), c = fold(cp);
        const uint32_t at = (uint32_t) i;
        i += n;
        if (c == kSkip) continue;
        const bool dense = c != 0 && no_spaces(c);
        const uint32_t here = unit;
        unit += dense ? 2 : 1;
        if (c == 0) {
            close();
            pair = 0;
            if (cp == '\n' || cp == 0x3002 || cp == 0xFF01 || cp == 0xFF1F || (stop && (cp == ' ' || cp == '\t' || cp == '\r' || cp == 0xA0))) {
                ++sentence;
                stop = false;
            } else if (cp == '.' || cp == '!' || cp == '?' || cp == 0x2026) {
                stop = true;
            } else if (cp != '"' && cp != '\'' && cp != ')' && cp != ']' && cp != 0xBB && cp != 0x201D && cp != 0x2019) {
                stop = false;
            }
            continue;
        }
        stop = false;
        if (dense) {
            close();
            if (pair != 0) word(mix(mix(kFnv, pair), c), 0, byte + pair_byte, byte + (uint32_t) i, pair_unit, sentence);
            pair = c;
            pair_byte = at;
            pair_unit = here;
            continue;
        }
        pair = 0;
        if (letters == 0) {
            h = kFnv;
            from = at;
            from_unit = here;
        }
        h = mix(h, c);
        to = (uint32_t) i;
        if (++letters == kHead) head = h;
    }
    close();
}

int32_t TextIndex::key_of(uint64_t hash) const {
    const auto it = hash != 0 ? dict_.find(hash) : dict_.end();
    return it == dict_.end() ? -1 : it->second;
}

int32_t TextIndex::hit(uint64_t hash, int32_t word) {
    if (hash == 0) return -1;
    const auto [it, fresh] = dict_.try_emplace(hash, (int32_t) keys_.size());
    if (fresh) keys_.emplace_back();
    Key& k = keys_[(size_t) it->second];
    hits_.push_back({word, k.last});
    k.last = (int32_t) hits_.size() - 1;
    ++k.count;
    return it->second;
}

void TextIndex::add(std::string_view text) {
    const uint32_t byte = (uint32_t) text_.size();
    text_ += text;
    text_ += '\n';
    cut(text, byte, unit_, sentence_, [&](uint64_t h, uint64_t head, uint32_t b, uint32_t, uint32_t u, uint32_t s) {
        const int32_t w = (int32_t) words_.size();
        words_.push_back({b, u, s, -1});
        const int32_t key = hit(h, w), first = hit(head, w);
        words_.back().key = key;
        keys_[(size_t) key].head = first;
    });
    ++unit_;
    ++sentence_;
}

void TextIndex::build(std::string&& text, const std::vector<Part>& parts) {
    text_ = std::move(text);
    starts_.reserve(parts.size());
    for (const Part& p : parts) starts_.push_back(p.from);
    // every part's words in order. A part begins at a passage's start with one empty step before it, so that no passage
    // holds words of two
    const auto each = [&](auto&& word) {
        unit_ = 0;
        sentence_ = 0;
        for (const Part& p : parts) {
            if (unit_ != 0) unit_ = ((unit_ + kStep - 1) / kStep + 1) * kStep;
            cut(std::string_view(text_).substr(p.from, p.bytes), p.from, unit_, sentence_, word);
            ++unit_;
            ++sentence_;
        }
    };
    const auto key = [&](uint64_t hash) {
        const auto [it, fresh] = dict_.try_emplace(hash, (int32_t) keys_.size());
        if (fresh) keys_.emplace_back();
        ++keys_[(size_t) it->second].count;
        return it->second;
    };
    size_t n = 0;   // the words; how often each stands
    each([&](uint64_t h, uint64_t head, uint32_t, uint32_t, uint32_t, uint32_t) {
        const int32_t k = key(h);
        if (head != 0) {
            const int32_t first = key(head);
            keys_[(size_t) k].head = first;
        }
        ++n;
    });
    int32_t at = 0;
    for (Key& k : keys_) {
        k.last = at;
        at += k.count;
        k.count = 0;
    }
    words_.reserve(n);
    post_.resize((size_t) at);
    const auto place = [&](int32_t k, uint32_t w) {
        Key& x = keys_[(size_t) k];
        post_[(size_t) x.last + (size_t) x.count++] = w;
    };
    each([&](uint64_t h, uint64_t head, uint32_t b, uint32_t, uint32_t u, uint32_t s) {
        const uint32_t w = (uint32_t) words_.size();
        const int32_t k = dict_.find(h)->second;
        words_.push_back({b, u, s, k});
        place(k, w);
        if (head != 0) place(keys_[(size_t) k].head, w);
    });
}

size_t TextIndex::part_of(size_t byte) const {
    return (size_t) (std::upper_bound(starts_.begin(), starts_.end(), (uint32_t) byte) - starts_.begin()) - 1;
}

size_t TextIndex::bytes() const {
    constexpr size_t kNode = 32, kBucket = 16;   // the dictionary's cost an entry and a bucket
    return text_.capacity() + words_.capacity() * sizeof(Word) + hits_.capacity() * sizeof(Hit) +
           (post_.capacity() + starts_.capacity()) * sizeof(uint32_t) + keys_.capacity() * sizeof(Key) + dict_.size() * kNode +
           dict_.bucket_count() * kBucket;
}

double TextIndex::worth(int32_t key) const {
    if (key < 0) return 0;
    const int32_t n = keys_[(size_t) key].count;
    // one that stands once tells, however short the talk; in a folder, one that stands a few times too
    if (n > (post_.empty() ? 1 : kFew) && (size_t) n * kCommon > words_.size()) return 0;
    return std::log(1.0 + (double) words_.size() / 48.0 / n);
}

int32_t TextIndex::places(const Word& w) const {
    const int32_t n = keys_[(size_t) w.key].count, head = head_of(w);
    return n > 1 || head < 0 ? n : keys_[(size_t) head].count;
}

size_t TextIndex::word_at(uint32_t unit) const {
    return (size_t) (std::partition_point(words_.begin(), words_.end(), [&](const Word& w) { return w.unit < unit; }) - words_.begin());
}

// the passages (half overlapping) by the summed worth of the words asked for, ties to the later one. One after another: a
// word a chosen passage has counts kFade times as much for the next ones, so that every telling word gets its place.
std::vector<TextIndex::Passage> TextIndex::search(const std::vector<Ask>& ask, size_t most, const std::vector<int32_t>& taken_before,
                                                  uint32_t end, uint32_t begin) const {
    struct Has {
        int32_t at, item;
        double worth;
    };
    struct Want {
        int32_t key, item;
        double worth;
    };
    std::vector<Want> want;
    for (size_t i = 0; i < ask.size(); ++i) {
        for (const auto& [key, share] : {std::pair<int32_t, double>{ask[i].key, 1.0}, {ask[i].head, kHeadWorth}}) {
            const double w = worth(key) * share;
            if (w > 0) want.push_back({key, (int32_t) i, w});
        }
    }
    // a text built whole: the rarest words find the passages; where together they stand at too many places, the commoner
    // ones are only looked up in the best of those
    size_t walked = want.size();
    if (!post_.empty()) {
        std::stable_sort(want.begin(), want.end(),
                         [&](const Want& a, const Want& b) { return keys_[(size_t) a.key].count < keys_[(size_t) b.key].count; });
        size_t sum = 0;
        for (walked = 0; walked < want.size(); ++walked) {
            sum += (size_t) keys_[(size_t) want[walked].key].count;
            if (walked > 0 && sum > kWalk) break;
        }
    }
    std::vector<Has> has;
    for (size_t i = 0; i < walked; ++i) {
        const Want& a = want[i];
        const Key& k = keys_[(size_t) a.key];
        const auto take = [&](const Word& x) {
            const int32_t p = (int32_t) (x.unit / kStep);
            has.push_back({p, a.item, a.worth});
            if (p > 0) has.push_back({p - 1, a.item, a.worth});
        };
        if (post_.empty()) {
            for (int32_t h = k.last; h >= 0; h = hits_[(size_t) h].prev)
                if (const Word& x = words_[(size_t) hits_[(size_t) h].word]; x.byte >= begin && x.byte < end) take(x);
        } else {
            for (int32_t h = k.last; h < k.last + k.count; ++h) {
                const Word& x = words_[post_[(size_t) h]];
                if (x.byte >= end) break;
                if (x.byte >= begin) take(x);
            }
        }
    }
    const auto once = [&] {   // a passage has an asked word once, at its best
        std::sort(has.begin(), has.end(), [](const Has& a, const Has& b) {
            return a.at != b.at ? a.at < b.at : a.item != b.item ? a.item < b.item : a.worth > b.worth;
        });
        has.erase(std::unique(has.begin(), has.end(), [](const Has& a, const Has& b) { return a.at == b.at && a.item == b.item; }),
                  has.end());
    };
    once();
    if (walked < want.size()) {
        std::vector<std::pair<double, int32_t>> best;   // what a passage has so far
        for (size_t i = 0; i < has.size();) {
            size_t j = i;
            double sum = 0;
            for (; j < has.size() && has[j].at == has[i].at; ++j) sum += has[j].worth;
            best.push_back({sum, has[i].at});
            i = j;
        }
        if (best.size() > kLook) {
            std::nth_element(best.begin(), best.begin() + kLook, best.end(), std::greater<>());
            best.resize(kLook);
        }
        std::sort(best.begin(), best.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
        for (size_t i = walked; i < want.size(); ++i) {
            const Want& a = want[i];
            const Key& k = keys_[(size_t) a.key];
            auto from = post_.begin() + k.last;
            const auto to = from + k.count;
            for (const auto& [sum, p] : best) {
                const uint32_t lo = (uint32_t) p * kStep;
                from = std::partition_point(from, to, [&](uint32_t w) { return words_[w].unit < lo; });
                if (from == to) break;
                const Word& x = words_[*from];
                if (x.unit < lo + kPass && x.byte >= begin && x.byte < end) has.push_back({p, a.item, a.worth});
            }
        }
        once();
    }
    struct Found {
        int32_t at;
        size_t from, to;
        double most;
    };
    std::vector<Found> found;
    for (size_t i = 0; i < has.size();) {
        size_t j = i;
        double sum = 0;
        for (; j < has.size() && has[j].at == has[i].at; ++j) sum += has[j].worth;
        found.push_back({has[i].at, i, j, sum});
        i = j;
    }
    std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.most != b.most ? a.most > b.most : a.at > b.at; });
    std::vector<double> left(ask.size(), 1.0);
    std::set<int32_t> taken(taken_before.begin(), taken_before.end());
    std::vector<Passage> out;
    while (out.size() < most) {
        const Found* best = nullptr;
        double top = 0;
        for (const Found& f : found) {
            if (best && f.most <= top) break;   // a word's worth only falls
            if (taken.count(f.at) || taken.count(f.at - 1) || taken.count(f.at + 1)) continue;
            double now = 0;
            for (size_t i = f.from; i < f.to; ++i) now += has[i].worth * left[(size_t) has[i].item];
            if (!best || now > top || (now == top && f.at > best->at)) {
                best = &f;
                top = now;
            }
        }
        if (!best) break;
        double rarest = 0;
        for (size_t i = best->from; i < best->to; ++i) {
            rarest = std::max(rarest, has[i].worth * left[(size_t) has[i].item]);
            left[(size_t) has[i].item] *= kFade;
        }
        taken.insert(best->at);
        out.push_back({best->at, top, rarest});
    }
    return out;
}

// what the next hop asks for: the rare words of the passage's best sentence that were not asked for yet
std::vector<TextIndex::Ask> TextIndex::next(const Passage& p, const std::vector<Ask>& asked) const {
    const uint32_t a = (uint32_t) p.at * kStep, b = a + kPass;
    const auto known = [&](const Word& w) {
        const int32_t head = head_of(w);
        return std::any_of(asked.begin(), asked.end(), [&](const Ask& x) { return x.key == w.key || (head >= 0 && x.head == head); });
    };
    const size_t lo = word_at(a);
    uint32_t best = 0, cur = 0;
    double top = -1, sum = 0;
    bool any = false;
    const auto end_sentence = [&] {
        if (any && sum > top) {
            top = sum;
            best = cur;
        }
        sum = 0;
        any = false;
    };
    for (size_t i = lo; i < words_.size() && words_[i].unit < b; ++i) {
        const Word& w = words_[i];
        if (w.sentence != cur) {
            end_sentence();
            cur = w.sentence;
        }
        if (!known(w)) continue;
        any = true;
        sum += std::max(worth(w.key), kHeadWorth * worth(head_of(w)));
    }
    end_sentence();
    std::vector<Ask> out;
    if (top < 0) return out;
    size_t i = lo;
    while (i > 0 && words_[i - 1].sentence >= best) --i;
    for (; i < words_.size() && words_[i].sentence <= best; ++i) {
        const Word& w = words_[i];
        if (w.sentence != best || known(w)) continue;
        const int32_t n = places(w);
        if (n > 1 && n <= kRare && std::none_of(out.begin(), out.end(), [&](const Ask& x) { return x.key == w.key; })) out.push_back({w.key, head_of(w)});
    }
    return out;
}

std::vector<std::pair<size_t, size_t>> TextIndex::find(std::string_view question, size_t end, int tokens, size_t beyond) const {
    std::vector<Ask> asked;
    uint32_t u = 0, s = 0;
    const auto ask = [&](std::string_view q) {
        cut(q, 0, u, s, [&](uint64_t h, uint64_t head, uint32_t, uint32_t, uint32_t, uint32_t) {
            const Ask x{key_of(h), key_of(head)};
            if ((x.key >= 0 || x.head >= 0) && std::none_of(asked.begin(), asked.end(), [&](const Ask& y) { return y.key == x.key && y.head == x.head; }))
                asked.push_back(x);
        });
    };
    if (question.size() > kAskHead + kAskTail) {
        ask(question.substr(0, kAskHead));
        ask(question.substr(question.size() - kAskTail));
    } else {
        ask(question);
    }
    const uint32_t stop = (uint32_t) std::min(end, text_.size()), last = std::max(stop, (uint32_t) std::min(beyond, text_.size()));
    const size_t total = (size_t) std::max(1, tokens / kPassTokens), first = std::max<size_t>(1, total / 2);
    const size_t each = std::max<size_t>(1, (total - first) / (kHops - 1));
    std::vector<Passage> got = search(asked, first, {}, stop);
    if (last > stop && !got.empty()) {
        // apart from the others: the same question asked before stands there and has all of its words
        std::vector<int32_t> taken;
        for (const Passage& p : got) taken.push_back(p.at);
        const std::vector<Passage> newest = search(asked, std::max<size_t>(1, first / 2), taken, last, stop);
        got.insert(got.end(), newest.begin(), newest.end());
    }
    std::vector<Passage> tip = got;
    for (int hop = 2; hop <= kHops && total > 1 && !tip.empty(); ++hop) {
        struct Next {
            Passage p;
            size_t by;
        };
        std::vector<int32_t> taken;
        for (const Passage& p : got) taken.push_back(p.at);
        std::vector<std::vector<Ask>> more;
        std::vector<Next> found;
        // a chain goes on from its rarest word, not from the passage with the most words
        std::stable_sort(tip.begin(), tip.end(), [](const Passage& a, const Passage& b) { return a.rarest > b.rarest; });
        for (size_t i = 0; i < tip.size() && i < (size_t) kBeam; ++i) {
            more.push_back(next(tip[i], asked));
            if (more.back().empty()) continue;
            for (const Passage& p : search(more.back(), each, taken, last)) found.push_back({p, more.size() - 1});
        }
        std::stable_sort(found.begin(), found.end(), [](const Next& a, const Next& b) { return a.p.score > b.p.score; });
        tip.clear();
        for (const Next& f : found) {
            if (tip.size() >= each) break;
            if (std::any_of(tip.begin(), tip.end(), [&](const Passage& x) { return std::abs(x.at - f.p.at) < 2; })) continue;
            tip.push_back(f.p);
            for (const Ask& x : more[f.by])
                if (std::none_of(asked.begin(), asked.end(), [&](const Ask& y) { return y.key == x.key; })) asked.push_back(x);
        }
        got.insert(got.end(), tip.begin(), tip.end());
    }
    // whole sentences, ascending, touching ones joined
    std::sort(got.begin(), got.end(), [](const Passage& a, const Passage& b) { return a.at < b.at; });
    std::vector<std::pair<size_t, size_t>> out;
    for (const Passage& p : got) {
        const uint32_t a = (uint32_t) p.at * kStep, b = a + kPass;
        size_t i = word_at(a), j = word_at(b);
        if (i >= words_.size() || j <= i) continue;
        --j;
        while (i > 0 && words_[i - 1].sentence == words_[i].sentence && a - std::min(a, words_[i - 1].unit) <= kGrow) --i;
        while (j + 1 < words_.size() && words_[j + 1].sentence == words_[j].sentence && words_[j + 1].unit - std::min(b, words_[j + 1].unit) <= kGrow) ++j;
        // up to the next word: the sentence's own stop and quotes with it
        size_t to = j + 1 < words_.size() ? words_[j + 1].byte : text_.size();
        const size_t from = words_[i].byte;
        bool apart = false;   // the passage before is of another part
        if (!starts_.empty()) {
            const size_t part = part_of(from);
            if (part + 1 < starts_.size()) to = std::min<size_t>(to, starts_[part + 1] - 1);
            apart = !out.empty() && out.back().first < starts_[part];
        }
        while (to > from && (text_[to - 1] == ' ' || text_[to - 1] == '\n' || text_[to - 1] == '\r' || text_[to - 1] == '\t')) --to;
        if (!out.empty() && !apart && from <= out.back().second + 1) out.back().second = std::max(out.back().second, to);
        else out.push_back({from, to});
    }
    return out;
}

bool Recall::load(const std::string& dir, std::string& err, Library* stats) {
    namespace fs = std::filesystem;
    const auto t0 = std::chrono::steady_clock::now();
    const std::string where = "recall-dir " + dir + ": ";
    const fs::path root(dir);
    std::error_code ec;
    if (!fs::is_directory(root, ec)) {
        err = where + "no such folder";
        return false;
    }
    struct File {
        std::string order, name;   // its path under the folder, and that without the extension
        fs::path path;
        uintmax_t bytes = 0;
    };
    const auto utf = [](const fs::path& p) {
        const auto s = p.generic_u8string();
        return std::string(s.begin(), s.end());
    };
    std::vector<File> files;
    uint64_t total = 0;
    fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec), done;
    for (; !ec && it != done; it.increment(ec)) {
        try {
            std::string ext = utf(it->path().extension());
            for (char& c : ext) c = (char) std::tolower((unsigned char) c);
            std::error_code e;
            if ((ext != ".txt" && ext != ".md") || !it->is_regular_file(e)) continue;
            const fs::path rel = it->path().lexically_relative(root);
            File f{utf(rel), utf(fs::path(rel).replace_extension()), it->path(), it->file_size(e)};
            if (e || f.bytes == 0) {
                log::warn("basalt recall", "%s is %s, left out", f.order.c_str(), e ? "unreadable" : "empty");
                continue;
            }
            total += (uint64_t) f.bytes + 1;
            files.push_back(std::move(f));
        } catch (const std::exception&) {   // a name that is not valid UTF-16 has no UTF-8 form
            log::warn("basalt recall", "a file whose name is not valid Unicode is left out");
        }
    }
    if (ec) {
        err = where + "cannot be listed: " + ec.message();
        return false;
    }
    if (total > kMostText) {
        err = where + std::to_string(total) + " bytes of text, the index takes " + std::to_string(kMostText);
        return false;
    }
    std::sort(files.begin(), files.end(), [](const File& a, const File& b) { return a.order < b.order; });
    std::string text;
    text.reserve((size_t) total);
    std::vector<TextIndex::Part> parts;
    parts.reserve(files.size());
    for (File& f : files) {
        const size_t at = text.size();
        std::ifstream in(f.path, std::ios::binary);
        if (in) {
            text.resize(at + (size_t) f.bytes);
            in.read(&text[at], (std::streamsize) f.bytes);
            text.resize(in.bad() ? at : at + (size_t) in.gcount());
        }
        if (text.compare(at, 3, "\xEF\xBB\xBF") == 0) text.erase(at, 3);
        if (text.size() == at) {
            log::warn("basalt recall", "%s is unreadable or empty, left out", f.order.c_str());
            continue;
        }
        if (!is_text(std::string_view(text).substr(at))) {
            log::warn("basalt recall", "%s is not UTF-8 text, left out", f.order.c_str());
            text.resize(at);
            continue;
        }
        parts.push_back({(uint32_t) at, (uint32_t) (text.size() - at)});
        names_.push_back(std::move(f.name));
        text += '\n';
    }
    Library l;
    l.files = names_.size();
    l.bytes = text.size() - names_.size();
    library_.build(std::move(text), parts);
    l.words = library_.words();
    l.ram = library_.bytes();
    for (const std::string& n : names_) l.ram += sizeof(std::string) + n.capacity();
    l.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    log::info("basalt recall", "library %s: %zu files, %zu bytes, %zu words, read in %.0f ms, index %zu MiB", dir.c_str(), l.files,
              l.bytes, l.words, l.ms, l.ram >> 20);
    if (stats) *stats = l;
    return true;
}

std::string Recall::library(std::string_view question, int tokens) const {
    std::string out;
    if (names_.empty() || tokens <= 0) return out;
    for (const auto& [a, b] : library_.find(question, library_.text().size(), tokens)) {
        out += "[" + names_[library_.part_of(a)] + "] ..." + one_line(library_.text(), a, b) + "...\n";
    }
    if (out.empty()) return out;
    return utf8_clean("From the library:\n" + out + "\n", nullptr);
}

bool Recall::hold_note(uint64_t key, const std::string& note) {
    if (!notes_.try_emplace(key, note).second) return false;
    note_order_.push_back(key);
    while (note_order_.size() > kNotes) {
        notes_.erase(note_order_.front());
        note_order_.pop_front();
    }
    return true;
}

void Recall::notes_in(const std::string& path) {
    namespace fs = std::filesystem;
    std::lock_guard<std::mutex> lk(mu_);
    std::error_code ec;
    fs::create_directories(fs::path(path).parent_path(), ec);
    size_t lines = 0;
    {
        std::ifstream f(path, std::ios::binary);
        for (std::string line; std::getline(f, line);) {
            if (line.empty()) continue;
            ++lines;
            Json one;
            std::string err;
            if (Json::parse(line, one, err) && one.get("key") && one.get("note")) hold_note((uint64_t) one.get_int("key"), one.get_string("note"));
        }
    }
    notes_path_ = path;
    if (lines <= notes_.size()) return;
    // more lines than notes held (old ones, one cut short): the file anew
    const std::string next = path + ".tmp";
    std::ofstream f(next, std::ios::binary);
    for (const uint64_t key : note_order_) f << note_line(key, notes_[key]);
    f.close();
    if (f) fs::rename(next, path, ec);
    else fs::remove(next, ec);
}

void Recall::keep_note(uint64_t key, std::string note) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!hold_note(key, note) || notes_path_.empty()) return;
    std::ofstream f(notes_path_, std::ios::binary | std::ios::app);
    f << note_line(key, note);
    f.close();
    if (!f) log::warn("basalt recall", "a note is not kept over a restart: %s cannot be written", notes_path_.c_str());
}

std::optional<std::string> Recall::kept_note(uint64_t key) {
    std::lock_guard<std::mutex> lk(mu_);
    const auto held = notes_.find(key);
    if (held == notes_.end()) return std::nullopt;
    return held->second;
}

int64_t Recall::apply(Json& messages, int64_t window, int tokens, const Count& count, std::string* last_pages, Side* side, bool write_pages,
                      int64_t shelf_most) {
    if (last_pages) last_pages->clear();
    if (side) *side = Side{};
    if (tokens <= 0 || !messages.is_array() || (window <= 0 && !has_library())) return 0;
    std::vector<std::string> texts;
    size_t bytes = 0;
    for (const Json& m : messages.items()) {
        texts.push_back(text_of(m));
        bytes += texts.back().size();
    }

    std::lock_guard<std::mutex> lk(mu_);
    // the library's passages of each user message: a function of its text, so every request writes them the same
    std::vector<Shelf> shelf(texts.size());
    if (has_library()) {
        int64_t shelved = 0;
        size_t dropped = 0;
        for (size_t i = 0; i < texts.size(); ++i) {
            if (texts[i].empty() || !asks(messages.at(i), texts[i])) continue;
            const uint64_t key = hash_text(texts[i], mix(kFnv, (uint32_t) tokens));
            auto held = shelves_.find(key);
            if (held == shelves_.end()) {
                if (shelves_.size() >= kShelves) shelves_.clear();
                Shelf s;
                s.pages = library(texts[i], tokens);
                s.tokens = s.pages.empty() ? 0 : count(s.pages);
                held = shelves_.emplace(key, std::move(s)).first;
            }
            // an earlier message keeps what it had: whether one fits depends on nothing behind it
            if (shelf_most > 0 && shelved + held->second.tokens > shelf_most) {
                ++dropped;
                continue;
            }
            shelf[i] = held->second;
            shelved += shelf[i].tokens;
            bytes += shelf[i].pages.size();
        }
        if (dropped > 0)
            log::warn("basalt recall", "the library's passages take %lld of at most %lld tokens: %zu messages go without",
                      (long long) shelved, (long long) shelf_most, dropped);
    }
    // the conversation's pages: only of one longer than the window. A token takes a byte at least, so a short
    // conversation costs one pass over its lengths
    const bool longer = window > 0 && (int64_t) bytes > window;
    if (!longer && !has_library()) return 0;
    std::vector<uint64_t> hashes;
    for (size_t i = 0; longer && i < texts.size(); ++i)
        hashes.push_back(hash_text(texts[i], hash_text(messages.at(i).get_string("role"), i ? hashes.back() : kFnv)));

    // the held conversation these messages go on from: the same texts, in the same order, from the start
    Talk* talk = nullptr;
    for (Talk& t : talks_) {
        if (!longer) break;
        if (t.window != window || t.budget != tokens || t.messages.size() > hashes.size()) continue;
        if (t.messages.empty() || t.messages.back().hash != hashes[t.messages.size() - 1]) continue;
        if (!talk || t.messages.size() > talk->messages.size()) talk = &t;
    }
    if (!talk && longer) {
        if (talks_.size() < kTalks) talks_.emplace_back();
        talk = &*std::min_element(talks_.begin(), talks_.end(), [](const Talk& a, const Talk& b) { return a.used < b.used; });
        *talk = Talk{};
        talk->window = window;
        talk->budget = tokens;
    }
    if (talk) talk->used = ++tick_;
    for (size_t i = talk ? talk->messages.size() : texts.size(); i < texts.size(); ++i) {
        Message m;
        m.hash = hashes[i];
        m.library = shelf[i].tokens;
        m.tokens = count(texts[i]) + m.library;   // the library's passages stay in the prompt
        const int64_t before = talk->ends.empty() ? 0 : talk->ends.back().second;
        const int64_t behind = before + m.tokens - window;   // tokens of the talk that this message's end leaves outside
        if (asks(messages.at(i), texts[i]) && behind > 0 && !talk->index.text().empty()) {
            // the byte where the window begins: inside a message by its share of tokens
            size_t end = talk->index.text().size(), at = 0;
            int64_t t0 = 0;
            for (size_t k = 0; k < talk->ends.size(); ++k) {
                const auto [b, t] = talk->ends[k];
                if (t >= behind) {
                    // the library's passages stand in front of the message's own text, the only one the index holds
                    const int64_t lead = t0 + talk->messages[k].library;
                    const double share = (double) std::max<int64_t>(0, behind - lead) / (double) std::max<int64_t>(1, t - lead);
                    end = std::min(end, at + (size_t) ((double) (b - at) * share));
                    break;
                }
                at = b;
                t0 = t;
            }
            // pages that are only read alone need every step of a chain, also one in the text the model sees well
            const auto found = talk->index.find(texts[i], end, tokens, write_pages ? 0 : talk->index.text().size());
            for (const auto& [a, b] : found) m.pages += "..." + one_line(talk->index.text(), a, b) + "...\n";
            if (!m.pages.empty()) m.pages = std::string(kPagesHead) + m.pages + "\n";
        }
        talk->index.add(texts[i]);
        talk->ends.push_back({talk->index.text().size(), before + m.tokens});
        talk->messages.push_back(std::move(m));
    }
    int64_t written = 0;
    size_t last = texts.size();
    for (size_t i = texts.size(); i-- > 0 && last == texts.size();)
        if (asks(messages.at(i), texts[i])) last = i;
    // a text right behind a tool's result is a step of a tool loop, a client's reminder as a rule: nothing is read alone for it
    const bool alone = side && !(texts.size() > 1 && tells(messages.at(texts.size() - 2), texts[texts.size() - 2]));
    for (size_t i = 0; i < texts.size(); ++i) {
        std::string pages = talk && write_pages ? talk->messages[i].pages : std::string();
        std::string note;
        if (talk && asks(messages.at(i), texts[i])) {
            const uint64_t key = mix(hashes[i], (uint32_t) window) | 1;
            const auto held = notes_.find(key);
            if (held != notes_.end()) note = held->second;
            else if (alone && i + 1 == texts.size() && !talk->messages[i].pages.empty()) {
                const std::string& all = talk->messages[i].pages;   // the lines between the heading and the empty one
                *side = {key, all.substr(kPagesHead.size(), all.size() - kPagesHead.size() - 2), texts[i]};
            }
        }
        if (!pages.empty() && i != last) {   // an earlier message keeps its pages where dropping them would cost more than they take
            size_t to = i + 1;
            while (to < texts.size() && !asks(messages.at(to), texts[to])) ++to;
            if (talk->ends[to - 1].second - talk->ends[i].second < kKeepBehind) pages.clear();
        }
        if (shelf[i].pages.empty() && pages.empty() && note.empty()) continue;
        // the library's first: they stay, so what the next request leaves out stands behind them
        put_before(messages.at(i), shelf[i].pages + pages + note);
        if (i == last && last_pages) *last_pages = pages;
        written += shelf[i].tokens + (pages.empty() ? 0 : count(pages)) + (note.empty() ? 0 : count(note));
    }
    return written;
}

}  // namespace basalt::front
