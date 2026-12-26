// include/basalt/front/recall.hpp - pages of a long conversation read again (docs/design/recall.md). A model reaches the
// text behind its attention window only through what its layers kept of it; a page held at its old place is hardly used,
// the same page read anew beside the question is. So before a user message is read, the words it shares with the text
// behind the window find passages there, the telling words of the sentences they hit find the next ones, and all of them
// are written in front of the message.
//
// A library, a folder of texts that are no part of the conversation, is searched the same way: every user message gets
// the passages its words point to, each with the file it is from.
//
// No model and no card: a function of the conversation's texts and the library alone, so a later request with the same
// messages gets the same pages and the K/V held for it goes on. Any model, any API.
#pragma once

#include "basalt/front/json.hpp"

#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace basalt::front {

/// The words of a growing text and where they stand. Letters are folded (case; the Russian yo as ye); a word of five
/// letters and more is also known by its first five, so an inflected form finds the others; a script without spaces is
/// indexed by pairs of characters.
class TextIndex {
public:
    /// A part of a text given whole: `bytes` of it from byte `from`.
    struct Part {
        uint32_t from = 0, bytes = 0;
    };

    /// `text` joins the end; its own end ends a sentence.
    void add(std::string_view text);
    /// The whole text at once, of parts that stand apart: each is followed by one byte that belongs to none, and no
    /// passage holds words of two. Everything is counted first and laid into arrays of its size, the places of a word
    /// side by side, and a search walks the places of the rarer words only where the asked ones stand at very many.
    /// On an empty index, which takes nothing afterwards.
    void build(std::string&& text, const std::vector<Part>& parts);
    size_t words() const { return words_.size(); }
    /// The part of a text built whole that byte `byte` is of.
    size_t part_of(size_t byte) const;
    size_t bytes() const;   // the memory held, about
    const std::string& text() const { return text_; }
    /// The passages behind which the most telling words of `question` stand, directly or by way of the sentences found
    /// first, about `tokens` tokens of them: byte ranges of whole sentences, ascending, apart from each other, all
    /// begun before byte `end`. `beyond` > end: when there are any, up to a quarter more that begin before `beyond`, and
    /// the sentences lead on to passages there too.
    std::vector<std::pair<size_t, size_t>> find(std::string_view question, size_t end, int tokens, size_t beyond = 0) const;

private:
    static constexpr int kHead = 5;
    struct Word {
        uint32_t byte = 0;       // where it begins
        uint32_t unit = 0;       // the place in characters (a script without spaces: two each)
        uint32_t sentence = 0;
        int32_t key = -1;
    };
    struct Hit {
        int32_t word = 0, prev = -1;
    };
    struct Key {
        int32_t last = -1;    // of a text that grows: its newest hit; of a text built whole: its first place in post_
        int32_t count = 0;
        int32_t head = -1;    // the key of its first letters
    };
    struct Ask {
        int32_t key = -1, head = -1;
    };
    struct Passage {
        int32_t at = 0;
        double score = 0;
        double rarest = 0;   // what its most telling word counted when it was chosen
    };
    // one text's words, given to `word(hash, head hash or 0, byte, end, unit, sentence)`
    template <class F> static void cut(std::string_view text, uint32_t byte, uint32_t& unit, uint32_t& sentence, F&& word);
    int32_t key_of(uint64_t hash) const;
    int32_t hit(uint64_t hash, int32_t word);
    double worth(int32_t key) const;   // 0: it stands everywhere, or nowhere
    int32_t head_of(const Word& w) const { return keys_[(size_t) w.key].head; }
    int32_t places(const Word& w) const;   // where the word stands; one that stands here alone: its other forms too
    std::vector<Passage> search(const std::vector<Ask>& ask, size_t most, const std::vector<int32_t>& taken, uint32_t end,
                                uint32_t begin = 0) const;
    std::vector<Ask> next(const Passage& p, const std::vector<Ask>& asked) const;
    size_t word_at(uint32_t unit) const;

    std::string text_;
    std::vector<Word> words_;
    std::vector<Hit> hits_;             // of a text that grows: each word's places, linked from the newest
    std::vector<uint32_t> post_;        // of a text built whole: each word's places, side by side, ascending
    std::vector<uint32_t> starts_;      // of a text built whole: where each part begins
    std::vector<Key> keys_;
    std::unordered_map<uint64_t, int32_t> dict_;
    uint32_t unit_ = 0, sentence_ = 0;
};

class Recall {
public:
    /// The tokens of a text.
    using Count = std::function<int64_t(std::string_view)>;

    /// What a library holds and what reading it took.
    struct Library {
        size_t files = 0, bytes = 0, words = 0, ram = 0;
        double ms = 0;
    };

    /// Every .txt and .md file under `dir`, in the order of their paths, as one index of its own; once, before the first
    /// apply. A file that cannot be read, is empty, is not UTF-8 or has a name that is not Unicode is left out with a
    /// warning. False with `err`: no such folder, or more text than the index takes.
    bool load(const std::string& dir, std::string& err, Library* stats = nullptr);
    bool has_library() const { return !names_.empty(); }
    /// The library's passages for `question`, about `tokens` tokens of them, each with its file's name, as they are
    /// written in front of a message; empty when nothing is found.
    std::string library(std::string_view question, int tokens) const;

    /// The pages found for the last message, when they can be read alone for a note of it (docs/design/side-reading.md).
    struct Side {
        uint64_t key = 0;       // under which the note is kept; 0: nothing to read alone
        std::string pages;      // the passages found, a line each
        std::string question;   // the message's own text
    };

    /// Writes into the user messages of `messages` (as a chat template takes them) that a person wrote (no tool result
    /// written as text, none marked _system) the library's passages, every one's, and then the pages of the conversation: the last one's, and those of an earlier one that much was read behind (a
    /// tool loop's: without them all of it would be read again). `window`: tokens the engine attends to (0: all, no
    /// pages of the conversation); `tokens`: of passages a message from each of the two, at most (0: none). The tokens
    /// written, about; `last`: the conversation's pages of the last user message, which the next one's request leaves out.
    /// A message's kept note follows its pages in every request. `side`: what to read alone, when the last message asks,
    /// stands behind no tool's result, pages were found for it and no note is kept yet. `write_pages` false: the pages are
    /// only looked for, where some are found behind the newest `window` tokens, and the prompt gets the notes alone.
    /// `shelf_most`: tokens the library's passages of all messages may take together (0: no bound); a message whose
    /// passages would pass it, after those of the messages before it, gets none.
    int64_t apply(Json& messages, int64_t window, int tokens, const Count& count, std::string* last = nullptr, Side* side = nullptr,
                  bool write_pages = true, int64_t shelf_most = 0);
    /// Keeps the note of the message `side` was asked for, as it is written (empty: it has none). The first one stays.
    void keep_note(uint64_t key, std::string note);
    /// That message's note; none when it was not asked for.
    std::optional<std::string> kept_note(uint64_t key);
    /// The notes are kept in the file `path` too, and the ones it holds are known from here on: a conversation whose K/V
    /// outlives the server is written as it was.
    void notes_in(const std::string& path);

private:
    struct Message {
        uint64_t hash = 0;
        int64_t tokens = 0;
        int64_t library = 0;   // ... of them the library's passages, which stand in front of its text
        std::string pages;     // what the user message got when it was the last
    };
    struct Talk {
        std::vector<Message> messages;
        TextIndex index;
        std::vector<std::pair<size_t, int64_t>> ends;   // of each message: bytes of text and tokens up to there
        uint64_t used = 0;
        int64_t window = 0;
        int budget = 0;
    };
    struct Shelf {
        std::string pages;
        int64_t tokens = 0;
    };
    bool hold_note(uint64_t key, const std::string& note);   // false: that message has one
    std::unordered_map<uint64_t, std::string> notes_;   // by the conversation up to their message
    std::deque<uint64_t> note_order_;    // oldest first
    std::string notes_path_;             // their file (empty: none)
    TextIndex library_;                  // the folder's texts; does not change after load
    std::vector<std::string> names_;     // of its files, one a part of the index
    std::unordered_map<uint64_t, Shelf> shelves_;   // what a message got from the library, by its text and budget
    std::mutex mu_;
    std::vector<Talk> talks_;
    uint64_t tick_ = 0;
};

}  // namespace basalt::front
