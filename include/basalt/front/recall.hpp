// include/basalt/front/recall.hpp - pages of a long conversation read again (docs/design/recall.md). A model reaches the
// text behind its attention window only through what its layers kept of it; a page held at its old place is hardly used,
// the same page read anew beside the question is. So before a user message is read, the words it shares with the text
// behind the window find passages there, the telling words of the sentences they hit find the next ones, and all of them
// are written in front of the message.
//
// No model and no card: a function of the conversation's texts alone, so a later request with the same messages gets the
// same pages and the K/V held for it goes on. Any model, any API.
#pragma once

#include "basalt/front/json.hpp"

#include <cstdint>
#include <functional>
#include <mutex>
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
    /// `text` joins the end; its own end ends a sentence.
    void add(std::string_view text);
    const std::string& text() const { return text_; }
    /// The passages behind which the most telling words of `question` stand, directly or by way of the sentences found
    /// first, about `tokens` tokens of them: byte ranges of whole sentences, ascending, apart from each other, all
    /// begun before byte `end`.
    std::vector<std::pair<size_t, size_t>> find(std::string_view question, size_t end, int tokens) const;

private:
    static constexpr int kHead = 5;
    struct Word {
        uint32_t byte = 0, end = 0;   // its bytes
        uint32_t unit = 0;            // the place in characters (a script without spaces: two each)
        uint32_t sentence = 0;
        int32_t key = -1, head = -1;
    };
    struct Hit {
        int32_t word = 0, prev = -1;
    };
    struct Key {
        int32_t last = -1, count = 0;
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
    int32_t places(const Word& w) const;   // where the word stands; one that stands here alone: its other forms too
    std::vector<Passage> search(const std::vector<Ask>& ask, size_t most, const std::vector<int32_t>& taken, uint32_t end) const;
    std::vector<Ask> next(const Passage& p, const std::vector<Ask>& asked) const;
    size_t word_at(uint32_t unit) const;

    std::string text_;
    std::vector<Word> words_;
    std::vector<Hit> hits_;
    std::vector<Key> keys_;
    std::unordered_map<uint64_t, int32_t> dict_;
    uint32_t unit_ = 0, sentence_ = 0;
};

class Recall {
public:
    /// The tokens of a text.
    using Count = std::function<int64_t(std::string_view)>;

    /// Writes the pages into the user messages of `messages` (as a chat template takes them): the last one's, and those
    /// of an earlier one that much was read behind (a tool loop's: without them all of it would be read again). `window`:
    /// tokens the engine attends to; `tokens`: of passages a message, at most (0: none). The tokens written, about;
    /// `last`: the pages of the last user message, which the next one's request leaves out.
    int64_t apply(Json& messages, int64_t window, int tokens, const Count& count, std::string* last = nullptr);

private:
    struct Message {
        uint64_t hash = 0;
        int64_t tokens = 0;
        std::string pages;   // what the user message got when it was the last
    };
    struct Talk {
        std::vector<Message> messages;
        TextIndex index;
        std::vector<std::pair<size_t, int64_t>> ends;   // of each message: bytes of text and tokens up to there
        uint64_t used = 0;
        int64_t window = 0;
        int budget = 0;
    };
    std::mutex mu_;
    std::vector<Talk> talks_;
    uint64_t tick_ = 0;
};

}  // namespace basalt::front
