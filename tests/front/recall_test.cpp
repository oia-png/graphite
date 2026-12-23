// tests/front/recall_test.cpp - pages of a long conversation read again (recall.hpp): what is found, where it is written, and
// that a later request with the same messages gets the same pages. Host only.
#include "basalt/front/recall.hpp"

#include <cstdio>
#include <string>

using namespace basalt::front;

namespace {
int fails = 0;
#define CHECK(c) \
    do { \
        if (!(c)) { \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++fails; \
        } \
    } while (0)

// text without any telling word: every word stands everywhere
std::string filler(int sentences, int seed) {
    static const char* const words[] = {"the", "field", "was", "quiet", "and", "a", "road", "went", "along", "it", "past", "old", "trees", "to", "water"};
    std::string s;
    unsigned x = (unsigned) seed * 2654435761u + 1;
    for (int i = 0; i < sentences; ++i) {
        for (int k = 0; k < 11; ++k) {
            x = x * 1664525u + 1013904223u;
            s += words[(x >> 16) % 15];
            s += k == 10 ? ". " : " ";
        }
        if (i % 8 == 7) s += "\n";
    }
    return s;
}
Json msg(const char* role, const std::string& text) {
    Json m = Json::object();
    m["role"] = role;
    m["content"] = text;
    return m;
}
int64_t count(std::string_view s) { return (int64_t) s.size() / 4; }
bool has(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }
std::string joined(const TextIndex& x, const std::vector<std::pair<size_t, size_t>>& found) {
    std::string s;
    for (const auto& [a, b] : found) s += x.text().substr(a, b - a) + "|";
    return s;
}
}  // namespace

int main() {
    {   // a chain: only the first note shares a word with the question
        TextIndex x;
        x.add(filler(400, 1) + "The copper ledger is kept by Marta Quill. " + filler(400, 2));
        x.add(filler(300, 3) + "Marta Quill lives in the town of Osterby. " + filler(300, 4));
        x.add(filler(200, 5) + "The gate number of the town of Osterby is 7316. " + filler(500, 6));
        const auto found = x.find("What is the gate number of the town where the keeper of the copper ledger lives?", x.text().size(), 1024);
        const std::string s = joined(x, found);
        CHECK(has(s, "The copper ledger is kept by Marta Quill."));
        CHECK(has(s, "Marta Quill lives in the town of Osterby."));
        CHECK(has(s, "The gate number of the town of Osterby is 7316."));
        for (size_t i = 1; i < found.size(); ++i) CHECK(found[i - 1].second < found[i].first);
        // nothing behind `end` is given
        const size_t at = x.text().find("Marta Quill lives");
        CHECK(!has(joined(x, x.find("Who keeps the copper ledger?", at, 1024)), "lives in the town"));
        CHECK(x.find("the and a", x.text().size(), 1024).empty());   // words that stand everywhere
        CHECK(x.find("", x.text().size(), 1024).empty());
        CHECK(TextIndex().find("copper", 100, 1024).empty());
    }
    {   // other forms of a word, yo and ye, a script without spaces
        TextIndex x;
        x.add(filler(300, 7) + "Книгу учёта ведёт Марфа Кречетова. " + filler(300, 8) + "У Марфы Кречетовой дом в Заозёрске. " + filler(300, 9));
        x.add(filler(200, 10) + "\xE9\x92\xA5\xE5\x8C\x99\xE5\x9C\xA8\xE6\x8A\xBD\xE5\xB1\x89\xE9\x87\x8C\xE3\x80\x82 " + filler(300, 11));
        CHECK(has(joined(x, x.find("Кто ведет книги учета?", x.text().size(), 512)), "Марфа Кречетова"));
        CHECK(has(joined(x, x.find("Где живёт тот, кто ведёт книгу учёта?", x.text().size(), 1024)), "Заозёрске"));
        CHECK(has(joined(x, x.find("\xE6\x8A\xBD\xE5\xB1\x89", x.text().size(), 256)), "\xE9\x92\xA5\xE5\x8C\x99"));
    }
    {   // bytes that are no text, one endless word, an empty text
        TextIndex x;
        x.add(std::string("\xFF\xC3 copper \xE2\x82", 12));
        CHECK(has(joined(x, x.find("copper", x.text().size(), 256)), "copper"));   // a word that stands once tells, however few there are
        x.add("");
        x.add(filler(300, 40) + std::string(100000, 'q') + " zinc.");
        CHECK(has(joined(x, x.find("copper", x.text().size(), 64)), "copper"));
        const std::string z = joined(x, x.find("zinc", x.text().size(), 64));
        CHECK(has(z, "zinc") && z.size() < 4096);
    }
    const std::string note = "The harbour code is 5521 for Lindqvist. ";
    Json talk = Json::array();
    talk.push_back(msg("system", "You are a helpful assistant."));
    talk.push_back(msg("user", filler(60, 20) + note + filler(1200, 21)));
    talk.push_back(msg("assistant", "OK"));
    talk.push_back(msg("user", "What is the harbour code for Lindqvist?"));
    const int64_t window = 8192;
    std::string first;
    {   // the page is written in front of the message, nothing else changes
        Recall r;
        Json m = talk;
        CHECK(r.apply(m, window, 1024, count) > 0);
        first = m.at(3).get_string("content");
        CHECK(has(first, "harbour code is 5521"));
        CHECK(first.size() > 39 && first.compare(first.size() - 39, 39, "What is the harbour code for Lindqvist?") == 0);
        CHECK(m.at(0) == talk.at(0) && m.at(1) == talk.at(1) && m.at(2) == talk.at(2));
        // what the last message got, for the engine to be told where it begins
        Json said = talk;
        std::string pages = "old";
        r.apply(said, window, 1024, count, &pages);
        CHECK(said == m && first == pages + "What is the harbour code for Lindqvist?");
        said = talk;
        CHECK(r.apply(said, 1 << 20, 1024, count, &pages) == 0 && pages.empty());
        // the same again, and from another start: the same bytes
        Json m2 = talk, m3 = talk;
        r.apply(m2, window, 1024, count);
        Recall other;
        other.apply(m3, window, 1024, count);
        CHECK(m2 == m && m3 == m);
        // switched off, or all of it inside the window: untouched
        Json off = talk, inside = talk;
        CHECK(r.apply(off, window, 0, count) == 0 && r.apply(off, 0, 1024, count) == 0 && off == talk);
        CHECK(r.apply(inside, 1 << 20, 1024, count) == 0 && inside == talk);
    }
    {   // a page still inside the window is not written again
        Recall r;
        Json m = Json::array();
        m.push_back(msg("user", filler(1200, 22) + note + filler(20, 23)));
        m.push_back(msg("assistant", "OK"));
        m.push_back(msg("user", "What is the harbour code for Lindqvist?"));
        r.apply(m, window, 1024, count);
        CHECK(!has(m.at(2).get_string("content"), "5521"));
    }
    {   // the next turn: a short answer behind the message, its pages go; a tool loop behind it, they stay as they were
        Recall r;
        Json m = talk;
        r.apply(m, window, 1024, count);
        Json chat = talk;
        chat.push_back(msg("assistant", "5521"));
        chat.push_back(msg("user", "And who is it for, the harbour code?"));
        Json c = chat;
        r.apply(c, window, 1024, count);
        CHECK(c.at(3) == talk.at(3) && has(c.at(5).get_string("content"), "Lindqvist."));
        Json loop = talk;
        loop.push_back(msg("assistant", "I look it up."));
        loop.push_back(msg("tool", filler(500, 24)));
        Json l = loop;
        r.apply(l, window, 1024, count);
        CHECK(l.at(3).get_string("content") == first);   // the last user message still
        loop.push_back(msg("assistant", "Done."));
        loop.push_back(msg("user", "Thanks. Anything else on Lindqvist?"));
        Json l2 = loop, l3 = loop;
        r.apply(l2, window, 1024, count);
        CHECK(l2.at(3).get_string("content") == first && has(l2.at(7).get_string("content"), "5521"));
        Recall other;
        other.apply(l3, window, 1024, count);
        CHECK(l3 == l2);
    }
    {   // content in parts, a message without text, calls
        Recall r;
        Json m = talk;
        Json parts = Json::array(), image = Json::object(), text = Json::object();
        image["type"] = "image";
        text["type"] = "text";
        text["text"] = "What is the harbour code for Lindqvist?";
        parts.push_back(image);
        parts.push_back(text);
        m.at(3)["content"] = parts;
        m.at(2)["content"] = Json();
        r.apply(m, window, 1024, count);
        CHECK(m.at(3).get("content")->size() == 2 && has(m.at(3).get("content")->at(1).get_string("text"), "5521"));
    }
    std::printf("recall_test: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
