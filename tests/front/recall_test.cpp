// tests/front/recall_test.cpp - pages of a long conversation read again (recall.hpp): what is found, where it is written, and
// that a later request with the same messages gets the same pages; the same of a library of files. Host only.
#include "basalt/front/recall.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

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
void write(const std::filesystem::path& p, const std::string& text) {
    std::filesystem::create_directories(p.parent_path());
    std::ofstream(p, std::ios::binary) << text;
}
// sentences of words of a vocabulary of 1,500, each of which stands at many places but tells a little
std::string babble(size_t bytes, unsigned& x) {
    std::string s;
    for (int k = 0; s.size() < bytes; ++k) {
        x = x * 1664525u + 1013904223u;
        const unsigned w = (x >> 8) % 1500;
        s += 'v';
        for (unsigned v = w, i = 0; i < 3; ++i, v /= 12) s += (char) ('a' + v % 12);
        s += k % 11 == 10 ? ". " : " ";
    }
    return s;
}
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
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "basalt_recall_test";
    fs::remove_all(dir);
    const std::string question = "What is the harbour code for Lindqvist?";
    {   // a text of one part built whole finds what one that grew finds
        const std::string one = filler(400, 1) + "The copper ledger is kept by Marta Quill. " + filler(700, 2) +
                                "Marta Quill lives in the town of Osterby. " + filler(300, 4);
        const std::string q = "Where does the keeper of the copper ledger live?";
        TextIndex grown, whole;
        grown.add(one);
        whole.build(one + "\n", {{0, (uint32_t) one.size()}});
        CHECK(grown.text() == whole.text() && grown.words() == whole.words());
        const std::string got = joined(grown, grown.find(q, grown.text().size(), 1024));
        CHECK(has(got, "town of Osterby") && got == joined(whole, whole.find(q, whole.text().size(), 1024)));
        // a passage holds words of one part only, though the next begins right behind it
        TextIndex parts;
        parts.build("alpha zinc\ncopper beta\n", {{0, 10}, {11, 11}});
        const auto found = parts.find("zinc copper", parts.text().size(), 1024);
        CHECK(found.size() == 2 && joined(parts, found) == "alpha zinc|copper beta|");
    }
    {   // a missing folder, an empty one
        Recall r;
        std::string err;
        CHECK(!r.load((dir / "none").string(), err) && has(err, "no such folder"));
        fs::create_directories(dir / "empty");
        write(dir / "empty" / "zero.txt", "");
        Recall::Library l;
        CHECK(r.load((dir / "empty").string(), err, &l) && l.files == 0 && l.words == 0 && !r.has_library());
        Json m = Json::array();
        m.push_back(msg("user", question));
        const Json was = m;
        CHECK(r.apply(m, 0, 1024, count) == 0 && m == was && r.library(question, 1024).empty());
    }
    write(dir / "books" / "tales" / "harbour.md", "\xEF\xBB\xBF" + filler(300, 50) + note + filler(300, 51));
    write(dir / "books" / "a.txt", filler(300, 52) + "Lindqvist was born in Osterby. " + filler(10, 53));
    write(dir / "books" / "skip.json", "Lindqvist zzz. ");
    {
        Recall r;
        std::string err;
        Recall::Library l;
        CHECK(r.load((dir / "books").string(), err, &l) && l.files == 2 && l.words > 0 && l.ram > l.bytes);
        // the first message of a short conversation, without a window: each passage with its file's name
        Json m = Json::array();
        m.push_back(msg("system", "You are a helpful assistant."));
        m.push_back(msg("user", question));
        std::string droppable = "old";
        CHECK(r.apply(m, 0, 1024, count, &droppable) > 0 && droppable.empty());
        const std::string asked = m.at(1).get_string("content");
        CHECK(asked.rfind("From the library:\n", 0) == 0 && asked.compare(asked.size() - question.size(), question.size(), question) == 0);
        CHECK(has(asked, "[tales/harbour] ...") && has(asked, "harbour code is 5521") && has(asked, "[a] ...") && !has(asked, "zzz"));
        CHECK(!has(asked, "\xEF\xBB\xBF") && !has(asked, "earlier in this conversation"));
        // the next turn: what stood in front of the first message stands there byte for byte
        m = Json::array();
        m.push_back(msg("system", "You are a helpful assistant."));
        m.push_back(msg("user", question));
        m.push_back(msg("assistant", "5521"));
        m.push_back(msg("user", "Where was Lindqvist born?"));
        Json again = m;
        r.apply(m, 0, 1024, count);
        CHECK(m.at(1).get_string("content") == asked && has(m.at(3).get_string("content"), "born in Osterby"));
        Recall other;
        other.load((dir / "books").string(), err);
        other.apply(again, 0, 1024, count);
        CHECK(again == m);
        Json off = m;
        CHECK(r.apply(off, 0, 0, count) == 0 && off == m);
    }
    {   // both kinds: the library's first and kept, the conversation's behind it and left out next time
        Recall r;
        std::string err;
        r.load((dir / "books").string(), err);
        const std::string own = "The harbour code of Lindqvist was changed to 9907. ";
        Json m = Json::array();
        m.push_back(msg("user", filler(60, 60) + own + filler(1200, 61)));
        m.push_back(msg("assistant", "OK"));
        m.push_back(msg("user", question));
        Json next = m;
        std::string droppable;
        r.apply(m, window, 1024, count, &droppable);
        const std::string got = m.at(2).get_string("content");
        const size_t lib = got.find("From the library:\n"), second = got.find("From earlier in this conversation:\n");
        CHECK(lib == 0 && second != std::string::npos && has(got.substr(second), "9907") && has(got.substr(0, second), "5521"));
        CHECK(!droppable.empty() && got == got.substr(0, second) + droppable + question);
        next.push_back(msg("assistant", "9907"));
        next.push_back(msg("user", "Thanks."));
        r.apply(next, window, 1024, count);
        CHECK(next.at(2).get_string("content") == got.substr(0, second) + question);
    }
    {   // about 20 MB of words that stand at very many places, one needle: the bounded search finds it
        unsigned x = 7;
        for (int i = 0; i < 40; ++i) {
            std::string s = babble(500000, x);
            if (i == 23) s.insert(s.find(". ", 200000) + 2, "The vault of Quillfeather opens with vaaa vbaa vcaa at midnight. ");
            write(dir / "big" / ("part" + std::to_string(100 + i) + ".txt"), s);
        }
        Recall r;
        std::string err;
        Recall::Library l;
        CHECK(r.load((dir / "big").string(), err, &l) && l.files == 40 && l.bytes > 19000000);
        std::string q = "Which vault does Quillfeather open at midnight?";
        CHECK(has(r.library(q, 1024), "[part123] ...") && has(r.library(q, 1024), "vault of Quillfeather"));
        unsigned y = 99;
        q += " " + babble(2500, y);   // some 500 words of about 2,000 places each: more than one search walks
        const std::string got = r.library(q, 1024);
        CHECK(has(got, "vault of Quillfeather"));
        CHECK(got == r.library(q, 1024) && got.size() < 20000);
    }
    {   // a few notes: a word that stands twice still tells
        write(dir / "tiny" / "note.txt", "Lindqvist keeps the harbour code in the desk. The harbour code of Lindqvist is 5521. ");
        Recall r;
        std::string err;
        CHECK(r.load((dir / "tiny").string(), err) && has(r.library(question, 1024), "is 5521"));
    }
    {   // files that are no UTF-8 text, and a name that has no UTF-8 form, are left out
        write(dir / "enc" / "good.txt", "Lindqvist \xD0\xBA\xD0\xBE\xD0\xB4 5521. ");
        write(dir / "enc" / "wide.txt", std::string("\xFF\xFEL\0i\0n\0", 8));
        write(dir / "enc" / "bare.txt", std::string("L\0i\0n\0", 6));
        write(dir / "enc" / "ansi.txt", "\xCF\xEE\xF0\xF2 \xEA\xEE\xE4 5521. ");
#ifdef _WIN32
        write(dir / "enc" / fs::path(L"cut\xD83D.txt"), "zinc. ");
#endif
        Recall r;
        std::string err;
        Recall::Library l;
        CHECK(r.load((dir / "enc").string(), err, &l) && l.files == 1 && has(r.library("Lindqvist?", 256), "[good] ..."));
    }
    {   // what no person wrote gets no passages, and a tool result as text does not take the question's pages from it
        Recall r;
        std::string err;
        r.load((dir / "books").string(), err);
        Json m = Json::array();
        m.push_back(msg("user", "<tool_response>\n" + question + "\n</tool_response>"));
        Json late = msg("user", question);
        late["_system"] = true;
        m.push_back(late);
        const Json was = m;
        CHECK(r.apply(m, 0, 1024, count) == 0 && m == was);
        Recall pages;
        Json asked = talk;
        pages.apply(asked, window, 1024, count);
        Json loop = talk;
        loop.push_back(msg("assistant", "I look it up."));
        loop.push_back(msg("user", "<tool_response>\n" + filler(500, 24) + "\n</tool_response>"));
        Json l = loop;
        std::string droppable;
        pages.apply(l, window, 1024, count, &droppable);
        CHECK(l.at(3) == asked.at(3) && l.at(5) == loop.at(5) && !droppable.empty());
    }
    {   // the window's edge inside a message that carries passages of the library: its own text begins behind them
        Recall r;
        std::string err;
        r.load((dir / "books").string(), err);
        const std::string ask = "Who keeps the copper ledger?";
        const std::string own = "The copper ledger is kept by Marta Quill. " + filler(20, 70) + question;
        const int64_t passages = count(r.library(own, 1024)), text = count(own);
        const auto with_edge = [&](int64_t behind) {   // the tokens of the talk the window does not reach
            Json m = Json::array();
            m.push_back(msg("user", own));
            m.push_back(msg("assistant", "OK"));
            m.push_back(msg("user", ask));
            r.apply(m, passages + text + count(ask) - behind, 1024, count);
            return m.at(2).get_string("content");
        };
        CHECK(passages > 40);
        CHECK(!has(with_edge(passages / 2), "Marta"));   // among the passages: all of the text is still attended
        CHECK(has(with_edge(passages + text / 2), "kept by Marta Quill"));
    }
    {   // read alone, a chain is found whole wherever its steps stand, also behind questions that share the words of this one
        const std::string keeper = "The copper ledger is kept by Marta Quill. ", town = "Marta Quill lives in the town of Osterby. ",
                          gate = "The gate number of the town of Osterby is 48213. ";
        const std::string ask = "Who keeps the copper ledger, in which town does that person live, and what is the gate number of that town?";
        const auto pages_of = [&](const std::string& old, const std::string& newest, bool write) {
            Json m = Json::array();
            m.push_back(msg("user", filler(400, 81) + old + filler(400, 82)));
            m.push_back(msg("assistant", "OK"));
            m.push_back(msg("user", filler(20, 83) + newest + filler(20, 84)));
            for (const char* other : {"tin", "zinc", "lead", "iron", "brass"}) {
                std::string same = ask;
                same.replace(same.find("copper"), 6, other);
                m.push_back(msg("assistant", "Nobody."));
                m.push_back(msg("user", same));
            }
            m.push_back(msg("assistant", "Nobody."));
            m.push_back(msg("user", ask));
            Recall r;
            Recall::Side side;
            std::string pages;
            r.apply(m, count(filler(20, 83) + newest + filler(20, 84)) + 400, 1024, count, &pages, &side, write);
            return write ? pages : side.pages;
        };
        const std::vector<std::pair<std::string, std::string>> cuts = {
            {keeper + town + gate, ""}, {town + gate, keeper}, {keeper + gate, town}, {keeper + town, gate}, {gate, keeper + town}};
        for (const auto& [old, newest] : cuts) {
            const std::string got = pages_of(old, newest, false);
            CHECK(has(got, "kept by Marta Quill") && has(got, "lives in the town of Osterby") && has(got, "is 48213"));
        }
        // pages written into the prompt are of the old text alone
        const std::string written = pages_of(keeper + gate, town, true);
        CHECK(has(written, "kept by Marta Quill") && !has(written, "lives in the town of Osterby"));
    }
    {   // a model that sees all of its past: the pages are only looked for, and the message's note is written once kept
        Recall r;
        Json m = talk;
        Recall::Side side;
        std::string pages = "old";
        CHECK(r.apply(m, window, 1024, count, &pages, &side, false) == 0 && m == talk && pages.empty());
        CHECK(side.key != 0 && side.question == "What is the harbour code for Lindqvist?" && has(side.pages, "harbour code is 5521"));
        CHECK(side.pages.rfind("...", 0) == 0 && side.pages.back() == '.' && !has(side.pages, "From earlier") && !has(side.pages, "\n\n"));
        CHECK(!r.kept_note(side.key));
        r.keep_note(side.key, "Noted: 5521.\n\n");
        r.keep_note(side.key, "another\n\n");   // the first one stays
        CHECK(r.kept_note(side.key) && *r.kept_note(side.key) == "Noted: 5521.\n\n");
        Recall::Side again;
        Json m2 = talk;
        CHECK(r.apply(m2, window, 1024, count, &pages, &again, false) > 0 && again.key == 0 && pages.empty());
        CHECK(m2.at(3).get_string("content") == "Noted: 5521.\n\nWhat is the harbour code for Lindqvist?" && m2.at(1) == talk.at(1));
        // later turns keep it; an edited message is a new one
        Json later = talk;
        later.push_back(msg("assistant", "5521"));
        later.push_back(msg("user", "Thank you."));
        r.apply(later, window, 1024, count, nullptr, &again, false);
        CHECK(later.at(3) == m2.at(3));
        Json edited = talk;
        edited.items()[3]["content"] = "Again: what is the harbour code for Lindqvist?";
        const Json was = edited;
        CHECK(r.apply(edited, window, 1024, count, nullptr, &again, false) == 0 && edited == was && again.key != 0 && again.key != side.key);
        // where the pages are written too the note follows them
        Recall written;
        Json both = talk;
        written.apply(both, window, 1024, count, &pages, &again);
        CHECK(again.key == side.key && !pages.empty());
        written.keep_note(again.key, "Noted.\n\n");
        both = talk;
        written.apply(both, window, 1024, count, &pages);
        CHECK(!pages.empty() && both.at(3).get_string("content") == pages + "Noted.\n\nWhat is the harbour code for Lindqvist?");
        // a text beside a tool's result, in a message of its own or written as the user's: a step of a tool loop
        for (const Json& told : {msg("tool", "done"), msg("user", "<tool_response>\ndone\n</tool_response>")}) {
            Json loop = talk;
            loop.push_back(msg("assistant", "I look it up."));
            loop.push_back(told);
            loop.push_back(msg("user", "Remember: what is the harbour code for Lindqvist?"));
            Recall steps;
            steps.apply(loop, window, 1024, count, &pages, &again);
            CHECK(!pages.empty() && again.key == 0);
        }
    }
    {   // notes in a file: a later server knows them, whatever a write cut short left there
        const std::string file = (dir / "kept" / "notes.jsonl").string();
        const std::string note = "\"Noted\": \xD0\xBA\xD0\xBE\xD0\xB4 5521.\nAnd more.\n\n";
        const uint64_t high = ~0ull - 4;
        {
            Recall r;
            r.notes_in(file);
            r.keep_note(high, note);
            r.keep_note(high, "another");
            r.keep_note(9, "");
        }
        std::ofstream(file, std::ios::binary | std::ios::app) << "\n{\"key\":13,\"no";
        for (int again = 0; again < 2; ++again) {   // (the first one writes the file anew)
            Recall r;
            r.notes_in(file);
            CHECK(r.kept_note(high) && *r.kept_note(high) == note && r.kept_note(9) && r.kept_note(9)->empty() && !r.kept_note(13));
            if (again == 0) r.keep_note(11, "Third.");
            CHECK(r.kept_note(11) && *r.kept_note(11) == "Third.");
        }
        {   // the newest ones are held, and the file keeps no others
            std::ofstream f(file, std::ios::binary | std::ios::app);
            for (int i = 100; i < 5100; ++i) f << "\n{\"key\":" << i << ",\"note\":\"x\"}";
        }
        const auto before = fs::file_size(file);
        Recall r;
        r.notes_in(file);
        CHECK(!r.kept_note(high) && !r.kept_note(1003) && r.kept_note(1004) && r.kept_note(5099) && fs::file_size(file) < before);
    }
    {   // the library's passages of all messages together are bounded, and an earlier message keeps its own
        Recall r;
        std::string err;
        r.load((dir / "books").string(), err);
        const int64_t one = count(r.library(question, 1024));
        Json m = Json::array();
        for (int k = 0; k < 3; ++k) {
            m.push_back(msg("user", question));
            m.push_back(msg("assistant", "OK"));
        }
        CHECK(one > 0 && r.apply(m, 0, 1024, count, nullptr, nullptr, true, 2 * one) == 2 * one);
        CHECK(m.at(0) == m.at(2) && m.at(0).get_string("content") != question && m.at(4).get_string("content") == question);
    }
    fs::remove_all(dir);
    std::printf("recall_test: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
