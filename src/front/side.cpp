// src/front/side.cpp - found pages read alone (docs/design/side-reading.md): before a request's own run, the pages recall
// found for its message are read as a conversation of their own, and the facts it writes down become the message's note.
#include "basalt/front/server.hpp"

#include "basalt/front/mistral5.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>

namespace basalt::front {
namespace {

// the words of a side reading: the head, the passages, the tail, the user's message, what is asked
constexpr const char* kSideHead = "These passages stand far back in a long conversation. The words of the user's next message pointed to them.\n\n";
constexpr const char* kSideTail = "\n\nThe user's next message:\n<message>\n";
constexpr const char* kSideAsk =
    "\n</message>\n\nDo not answer the message. Write down what the passages say that is needed to answer it: every fact as one short "
    "sentence, names and numbers exactly as they stand there, following one passage to the next where a fact leads on. Use the passages "
    "alone and add nothing. If they hold nothing that is needed, reply with the one word NONE.";
constexpr const char* kNoteHead = "Facts found in the earlier conversation:\n";

constexpr int64_t kSideTokens = 1500;    // written by a side reading, at most
constexpr size_t kSideQuestion = 16384;  // bytes of a message that is still asked about

std::string trimmed(const std::string& s) {
    const char* const blank = " \t\n\r\v\f";
    const size_t a = s.find_first_not_of(blank), b = s.find_last_not_of(blank);
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

// the one word NONE, whatever marks and spaces stand around it
bool says_none(const std::string& s) {
    const auto word = [](char c) { return std::isalnum((unsigned char) c) || c == '_'; };
    const auto a = std::find_if(s.begin(), s.end(), word), b = std::find_if(s.rbegin(), s.rend(), word).base();
    if (b - a != 4) return false;
    std::string w(a, b);
    for (char& c : w) c = (char) std::toupper((unsigned char) c);
    return w == "NONE";
}

}  // namespace

bool Front::reads_fresh() {
    {
        std::unique_lock<std::mutex> lk(life_mu_);
        life_cv_.wait(lk, [&] { return load_ != Load::Loading; });
    }
    return engine_.info().get_string("fresh") == "1" && engine_.slots() <= 1;
}

bool Front::read_aside(const SideAsk& ask, const std::string& prompt, const std::vector<std::pair<size_t, size_t>>& plain, int64_t want,
                       const std::function<bool()>& waiting, const std::atomic<bool>& answer_now) {
    const Recall::Side& found = ask.found;
    if (!reads_fresh() || recall_.kept_note(found.key) || found.question.size() > kSideQuestion) return true;
    // where the last user turn's header begins: its last occurrence that is no quoted text
    const std::string header = mistral5_ ? "[INST]" : llama_ && !qwen4_ ? "<|start_header_id|>user" : "<|im_start|>user";
    size_t cut = prompt.rfind(header);
    while (cut != std::string::npos && std::any_of(plain.begin(), plain.end(), [&](const auto& s) { return s.first <= cut && cut < s.second; }))
        cut = cut ? prompt.rfind(header, cut - 1) : std::string::npos;
    if (cut == std::string::npos || cut == 0) return true;

    Json message = Json::object();
    message["role"] = "user";
    message["content"] = kSideHead + found.pages + kSideTail + found.question + kSideAsk;
    Json messages = Json::array();
    messages.push_back(std::move(message));
    Json kwargs = Json::object();
    kwargs["enable_thinking"] = false;   // the family's lowest
    std::string side, err;
    std::vector<std::pair<size_t, size_t>> side_plain, head, tail;
    for (const auto& [a, b] : plain) {
        if (a < cut) head.emplace_back(a, std::min(b, cut));
        if (b > cut) tail.emplace_back(a > cut ? a - cut : 0, b - cut);
    }
    std::vector<int32_t> ids, rest, own;
    if (!encode(messages, Json(), kwargs, side, err, &side_plain) || !vocab_.encode_spans(std::string_view(prompt).substr(0, cut), head, ids, err) ||
        !vocab_.encode_spans(std::string_view(prompt).substr(cut), tail, rest, err) || !vocab_.encode_spans(side, side_plain, own, err)) {
        log::warn("basalt recall", "no side reading: %s", err.c_str());
        return true;
    }
    // room for the side reading behind the conversation before the message, and for the message with its note
    const int64_t n = (int64_t) ids.size(), main = n + (int64_t) rest.size(), room = ctx_.load() - kContextSlack;
    if (n == 0 || n + (int64_t) own.size() + kSideTokens > room || main + kSideTokens + std::max<int64_t>(want, 1) > room) return true;

    GenRequest g;
    g.use_text = false;
    g.ids = std::move(ids);
    g.ids.insert(g.ids.end(), own.begin(), own.end());
    g.max_new = kSideTokens;
    g.keys = {{"temperature", "0"}, {"fresh", std::to_string(n)}};
    std::unique_ptr<OutputParser> parser;
    if (mistral5_) parser = std::make_unique<Mistral5Parser>(false);
    else if (qwen4_) parser = std::make_unique<QwenParser>(thinking_on(kwargs, {}), Json(), false, false, false);
    else parser = std::make_unique<DecoderParser>(thinking_on(kwargs, {}), false, false, llama_);
    std::string answer;
    const auto take = [&](const std::vector<Event>& events) {
        for (const Event& e : events)
            if (e.kind == Event::Kind::Content) answer += e.text;
    };
    Detokenizer detok(vocab_);
    int64_t written = 0;
    bool gone = false, stopped = false;
    GenDone done;
    bool err_request = false;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = engine_.generate(g, [&](const GenEvent& e) {
        if (answer_now.load()) {
            stopped = true;
            return false;
        }
        if (e.kind == GenEvent::Kind::Heartbeat) {
            gone = !waiting();
            return !gone;
        }
        if (e.kind != GenEvent::Kind::Token) return true;
        const int32_t t = (int32_t) e.a;
        ++written;
        if (std::find(eos_ids_.begin(), eos_ids_.end(), t) != eos_ids_.end()) return false;
        take(parser->feed(detok.push(t)));
        return true;
    }, done, err, err_request);
    if (gone) return false;   // nothing was written for this message: a later request asks again
    take(parser->finish());
    answer = trimmed(answer);
    std::string note;
    // (one that did not end is a loop, or ends inside a name or a number)
    const bool ended = ok && !stopped && done.finish != "length" && done.finish != "error" && done.finish != "room";
    if (ended && !answer.empty() && !says_none(answer)) note = kNoteHead + answer + "\n\n";
    if (!ok && !stopped) log::warn("basalt recall", "the side reading failed: %s", err.c_str());
    log::info("basalt recall", "side reading: %zu tokens read behind %lld, %lld written, %.1f s, %s", own.size(), (long long) n, (long long) written,
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), note.empty() ? "none" : "a note");
    recall_.keep_note(found.key, std::move(note));
    return true;
}

}  // namespace basalt::front
