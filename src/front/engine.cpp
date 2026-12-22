// src/front/engine.cpp - the native front's engine client (include/basalt/front/engine.hpp).
#include "basalt/front/engine.hpp"

#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/protocol.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace basalt::front {
namespace {

using Clock = std::chrono::steady_clock;

std::vector<std::string> split_ws(const std::string& s) {
    std::vector<std::string> out;
    std::istringstream in(s);
    std::string w;
    while (in >> w) out.push_back(w);
    return out;
}

bool starts(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }

// a P line's fields from `at` on: <id> <lp> [<id>:<lp> ...] (BP lines have the slot first)
GenEvent logprob_event(const std::vector<std::string>& f, size_t at) {
    GenEvent lp;
    lp.has_logprob = f.size() >= at + 2;
    lp.a = f.size() >= at + 1 ? std::atoll(f[at].c_str()) : -1;   // the pick it is for
    if (lp.has_logprob) lp.logprob = std::atof(f[at + 1].c_str());
    for (size_t i = at + 2; i < f.size(); ++i) {
        const size_t c = f[i].find(':');
        if (c != std::string::npos) lp.top.emplace_back((int32_t) std::atol(f[i].substr(0, c).c_str()), std::atof(f[i].substr(c + 1).c_str()));
    }
    return lp;
}

// a DONE line's figures
GenDone parse_done(const std::string& line) {
    const auto f = split_ws(line);
    GenDone done;
    done.fields = f;
    const auto num = [&](size_t i) { return i < f.size() ? std::atoll(f[i].c_str()) : 0LL; };
    const auto dbl = [&](size_t i) { return i < f.size() ? std::atof(f[i].c_str()) : 0.0; };
    done.generated = num(1);
    done.prompt = num(2);
    done.prompt_ms = dbl(3);
    done.decode_ms = dbl(4);
    done.finish = f.size() > 5 ? f[5] : "";
    done.drafts_accepted = num(6);
    done.drafts_offered = num(7);
    done.reused = num(8);
    done.windows = num(16);
    return done;
}

// the engine's last error lines in its log (an engine that died before READY says why there)
std::string last_error(const std::string& log_path) {
    std::ifstream f(log_path, std::ios::binary);
    if (!f) return {};
    std::string line, last, last_err;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        last = line;
        if (line.find("error") != std::string::npos) last_err = line;
    }
    return last_err.empty() ? last : last_err;
}

// a request's fault (HTTP 400) rather than the engine's (500)
bool request_error(const std::string& e) {
    static const char* prefixes[] = {"prompt (", "bad request:", "sampling ", "logit_bias:", "grammar:", "ppl:", "context_overflow ",
                                     "context_no_room ", "context_kv_room ", "a token id is outside the vocabulary",
                                     "this engine was started without --vision", "the prompt cannot end in an image"};
    for (const char* p : prefixes)
        if (starts(e, p)) return true;
    return false;
}

}  // namespace

std::optional<ContextRefusal> ContextRefusal::of(const std::string& err) {
    const size_t colon = err.find(": ");
    if (colon == std::string::npos) return std::nullopt;
    const std::vector<std::string> words = split_ws(err.substr(0, colon));
    if (words.empty() || (words[0] != "context_overflow" && words[0] != "context_no_room" && words[0] != "context_kv_room")) return std::nullopt;
    ContextRefusal r;
    for (size_t i = 1; i < words.size(); ++i) {
        const size_t eq = words[i].find('=');
        const int64_t n = eq == std::string::npos ? 0 : std::atoll(words[i].c_str() + eq + 1);
        const std::string key = words[i].substr(0, eq);
        if (key == "prompt") r.prompt = n;
        else if (key == "max_new") r.max_new = n;
        else if (key == "context") r.context = n;
    }
    if (words[0] == "context_kv_room") r.why = err.substr(colon + 2);
    return r;
}

std::string ContextRefusal::text() const {
    const std::string start = "request exceeds the context window: ";
    if (context == 0) return start + why + "; requests are never truncated";
    const std::string tokens = "prompt (" + std::to_string(prompt) + " tokens)", in = "the context (" + std::to_string(context) + ")";
    if (max_new == 0) return start + tokens + " leaves no room to answer in " + in + "; requests are never truncated";
    return start + tokens + " + max tokens (" + std::to_string(max_new) + ") exceeds " + in + "; requests are never truncated. Send a smaller " +
           "max_tokens (at most " + std::to_string(std::max<int64_t>(0, context - kContextSlack - prompt)) + " here)";
}

std::string ContextRefusal::anthropic_text() const {
    if (context == 0) return text();
    const int64_t maximum = context - kContextSlack - 1;
    if (max_new == 0 || prompt > maximum)
        return "prompt is too long: " + std::to_string(prompt) + " tokens > " + std::to_string(maximum) + " maximum; " + text();
    return "input length and `max_tokens` exceed context limit: " + std::to_string(prompt) + " + " + std::to_string(max_new) + " > " +
           std::to_string(context - kContextSlack) + "; " + text();
}

Engine::~Engine() { close(5000); }

bool Engine::start(const std::string& exe, const std::vector<std::string>& args, const std::string& log_path, std::string& err,
                   int ready_s) {
    auto* pc = new platform::PipedChild();
    std::vector<std::string> argv{exe, "--serve"};
    argv.insert(argv.end(), args.begin(), args.end());
    // off the terminal: Ctrl+C is this server's to handle, which ends the engine with QUIT so it writes what it holds
    if (!platform::spawn_piped(argv, log_path, *pc, err, /*off_terminal=*/true)) {
        delete pc;
        err = "the engine could not be started: " + err;
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        proc_ = pc;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        eof_ = false;
        lines_.clear();
    }
    pump_ = std::thread([this] { pump(); });
    const auto deadline = Clock::now() + std::chrono::seconds(ready_s);
    while (true) {
        const int left = (int) std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (left <= 0) {
            err = "the engine did not report READY within " + std::to_string(ready_s) + " s";
            close(1000);
            return false;
        }
        std::string line;
        bool eof = false;
        if (!next_line(line, left, eof)) {
            if (eof) {
                const std::string why = last_error(log_path);
                err = why.empty() ? "the engine exited before it was ready" : why;
                close(1000);
                return false;
            }
            continue;
        }
        if (starts(line, "INFO ")) {
            const auto f = split_ws(line);
            std::lock_guard<std::mutex> lk(mu_);   // /v1/status reads it meanwhile
            for (size_t i = 1; i < f.size(); ++i) {
                const size_t eq = f[i].find('=');
                if (eq != std::string::npos) info_[f[i].substr(0, eq)] = f[i].substr(eq + 1);
            }
        } else if (starts(line, "READY")) {
            const auto f = split_ws(line);
            context_ = f.size() > 1 ? std::atoll(f[1].c_str()) : 0;
            for (size_t i = 2; i < f.size(); ++i) can_stop_ = can_stop_ || f[i] == "stop";
            std::lock_guard<std::mutex> lk(mu_);
            slot_lines_.assign((size_t) std::max(0, std::atoi(info_.get_string("batch_slots").c_str())), {});
            slot_ends_ = 0;
            return context_ > 0;
        }
    }
}

int Engine::slots() const {
    std::lock_guard<std::mutex> lk(mu_);
    return (int) slot_lines_.size();
}

bool Engine::alive() const {
    std::lock_guard<std::mutex> lk(mu_);
    return proc_ != nullptr && !eof_;
}

std::vector<int32_t> Engine::eos_ids() const {
    std::vector<int32_t> out;
    const std::string s = info().get_string("eos_ids");
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        if (j > i) out.push_back((int32_t) std::atol(s.substr(i, j - i).c_str()));
        i = j + 1;
    }
    return out;
}

void Engine::pump() {
    auto* pc = static_cast<platform::PipedChild*>(proc_);
    std::string buf;
    char tmp[65536];
    while (true) {
        const int64_t n = platform::pipe_read(pc->out_fd, tmp, sizeof tmp);
        if (n <= 0) break;
        buf.append(tmp, (size_t) n);
        size_t start = 0;
        std::vector<std::string> got;
        while (true) {
            const size_t nl = buf.find('\n', start);
            if (nl == std::string::npos) break;
            std::string line = buf.substr(start, nl - start);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            got.push_back(std::move(line));
            start = nl + 1;
        }
        buf.erase(0, start);
        if (!got.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto& l : got) {
                if (starts(l, "CONV ") || starts(l, "REUSED ")) continue;   // figures, not replies
                if (starts(l, "BT ") || starts(l, "BP ") || starts(l, "BDONE ")) {   // a batch slot's own lines
                    const int b = std::atoi(l.c_str() + (l[1] == 'D' ? 6 : 3));
                    if (b >= 0 && b < (int) slot_lines_.size()) {
                        if (l[1] == 'D') ++slot_ends_;
                        slot_lines_[(size_t) b].push_back(std::move(l));
                    }
                    continue;
                }
                lines_.push_back(std::move(l));
            }
            cv_.notify_all();
        }
    }
    std::lock_guard<std::mutex> lk(mu_);
    eof_ = true;
    cv_.notify_all();
}

bool Engine::next_line(std::string& line, int timeout_ms, bool& eof, int slot) {
    std::unique_lock<std::mutex> lk(mu_);
    const auto q = [&]() -> std::deque<std::string>& { return slot >= 0 && slot < (int) slot_lines_.size() ? slot_lines_[(size_t) slot] : lines_; };
    cv_.wait_for(lk, std::chrono::milliseconds(std::max(0, timeout_ms)), [&] { return !q().empty() || eof_; });
    if (!q().empty()) {
        line = std::move(q().front());
        q().pop_front();
        eof = false;
        return true;
    }
    eof = eof_;
    return false;
}

bool Engine::send_line(const std::string& s) {
    auto* pc = static_cast<platform::PipedChild*>(proc_);
    if (!pc) return false;
    std::lock_guard<std::mutex> lk(write_mu_);
    return platform::pipe_write_all(pc->in_fd, s.data(), s.size());
}

bool Engine::send_request(const GenRequest& r, int slot) {
    std::string keys;
    for (const auto& [k, v] : r.keys) keys += " " + k + "=" + v;
    if (r.hold > 0) keys += " hold=" + std::to_string(r.hold);
    const std::string at = slot >= 0 ? std::to_string(slot) + " " : "";
    if (r.use_text) {
        std::string plain;
        for (const auto& [a, b] : r.plain) plain += (plain.empty() ? " plain=" : ",") + std::to_string(a) + ":" + std::to_string(b);
        const std::string head = (slot >= 0 ? "BGENT " : "GENT ") + at + std::to_string(r.max_new) + keys + (r.clip ? " clip=1" : "") + " " +
                                 std::to_string(r.text.size()) + plain + "\n";
        return send_line(head + r.text);
    }
    std::string ids;
    for (size_t i = 0; i < r.ids.size(); ++i) ids += (i ? "," : "") + std::to_string(r.ids[i]);
    const std::string cmd = r.embeddings.empty() ? (slot >= 0 ? "BGEN " : "GEN ") : (slot >= 0 ? "BGENI " : "GENI ");
    const std::string emb = r.embeddings.empty() ? "" : " " + protocol::path_field(r.embeddings);
    return send_line(cmd + at + std::to_string(r.max_new) + keys + emb + " " + ids + "\n");
}

bool Engine::generate(const GenRequest& r, const std::function<bool(const GenEvent&)>& on_event, GenDone& done, std::string& err,
                      bool& err_request, double beat_s, double silence_s, int slot) {
    err_request = false;
    if (!alive()) {
        err = "the engine is unavailable";
        return false;
    }
    if (slot >= slots()) {
        err = "no such batch slot";
        return false;
    }
    // the control stream is one request's at a time: a solo run's whole, a slot's admission (the slots then run beside)
    std::unique_lock<std::timed_mutex> ctl(ctl_mu_, std::defer_lock);
    const auto take_control = [&] {   // false: the caller gave the request up while it waited
        const auto wait = std::chrono::milliseconds((int64_t) (beat_s * 1000));
        while (!ctl.try_lock_for(wait)) {
            GenEvent e;
            e.kind = GenEvent::Kind::Heartbeat;
            if (on_event(e)) continue;
            err = "the request was cancelled while it waited for the engine";
            return false;
        }
        return true;
    };
    if (!take_control()) return false;
    for (bool admitted = false; !admitted;) {
        {   // lines left from an earlier request (a drained one) are not this one's
            std::lock_guard<std::mutex> lk(mu_);
            lines_.clear();
            if (slot >= 0) slot_lines_[(size_t) slot].clear();
        }
        if (!send_request(r, slot)) {
            err = "the engine is gone";
            return false;
        }
        auto heard = Clock::now(), beat = heard;
        bool stopped = false, have_done = false, waits = false;
        GenEvent lp;   // a P line waits for its T line
        bool have_lp = false;
        const auto stop = [&]() {
            if (!stopped) send_line("STOP\n");
            stopped = true;
        };
        // a heartbeat every beat_s whatever the engine says (the caller checks its client there, as the Python front's
        // watcher does), not only after a quiet spell: during a long prompt read the engine talks twice a second
        const auto heartbeat = [&]() {
            if (std::chrono::duration<double>(Clock::now() - beat).count() < beat_s) return;
            beat = Clock::now();
            if (stopped) {   // again: the engine drops a STOP that came before it took the request up
                send_line("STOP\n");
                return;
            }
            GenEvent e;
            e.kind = GenEvent::Kind::Heartbeat;
            if (!on_event(e)) stop();
        };
        while (true) {
            std::string line;
            bool eof = false;
            if (!next_line(line, 250, eof)) {
                if (eof) {
                    err = "the engine died during the request";
                    return false;
                }
                const double quiet = std::chrono::duration<double>(Clock::now() - heard).count();
                if (silence_s > 0 && quiet > silence_s) {
                    // ended, as serve/engine/process.py does: its late lines must not become the next request's reply
                    err = "the engine said nothing for " + std::to_string((int) quiet) + " s during the request; it was stopped";
                    kill();
                    return false;
                }
                heartbeat();
                continue;
            }
            heard = Clock::now();
            heartbeat();
            if (starts(line, "DONE")) {
                done = parse_done(line);
                have_done = true;
                if (slot < 0) return true;
                continue;   // the admission's figures: its BADM follows
            }
            if (slot >= 0 && starts(line, "BWAIT ")) {   // no room in the KV pool until a slot ends: then ask again
                waits = true;
                break;
            }
            if (slot >= 0 && starts(line, "BADM ")) {
                const auto f = split_ws(line);
                const int c = f.size() > 2 ? std::atoi(f[2].c_str()) : 0;
                if (!have_done) {
                    err = "the engine admitted the request without its figures";
                    return false;
                }
                if (c == 0) return true;   // it ended in its admission
                admitted = true;
                break;
            }
            if (starts(line, "ERR")) {
                err = line.size() > 4 ? line.substr(4) : "the engine failed";
                err_request = request_error(err);
                return false;
            }
            if (stopped) continue;   // after STOP only DONE matters
            GenEvent e;
            if (starts(line, "P ")) {
                lp = logprob_event(split_ws(line), 1);
                have_lp = true;
                continue;
            }
            if (starts(line, "T ")) {
                const int64_t id = std::atoll(line.c_str() + 2);
                e = have_lp && lp.a == id ? lp : GenEvent{};   // a P line for another id is not this pick's (logprobs.py token)
                have_lp = false;
                e.kind = GenEvent::Kind::Token;
                e.a = id;
            } else if (starts(line, "PT ")) {
                const auto f = split_ws(line);
                e.kind = GenEvent::Kind::Counted;
                e.a = f.size() > 1 ? std::atoll(f[1].c_str()) : 0;
                e.b = f.size() > 2 ? std::atoll(f[2].c_str()) : 0;
            } else if (starts(line, "PP ") || starts(line, "PL ")) {
                const auto f = split_ws(line);
                e.kind = GenEvent::Kind::Progress;
                e.a = f.size() > 1 ? std::atoll(f[1].c_str()) : 0;
                e.b = f.size() > 2 ? std::atoll(f[2].c_str()) : 0;
                e.rate = f.size() > 4 ? std::atof(f[4].c_str()) : 0.0;
            } else if (starts(line, "RESUME ")) {
                e.kind = GenEvent::Kind::Resume;
                e.a = std::atoll(line.c_str() + 7);
            } else {
                continue;   // INFO, VRAM, console figures: not this request's
            }
            if (!on_event(e)) stop();
        }
        if (waits) {   // the control stream is free for others while this one waits for a slot's end
            uint64_t seen;
            {
                std::lock_guard<std::mutex> lk(mu_);
                seen = slot_ends_;
            }
            ctl.unlock();
            std::unique_lock<std::mutex> lk(mu_);
            while (slot_ends_ == seen && !eof_) {
                cv_.wait_for(lk, std::chrono::milliseconds(250));
                lk.unlock();
                GenEvent e;
                e.kind = GenEvent::Kind::Heartbeat;
                const bool go_on = on_event(e);
                lk.lock();
                if (!go_on) {
                    err = "the request was cancelled while it waited for room";
                    return false;
                }
            }
            if (eof_) {
                err = "the engine died during the request";
                return false;
            }
            lk.unlock();
            if (!take_control()) return false;
        }
    }
    ctl.unlock();
    // in the slot: the admission's figures (its prompt, its first token's time) and the slot's own
    GenDone slot_done;
    if (!slot_run(slot, on_event, slot_done, err, beat_s, silence_s)) return false;
    done.generated = slot_done.generated;
    done.finish = slot_done.finish;
    done.decode_ms += slot_done.decode_ms;
    done.drafts_accepted += slot_done.drafts_accepted;
    done.drafts_offered += slot_done.drafts_offered;
    done.windows += slot_done.windows;
    return true;
}

bool Engine::slot_run(int slot, const std::function<bool(const GenEvent&)>& on_event, GenDone& done, std::string& err, double beat_s,
                      double silence_s) {
    auto heard = Clock::now(), beat = heard;
    bool stopped = false;
    std::deque<GenEvent> lps;   // BP lines wait for their BT line, in order
    const auto stop = [&]() {
        if (!stopped) send_line("BSTOP " + std::to_string(slot) + "\n");
        stopped = true;
    };
    const auto heartbeat = [&]() {
        if (stopped || std::chrono::duration<double>(Clock::now() - beat).count() < beat_s) return;
        beat = Clock::now();
        GenEvent e;
        e.kind = GenEvent::Kind::Heartbeat;
        if (!on_event(e)) stop();
    };
    while (true) {
        std::string line;
        bool eof = false;
        if (!next_line(line, 250, eof, slot)) {
            if (eof) {
                err = "the engine died during the request";
                return false;
            }
            const double quiet = std::chrono::duration<double>(Clock::now() - heard).count();
            if (silence_s > 0 && quiet > silence_s) {
                err = "the engine said nothing to slot " + std::to_string(slot) + " for " + std::to_string((int) quiet) + " s; it was stopped";
                kill();
                return false;
            }
            heartbeat();
            continue;
        }
        heard = Clock::now();
        heartbeat();
        const auto f = split_ws(line);
        if (f[0] == "BDONE") {   // BDONE <slot> <n> <finish> <ms> [<accepted> <offered> <windows> ...]
            const auto num = [&](size_t i) { return i < f.size() ? std::atoll(f[i].c_str()) : 0LL; };
            done = GenDone{};
            done.fields = f;
            done.generated = num(2);
            done.finish = f.size() > 3 ? f[3] : "";
            done.decode_ms = f.size() > 4 ? std::atof(f[4].c_str()) : 0.0;
            done.drafts_accepted = num(5);
            done.drafts_offered = num(6);
            done.windows = num(7);
            return true;
        }
        if (stopped) continue;   // after BSTOP only BDONE matters
        if (f[0] == "BP") {
            lps.push_back(logprob_event(f, 2));
            continue;
        }
        if (f[0] == "BT") {
            for (size_t i = 2; i < f.size() && !stopped; ++i) {
                const int64_t id = std::atoll(f[i].c_str());
                GenEvent e;
                if (!lps.empty()) {
                    if (lps.front().a == id) e = lps.front();
                    lps.pop_front();
                }
                e.kind = GenEvent::Kind::Token;
                e.a = id;
                if (!on_event(e)) stop();
            }
        }
    }
}

bool Engine::command(const std::string& line, const std::vector<std::string>& replies, std::string& reply, std::string& err,
                     double timeout_s) {
    if (!alive()) {
        err = "the engine is not running";
        return false;
    }
    std::lock_guard<std::timed_mutex> ctl(ctl_mu_);   // its reply comes on the control stream
    {
        std::lock_guard<std::mutex> lk(mu_);
        lines_.clear();
    }
    if (!send_line(line + "\n")) {
        err = "the engine is gone";
        return false;
    }
    const auto deadline = Clock::now() + std::chrono::milliseconds((int64_t) (timeout_s * 1000));
    while (true) {
        const int left = (int) std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (left <= 0) {
            err = "the engine did not answer " + line;
            return false;
        }
        std::string l;
        bool eof = false;
        if (!next_line(l, std::min(left, 500), eof)) {
            if (eof) {
                err = "the engine ended";
                return false;
            }
            continue;
        }
        if (starts(l, "ERR")) {
            err = l.size() > 4 ? l.substr(4) : "the engine refused " + line;
            return false;
        }
        for (const std::string& r : replies)
            if (starts(l, r.c_str())) {
                reply = l;
                return true;
            }
    }
}

bool Engine::encode_images(const std::vector<std::pair<std::string, std::string>>& jobs, std::vector<int64_t>& tokens, std::string& err,
                           bool& refused, double timeout_s) {
    refused = false;
    tokens.clear();
    if (!alive()) {
        err = "the engine is not running";
        return false;
    }
    std::lock_guard<std::timed_mutex> ctl(ctl_mu_);   // its replies come on the control stream
    {
        std::lock_guard<std::mutex> lk(mu_);
        lines_.clear();
    }
    std::string cmd = "ENC";
    for (const auto& [in, out] : jobs) cmd += " " + protocol::path_field(in) + " " + protocol::path_field(out);
    if (!send_line(cmd + "\n")) {
        err = "the engine is gone";
        return false;
    }
    const auto deadline = Clock::now() + std::chrono::milliseconds((int64_t) (timeout_s * 1000));
    while (tokens.size() < jobs.size()) {
        std::string line;
        bool eof = false;
        const int left = (int) std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (left <= 0) {
            err = "the engine did not answer the image command";
            return false;
        }
        if (!next_line(line, std::min(left, 500), eof)) {
            if (eof) {
                err = "the engine ended";
                return false;
            }
            continue;
        }
        if (starts(line, "ENC ERR")) {
            err = "the image could not be read: " + (line.size() > 8 ? line.substr(8) : std::string("the engine refused it"));
            refused = true;
            return false;
        }
        if (starts(line, "ENC OK ")) {
            const auto f = split_ws(line);
            tokens.push_back(f.size() > 2 ? std::atoll(f[2].c_str()) : 0);
        }
    }
    return true;
}

Json Engine::info() const {
    std::lock_guard<std::mutex> lk(mu_);
    return info_;
}

void Engine::kill() {
    auto* pc = static_cast<platform::PipedChild*>(proc_);
    if (!pc) return;
    platform::child_terminate(pc->child);
    std::lock_guard<std::mutex> lk(mu_);
    eof_ = true;   // alive() is false from here; close() collects it
}

void Engine::close(int wait_ms) {
    auto* pc = static_cast<platform::PipedChild*>(proc_);
    if (!pc) return;
    send_line("QUIT\n");
    if (platform::child_wait(pc->child, wait_ms) < 0) {
        platform::child_terminate(pc->child);
        platform::child_wait(pc->child, 5000);
    }
    platform::close_fd(pc->in_fd);
    platform::close_fd(pc->out_fd);
    if (pump_.joinable()) pump_.join();
    platform::child_close(pc->child);
    delete pc;
    std::lock_guard<std::mutex> lk(mu_);
    proc_ = nullptr;
}

}  // namespace basalt::front
