// front_mock_engine: an engine stand-in for the native front's tests, on the CPU. It speaks the engine's line protocol
// (INFO / READY, GENT / GEN / GENI, PT, P, T, DONE, STOP, VRAM / SLEEP / WAKE, TRACE, QUIT) and writes a scripted reply as the model pack's tokens,
// so a front's whole path (templates, passes, parsers, the APIs' shapes, answer now, unload) runs without a GPU, as
// serve/tests run the Python front on its mock engine.
//   front_mock_engine --serve --model PACK [engine flags...]     (started by the front as its engine)
// The script is a JSON file named by BASALT_MOCK_SCRIPT: {"reply": TEXT, "continue": TEXT, "ms": N, "context": N, "finish": F}:
// a request's first pass writes `reply`, a pass that continues a reply (key reply=N) writes `continue`, a token every
// `ms` milliseconds; special tokens in the texts (<think>, <|im_end|>, ...) are written as the special tokens.
#include "basalt/front/json.hpp"
#include "basalt/front/tokens.hpp"
#include "basalt/platform/process.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

using namespace basalt::front;

namespace {

std::mutex mu;
std::condition_variable cv;
std::deque<std::string> lines;   // stdin lines not yet taken
bool input_done = false;
std::atomic<bool> stop_asked{false};

std::vector<std::string> split_ws(const std::string& s) {
    std::vector<std::string> out;
    std::istringstream in(s);
    for (std::string w; in >> w;) out.push_back(w);
    return out;
}

bool next_line(std::string& line) {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [] { return !lines.empty() || input_done; });
    if (lines.empty()) return false;
    line = std::move(lines.front());
    lines.pop_front();
    return true;
}

bool is_number(const std::string& s) { return !s.empty() && s.find_first_not_of("0123456789") == std::string::npos; }

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);   // a prompt's bytes as sent, its CR LF too
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    std::string pack;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::string(argv[i]) == "--model") pack = argv[i + 1];
    Vocab vocab;
    std::string err;
    if (pack.empty() || !vocab.load_pack(pack, err)) {
        std::fprintf(stderr, "error: front_mock_engine needs --model PACK (%s)\n", err.c_str());
        return 1;
    }
    const auto load_script = [&](Json& script) -> bool {
        script = Json::object();
        std::string path;
#ifdef _WIN32
        if (char* v = nullptr; _dupenv_s(&v, nullptr, "BASALT_MOCK_SCRIPT") == 0 && v) {
            path = v;
            std::free(v);
        }
#else
        if (const char* v = std::getenv("BASALT_MOCK_SCRIPT")) path = v;
#endif
        if (!path.empty()) {
            std::ifstream f(path, std::ios::binary);
            std::stringstream ss;
            ss << f.rdbuf();
            if (!Json::parse(ss.str(), script, err)) {
                std::fprintf(stderr, "error: the mock script %s: %s\n", path.c_str(), err.c_str());
                return false;
            }
        }
        return true;
    };
    Json script;
    if (!load_script(script)) return 1;
    const int64_t context = script.get_int("context", 4096);
    std::vector<int32_t> eos;
    for (const char* t : {"<|im_end|>", "<|eot_id|>", "<|endoftext|>"}) {
        std::vector<int32_t> ids;
        if (vocab.encode(t, true, ids, err) && ids.size() == 1) eos.push_back(ids[0]);
    }
    std::string eos_text;
    for (const int32_t id : eos) eos_text += (eos_text.empty() ? "" : ",") + std::to_string(id);
    std::printf("INFO context=%lld logit_bias=%zu engine=mock eos_ids=%s text_prompt=1\n", (long long) context, vocab.size(), eos_text.c_str());
    std::printf("READY %lld stop\n", (long long) context);
    std::fflush(stdout);

    std::thread reader([] {   // stdin lines (and a GENT's text bytes) into the queue; STOP is seen at once
        std::string buf;
        char chunk[65536];
        const auto more = [&] {   // what the pipe has now (a whole read would wait for a full chunk)
            const int64_t n = basalt::platform::pipe_read(0, chunk, sizeof chunk);
            if (n > 0) buf.append(chunk, (size_t) n);
            return n > 0;
        };
        while (more()) {
            size_t nl;
            while ((nl = buf.find('\n')) != std::string::npos) {
                std::string line = buf.substr(0, nl);
                buf.erase(0, nl + 1);
                if (line == "STOP") {
                    stop_asked = true;
                    continue;
                }
                const auto f = split_ws(line);
                if (!f.empty() && f[0] == "GENT") {   // its text follows: <nbytes> is the last number before plain=
                    size_t nbytes = 0;
                    for (size_t i = 2; i < f.size(); ++i)
                        if (is_number(f[i])) nbytes = (size_t) std::atoll(f[i].c_str());
                    while (buf.size() < nbytes && more()) {
                    }
                    line += '\n' + buf.substr(0, nbytes);
                    buf.erase(0, std::min(nbytes, buf.size()));
                }
                std::lock_guard<std::mutex> lk(mu);
                lines.push_back(std::move(line));
                cv.notify_all();
            }
        }
        std::lock_guard<std::mutex> lk(mu);
        input_done = true;
        cv.notify_all();
    });
    reader.detach();

    std::string line;
    while (next_line(line)) {
        const size_t nl = line.find('\n');
        const std::string head = line.substr(0, nl);
        const auto f = split_ws(head);
        if (f.empty()) continue;
        if (f[0] == "QUIT") break;
        if (f[0] == "STATS") continue;
        if (f[0] == "VRAM" || f[0] == "SLEEP" || f[0] == "WAKE") {   // the controls between requests: a VRAM line
            std::printf("VRAM reserve_mib=%s free_mib=1000\n", f[0] == "VRAM" && f.size() > 1 ? f[1].c_str() : "128");
            std::fflush(stdout);
            continue;
        }
        if (f[0] == "TRACE") {   // no flight recorder here
            std::printf("TRACE ERR the recorder is off\n");
            std::fflush(stdout);
            continue;
        }
        if (f[0] != "GENT" && f[0] != "GEN" && f[0] != "GENI") {
            std::printf("ERR bad request: the mock engine does not take %s\n", f[0].c_str());
            std::fflush(stdout);
            continue;
        }
        load_script(script);   // a test may change the script between requests
        const int ms_now = (int) script.get_int("ms", 2);
        stop_asked = false;
        const int64_t max_new = f.size() > 1 ? std::atoll(f[1].c_str()) : 0;
        bool cont = false;
        int top = -1;
        int64_t prompt_n = 0;
        for (size_t i = 2; i < f.size(); ++i) {
            if (f[i].rfind("reply=", 0) == 0) cont = true;
            if (f[i].rfind("logprobs=", 0) == 0) top = std::atoi(f[i].c_str() + 9);
        }
        if (f[0] == "GENT") {
            std::vector<int32_t> ids;
            vocab.encode(nl == std::string::npos ? "" : line.substr(nl + 1), true, ids, err);
            prompt_n = (int64_t) ids.size();
            if (prompt_n >= context) {
                std::printf("ERR prompt (%lld tokens) does not fit the context (%lld)\n", (long long) prompt_n, (long long) context);
                std::fflush(stdout);
                continue;
            }
            std::printf("PT %lld %lld\n", (long long) prompt_n, (long long) (context - prompt_n));
        } else {
            const std::string& last = f.back();
            prompt_n = 1 + (int64_t) std::count(last.begin(), last.end(), ',');
        }
        std::vector<int32_t> out;
        vocab.encode(script.get_string(cont ? "continue" : "reply"), true, out, err);
        int64_t n = 0;
        const char* finish = "stop";
        const auto t0 = std::chrono::steady_clock::now();
        for (const int32_t id : out) {
            if (stop_asked) {
                finish = "stop";
                break;
            }
            if (n >= max_new) {
                finish = "length";
                break;
            }
            if (top >= 0) {   // the pick and its alternatives, made up but fixed
                std::printf("P %d -0.25", id);
                for (int k = 0; k < top; ++k) std::printf(" %d:-%d.5", (id + k + 1) % (int) vocab.size(), k + 1);
                std::printf("\n");
            }
            std::printf("T %d\n", id);
            std::fflush(stdout);
            ++n;
            std::this_thread::sleep_for(std::chrono::milliseconds(ms_now));
        }
        if (!stop_asked && n < max_new && (out.empty() || std::find(eos.begin(), eos.end(), out.back()) == eos.end())) finish = "length";
        const std::string forced = script.get_string("finish");   // a test of the engine ending a request itself (error, room)
        if (!forced.empty() && !cont) finish = forced.c_str();
        const double dms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("DONE %lld %lld 1.0 %.1f %s 0 0 0 0 0 0 0 0.0 %lld 0 0\n", (long long) n, (long long) prompt_n, dms, finish, (long long) prompt_n);
        std::fflush(stdout);
    }
    return 0;
}
