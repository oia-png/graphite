// tests/front/fixture.hpp - what the native front's tests share: a scratch folder, a tiny model (a GGUF of a byte-level
// tokenizer and a chat template, no weights, and its companion pack), and a client that speaks raw HTTP over a socket,
// so a test can send what no HTTP library would.
#pragma once

#include "basalt/front/server.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace basalt::test {

inline int fails = 0;

inline void check(bool ok, const std::string& what, const std::string& got = {}) {
    std::printf("%-78s %s\n", what.c_str(), ok ? "ok" : ("FAIL" + (got.empty() ? "" : ": got [" + got.substr(0, 400) + "]")).c_str());
    std::fflush(stdout);
    if (!ok) ++fails;
}

/// A new folder under the system's temporary one, removed with what is in it.
class Scratch {
public:
    explicit Scratch(const std::string& name) : dir_(std::filesystem::path(platform::temp_dir()) / (name + "-" + std::to_string(platform::process_id()))) {
        std::filesystem::create_directories(dir_);
    }
    ~Scratch() {
        std::error_code ec;
        std::filesystem::remove_all(dir_, ec);
    }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
    std::string path(const std::string& name) const { return (dir_ / name).string(); }
    std::string write(const std::string& name, const std::string& bytes) const {
        std::ofstream(path(name), std::ios::binary | std::ios::trunc) << bytes;
        return path(name);
    }

private:
    std::filesystem::path dir_;
};

/// The tiny model's added tokens and their GGUF types: 3 a control token, 4 a user-defined one.
inline const std::vector<std::pair<std::string, int>>& added_tokens() {
    static const std::vector<std::pair<std::string, int>> t = {
        {"<|endoftext|>", 3}, {"<|im_start|>", 3}, {"<|im_end|>", 3},      {"<think>", 4},         {"</think>", 4},
        {"<tool_call>", 4},   {"</tool_call>", 4}, {"<tool_response>", 4}, {"</tool_response>", 4}, {"<|vision_start|>", 3},
        {"<|vision_end|>", 3}, {"<|image_pad|>", 3}};
    return t;
}

/// Mistral 5's control tokens.
inline const std::vector<std::pair<std::string, int>>& mistral5_tokens() {
    static const std::vector<std::pair<std::string, int>> t = {
        {"<s>", 3},               {"</s>", 3},               {"[INST]", 3},         {"[/INST]", 3},         {"[SYSTEM_PROMPT]", 3},
        {"[/SYSTEM_PROMPT]", 3},  {"[AVAILABLE_TOOLS]", 3},  {"[/AVAILABLE_TOOLS]", 3}, {"[TOOL_RESULTS]", 3}, {"[/TOOL_RESULTS]", 3},
        {"[MODEL_SETTINGS]", 3},  {"[/MODEL_SETTINGS]", 3},  {"[THINK]", 3},        {"[/THINK]", 3},        {"[TOOL_CALLS]", 3},
        {"[ARGS]", 3},            {"[IMG]", 3}};
    return t;
}

/// Qwen's turns in the few lines a test needs: a system text, the tools, tool calls and results, a thinking block.
inline const char* const kTinyTemplate =
    "{% if tools %}<|im_start|>system\n# Tools\n{% for t in tools %}{{ t | tojson }}\n{% endfor %}<|im_end|>\n{% endif %}"
    "{% for m in messages %}"
    "{% if m.role == 'tool' %}<|im_start|>user\n<tool_response>\n{{ m.content }}\n</tool_response><|im_end|>\n"
    "{% else %}<|im_start|>{{ m.role }}\n"
    "{% if m.reasoning_content %}<think>\n{{ m.reasoning_content }}\n</think>\n\n{% endif %}{{ m.content }}"
    "{% for c in m.tool_calls or [] %}{{ '\\n' }}<tool_call>\n{{ c.function | tojson }}\n</tool_call>{% endfor %}<|im_end|>\n"
    "{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

/// Writes the tiny model's GGUF and its pack into `dir`; the pack's path, empty (after a failed check) when it could
/// not be made. `arch` is the family: qwen2, or qwen3, whose replies think; `pre` the pre-tokenizer: qwen4 makes it a
/// Qwen4, whose turns the front encodes itself and which reads images, mistral5 a Mistral 5, which has no template either
/// (tekken is the other name of its rule).
inline std::string tiny_pack(const Scratch& dir, const std::string& arch = "qwen2", const std::string& pre = "qwen2") {
    std::string out;
    const auto u32 = [&](uint32_t v) { out.append((const char*) &v, 4); };
    const auto u64 = [&](uint64_t v) { out.append((const char*) &v, 8); };
    const auto str = [&](const std::string& s) { u64(s.size()); out += s; };
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    int high = 256;
    for (int b = 0; b < 256; ++b) {   // GPT-2's spelling of the bytes: the printable ones as they are, the others from U+0100 on
        const bool plain = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        const int cp = plain ? b : high++;
        tokens.push_back(cp < 0x80 ? std::string(1, (char) cp) : std::string{(char) (0xC0 | cp >> 6), (char) (0x80 | (cp & 0x3F))});
        types.push_back(1);
    }
    const bool mistral5 = pre == "mistral5" || pre == "tekken";
    std::vector<std::string> merges = {"h e", "l l", "he ll", "hell o", "t h", "th e", "a n", "i n"};
    if (mistral5) merges.insert(merges.end(), {"0 2", "02 6"});   // a group of three digits
    for (const std::string& m : merges) {
        tokens.push_back(m.substr(0, m.find(' ')) + m.substr(m.find(' ') + 1));
        types.push_back(1);
    }
    for (const auto& [text, type] : mistral5 ? mistral5_tokens() : added_tokens()) {
        tokens.push_back(text);
        types.push_back(type);
    }
    out += "GGUF";
    u32(3);
    u64(0);                    // tensors
    u64(mistral5 ? 10 : 11);   // keys
    const auto text = [&](const char* key, const std::string& v) { str(key); u32(8); str(v); };
    const auto number = [&](const std::string& key, uint32_t v) { str(key); u32(4); u32(v); };
    text("general.architecture", arch);
    text("general.name", "tiny");
    number(arch + ".block_count", 1);
    number(arch + ".embedding_length", 8);
    number(arch + ".attention.head_count", 1);
    text("tokenizer.ggml.model", "gpt2");
    text("tokenizer.ggml.pre", pre);
    if (!mistral5) text("tokenizer.chat_template", kTinyTemplate);
    const auto strings = [&](const char* key, const std::vector<std::string>& v) {
        str(key);
        u32(9);
        u32(8);
        u64(v.size());
        for (const std::string& s : v) str(s);
    };
    strings("tokenizer.ggml.tokens", tokens);
    strings("tokenizer.ggml.merges", merges);
    str("tokenizer.ggml.token_type");
    u32(9);
    u32(5);
    u64(types.size());
    for (const int32_t t : types) u32((uint32_t) t);
    out.append(64, '\0');   // the (empty) data section starts within the file
    const std::string name = "tiny-" + arch + "-" + pre, gguf = dir.write(name + ".gguf", out), pack = dir.path(name + ".basalt");
    std::string err;
    const bool ok = front::make_companion(gguf, pack, err);
    check(ok, "the tiny model's pack is made (" + arch + ", " + pre + ")", err);
    return ok ? pack : std::string();
}

/// An answer as the client read it.
struct Answer {
    int status = 0;   ///< 0: none came
    std::string head, body;
    bool closed = false;   ///< the server ended the connection
};

/// One raw connection to 127.0.0.1.
class Client {
public:
#ifdef _WIN32
    using Socket = SOCKET;
#else
    using Socket = int;
#endif
    explicit Client(int port) {
#ifdef _WIN32
        static const int started = [] { WSADATA d; return WSAStartup(MAKEWORD(2, 2), &d); }();
        (void) started;
#endif
        s_ = socket(AF_INET, SOCK_STREAM, 0);
        const sockaddr_in a = local(port);
        open_ = ::connect(s_, (const sockaddr*) &a, sizeof a) == 0;
    }
    ~Client() { close(); }
    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;

    bool connected() const { return open_; }
    void close() {
        if (s_ == (Socket) -1) return;
#ifdef _WIN32
        closesocket(s_);
#else
        ::close(s_);
#endif
        s_ = (Socket) -1;
    }
    bool send(const std::string& bytes) {
#ifdef _WIN32
        const int flags = 0;
#else
        const int flags = MSG_NOSIGNAL;
#endif
        for (size_t at = 0; at < bytes.size();) {
            const auto n = ::send(s_, bytes.data() + at, (int) (bytes.size() - at), flags);
            if (n <= 0) return false;
            at += (size_t) n;
        }
        return true;
    }
    /// Reads until the connection ends, `seconds` pass or `done` says what came is enough.
    template <class Done>
    std::string read(double seconds, Done done) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
        while (!done(got_)) {
            const auto left = std::chrono::duration_cast<std::chrono::microseconds>(until - std::chrono::steady_clock::now()).count();
            if (left <= 0) break;
            fd_set set;
            FD_ZERO(&set);
            FD_SET(s_, &set);
            timeval tv{(long) (left / 1000000), (long) (left % 1000000)};
            if (select((int) s_ + 1, &set, nullptr, nullptr, &tv) <= 0) break;
            char buf[16384];
            const auto n = recv(s_, buf, sizeof buf, 0);
            if (n <= 0) {
                closed_ = true;
                break;
            }
            got_.append(buf, (size_t) n);
        }
        return std::exchange(got_, {});
    }
    /// One answer: its head and the Content-Length bytes after it (`body` false: the head alone), or, without a length,
    /// everything until the connection ends.
    Answer answer(double seconds = 20, bool body = true) {
        size_t end = 0, len = 0;
        bool sized = false;
        const std::string all = read(seconds, [&](const std::string& got) {
            if (end == 0) {
                const size_t e = got.find("\r\n\r\n");
                if (e == std::string::npos) return false;
                end = e + 4;
                if (const size_t cl = got.substr(0, end).find("Content-Length: "); cl != std::string::npos) {
                    sized = true;
                    len = body ? (size_t) std::stoull(got.substr(cl + 16)) : 0;
                }
            }
            return sized && got.size() >= end + len;
        });
        Answer a;
        a.closed = closed_;
        if (all.rfind("HTTP/1.1 ", 0) != 0) return a;
        a.status = std::stoi(all.substr(9, 3));
        a.head = all.substr(0, end);
        if (end) a.body = all.substr(end, sized ? len : std::string::npos);
        if (sized && end) got_ = all.substr(end + len);
        return a;
    }
    /// Whether the server ends the connection within `seconds`, sending nothing more.
    bool ends(double seconds) { return read(seconds, [](const std::string&) { return false; }).empty() && closed_; }

    static sockaddr_in local(int port) {
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons((uint16_t) port);
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        return a;
    }

private:
    Socket s_ = (Socket) -1;
    bool open_ = false, closed_ = false;
    std::string got_;
};

/// A request of `method` on `path` with a JSON body, as one text; `headers` are whole lines, each with its CRLF.
inline std::string request(const std::string& method, const std::string& path, const std::string& body = {}, const std::string& headers = {}) {
    std::string r = method + " " + path + " HTTP/1.1\r\nHost: localhost\r\n" + headers;
    if (!body.empty()) r += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    return r + "\r\n" + body;
}

}  // namespace basalt::test
