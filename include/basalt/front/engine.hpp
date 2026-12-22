// include/basalt/front/engine.hpp - the native front's engine client (docs/design/native-front.md): one engine child
// (`basalt --serve <args>`) driven over its stdin/stdout line protocol (src/program/serve/protocol.cpp, commands.cpp;
// the protocol's summary is at the head of serve/engine/process.py): start and READY, the INFO facts, a solo request
// (GENT with the text, or GEN with token ids) and its events, STOP, QUIT; with batch slots (INFO batch_slots=N) a request
// runs in a slot: BGENT/BGEN admits it (its prompt read as a GEN 1, then BADM, or BWAIT when the KV pool has no room
// until a slot ends), BT/BP/BDONE carry the slot's tokens, BSTOP ends it.
#pragma once

#include "basalt/front/json.hpp"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace basalt::front {

/// One request: the prompt as text (the engine tokenizes it; `plain` byte spans stay text) or as token ids.
struct GenRequest {
    std::string text;
    std::vector<std::pair<size_t, size_t>> plain;
    std::vector<int32_t> ids;
    bool use_text = true;
    int64_t max_new = 0;
    bool clip = false;   ///< cut max_new to the room the context leaves
    /// What the conversation's next turn keeps of the prompt, when it is not all of it: bytes of the text, or ids; -1:
    /// nothing is said. The engine keeps a checkpoint there.
    int64_t hold = -1;
    /// Sampling and request keys as the engine reads them (request_parse.cpp): temperature, top_p, top_k, min_p,
    /// seed, penalty_*, logit_bias, grammar, gprompt, logprobs, ... Values are written as they are.
    std::vector<std::pair<std::string, std::string>> keys;
    /// With token ids: the request's image embeddings file (GENI).
    std::string embeddings;
};

/// The run's figures from its DONE line.
struct GenDone {
    int64_t generated = 0, prompt = 0, reused = 0;
    double prompt_ms = 0, decode_ms = 0;
    std::string finish;
    int64_t drafts_accepted = 0, drafts_offered = 0, windows = 0;
    std::vector<std::string> fields;   ///< every field as sent
};

/// A request refused because the prompt, or the prompt with its answer, does not fit: the counts, for the sentence each
/// API's clients act on (serve/prompt.py ContextOverflow).
struct ContextRefusal {
    int64_t prompt = 0;    ///< the prompt's tokens
    int64_t max_new = 0;   ///< the answer's, when the prompt alone would have fitted; 0: it leaves no room
    int64_t context = 0;   ///< the context's tokens; 0: the context fits it, the KV pool has no room (`why`)
    std::string why;

    /// From an ERR line's text: `context_overflow`, `context_no_room` or `context_kv_room` (basalt/protocol.hpp).
    static std::optional<ContextRefusal> of(const std::string& err);
    std::string text() const;
    /// As Anthropic's API words it: a client shortens its conversation, or lowers max_tokens, on these words.
    std::string anthropic_text() const;
};
/// Positions the engine keeps free: prompt + max_new + this <= context.
constexpr int64_t kContextSlack = 8;

struct GenEvent {
    enum class Kind { Counted, Progress, Resume, Token, Heartbeat } kind = Kind::Heartbeat;
    int64_t a = 0, b = 0;   ///< Counted: prompt tokens, max_new; Progress: read, total; Resume: reused; Token: id
    double rate = 0;        ///< Progress: tok/s
    /// Token with logprobs: the pick's log probability and the alternatives (id, logprob).
    bool has_logprob = false;
    double logprob = 0;
    std::vector<std::pair<int32_t, double>> top;
};

class Engine {
public:
    Engine() = default;
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    /// Starts `exe --serve args...`, its stderr into `log_path`, and waits up to `ready_s` for READY. False with `err`
    /// (the engine's own last error line when it left one).
    bool start(const std::string& exe, const std::vector<std::string>& args, const std::string& log_path, std::string& err,
               int ready_s = 900);
    bool alive() const;
    int64_t context() const { return context_; }
    /// The engine's batch slots (INFO batch_slots), 0 for the solo engine.
    int slots() const;
    bool can_stop() const { return can_stop_; }
    /// The INFO facts (k=v of every INFO line before READY), as strings.
    Json info() const;   // a copy: a load writes it while the status routes read it
    std::vector<int32_t> eos_ids() const;

    /// Runs one solo request: `on_event` gets each event (a heartbeat every `beat_s` seconds of quiet, also while the
    /// request waits for the control stream or for room); returning false stops the request (STOP, then the lines up to
    /// DONE are drained). False with `err` on ERR, a dead engine
    /// or silence; `err_request` tells a client's fault (the prompt does not fit) from an engine failure.
    /// `slot` >= 0 runs it in that batch slot (the caller owns the slot until this returns); the events and the figures
    /// are a solo run's. Requests in different slots run at once.
    bool generate(const GenRequest& r, const std::function<bool(const GenEvent&)>& on_event, GenDone& done, std::string& err,
                  bool& err_request, double beat_s = 1.0, double silence_s = 300.0, int slot = -1);
    /// A control command (VRAM [mib], SLEEP, WAKE, TRACE): its reply, the first line that starts with one of `replies`.
    /// False with `err` on ERR (the engine's words), a dead engine or no reply within `timeout_s`.
    bool command(const std::string& line, const std::vector<std::string>& replies, std::string& reply, std::string& err,
                 double timeout_s = 120.0);
    /// ENC: the engine's own image encoder reads each (image file, output file); one token count per image. False with
    /// `err` (`refused`: the engine could not read an image, the client's fault).
    bool encode_images(const std::vector<std::pair<std::string, std::string>>& jobs, std::vector<int64_t>& tokens, std::string& err,
                       bool& refused, double timeout_s = 600.0);
    /// Ends the engine at once (no QUIT): a silent or stuck engine. alive() is false after it; close() collects it.
    void kill();
    /// QUIT, then a wait, then a kill.
    void close(int wait_ms = 20000);

private:
    bool send_line(const std::string& s);
    // the next stdout line (of the control stream, or of batch slot `slot`), waiting at most timeout_ms; false at the
    // timeout; `eof` when the engine is gone
    bool next_line(std::string& line, int timeout_ms, bool& eof, int slot = -1);
    void pump();
    // the request line: GENT/GEN, or BGENT/BGEN in a slot
    bool send_request(const GenRequest& r, int slot);
    // a slot's run after its admission: BT/BP to events, BDONE to its figures
    bool slot_run(int slot, const std::function<bool(const GenEvent&)>& on_event, GenDone& done, std::string& err, double beat_s,
                  double silence_s);

    void* proc_ = nullptr;   // platform::PipedChild
    std::thread pump_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::string> lines_;                 // the control stream (solo replies, admissions, ENC, ...)
    std::vector<std::deque<std::string>> slot_lines_;   // each batch slot's BT/BP/BDONE lines
    uint64_t slot_ends_ = 0;                        // BDONE lines so far (a request told BWAIT waits for the next)
    std::timed_mutex ctl_mu_;                       // one reader of the control stream at a time
    bool eof_ = false;
    int64_t context_ = 0;
    bool can_stop_ = false;
    Json info_ = Json::object();
    std::mutex write_mu_;
};

}  // namespace basalt::front
