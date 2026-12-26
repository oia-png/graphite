// include/basalt/front/server.hpp - the native front's server (docs/design/native-front.md), phase 0/1: one model's
// engine child, its tokenizer and chat template, and the routes /health, /v1/models, /tokenize, /detokenize,
// /apply-template and /v1/completions (stream or not). Requests run one at a time on the solo engine.
#pragma once

#include "basalt/front/dialect.hpp"
#include "basalt/front/engine.hpp"
#include "basalt/front/http.hpp"
#include "basalt/front/jinja.hpp"
#include "basalt/front/json.hpp"
#include "basalt/front/literals.hpp"
#include "basalt/front/recall.hpp"
#include "basalt/front/tokens.hpp"
#include "basalt/front/vision.hpp"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <thread>
#include <string>
#include <vector>

namespace basalt::front {

struct FrontConfig {
    std::string pack;                 ///< the model's .basalt (or companion pack of a GGUF)
    std::string alias;                ///< the model's name in the API
    std::string engine_exe;           ///< basalt.exe
    std::vector<std::string> engine_args;   ///< after --serve (--model is added from `pack`)
    std::string engine_log;           ///< the engine's stderr
    std::string host = "127.0.0.1";
    int port = 8080;
    int max_running = 1;              ///< the config's max-running (the engine's batch slots it asks for)
    std::string api_key;              ///< empty: none
    Json sampling_defaults = Json::object();   ///< the config's sampling (temperature, top_p, ...) under each request's
    std::string reasoning_effort;     ///< the config's default effort, for a request that names none
    int thinking_loop_tokens = 256;   ///< one token repeated this often in the thinking ends it (0: off)
    int answer_room = -1;             ///< tokens of a thinking reply's cap kept for its answer (-1: auto, 0: none)
    int64_t reasoning_budget_tokens = 0;   ///< the default thinking budget (0: none)
    bool grammar = true;              ///< tools and JSON formats enforced by the engine's grammar (the config's grammar option)
    double idle_unload_s = 0;         ///< the model unloads after this long without a request (0: never)
    int recall_tokens = 1024;         ///< passage tokens in front of a user message, from earlier pages (--kv-window) and recall_dir each (0: none)
    std::string recall_dir;           ///< a folder of texts whose passages every user message asks for (empty: none)
};

/// A config file (version 2) as the front's settings: server host and port, the first model, its options and engine
/// flags; a GGUF model stands for its companion pack. False with `err`.
bool load_config(const std::string& path, FrontConfig& cfg, std::string& err);
/// An API key as a client can send it: `value` without the spaces and line ends around it, which an HTTP header loses.
/// False with `err` when nothing is left: an empty key never means "no key".
bool api_key_of(const std::string& value, std::string& key, std::string& err);
/// The key in the first line of the file `path` (UTF-8). False with `err` when it cannot be read or holds no key there.
bool api_key_from_file(const std::string& path, std::string& key, std::string& err);
/// `basalt serve MODEL [--name value ...]`: the model (.basalt or .gguf) and the options after it as one config entry.
bool model_config(const std::string& model, const std::vector<std::string>& flags, FrontConfig& cfg, std::string& err);

class Front {
public:
    /// Loads the tokenizer and template and starts loading the model in the background (serve/service.py start_load);
    /// false with `err`.
    bool start(const FrontConfig& cfg, std::string& err);
    /// Serves HTTP until stop(); false with `err` when the model could not be loaded at start.
    bool serve(std::string& err);
    /// Asks serve() to return (async-signal-safe: one atomic store); stop() then ends the engine with QUIT.
    void request_stop() { server_.stop(); }
    void stop();

    /// Whether a request may go on, judged by its head before the body is read: the Host, the API key, a route there is,
    /// and the Origin of a web page. False when it answered the request.
    bool admit(const http::Request& req, http::Response& res);
    /// The routes, for a request admit() let through.
    void handle(const http::Request& req, http::Response& res);

private:
    void json_reply(http::Response& res, int status, const Json& body, const http::Headers& extra = {});
    void error_reply(http::Response& res, int status, const std::string& message, const char* type = "invalid_request_error");
    void completions(const http::Request& req, http::Response& res, const Json& body);
    void chat(const http::Request& req, http::Response& res, const Json& body);
    void messages(const http::Request& req, http::Response& res, const Json& body, bool count_only);
    void responses(const http::Request& req, http::Response& res, const Json& body);
    void answer_now(const http::Request& req, http::Response& res, const Json& body);
    // what a side reading is asked for, and the request's messages as render_messages took them, rendered again with the
    // note (src/front/side.cpp)
    struct SideAsk {
        Recall::Side found;
        Json messages, tools, kwargs;
    };
    // whether the engine reads a prompt apart from the conversation (INFO fresh=1) on the one lane; waits for a load
    bool reads_fresh();
    // the found pages read alone before the request's own run, their facts kept as the message's note; false: the client left
    bool read_aside(const SideAsk& ask, const std::string& prompt, const std::vector<std::pair<size_t, size_t>>& plain, int64_t want,
                    const std::function<bool()>& waiting, const std::atomic<bool>& answer_now);
    // the family's encoder or the template
    bool encode(const Json& messages, const Json& tools, const Json& kwargs, std::string& prompt, std::string& err,
                std::vector<std::pair<size_t, size_t>>* plain);
    // template messages, tools and keywords as the prompt (the server's default effort applied; the family's encoder or the
    // template); `hold`: the byte where the pages read again for this turn alone begin (GenRequest::hold), -1 none
    bool render_messages(const Json& messages, const Json& tools, Json kwargs, std::string& prompt, std::string& err, Json* tools_out,
                         Json* kwargs_out, std::vector<std::pair<size_t, size_t>>* plain, int64_t* hold = nullptr, SideAsk* side = nullptr);
    // the run every chat API shares (src/front/server.cpp): a request as its API read it, how the API shapes the output,
    // and what the run came to
    struct ChatJob;
    struct ChatSink;
    struct ChatOutcome;
    ChatOutcome run_chat(ChatJob& job, ChatSink& sink);
    void apply_template(http::Response& res, const Json& body);
    // `shown`: the prompt is only shown, its pictures not read, so none is refused
    bool render(const Json& body, std::string& prompt, std::string& err, Json* tools_out = nullptr, Json* kwargs_out = nullptr,
                std::vector<std::pair<size_t, size_t>>* plain = nullptr, Json* images = nullptr, bool anthropic = false, bool shown = false,
                int64_t* hold = nullptr, SideAsk* side = nullptr);
    // whether the template messages' pictures can reach the prompt (serve/service_prompt.py _check_images); asked before
    // they are read, so that a server that takes none says so whatever their sources are
    bool takes_images(const Json& messages, std::string& err) const;
    // whether the reply may open a thinking block; `force` is a forced call's opening
    bool thinking_on(const Json& kwargs, const std::string& force) const;

    // the model's lifecycle (serve/service.py load, unload, ensure_loaded): loaded in the background at start, ended
    // between requests by POST /unload (QUIT: the engine writes what it holds first), loaded again by the next request
    enum class Load { Unloaded, Loading, Loaded, Failed };
    bool load_engine(std::string& err);     // starts the engine (life_mu_ not held, no other start or end running)
    // waits for a load under way; loads an unloaded or dead engine, holding gen_mu_ whole: a request still draining the
    // old engine's lines must not see it restarted under it (requests call it before they take a lane)
    bool ensure_engine(std::string& err);
    std::string unload_engine();            // "unloaded", "not loaded" or "busy"
    // POST /sleep, /wake (serve/router.py sleep_control): the engine gives its expert cache's VRAM back between requests
    // and takes it again; asleep, requests are refused until a wake, also when the engine has ended meanwhile (an unload,
    // a crash): the wake then loads it. "asleep", "awake", "busy", "not loaded" or "refused" (the engine's reason in `err`)
    std::string sleep_control(bool wake, std::string& err);
    // the control routes (serve/handler.py): /v1/load, /v1/unload, /models/load, /models/unload, /sleep, /wake,
    // /v1/vram, /v1/trace; true when `path` was one
    bool control_route(const std::string& path, const Json& body, http::Response& res);
    std::atomic<bool> asleep_{false};
    Json model_row();
    Json slot_rows();
    Json status_json();
    Json props_json();
    // one run in lane `lane` (its batch slot, or the solo engine), its events counted into the lane's live figures
    bool run_gen(int lane, const GenRequest& g, const std::function<bool(const GenEvent&)>& on_event, GenDone& done, std::string& err,
                 bool& err_request);
    void begin_live(int lane, const char* api, int64_t max_tokens);
    void end_live(int lane, const Json& timings);
    // lanes: the engine's batch slots, one request each (one lane for the solo engine). A request takes the free lane
    // whose last prompt shares the longest head with its own (its conversation's K/V likely sits in that slot), the
    // requests in their arrival order; gen_mu_ is held shared meanwhile (a load, an unload or the end takes it whole).
    struct Lane {
        bool busy = false;
        std::string text;   // the last prompt it ran
        double used = 0;
    };
    struct LaneHold;
    // the lane, or -1 when `waiting` said the request's client is gone: asked every half second in the queue, and once
    // more before the lane is given
    int take_lane(const std::string& text, const std::function<bool()>& waiting);
    void give_lane(int lane);
    void size_lanes();   // after a load: a lane per batch slot of the engine
    std::mutex lane_mu_;
    std::condition_variable lane_cv_;
    std::vector<Lane> lanes_;
    uint64_t lane_tickets_ = 0;      // given out so far
    std::set<uint64_t> lane_queue_;   // those of the requests that wait, the next one first
    std::mutex life_mu_;
    std::condition_variable life_cv_;
    Load load_ = Load::Unloaded;
    std::string load_err_;
    bool boot_failed_ = false;
    std::thread loader_;
    std::thread idle_;                 // the idle unload's watch
    std::atomic<bool> stopping_{false};
    std::atomic<int64_t> ctx_{0};      // the engine's context (the same for every load of one config)
    // the load under way, from the engine log's `basalt load: weights <done> <total>` lines (-1: no total yet)
    std::atomic<int> load_pct_{-1};
    std::atomic<int64_t> load_bytes_{0};
    int gpu_index_ = 0;                // the main card as nvidia-smi numbers it (the config's gpu, first of a list)
    int64_t configured_ctx_ = 0;       // the config's, before the first load
    int64_t window_ = 0;               // the engine's attention window (--kv-window) when it is shorter than the context, else 0
    Recall recall_;
    double started_at_ = 0;
    bool images_ = false;              // the engine encodes images (--vision)
    bool eos_merged_ = false;
    std::string template_src_;
    // the requests running or waiting, for answer now (serve/live.py): by id, and the ids of the last ones that finished
    struct LiveReq {
        std::string id, client_id, session;
        std::string state = "queued";   // queued, prompt, thinking, answering
        bool thinking = true;
        uint64_t seq = 0;   // the order requests came in (a session's newest)
        std::atomic<bool> answer_now{false};
    };
    uint64_t reqs_seq_ = 0;
    std::mutex reqs_mu_;
    std::map<std::string, std::shared_ptr<LiveReq>> reqs_;
    std::vector<std::pair<std::string, std::string>> finished_;   // (id or client id, request id), oldest first
    std::set<std::string> host_names_;   // the names this server answers to without an API key (DNS-rebinding check)
    // each lane's request (serve/service.py status, slot_last, last_timings), and the last timings
    struct Live {
        bool busy = false;
        std::string api;
        double started = 0, first_token = -1;
        int64_t prompt = 0, prefill_done = 0, generated = 0, max_tokens = -1, reused = -1;
    };
    std::mutex live_mu_;
    std::vector<Live> live_ = std::vector<Live>(1);
    std::vector<int64_t> ctx_held_ = std::vector<int64_t>(1, 0);
    Json last_timings_;
    int64_t requests_done_ = 0;
    double last_request_at_ = 0;
    FrontConfig cfg_;
    Engine engine_;
    Vocab vocab_;
    Literals literals_;   // what of the messages' text spells a special token (the template path)
    jinja::Template tmpl_;
    std::string bos_text_, eos_text_;
    std::vector<int32_t> eos_ids_;
    bool llama_ = false, thinks_ = false;   // the family: Llama 3 turns and calls; Qwen3 opens a <think> block
    bool qwen4_ = false;                    // Qwen4: its own encoder (front/qwen4.hpp) and the Qwen parser
    bool mistral5_ = false;                 // Mistral 5: its own encoder and parser (front/mistral5.hpp)
    std::shared_mutex gen_mu_;   // requests hold it shared (each in its lane); loads, unloads and the end whole
    Vision vision_;       // the images a request carries, through the engine's encoder
    http::Server server_;
};

/// The OpenAI chat request's messages and tools as the chat templates take them (serve/frontend.py
/// openai_to_messages): developer as system, tool results with _call_id, calls as {function: {name, arguments as an
/// object}, _call_id}, flat tools; and the template keywords (enable_thinking passed only when off). False with `err`.
bool openai_to_template(const Json& req, Json& messages, Json& tools, Json& kwargs, std::string& err, Json* images = nullptr);
/// Anthropic Messages as the chat templates take them (serve/frontend.py anthropic_to_messages): the system and the
/// messages' blocks (text, images, thinking, tool_use, tool_result), the tools, thinking from thinking / output_config.effort;
/// `think_unasked` false renders a request that asks nothing about thinking without it.
bool anthropic_to_template(const Json& req, bool think_unasked, Json& messages, Json& tools, Json& kwargs, std::string& err,
                           Json* images = nullptr);

/// A GGUF model's companion pack in the cache (serve/engine/modelfile.py companion_pack): ~/.cache/basalt/gguf/<stem>-<key>.basalt,
/// the key the head of sha256(path|size|mtime_ns)
std::string companion_path(const std::string& gguf);
/// Make it (src/front/companion.cpp): the tokenizer, chat template and metadata; the weights stay in the GGUF
bool make_companion(const std::string& gguf, const std::string& out, std::string& err);
/// A pack's cache folder (serve/engine/modelfile.py cache_dir): ~/.cache/basalt/<its meta section's sha256, 16 hex>; empty
/// when the file is not a pack
std::string pack_cache_dir(const std::string& pack);

}  // namespace basalt::front
