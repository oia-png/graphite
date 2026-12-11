// include/basalt/front/server.hpp - the native front's server (docs/design/native-front.md), phase 0/1: one model's
// engine child, its tokenizer and chat template, and the routes /health, /v1/models, /tokenize, /detokenize,
// /apply-template and /v1/completions (stream or not). Requests run one at a time on the solo engine.
#pragma once

#include "basalt/front/dialect.hpp"
#include "basalt/front/engine.hpp"
#include "basalt/front/http.hpp"
#include "basalt/front/jinja.hpp"
#include "basalt/front/json.hpp"
#include "basalt/front/tokens.hpp"
#include "basalt/front/vision.hpp"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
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
    std::string api_key;              ///< empty: none
    Json sampling_defaults = Json::object();   ///< the config's sampling (temperature, top_p, ...) under each request's
    std::string reasoning_effort;     ///< the config's default effort, for a request that names none
    int thinking_loop_tokens = 256;   ///< one token repeated this often in the thinking ends it (0: off)
    int answer_room = -1;             ///< tokens of a thinking reply's cap kept for its answer (-1: auto, 0: none)
    int64_t reasoning_budget_tokens = 0;   ///< the default thinking budget (0: none)
    bool grammar = true;              ///< tools and JSON formats enforced by the engine's grammar (the config's grammar option)
    double idle_unload_s = 0;         ///< the model unloads after this long without a request (0: never)
};

/// A config file (version 2) as the front's settings: server host and port, the first model, its options and engine
/// flags; a GGUF model stands for its companion pack. False with `err`.
bool load_config(const std::string& path, FrontConfig& cfg, std::string& err);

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

    /// The routes, for tests and for a server that embeds the front.
    void handle(const http::Request& req, http::Response& res);

private:
    void json_reply(http::Response& res, int status, const Json& body, const http::Headers& extra = {});
    void error_reply(http::Response& res, int status, const std::string& message, const char* type = "invalid_request_error");
    void completions(const http::Request& req, http::Response& res, const Json& body);
    void chat(const http::Request& req, http::Response& res, const Json& body);
    void messages(const http::Request& req, http::Response& res, const Json& body, bool count_only);
    void responses(const http::Request& req, http::Response& res, const Json& body);
    void answer_now(const http::Request& req, http::Response& res, const Json& body);
    // template messages, tools and keywords as the prompt (the server's default effort applied; Qwen4's encoder or the template)
    bool render_messages(const Json& messages, const Json& tools, Json kwargs, std::string& prompt, std::string& err, Json* tools_out,
                         Json* kwargs_out, std::vector<std::pair<size_t, size_t>>* plain);
    // the run every chat API shares (src/front/server.cpp): a request as its API read it, how the API shapes the output,
    // and what the run came to
    struct ChatJob;
    struct ChatSink;
    struct ChatOutcome;
    ChatOutcome run_chat(ChatJob& job, ChatSink& sink);
    void apply_template(http::Response& res, const Json& body);
    bool render(const Json& body, std::string& prompt, std::string& err, Json* tools_out = nullptr, Json* kwargs_out = nullptr,
                std::vector<std::pair<size_t, size_t>>* plain = nullptr, Json* images = nullptr, bool anthropic = false);

    // the model's lifecycle (serve/service.py load, unload, ensure_loaded): loaded in the background at start, ended
    // between requests by POST /unload (QUIT: the engine writes what it holds first), loaded again by the next request
    enum class Load { Unloaded, Loading, Loaded, Failed };
    bool load_engine(std::string& err);     // starts the engine (life_mu_ not held, no other start or end running)
    // waits for a load under way; loads an unloaded or dead engine, holding gen_mu_ (taken here unless `holding_gen`): a
    // request still draining the old engine's lines must not see it restarted under it
    bool ensure_engine(std::string& err, bool holding_gen = false);
    std::string unload_engine();            // "unloaded", "not loaded" or "busy"
    Json model_row();
    Json slot_rows();
    Json status_json();
    Json props_json();
    // one solo run, its events counted into the live request's figures
    bool run_gen(const GenRequest& g, const std::function<bool(const GenEvent&)>& on_event, GenDone& done, std::string& err,
                 bool& err_request);
    void begin_live(const char* api, int64_t max_tokens);
    void end_live(const Json& timings);
    std::mutex life_mu_;
    std::condition_variable life_cv_;
    Load load_ = Load::Unloaded;
    std::string load_err_;
    bool boot_failed_ = false;
    std::thread loader_;
    std::thread idle_;                 // the idle unload's watch
    std::atomic<bool> stopping_{false};
    std::atomic<int64_t> ctx_{0};      // the engine's context (the same for every load of one config)
    int64_t configured_ctx_ = 0;       // the config's, before the first load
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
    // the request the solo engine runs, and the last one (serve/service.py status, slot_last, last_timings)
    struct Live {
        bool busy = false;
        std::string api;
        double started = 0, first_token = -1;
        int64_t prompt = 0, prefill_done = 0, generated = 0, max_tokens = -1, reused = -1;
    };
    std::mutex live_mu_;
    Live live_;
    int64_t ctx_held_ = 0;
    Json last_timings_;
    int64_t requests_done_ = 0;
    double last_request_at_ = 0;
    FrontConfig cfg_;
    Engine engine_;
    Vocab vocab_;
    jinja::Template tmpl_;
    std::string bos_text_, eos_text_;
    std::vector<int32_t> eos_ids_;
    bool llama_ = false, thinks_ = false;   // the family: Llama 3 turns and calls; Qwen3 opens a <think> block
    bool qwen4_ = false;                    // Qwen4: its own encoder (front/qwen4.hpp) and the Qwen parser
    std::mutex gen_mu_;   // the solo engine runs one request at a time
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
