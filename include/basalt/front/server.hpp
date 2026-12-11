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

#include <mutex>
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
};

/// A config file (version 2) as the front's settings: server host and port, the first model, its options and engine
/// flags; a GGUF model stands for its companion pack. False with `err`.
bool load_config(const std::string& path, FrontConfig& cfg, std::string& err);

class Front {
public:
    /// Loads the tokenizer and template, starts the engine; false with `err`.
    bool start(const FrontConfig& cfg, std::string& err);
    /// Serves HTTP until stop().
    bool serve(std::string& err);
    void stop();

    /// The routes, for tests and for a server that embeds the front.
    void handle(const http::Request& req, http::Response& res);

private:
    void json_reply(http::Response& res, int status, const Json& body);
    void error_reply(http::Response& res, int status, const std::string& message, const char* type = "invalid_request_error");
    void completions(const http::Request& req, http::Response& res, const Json& body);
    void chat(http::Response& res, const Json& body);
    void apply_template(http::Response& res, const Json& body);
    bool render(const Json& body, std::string& prompt, std::string& err, Json* tools_out = nullptr, Json* kwargs_out = nullptr,
                std::vector<std::pair<size_t, size_t>>* plain = nullptr, Json* images = nullptr);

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

/// A GGUF model's companion pack in the cache (serve/engine/modelfile.py companion_pack): ~/.cache/basalt/gguf/<stem>-<key>.basalt,
/// the key the head of sha256(path|size|mtime_ns)
std::string companion_path(const std::string& gguf);
/// Make it (src/front/companion.cpp): the tokenizer, chat template and metadata; the weights stay in the GGUF
bool make_companion(const std::string& gguf, const std::string& out, std::string& err);

}  // namespace basalt::front
