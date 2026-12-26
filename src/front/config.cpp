// src/front/config.cpp - a config file (version 2, serve/config.py) as the native front's settings: the server's host
// and port, the first model entry, its model options and its engine flags (include/basalt/front/server.hpp).
#include "basalt/core/model_file.hpp"
#include "basalt/front/server.hpp"
#include "basalt/front/tokens.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace basalt::front {
namespace {

namespace fs = std::filesystem;

std::string config_name(const std::string& key) {
    std::string n;
    for (char c : key) n += c == '_' ? '-' : (char) std::tolower((unsigned char) c);
    while (n.rfind("--", 0) == 0) n.erase(0, 2);
    return n;
}

// the options of the `server` block this front does not read and --python's server does (docs/configuration/index.md)
bool python_server_option(const std::string& name) {
    static const char* const names[] = {
        "allowed-host", "cors-origin", "cost-cache-hit", "cost-cache-write", "cost-in", "cost-out", "debug", "dynatemp-exponent",
        "dynatemp-max", "dynatemp-min", "force-call-on-reopen", "gbnf-grammar", "health-loading", "image-dir", "image-remote-only",
        "image-url-host", "lazy", "max-loaded-models", "max-payload-mib", "max-queue", "mock-engine", "model-cache-mib",
        "more-samplers", "open", "pool-spread", "queue-timeout", "request-lines", "script", "session-headers", "smoothing-curve",
        "smoothing-factor", "tfs", "thinking-temperature", "tokenizer", "top-a", "totals-file", "totals-reset", "typical", "web-host",
        "web-port", "xtc-probability", "xtc-threshold"};
    return std::any_of(std::begin(names), std::end(names), [&](const char* n) { return name == n; });
}

// a key in a file that is shared or shown is a leaked one: refused in every section, however it is spelled
bool no_api_key(const Json& section, std::string& err) {
    for (const auto& [k, v] : section.members()) {
        std::string letters;
        for (const char c : k)
            if (std::isalpha((unsigned char) c)) letters += (char) std::tolower((unsigned char) c);
        if (letters.rfind("apikey", 0) != 0) continue;
        err = "api-key can't be set in a config file; pass --api-key or --api-key-file on the command line";
        return false;
    }
    return true;
}

std::string value_text(const Json& v) {
    if (v.is_string()) return v.str();
    if (v.is_int()) return v.dump();
    return py_float(v.as_number());
}

// the engine words of one entry (serve/config.py engine_words): a switch is its flag or nothing, a value or a list
bool engine_words(const std::string& key, const Json& v, std::vector<std::string>& out, std::string& err) {
    const std::string flag = "--" + config_name(key);
    if (v.is_bool()) {
        if (v.as_bool()) out.push_back(flag);
        return true;
    }
    std::vector<Json> items = v.is_array() ? v.items() : std::vector<Json>{v};
    for (const Json& x : items)
        if (!(x.is_string() || x.is_number()) || (x.is_string() && x.str().empty())) {
            err = "engine." + key + ": expected a string or number, or true/false for a switch";
            return false;
        }
    out.push_back(flag);
    for (const Json& x : items) out.push_back(value_text(x));
    return true;
}

// the companion pack of a GGUF model (serve/engine/modelfile.py companion_pack), made once when the cache lacks it
std::string companion(const std::string& gguf, std::string& err) {
    const std::string out = companion_path(gguf);
    std::error_code ec0;
    if (fs::is_regular_file(out, ec0)) return out;
    if (!make_companion(gguf, out, err)) return {};
    std::fprintf(stderr, "[server] %s: companion pack %s (the weights stay in the GGUF)\n", fs::path(gguf).filename().string().c_str(), out.c_str());
    return out;
}

// Whether a token's bytes hold a Cyrillic letter (U+0400..U+04FF) as UTF-8 reads them with errors ignored: such a
// letter is a lead byte D0..D3 and a continuation byte, and a lead byte is never another character's continuation.
bool has_cyrillic(const std::string& b) {
    for (size_t i = 0; i + 1 < b.size(); ++i)
        if ((uint8_t) b[i] >= 0xD0 && (uint8_t) b[i] <= 0xD3 && ((uint8_t) b[i + 1] & 0xC0) == 0x80) return true;
    return false;
}

// `"draft-vocab": "cyrillic"` (qwen4exp): the pack's draft vocabulary (mtp/draft_vocab) with every Cyrillic token of
// the vocabulary in its base tier, the tier the DFlash 2 head scores (Qwen4's own list holds 142 of its 18,580), so the
// drafts in Russian are not cut short; the added tier keeps its order without the moved ids. Made once in the model's
// cache folder, as the file --draft-vocab reads (int32 ids: the base tier ascending, then the added tier).
std::string cyrillic_draft_vocab(const std::string& pack, std::string& err) {
    const std::string dir = pack_cache_dir(pack);
    const fs::path out = fs::path(dir.empty() ? "." : dir) / "draft-vocab-cyrillic.bin";
    std::error_code ec;
    if (fs::is_regular_file(out, ec)) return out.string();
    core::ModelFile m;
    std::vector<uint8_t> raw;
    if (!m.open(pack, err, true) || !m.read("mtp/draft_vocab", raw, err)) {
        err = "draft-vocab cyrillic: " + pack + ": " + (err.empty() ? "no draft vocabulary (mtp/draft_vocab)" : err);
        return {};
    }
    std::vector<int32_t> ids(raw.size() / 4);
    std::memcpy(ids.data(), raw.data(), ids.size() * 4);
    size_t n_base = ids.size();   // the base tier ascends; the added tier starts where an id is below the one before it
    for (size_t k = 1; k < ids.size(); ++k)
        if (ids[k] < ids[k - 1]) {
            n_base = k;
            break;
        }
    Vocab v;
    if (!v.load_pack(pack, err)) {
        err = "draft-vocab cyrillic: " + err;
        return {};
    }
    std::vector<int32_t> base(ids.begin(), ids.begin() + (ptrdiff_t) n_base);
    const size_t had = base.size();
    for (int32_t id = 0; (size_t) id < v.size(); ++id)
        if (!v.special(id) && has_cyrillic(v.bytes(id))) base.push_back(id);
    std::sort(base.begin(), base.end());
    base.erase(std::unique(base.begin(), base.end()), base.end());
    std::vector<int32_t> all = base;
    for (size_t k = n_base; k < ids.size(); ++k)
        if (!std::binary_search(base.begin(), base.end(), ids[k])) all.push_back(ids[k]);
    if (all.size() > base.size() && all[base.size()] > base.back()) {   // the engine finds the tier's end by that drop
        err = "draft-vocab cyrillic: the added tier would not start below the base tier's last id";
        return {};
    }
    fs::create_directories(out.parent_path(), ec);
    const fs::path tmp = out.string() + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(all.data()), (std::streamsize) (all.size() * 4));
        if (!f) {
            err = "draft-vocab cyrillic: cannot write " + tmp.string();
            return {};
        }
    }
    fs::rename(tmp, out, ec);
    if (ec) {
        err = "draft-vocab cyrillic: cannot write " + out.string();
        return {};
    }
    std::fprintf(stderr, "[server] draft vocabulary with Cyrillic: %zu base ids (%zu added to the pack's %zu), %zu in all -> %s\n",
                 base.size(), base.size() - had, had, all.size(), out.string().c_str());
    return out.string();
}

// A version 2 config read (path names it in messages; relative model paths are from `here`).
bool config_from_json(const Json& c, const std::string& path, const fs::path& here, FrontConfig& cfg, std::string& err) {
    if (c.get_int("version", 1) < 2) {
        err = path + ": a version 1 config; convert it to version 2";
        return false;
    }
    for (const char* block : {"server", "engine"})
        if (const Json* section = c.get(block)) {
            if (!section->is_object()) {
                err = path + ": \"" + block + "\" must be an object";
                return false;
            }
            if (!no_api_key(*section, err)) return false;
        }
    if (const Json* server = c.get("server"))
        for (const auto& [k, v] : server->members()) {
            const std::string n = config_name(k);
            if (n == "host") {
                if (!v.is_string() || v.str().empty()) {
                    err = path + ": server.host: expected an address";
                    return false;
                }
                cfg.host = v.str();
            } else if (n == "port") {
                const std::string t = v.is_string() ? v.str() : v.is_int() ? std::to_string(v.as_int()) : std::string();
                int port = -1;
                const auto r = std::from_chars(t.data(), t.data() + t.size(), port);
                if (t.empty() || r.ec != std::errc() || r.ptr != t.data() + t.size() || port < 0 || port > 65535) {
                    err = path + ": server.port: expected a port number";
                    return false;
                }
                cfg.port = port;
            } else if (python_server_option(n)) {
                log::warn("basalt serve", "server.%s is not read by the native front, so it has no effect; `basalt serve --python` has it", k.c_str());
            } else {
                err = path + ": server." + k + ": not a server option (engine flags go under \"engine\")";
                return false;
            }
        }
    const Json* models = c.get("models");
    if (!models || !models->is_array() || models->empty() || !models->at(0).is_object()) {
        err = path + ": models must list at least one model entry";
        return false;
    }
    if (models->size() > 1) std::fprintf(stderr, "[server] warning: %zu models in %s; the native front serves the first\n", models->size(), path.c_str());
    // model options the server reads, the rest the engine's own flags (the entry's own win over the shared ones)
    static const char* model_options[] = {"gpu", "gpu-mode", "gpu-share", "vision", "max-running", "kv-pool", "idle-sleep", "idle-unload",
        "min-free-vram-mib", "fit-max-tokens", "grammar", "reasoning-effort", "reasoning-budget-tokens", "thinking-loop-tokens",
        "answer-room", "temperature", "top-p", "top-k", "min-p", "presence-penalty", "frequency-penalty", "repetition-penalty",
        "penalty-last-n", "seed", "video-max-tokens", "recall-tokens", "recall-dir"};
    const auto is_model_option = [&](const std::string& n) {
        for (const char* o : model_options)
            if (n == o) return true;
        return false;
    };
    Json merged = Json::object();   // name -> value, the entry's over the shared engine section's
    if (const Json* shared = c.get("engine"); shared && shared->is_object())
        for (const auto& [k, v] : shared->members()) merged[config_name(k)] = v;
    const Json& entry = models->at(0);
    if (!no_api_key(entry, err)) return false;
    for (const auto& [k, v] : entry.members()) merged[config_name(k)] = v;
    std::string model = merged.get_string("model");
    if (model.empty()) {
        err = "models[0]: \"model\" names the model file";
        return false;
    }
    fs::path mp(model);
    if (mp.is_relative()) mp = here / mp;
    model = fs::absolute(mp).lexically_normal().string();
    if (fs::path(model).extension() == ".gguf") {
        model = companion(model, err);
        if (model.empty()) return false;
    }
    cfg.pack = model;
    cfg.alias = merged.get_string("alias", fs::path(model).stem().string());
    for (const auto& [n, v] : merged.members()) {
        if (n == "model" || n == "alias") continue;
        if (n == "host" || n == "port" || python_server_option(n)) {
            err = path + ": " + n + " is an option of the server, not of a model" +
                  (python_server_option(n) ? "; the native front does not read it, `basalt serve --python` does" : "; set it under \"server\"");
            return false;
        }
        if (is_model_option(n)) {
            if (n == "gpu") cfg.engine_args.insert(cfg.engine_args.end(), {"--gpu", value_text(v)});
            else if (n == "max-running" && v.is_number() && v.as_int() > 0) {
                cfg.engine_args.insert(cfg.engine_args.end(), {"--max-running", std::to_string(v.as_int())});
                cfg.max_running = (int) v.as_int();
            }
            else if (n == "kv-pool") {   // true, "full" or a count of tokens (serve/config.py); the pool is always on
                if (v.is_string() || v.is_number()) cfg.engine_args.insert(cfg.engine_args.end(), {"--kv-pool", value_text(v)});
                else if (v.is_bool() && !v.as_bool())
                    std::fprintf(stderr, "[server] note: \"kv-pool\": false is not an engine setting any more (the pool is "
                                         "always on); true, \"full\" or a count of tokens\n");
            }
            else if (n == "temperature" || n == "top-p" || n == "top-k" || n == "min-p" || n == "presence-penalty" || n == "frequency-penalty" ||
                     n == "repetition-penalty" || n == "penalty-last-n" || n == "seed")
                cfg.sampling_defaults[n == "top-p" ? "top_p" : n == "top-k" ? "top_k" : n == "min-p" ? "min_p" : n == "presence-penalty" ? "presence_penalty"
                                      : n == "frequency-penalty" ? "frequency_penalty" : n == "repetition-penalty" ? "repetition_penalty"
                                      : n == "penalty-last-n" ? "penalty_last_n" : n] = v;
            else if (n == "reasoning-effort" && v.is_string()) cfg.reasoning_effort = v.str();
            else if (n == "thinking-loop-tokens" && v.is_number()) cfg.thinking_loop_tokens = (int) v.as_int();
            else if (n == "answer-room") cfg.answer_room = v.is_string() && v.str() == "auto" ? -1 : (int) v.as_int();
            else if (n == "reasoning-budget-tokens" && v.is_number()) cfg.reasoning_budget_tokens = v.as_int();
            else if (n == "vision" && v.is_string() && v.str() == "dynamic") cfg.engine_args.push_back("--vision");   // the engine's own encoder
            else if (n == "vision" && (v.is_null() || (v.is_string() && v.str() == "off"))) {
            }
            else if (n == "idle-unload" && v.is_number()) cfg.idle_unload_s = v.as_number();
            else if (n == "recall-tokens" && v.is_number()) cfg.recall_tokens = (int) std::clamp<int64_t>(v.as_int(), 0, 16384);
            else if (n == "recall-dir") {   // a relative folder is beside the config, as a model is
                if (!v.is_null() && !v.is_string()) {
                    err = path + ": recall-dir: expected one folder path";
                    return false;
                }
                const std::string dir = v.is_null() ? std::string() : v.str();
                cfg.recall_dir = dir.empty() || fs::path(dir).is_absolute() ? dir : (here / dir).lexically_normal().string();
            }
            else if (n == "grammar") cfg.grammar = !(v.is_bool() && !v.as_bool()) && !(v.is_string() && v.str() == "off");
            else std::fprintf(stderr, "[server] note: the model option %s is not read by the native front yet\n", n.c_str());
            continue;
        }
        if (n == "draft-model" && v.is_string() && !v.str().empty()) {   // a GGUF drafter gets its companion pack too, as the
            fs::path dp(v.str());                                         // model does (serve/engine/modelfile.py): the engine
            if (dp.is_relative()) dp = here / dp;                         // reads a drafter from a pack only
            std::string draft = fs::absolute(dp).lexically_normal().string();
            if (fs::path(draft).extension() == ".gguf") {
                draft = companion(draft, err);
                if (draft.empty()) return false;
            }
            cfg.engine_args.insert(cfg.engine_args.end(), {"--draft-model", draft});
            continue;
        }
        if (n == "draft-vocab" && v.is_string() && v.str() == "cyrillic") {
            const std::string list = cyrillic_draft_vocab(cfg.pack, err);
            if (list.empty()) return false;
            cfg.engine_args.insert(cfg.engine_args.end(), {"--draft-vocab", list});
            continue;
        }
        if (!engine_words(n, v, cfg.engine_args, err)) return false;
    }
    // the default conversation folder (serve/engine/modelfile.py with_conversation_dir): in the model's cache folder,
    // when the disk budget is above zero and no folder is named
    const auto flag = [&](const char* name) {
        std::string v;
        for (size_t i = 0; i + 1 < cfg.engine_args.size(); ++i)
            if (cfg.engine_args[i] == name) v = cfg.engine_args[i + 1];
        return v;
    };
    const std::string budget = flag("--conversation-cache-disk-mib");
    if (!budget.empty() && budget.find_first_not_of("0123456789") == std::string::npos && std::atoll(budget.c_str()) > 0 &&
        flag("--conversation-cache-dir").empty()) {
        const std::string dir = pack_cache_dir(cfg.pack);
        std::error_code ec;
        if (!dir.empty()) fs::create_directories(dir, ec);
        if (!dir.empty()) cfg.engine_args.insert(cfg.engine_args.end(), {"--conversation-cache-dir", (fs::path(dir) / "conversations").string()});
    }
    if (std::find(cfg.engine_args.begin(), cfg.engine_args.end(), "--gpu") == cfg.engine_args.end())
        cfg.engine_args.insert(cfg.engine_args.end(), {"--gpu", "0"});
    cfg.engine_args.insert(cfg.engine_args.end(), {"--grammar", "on"});
    return true;
}

}  // namespace

bool api_key_of(const std::string& value, std::string& key, std::string& err) {
    const char* const space = " \t\r\n";
    const size_t a = value.find_first_not_of(space);
    if (a == std::string::npos) {
        err = "the API key is empty: give a key, or leave --api-key out";
        return false;
    }
    key = value.substr(a, value.find_last_not_of(space) + 1 - a);
    return true;
}

bool api_key_from_file(const std::string& path, std::string& key, std::string& err) {
    const std::string where = "--api-key-file " + path + ": ";
    std::string line(4096, '\0');
    std::ifstream f(path, std::ios::binary);
    if (f) f.read(line.data(), (std::streamsize) line.size());
    if (f.bad() || (!f.eof() && f.fail())) {
        err = where + "cannot be read";
        return false;
    }
    line.resize((size_t) f.gcount());
    const bool whole = f.eof();
    const size_t nl = line.find('\n');
    if (nl == std::string::npos && !whole) {
        err = where + "its first line is too long for a key";
        return false;
    }
    line.resize(std::min(nl, line.size()));
    if (line.rfind("\xEF\xBB\xBF", 0) == 0) line.erase(0, 3);
    if (line.find('\0') != std::string::npos || utf8_clean(line, nullptr) != line) {
        err = where + "not UTF-8 text";
        return false;
    }
    std::string none;
    if (!api_key_of(line, key, none)) {
        err = where + "no key in its first line";
        return false;
    }
    return true;
}

bool load_config(const std::string& path, FrontConfig& cfg, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot read " + path;
        return false;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    Json c;
    if (!Json::parse(ss.str(), c, err) || !c.is_object()) {
        err = path + ": " + (err.empty() ? "not a JSON object" : err);
        return false;
    }
    return config_from_json(c, path, fs::absolute(fs::path(path)).parent_path(), cfg, err);
}

bool model_config(const std::string& model, const std::vector<std::string>& flags, FrontConfig& cfg, std::string& err) {
    // the command line as the one model entry of a config: --name value is "name": value (a number when it reads as one),
    // a --name with no value after it a switch, a name given again a list
    Json entry = Json::object();
    entry["model"] = model;
    const auto number = [](const std::string& t, Json& out) {
        if (t.empty()) return false;
        char* end = nullptr;
        const double d = std::strtod(t.c_str(), &end);
        if (end == nullptr || *end != '\0') return false;
        out = t.find_first_of(".eE") == std::string::npos ? Json((int64_t) std::llround(d)) : Json(d);
        return true;
    };
    for (size_t i = 0; i < flags.size(); ++i) {
        const std::string& f = flags[i];
        if (f.size() < 3 || f.rfind("--", 0) != 0) {
            err = "basalt serve: " + f + ": expected an option (--name [value])";
            return false;
        }
        const std::string name = f.substr(2);
        Json v = true;
        if (i + 1 < flags.size() && flags[i + 1].rfind("--", 0) != 0) {
            const std::string& t = flags[++i];
            if (config_name(name) == "recall-dir" || !number(t, v)) v = t;   // a folder's name stays as written
        }
        if (const Json* had = entry.get(name)) {
            Json list = had->is_array() ? *had : Json::array();
            if (!had->is_array()) list.push_back(*had);
            list.push_back(v);
            entry[name] = list;
        } else {
            entry[name] = v;
        }
    }
    Json c = Json::object();
    c["version"] = 2;
    Json models = Json::array();
    models.push_back(entry);
    c["models"] = models;
    return config_from_json(c, "the command line", fs::current_path(), cfg, err);
}

}  // namespace basalt::front
