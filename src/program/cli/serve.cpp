#include "serve.hpp"

#include "basalt/front/server.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace basalt::program::cli {

namespace {

// `--python [PY]`: the Python front, PY its interpreter when the next word is not a model file or an option
bool python_value(int argc, char** argv, int i) {
    if (i + 1 >= argc || argv[i + 1][0] == '-') return false;
    const std::string next = argv[i + 1];
    const auto ends = [&](const char* x) {
        const size_t n = std::strlen(x);
        return next.size() >= n && next.compare(next.size() - n, n, x) == 0;
    };
    return !ends(".basalt") && !ends(".gguf") && !ends(".json");
}

// Ctrl+C / SIGTERM: serve() returns and stop() sends the engine QUIT, so a disk tier writes what it holds (the Python
// front does the same, serve/server.py)
std::atomic<basalt::front::Front*> g_front{nullptr};
#ifdef _WIN32
BOOL WINAPI on_console(DWORD) {
    if (basalt::front::Front* f = g_front.load()) f->request_stop();
    return TRUE;
}
#else
void on_signal(int) {
    if (basalt::front::Front* f = g_front.load()) f->request_stop();
}
#endif

/// `basalt serve --config FILE | MODEL [--name value ...] [--host H] [--port P] [--api-key K | --api-key-file F]`: the
/// server in this process, in C++ (docs/design/native-front.md), over an engine child of this binary. A model file
/// (.basalt or .gguf) and the options after it stand for a config of that one model.
int serve_native(int argc, char** argv) {
    basalt::front::FrontConfig cfg;
    std::string config, model, err;
    std::vector<std::string> flags;   // the model's own options (engine flags and model options)
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) { basalt::log::error("basalt serve", "%s needs a value", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--native") continue;   // the default now; the word older scripts pass
        if (a == "--config") config = value();
        else if (a == "--model") model = value();
        else if (i == 2 && !a.empty() && a[0] != '-') model = a;
        else if (a == "--host") cfg.host = value();
        else if (a == "--port") cfg.port = std::atoi(value().c_str());
        else if (a == "--api-key") cfg.api_key = value();
        else if (a == "--api-key-file") {
            const std::string path = value();
            FILE* f = std::fopen(path.c_str(), "rb");
            char buf[512] = {0};
            const size_t n = f ? std::fread(buf, 1, sizeof buf - 1, f) : 0;
            if (f) std::fclose(f);
            cfg.api_key.assign(buf, n);
            while (!cfg.api_key.empty() && (cfg.api_key.back() == '\n' || cfg.api_key.back() == '\r' || cfg.api_key.back() == ' ')) cfg.api_key.pop_back();
        } else flags.push_back(a);
    }
    if (config.empty() == model.empty() || (!config.empty() && !flags.empty())) {
        basalt::log::error("basalt", "usage: basalt serve --config FILE | MODEL [--name value ...] [--host H] [--port P] "
                                     "[--api-key K]  (with --config the model's options are in the file; --python [PY]: the "
                                     "Python front, for the Basalt models the native one does not speak)");
        return 2;
    }
    const std::string host = cfg.host;
    const int port = cfg.port;
    std::string model_path;
    if (!model.empty() && !basalt::platform::absolute_path(model, model_path)) {
        basalt::log::error("basalt serve", "cannot open %s", model.c_str());
        return 1;
    }
    if (!(config.empty() ? basalt::front::model_config(model_path, flags, cfg, err) : basalt::front::load_config(config, cfg, err))) {
        basalt::log::error("basalt serve", "%s", err.c_str());
        return 1;
    }
    for (int i = 2; i < argc; ++i) {   // the command line wins over the file
        if (std::strcmp(argv[i], "--host") == 0) cfg.host = host;
        if (std::strcmp(argv[i], "--port") == 0) cfg.port = port;
    }
    cfg.engine_exe = basalt::platform::module_path();
    // the engine's log in the model's cache folder, as the Python front keeps it (serve/engine/modelfile.py cache_dir)
    const std::string cdir = basalt::front::pack_cache_dir(cfg.pack);
    std::error_code ec;
    if (!cdir.empty()) std::filesystem::create_directories(cdir, ec);
    cfg.engine_log = (std::filesystem::path(cdir.empty() ? "." : cdir) / "engine.log").string();
    basalt::platform::ignore_broken_pipe();   // a dead engine's pipe is an error, not the end of the server
    basalt::front::Front front;
    g_front = &front;
#ifdef _WIN32
    SetConsoleCtrlHandler(on_console, TRUE);
#else
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
#endif
    if (!front.start(cfg, err)) {
        basalt::log::error("basalt serve", "%s", err.c_str());
        return 1;
    }
    if (!front.serve(err)) {
        basalt::log::error("basalt serve", "%s", err.c_str());
        front.stop();
        return 1;
    }
    front.stop();
    g_front = nullptr;
    return 0;
}

}  // namespace

/// `basalt serve ... --python [PY]`: the Python server (serve/) over this binary, for the models of Basalt whose dialects
/// the native front does not speak.  The server gets `--engine-bin` and what was typed; a MODEL.basalt argument stands
/// for `--model MODEL.basalt`.  Only returns on failure.
int serve_subcommand(int argc, char** argv) {
    bool python_front = false;
    for (int i = 2; i < argc; ++i)
        if (std::strcmp(argv[i], "--python") == 0) python_front = true;
    if (!python_front) return serve_native(argc, argv);
    std::string python;
    std::vector<std::string> extra;
    bool have_model = false;
    // the working directory changes below: the paths the server reads must not depend on it
    auto absolute = [](const std::string& path) {
        std::string real;
        if (!basalt::platform::absolute_path(path, real)) {
            basalt::log::error("basalt serve", "cannot open %s", path.c_str());
            std::exit(1);
        }
        return real;
    };
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) { basalt::log::error("basalt serve", "%s needs a value", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--python") { if (python_value(argc, argv, i)) python = value(); }
        else if (a == "--model") { extra.insert(extra.end(), {a, absolute(value())}); have_model = true; }
        else if (a == "--config") extra.insert(extra.end(), {a, absolute(value())});
        // only the first argument can be MODEL.basalt; a later bare word is the value of the option before it
        else if (i == 2 && !have_model && !a.empty() && a[0] != '-') { extra.insert(extra.end(), {"--model", absolute(a)}); have_model = true; }
        else extra.push_back(a);
    }
    if (extra.empty()) {
        basalt::log::error("basalt", "usage: basalt serve --python [PY] --config FILE | MODEL.basalt [server args...]");
        return 2;
    }
    const std::string exe = basalt::platform::module_path();
    if (exe.empty()) { basalt::log::error("basalt serve", "cannot find this binary"); return 1; }
    const std::string src_dir = basalt::platform::install_root();
    if (src_dir.empty()) { basalt::log::error("basalt serve", "cannot find the directory above this binary"); return 1; }
    if (python.empty()) python = basalt::platform::python_interpreter(src_dir);
    if (basalt::platform::set_working_dir(src_dir) != 0) {
        basalt::log::error("basalt serve", "cannot enter %s", src_dir.c_str());
        return 1;
    }
    std::vector<std::string> args = {python, "-m", "serve.server", "--engine-bin", exe};
    args.insert(args.end(), extra.begin(), extra.end());
    // Does not return when it works. Windows has no exec, so this process waits for the server and ends with the
    // server's exit code. Reaching the line below means the server never started, and errno says why.
    basalt::platform::exec_replacing(args);
    basalt::log::error("basalt serve", "cannot run %s: %s", python.c_str(), std::strerror(errno));
    return 1;
}

}  // namespace basalt::program::cli
