#include "serve.hpp"
#include "doctor.hpp"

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
// front does the same, serve/server.py). The engine itself is off the terminal and sees none of these (front/engine.cpp).
std::atomic<basalt::front::Front*> g_front{nullptr};
#ifdef _WIN32
BOOL WINAPI on_console(DWORD event) {
    basalt::front::Front* f = g_front.load();
    if (f) f->request_stop();
    // a closed window, a logoff: Windows ends the process as soon as this returns (and after some seconds in any case), so
    // it waits here while serve_native stops the engine; that function's return ends the process
    if (f && event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT) Sleep(INFINITE);
    return TRUE;
}
#else
void on_signal(int) {
    if (basalt::front::Front* f = g_front.load()) f->request_stop();
}
#endif

/// `basalt serve --config FILE | MODEL [--name value ...] [--host H] [--port P] [--api-key K | --api-key-file F]`: the
/// server in this process, in C++ (docs/design/native-front.md), over an engine child of this binary. A model file
/// (.basalt or .gguf) and the options after it stand for a config of that one model. A key that was asked for and is not
/// there stops the start: the server never runs open because of it.
int serve_native(int argc, char** argv) {
    basalt::front::FrontConfig cfg;
    std::string config, model, err;
    std::vector<std::string> flags;   // the model's own options (engine flags and model options)
    std::string host, port, key, key_file;
    bool host_given = false, port_given = false, key_given = false, key_file_given = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i], joined;
        bool has_joined = false;
        for (const char* own : {"--config=", "--model=", "--host=", "--port=", "--api-key=", "--api-key-file="})   // --name=value
            if (a.rfind(own, 0) == 0) {
                joined = a.substr(std::strlen(own));
                a = std::string(own, std::strlen(own) - 1);
                has_joined = true;
                break;
            }
        auto value = [&]() -> std::string {
            if (has_joined) return joined;
            if (i + 1 >= argc) { basalt::log::error("basalt serve", "%s needs a value", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--native") continue;   // the default now; the word older scripts pass
        if (a == "--config") config = value();
        else if (a == "--model") model = value();
        else if (i == 2 && !a.empty() && a[0] != '-') model = a;
        else if (a == "--host") { host = value(); host_given = true; }
        else if (a == "--port") { port = value(); port_given = true; }
        else if (a == "--api-key") { key = value(); key_given = true; }
        else if (a == "--api-key-file") { key_file = value(); key_file_given = true; }
        else flags.push_back(a);
    }
    if (config.empty() == model.empty() || (!config.empty() && !flags.empty())) {
        basalt::log::error("basalt", "usage: basalt serve --config FILE | MODEL [--name value ...] [--host H] [--port P] "
                                     "[--api-key K | --api-key-file F]  (with --config the model's options are in the file; --python [PY]: the "
                                     "Python front, for the Basalt models the native one does not speak)");
        return 2;
    }
    if (key_given && key_file_given) {
        basalt::log::error("basalt serve", "give --api-key or --api-key-file, not both");
        return 2;
    }
    if (key_file_given ? !basalt::front::api_key_from_file(key_file, cfg.api_key, err)
                       : key_given && !basalt::front::api_key_of(key, cfg.api_key, err)) {
        basalt::log::error("basalt serve", "%s", err.c_str());
        return 2;
    }
    std::string model_path;
    if (!model.empty() && !basalt::platform::absolute_path(model, model_path)) {
        basalt::log::error("basalt serve", "cannot open %s", model.c_str());
        return 1;
    }
    if (!(config.empty() ? basalt::front::model_config(model_path, flags, cfg, err) : basalt::front::load_config(config, cfg, err))) {
        basalt::log::error("basalt serve", "%s", err.c_str());
        return 1;
    }
    if (host_given) cfg.host = host;   // the command line wins over the file
    if (port_given) cfg.port = std::atoi(port.c_str());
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

bool read_server_args(int argc, char** argv, ServerArgs& out) {
    bool have_model = false;
    const std::string tag = std::string("basalt ") + (argc >= 2 ? argv[1] : "serve");
    // the working directory changes before the server starts: the paths it reads must not depend on it
    auto path_arg = [&](const char* flag, const std::string& path) {
        std::string real;
        if (basalt::platform::absolute_path(path, real)) {
            out.args.insert(out.args.end(), {flag, real});
            return;
        }
        const bool model = std::strcmp(flag, "--model") == 0;
        out.problems.push_back("the path '" + path + "' (" + flag + ") cannot be made absolute: give the path of " +
                               (model ? "a .basalt model file" : "a basalt_config.json"));
    };
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        // the `--config=FILE` and `--model=FILE` spellings take the same path handling as the two-word forms
        auto joined = [&](const char* flag) -> const char* {
            const size_t n = std::strlen(flag);
            return a.size() > n && a.compare(0, n, flag) == 0 && a[n] == '=' ? a.c_str() + n + 1 : nullptr;
        };
        const bool takes_value = a == "--model" || a == "--config";
        if (takes_value && i + 1 >= argc) {
            basalt::log::error(tag.c_str(), "%s needs a value", a.c_str());
            return false;
        }
        if (const char* v = joined("--model")) { path_arg("--model", v); have_model = true; }
        else if (const char* v = joined("--config")) path_arg("--config", v);
        else if (a == "--python") { if (python_value(argc, argv, i)) out.python = value(); }   // PY is optional
        else if (a == "--model") { path_arg("--model", value()); have_model = true; }
        else if (a == "--config") path_arg("--config", value());
        // only the first argument (after a bare --python) can be MODEL.basalt; a later bare word is the value of the
        // option before it
        else if ((i == 2 || (i == 3 && std::strcmp(argv[2], "--python") == 0)) && !have_model && !a.empty() && a[0] != '-') {
            path_arg("--model", a);
            have_model = true;
        }
        else out.args.push_back(a);
    }
    return true;
}

/// `basalt serve ... --python [PY]`: the Python server (serve/) over this binary, for the models of Basalt whose dialects
/// the native front does not speak.  The server gets `--engine-bin` and the arguments with their model and config paths
/// made absolute; a MODEL.basalt argument stands for `--model MODEL.basalt`. The checks of `basalt doctor` run first, and
/// a problem stops it with their lines. Without --python the native front serves (serve_native). Only returns on failure.
int serve_subcommand(int argc, char** argv) {
    bool python_front = false;
    for (int i = 2; i < argc; ++i)
        if (std::strcmp(argv[i], "--python") == 0) python_front = true;
    if (!python_front) return serve_native(argc, argv);
    if (argc <= 3) {
        basalt::log::error("basalt", "usage: basalt serve --python [PY] --config FILE | MODEL.basalt [server args...]");
        return 2;
    }
    ServerArgs sa;
    if (!read_server_args(argc, argv, sa)) return 2;
    const std::string exe = basalt::platform::module_path();
    if (exe.empty()) { basalt::log::error("basalt serve", "cannot find this binary"); return 1; }
    const std::string src_dir = basalt::platform::install_root();
    if (src_dir.empty()) { basalt::log::error("basalt serve", "cannot find the directory above this binary"); return 1; }
    if (sa.python.empty()) sa.python = basalt::platform::python_interpreter(src_dir);
    if (basalt::platform::set_working_dir(src_dir) != 0) {
        basalt::log::error("basalt serve", "cannot enter %s", src_dir.c_str());
        return 1;
    }
    // a request for the server's help needs nothing of the machine
    bool help = false;
    for (const std::string& a : sa.args) help = help || a == "--help" || a == "-h";
    if (!help && !run_checks("basalt serve", exe, src_dir, sa, /*quiet=*/true)) return 1;
    std::vector<std::string> args = {sa.python, "-m", "serve.server", "--engine-bin", exe};
    args.insert(args.end(), sa.args.begin(), sa.args.end());
    // Does not return when it works. Windows has no exec, so this process waits for the server and ends with the
    // server's exit code. Reaching the line below means the server never started, and errno says why.
    basalt::platform::exec_replacing(args);
    basalt::log::error("basalt serve", "cannot run %s: %s", sa.python.c_str(), std::strerror(errno));
    return 1;
}

}  // namespace basalt::program::cli
