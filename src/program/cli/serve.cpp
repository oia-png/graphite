#include "serve.hpp"

#include "basalt/front/server.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace basalt::program::cli {

/// `basalt serve --config FILE` or `basalt serve MODEL.basalt [--python PY] [server args...]`: runs the Python server
/// over this binary.  The server gets `--engine-bin` and what was typed; a MODEL.basalt argument stands for `--model MODEL.basalt`.
/// Only returns on failure.
namespace {

/// `basalt serve --native --config FILE [--host H] [--port P] [--api-key K]`: the server in this process, in C++
/// (docs/design/native-front.md), over an engine child of this binary.
int serve_native(int argc, char** argv) {
    basalt::front::FrontConfig cfg;
    std::string config, err;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) { basalt::log::error("basalt serve", "%s needs a value", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--native") continue;
        if (a == "--config") config = value();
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
        } else if (a == "--python") value();   // the Python server's interpreter: not used here
        else { basalt::log::error("basalt serve", "--native: unknown option %s", a.c_str()); return 2; }
    }
    if (config.empty()) {
        basalt::log::error("basalt", "usage: basalt serve --native --config FILE [--host H] [--port P] [--api-key K]");
        return 2;
    }
    const std::string host = cfg.host;
    const int port = cfg.port;
    if (!basalt::front::load_config(config, cfg, err)) {
        basalt::log::error("basalt serve", "%s", err.c_str());
        return 1;
    }
    for (int i = 2; i < argc; ++i) {   // the command line wins over the file
        if (std::strcmp(argv[i], "--host") == 0) cfg.host = host;
        if (std::strcmp(argv[i], "--port") == 0) cfg.port = port;
    }
    cfg.engine_exe = basalt::platform::module_path();
    const char* home = std::getenv("USERPROFILE");
    if (!home) home = std::getenv("HOME");
    const std::filesystem::path logs = std::filesystem::path(home ? home : ".") / ".cache" / "basalt";
    std::error_code ec;
    std::filesystem::create_directories(logs, ec);
    cfg.engine_log = (logs / ("native-" + cfg.alias + ".log")).string();
    std::printf("[front] model    %s (%s)\n[front] engine   %s, log %s\n", cfg.alias.c_str(), cfg.pack.c_str(), cfg.engine_exe.c_str(),
                cfg.engine_log.c_str());
    std::fflush(stdout);
    basalt::front::Front front;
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
    return 0;
}

}  // namespace

int serve_subcommand(int argc, char** argv) {
    for (int i = 2; i < argc; ++i)
        if (std::strcmp(argv[i], "--native") == 0) return serve_native(argc, argv);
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
        if (a == "--python") python = value();
        else if (a == "--model") { extra.insert(extra.end(), {a, absolute(value())}); have_model = true; }
        else if (a == "--config") extra.insert(extra.end(), {a, absolute(value())});
        // only the first argument can be MODEL.basalt; a later bare word is the value of the option before it
        else if (i == 2 && !have_model && !a.empty() && a[0] != '-') { extra.insert(extra.end(), {"--model", absolute(a)}); have_model = true; }
        else extra.push_back(a);
    }
    if (extra.empty()) {
        basalt::log::error("basalt", "usage: basalt serve --config FILE | MODEL.basalt [--python PY] [server args...]");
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
