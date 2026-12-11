// tests/front/front_serve.cpp - the native front on one model, for the phase-0/1 checks (docs/design/native-front.md)
// until `basalt serve` runs it:
//   front_serve --pack PACK --alias NAME --engine BASALT_EXE [--host H] [--port P] [--log FILE] [--api-key K] -- ENGINE_ARGS...
#include "basalt/front/server.hpp"

#include <cstdio>
#include <string>

int main(int argc, char** argv) {
    basalt::front::FrontConfig cfg;
    int i = 1;
    for (; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--") {
            ++i;
            break;
        }
        if (i + 1 >= argc) break;
        const std::string v = argv[++i];
        if (k == "--pack") cfg.pack = v;
        else if (k == "--alias") cfg.alias = v;
        else if (k == "--engine") cfg.engine_exe = v;
        else if (k == "--host") cfg.host = v;
        else if (k == "--port") cfg.port = std::stoi(v);
        else if (k == "--log") cfg.engine_log = v;
        else if (k == "--api-key") cfg.api_key = v;
        else if (k == "--config") {
            std::string err;
            if (!basalt::front::load_config(v, cfg, err)) {
                std::fprintf(stderr, "[server] error: %s\n", err.c_str());
                return 1;
            }
        }
    }
    for (; i < argc; ++i) cfg.engine_args.push_back(argv[i]);
    if (cfg.pack.empty()) {   // without --engine only the routes that need no engine answer
        std::fprintf(stderr, "give --pack (and --engine)\n");
        return 2;
    }
    if (cfg.alias.empty()) cfg.alias = "model";
    if (cfg.engine_log.empty()) cfg.engine_log = "front-engine.log";
    basalt::front::Front front;
    std::string err;
    if (!front.start(cfg, err)) {
        std::fprintf(stderr, "[server] error: %s\n", err.c_str());
        return 1;
    }
    if (!front.serve(err)) {
        std::fprintf(stderr, "[server] error: %s\n", err.c_str());
        front.stop();
        return 1;
    }
    front.stop();
    return 0;
}
