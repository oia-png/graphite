#include "help.hpp"

#include "basalt/log.hpp"

namespace basalt::program::cli {

void usage() {
    basalt::log::raw_text("basalt serve --config FILE [--host H] [--port P] [--api-key K | --api-key-file F]\n"
                 "basalt serve MODEL [--name value ...] [--host H] [--port P] [--api-key K | --api-key-file F]\n"
                 "    the OpenAI / Anthropic compatible server, in this process (docs/design/native-front.md), over an\n"
                 "    engine child of this binary. MODEL is a .basalt pack or a GGUF file (llama, qwen2, qwen3: a small\n"
                 "    companion pack is made beside it once); the options after it are the config entry's, named the same\n"
                 "    (--max-context 32768, --kv-window 4096, --temperature 0.6 ...).\n"
                 "basalt serve --python [PY] --config FILE | MODEL.basalt [server args...]\n"
                 "    the Python server (serve/) instead, for the Basalt models whose dialects the native server does not\n"
                 "    speak: the server reads its options and the engine flags from the config file and the command line;\n"
                 "    PY defaults to .venv/bin/python in the source tree, else python3 (on Windows .venv/Scripts/python.exe,\n"
                 "    else python); the other arguments go to the server.  It runs in the source tree; --model and --config\n"
                 "    paths are made absolute.  It runs the checks of basalt doctor first and stops with their lines when\n"
                 "    one fails.\n"
                 "basalt doctor [--config FILE | MODEL.basalt] [--python PY] [--json] [--models-dir DIR] [server args...]\n"
                 "    checks what serving needs, one line each: the NVIDIA driver (CUDA 13), a Blackwell GPU, cuBLAS, the\n"
                 "    Python environment against uv.lock, the model files the settings name and the server's port. A\n"
                 "    problem is one error line with its fix; the exit code is 1 when there is one, else 0.  --json writes one\n"
                 "    JSON object to standard output instead (docs/configuration/doctor-json.md); --models-dir names the\n"
                 "    folder whose free disk space it reports when no model file is named\n"
                 "basalt --version\n"
                 "    prints the engine version\n"
                 "basalt config check FILE [--json] [--python PY]\n"
                 "    reads a --config file as the server does, without starting it, and names every setting the server\n"
                 "    would refuse (an unknown key, a value that is not valid, an engine flag the binary lacks).  The exit\n"
                 "    code is 0 when the file is fine and 1 when it has errors; --json writes them as one JSON object\n"
                 "basalt --model FILE.basalt --tokens \"1,2,3\" [options]\n"
                 "\n"
#include "flag_help.inc"
    );
}

}  // namespace basalt::program::cli
