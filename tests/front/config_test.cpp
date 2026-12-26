// tests/front/config_test.cpp - what the native front takes as its API key and as its config file
// (include/basalt/front/server.hpp): a key that was asked for and is not there is an error, never a server without one.
#include "fixture.hpp"

using namespace basalt::front;
using basalt::test::check;

namespace {

// the key as "=KEY", or the error
std::string from_file(const std::string& path) {
    std::string key, err;
    return api_key_from_file(path, key, err) ? "=" + key : err;
}

void keys(const basalt::test::Scratch& dir) {
    std::string key, err;
    check(api_key_of(" secret\r\n", key, err) && key == "secret", "a key without the spaces around it", key);
    check(!api_key_of("", key, err) && !api_key_of(" \t\n", key, err) && !err.empty(), "an empty key is refused");

    const auto file = [&](const char* what, const std::string& bytes, const std::string& want) {
        const std::string got = from_file(dir.write("key.txt", bytes));
        check(want.empty() ? !got.empty() && got[0] != '=' : got == "=" + want, what, got);
    };
    file("a key file", "secret", "secret");
    file("a key file with a line end", "secret\r\n", "secret");
    file("a key file of several lines: the first is the key", "secret\nwhose it is\n", "secret");
    file("a key file with a byte order mark", "\xEF\xBB\xBFsecret\n", "secret");
    file("a long key", std::string(2000, 'k') + "\n", std::string(2000, 'k'));
    file("an empty key file is refused", "", "");
    file("a blank first line is refused", "\nsecret\n", "");
    file("a byte order mark alone is refused", "\xEF\xBB\xBF\n", "");
    file("UTF-16 is refused", std::string("\xFF\xFEs\0e\0c\0", 8), "");
    file("UTF-16 without a mark is refused", std::string("s\0e\0c\0", 6), "");
    file("a first line too long for a key is refused", std::string(100000, 'k'), "");
    const std::string missing = from_file(dir.path("no-such-file"));
    check(missing.find("cannot be read") != std::string::npos, "a missing key file is refused", missing);
    const std::string folder = from_file(dir.path(""));
    check(!folder.empty() && folder[0] != '=', "a folder is refused", folder);
}

void configs(const basalt::test::Scratch& dir) {
    // with `extra` among the config's members and `entry` in the model's; "" when it loads, the error otherwise
    FrontConfig cfg;
    const auto load = [&](const std::string& extra, const std::string& entry = {}) {
        const std::string path = dir.write("config.json", "{\"version\":2," + extra + (extra.empty() ? "" : ",") +
                                                              "\"models\":[{\"model\":\"m.basalt\"" + (entry.empty() ? "" : ",") + entry + "}]}");
        cfg = FrontConfig();
        std::string err;
        return load_config(path, cfg, err) ? std::string() : err;
    };
    const auto refused = [&](const char* what, const std::string& got, const char* about) {
        check(got.find(about) != std::string::npos, what, got.empty() ? "it loads" : got);
    };
    std::string got = load(R"("server":{"host":"0.0.0.0","port":9000})");
    check(got.empty() && cfg.host == "0.0.0.0" && cfg.port == 9000, "the server's host and port", got);
    for (const char* spelling : {"api-key", "api_key", "apikey", "API-Key", "api-key-file"}) {
        const std::string member = std::string("\"") + spelling + "\":\"secret\"";
        refused((std::string(spelling) + " in the server block is refused").c_str(), load("\"server\":{" + member + "}"), "api-key");
        refused((std::string(spelling) + " in the engine block is refused").c_str(), load("\"engine\":{" + member + "}"), "api-key");
        refused((std::string(spelling) + " in a model's entry is refused").c_str(), load("", member), "api-key");
    }
    refused("an unknown server option is refused", load(R"("server":{"prot":9000})"), "server.prot");
    refused("a model's option in the server block is refused", load(R"("server":{"temperature":0.5})"), "server.temperature");
    refused("a port that is no number is refused", load(R"("server":{"port":"80x"})"), "server.port");
    refused("a port past the last one is refused", load(R"("server":{"port":70000})"), "server.port");
    refused("a server block that is no object is refused", load(R"("server":[])"), "\"server\"");
    refused("a server option in the engine block is refused", load(R"("engine":{"port":9000})"), "port");
    refused("a server option in a model's entry is refused", load("", R"("max-queue":4)"), "max-queue");
    got = load(R"("server":{"max-queue":4,"cors-origin":["http://a"]})");
    check(got.empty(), "an option of the Python server alone does not stop the start (it is warned about)", got);
    namespace fs = std::filesystem;
    const auto at = [](const fs::path& p) { return p.lexically_normal().string(); };
    got = load("", R"("recall-dir":"notes")");
    check(got.empty() && cfg.recall_dir == at(dir.path("notes")), "a relative recall-dir is beside the config", got + cfg.recall_dir);
    got = load(R"("engine":{"recall-dir":"notes"})");
    check(got.empty() && cfg.recall_dir == at(dir.path("notes")), "also from the engine block", got + cfg.recall_dir);
    got = load("", "\"recall-dir\":" + Json(dir.path("elsewhere")).dump());
    check(got.empty() && cfg.recall_dir == dir.path("elsewhere"), "an absolute one stays", got + cfg.recall_dir);
    for (const char* bad : {R"("recall-dir":false)", R"("recall-dir":7)", R"("recall-dir":["a","b"])"})
        refused("a recall-dir that is no path is refused", load("", bad), "recall-dir");
    std::string err;
    cfg = FrontConfig();
    check(model_config("m.basalt", {"--recall-dir", "007"}, cfg, err) && cfg.recall_dir == at(fs::current_path() / "007"),
          "a folder named like a number keeps its name", err + cfg.recall_dir);
    err.clear();
    check(!model_config("m.basalt", {"--recall-dir"}, cfg, err) && err.find("recall-dir") != std::string::npos, "recall-dir without a folder is refused", err);
}

}  // namespace

int main() {
    const basalt::test::Scratch dir("front-config-test");
    keys(dir);
    configs(dir);
    std::printf("%d failed\n", basalt::test::fails);
    return basalt::test::fails ? 1 : 0;
}
