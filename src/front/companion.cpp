// src/front/companion.cpp - a GGUF's companion pack, made by the native front (no Python): the .basalt holding the
// GGUF's tokenizer files, chat template and metadata, its weights left in the GGUF (meta.gguf_source names it). A port of
// tools/convert/convert.py convert_companion with tools/tokenizer.py extract and tools/model_file.py's container
// (include/basalt/core/model_format.hpp), for the decoder family (llama, qwen2, qwen3).
#include "basalt/front/server.hpp"

#include "basalt/core/model_format.hpp"
#include "basalt/front/vision.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>

namespace basalt::front {
namespace {

namespace fs = std::filesystem;

// the GGUF pre-tokenizers' regexes, shipped in tokenizer.json (tools/tokenizer.py)
const char* const QWEN35_PATTERN =
    R"((?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
const char* const GLM4_PATTERN =
    R"((?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
const char* const QWEN2_PATTERN =
    R"((?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

// GGUF v3 header, read whole (artifact/gguf_reader.hpp keeps a sample of each array; the tokenizer needs all of it):
// metadata in file order as JSON (tools/convert/convert.py json_safe: a non-finite float as its repr), tensor records
struct GgufHeader {
    std::vector<std::pair<std::string, Json>> kv;
    struct Tensor {
        std::string name;
        std::vector<uint64_t> shape;
        uint32_t type = 0;
        uint64_t offset = 0;
    };
    std::vector<Tensor> tensors;
};

struct Reader {
    std::ifstream f;
    template <class T>
    T get() {
        T v{};
        f.read(reinterpret_cast<char*>(&v), sizeof v);
        if (!f) throw std::runtime_error("unexpected end of the GGUF header");
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (n > (1ull << 30)) throw std::runtime_error("implausible string length in the GGUF header");
        std::string s(n, '\0');
        f.read(s.data(), (std::streamsize) n);
        if (!f) throw std::runtime_error("unexpected end of the GGUF header");
        return s;
    }
    Json value(uint32_t t, int depth = 0) {
        switch (t) {
        case 0: return Json((int64_t) get<uint8_t>());
        case 1: return Json((int64_t) get<int8_t>());
        case 2: return Json((int64_t) get<uint16_t>());
        case 3: return Json((int64_t) get<int16_t>());
        case 4: return Json((int64_t) get<uint32_t>());
        case 5: return Json((int64_t) get<int32_t>());
        case 6: return real((double) get<float>());
        case 7: return Json(get<uint8_t>() != 0);
        case 8: return Json(str());
        case 9: {
            if (depth > 4) throw std::runtime_error("GGUF arrays nested too deep");
            const uint32_t elem = get<uint32_t>();
            const uint64_t n = get<uint64_t>();
            if (n > (1ull << 26)) throw std::runtime_error("implausible array length in the GGUF header");
            Json a = Json::array();
            for (uint64_t i = 0; i < n; ++i) a.push_back(value(elem, depth + 1));
            return a;
        }
        case 10: return Json(get<uint64_t>());
        case 11: return Json(get<int64_t>());
        case 12: return real(get<double>());
        default: throw std::runtime_error("unknown GGUF metadata type " + std::to_string(t));
        }
    }
    static Json real(double v) {
        if (std::isnan(v)) return Json("nan");
        if (std::isinf(v)) return Json(v < 0 ? "-inf" : "inf");
        return Json(v);
    }
};

GgufHeader read_gguf(const fs::path& path) {
    Reader r;
    r.f.open(path, std::ios::binary);
    if (!r.f) throw std::runtime_error("cannot open");
    if (r.get<uint32_t>() != 0x46554747u) throw std::runtime_error("not a GGUF file");
    if (r.get<uint32_t>() != 3) throw std::runtime_error("not GGUF version 3");
    const uint64_t n_tensors = r.get<uint64_t>();
    const uint64_t n_kv = r.get<uint64_t>();
    GgufHeader h;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = r.str();
        const uint32_t t = r.get<uint32_t>();
        h.kv.emplace_back(std::move(key), r.value(t));
    }
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufHeader::Tensor t;
        t.name = r.str();
        const uint32_t dims = r.get<uint32_t>();
        if (dims > 8) throw std::runtime_error("implausible tensor rank");
        for (uint32_t d = 0; d < dims; ++d) t.shape.push_back(r.get<uint64_t>());
        t.type = r.get<uint32_t>();
        t.offset = r.get<uint64_t>();
        h.tensors.push_back(std::move(t));
    }
    return h;
}

// tools/gguf_reader.py GGML_TYPES and BLOCK_GEOMETRY: a type's name, and its bytes (null when unknown or ragged)
const char* type_name(uint32_t t) {
    static const char* const names[] = {"F32", "F16", "Q4_0", "Q4_1", "Q4_2", "Q4_3", "Q5_0", "Q5_1", "Q8_0", "Q8_1", "Q2_K", "Q3_K",
                                        "Q4_K", "Q5_K", "Q6_K", "Q8_K", "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ4_NL", "IQ3_S",
                                        "IQ2_S", "IQ4_XS", "I8", "I16", "I32", "I64", "F64", "IQ1_M", "BF16", "Q4_0_4_4", "Q4_0_4_8",
                                        "Q4_0_8_8", "TQ1_0", "TQ2_0", "IQ4_NL_4_4", "IQ4_NL_4_8", "IQ4_NL_8_8", "MXFP4", "NVFP4",
                                        "Q4_0_8_8", "Q2_0", "F8_E4M3_RAW", "F8_E4M3", "NVFP4_PLANES", "MXFP8"};
    return t < sizeof names / sizeof names[0] ? names[t] : nullptr;
}

Json tensor_bytes(const std::string& type, uint64_t elements) {
    static const std::map<std::string, std::pair<uint64_t, uint64_t>> geom = {
        {"F32", {1, 4}},       {"F16", {1, 2}},        {"BF16", {1, 2}},          {"F64", {1, 8}},       {"Q4_0", {32, 18}},
        {"Q4_1", {32, 20}},    {"Q5_0", {32, 22}},     {"Q5_1", {32, 24}},        {"Q8_0", {32, 34}},    {"Q8_1", {32, 36}},
        {"Q2_K", {256, 84}},   {"Q3_K", {256, 110}},   {"Q4_K", {256, 144}},      {"Q5_K", {256, 176}},  {"Q6_K", {256, 210}},
        {"Q8_K", {256, 292}},  {"IQ2_XXS", {256, 66}}, {"IQ2_XS", {256, 74}},     {"IQ3_XXS", {256, 98}}, {"IQ1_S", {256, 50}},
        {"IQ4_NL", {32, 18}},  {"IQ3_S", {256, 110}},  {"IQ2_S", {256, 82}},      {"IQ4_XS", {256, 136}}, {"IQ1_M", {256, 56}},
        {"Q2_0", {64, 18}},    {"MXFP4", {32, 17}},    {"NVFP4", {64, 36}},       {"F8_E4M3", {1, 1}},   {"F8_E4M3_RAW", {1, 1}},
        {"NVFP4_PLANES", {64, 36}}, {"MXFP8", {128, 132}}};
    const auto it = geom.find(type);
    if (it == geom.end() || elements % it->second.first) return Json();
    return Json(elements / it->second.first * it->second.second);
}

// Python's os.stat st_mtime_ns: nanoseconds since 1970
int64_t mtime_ns(const fs::path& p) {
    std::error_code ec;
    const auto t = fs::last_write_time(p, ec);
    const auto sys = std::chrono::clock_cast<std::chrono::system_clock>(t);
    return (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(sys.time_since_epoch()).count();
}

// an environment variable, empty when unset
std::string env(const char* name) {
#ifdef _WIN32
    char* v = nullptr;
    size_t n = 0;
    if (_dupenv_s(&v, &n, name) != 0 || v == nullptr) return {};
    std::string s(v);
    std::free(v);
    return s;
#else
    const char* v = std::getenv(name);
    return v ? v : "";
#endif
}

struct Section {
    std::string name, bytes;
};

// tools/model_file.py's container: the header and table in the first 64 KiB, each section at a 2 MiB boundary
bool write_pack(const std::string& path, const std::vector<Section>& sections, std::string& err) {
    const std::string partial = path + ".partial";
    {
        std::ofstream f(partial, std::ios::binary | std::ios::trunc);
        if (!f) {
            err = "cannot write " + partial;
            return false;
        }
        std::vector<core::SectionEntry> table(sections.size());
        uint64_t pos = core::kHeaderBytes;
        for (size_t i = 0; i < sections.size(); ++i) {
            pos = (pos + core::kSectionAlign - 1) / core::kSectionAlign * core::kSectionAlign;
            core::SectionEntry& e = table[i];
            std::memset(&e, 0, sizeof e);
            std::memcpy(e.name, sections[i].name.data(), std::min(sections[i].name.size(), sizeof e.name - 1));
            e.offset = pos;
            e.bytes = sections[i].bytes.size();
            const std::string hex = sha256_hex(sections[i].bytes);
            for (int k = 0; k < 32; ++k) e.sha256[k] = (uint8_t) std::stoi(hex.substr((size_t) k * 2, 2), nullptr, 16);
            pos += e.bytes;
        }
        core::FileHeader h;
        std::memset(&h, 0, sizeof h);
        std::memcpy(h.magic, core::kModelMagic, 8);
        h.version = core::kModelVersion;
        h.n_sections = (uint32_t) sections.size();
        h.file_bytes = pos;
        std::string head(core::kHeaderBytes, '\0');
        std::memcpy(head.data(), &h, sizeof h);
        std::memcpy(head.data() + sizeof h, table.data(), table.size() * sizeof(core::SectionEntry));
        f.write(head.data(), (std::streamsize) head.size());
        uint64_t at = core::kHeaderBytes;
        for (size_t i = 0; i < sections.size(); ++i) {
            const std::string pad(table[i].offset - at, '\0');
            f.write(pad.data(), (std::streamsize) pad.size());
            f.write(sections[i].bytes.data(), (std::streamsize) sections[i].bytes.size());
            at = table[i].offset + table[i].bytes;
        }
        if (!f) {
            err = "cannot write " + partial;
            return false;
        }
    }
    std::error_code ec;
    fs::rename(partial, path, ec);
    if (ec) {
        err = "cannot publish " + path + ": " + ec.message();
        return false;
    }
    return true;
}

}  // namespace

std::string companion_path(const std::string& gguf) {
    std::error_code ec;
    const fs::path src = fs::canonical(fs::path(gguf), ec);
    const uintmax_t size = fs::file_size(src, ec);
    const std::string key = sha256_hex(src.string() + "|" + std::to_string((unsigned long long) size) + "|" + std::to_string((long long) mtime_ns(src))).substr(0, 12);
    std::string home = env("USERPROFILE");
    if (home.empty()) home = env("HOME");
    return (fs::path(home.empty() ? "." : home) / ".cache" / "basalt" / "gguf" / (src.stem().string() + "-" + key + ".basalt")).string();
}

std::string pack_cache_dir(const std::string& pack) {
    std::ifstream f(pack, std::ios::binary);
    std::string head(core::kHeaderBytes, '\0');
    f.read(head.data(), (std::streamsize) head.size());
    if (!f) return {};
    core::FileHeader h;
    std::memcpy(&h, head.data(), sizeof h);
    if (std::memcmp(h.magic, core::kModelMagic, 8) != 0 || h.n_sections > core::kMaxSections) return {};
    for (uint32_t i = 0; i < h.n_sections; ++i) {
        core::SectionEntry e;
        std::memcpy(&e, head.data() + sizeof h + (size_t) i * sizeof e, sizeof e);
        if (std::strncmp(e.name, "meta", sizeof e.name) != 0) continue;
        static const char* hexd = "0123456789abcdef";
        std::string key;
        for (int k = 0; k < 8; ++k) {
            key += hexd[e.sha256[k] >> 4];
            key += hexd[e.sha256[k] & 15];
        }
        std::string home = env("USERPROFILE");
        if (home.empty()) home = env("HOME");
        return (fs::path(home.empty() ? "." : home) / ".cache" / "basalt" / key).string();
    }
    return {};
}

bool make_companion(const std::string& gguf, const std::string& out, std::string& err) {
    try {
        std::error_code ec;
        const fs::path src = fs::canonical(fs::path(gguf), ec);
        if (ec) {
            err = "cannot open " + gguf;
            return false;
        }
        const GgufHeader g = read_gguf(src);
        const auto get = [&](std::string_view k) -> const Json* {
            for (const auto& [key, v] : g.kv)
                if (key == k) return &v;
            return nullptr;
        };
        const auto text = [&](std::string_view k) -> std::string {
            const Json* v = get(k);
            return v && v->is_string() ? v->str() : std::string();
        };
        const std::string a = text("general.architecture");
        if (a != "llama" && a != "qwen2" && a != "qwen3") {
            err = "architecture '" + a + "': a companion pack is for the decoder family (llama, qwen2, qwen3)";
            return false;
        }
        for (const char* k : {"block_count", "embedding_length", "attention.head_count"})
            if (!get(a + "." + k)) {
                err = "the GGUF lacks " + a + "." + k;
                return false;
            }
        const Json* tokens = get("tokenizer.ggml.tokens");
        const Json* merges = get("tokenizer.ggml.merges");
        if (!tokens || !merges || !tokens->is_array() || !merges->is_array()) {
            err = "the GGUF does not carry a tokenizer";
            return false;
        }
        if (text("tokenizer.ggml.model") != "gpt2") {
            err = "expected a byte-level BPE tokenizer (model 'gpt2')";
            return false;
        }
        const Json* types = get("tokenizer.ggml.token_type");
        const std::string pre = get("tokenizer.ggml.pre") ? text("tokenizer.ggml.pre") : "qwen35";
        if (pre == "joyai-llm" || pre == "hy_v4" || pre == "inkling2" || pre == "gemma4") {
            err = "pre-tokenizer '" + pre + "' is not one of the decoder family's";
            return false;
        }
        // vocab.json: {token: id} in id order, a repeated token refused (tools/tokenizer.py)
        std::string vocab = "{";
        std::map<std::string, size_t> seen;
        for (size_t i = 0; i < tokens->items().size(); ++i) {
            const std::string& t = tokens->items()[i].str();
            if (!seen.emplace(t, i).second) {
                err = "the vocabulary repeats a token";
                return false;
            }
            if (i) vocab += ", ";
            json_quote(vocab, t, false);
            vocab += ": " + std::to_string(i);
        }
        vocab += "}";
        // merges.txt by rank; a repeated pair keeps its last rank (a dict in the Python tool)
        std::map<std::string, size_t> last;
        for (size_t i = 0; i < merges->items().size(); ++i) last[merges->items()[i].str()] = i;
        std::string merges_txt;
        size_t first_kept = 0;
        while (first_kept < merges->items().size() && last[merges->items()[first_kept].str()] != first_kept) ++first_kept;
        for (size_t i = 0; i < merges->items().size(); ++i) {
            const std::string& m = merges->items()[i].str();
            if (last[m] != i) continue;
            if (i != first_kept) merges_txt += "\n";
            merges_txt += m;
        }
        std::string tt = "null";
        if (types && types->is_array() && !types->items().empty()) {
            tt = "[";
            for (size_t i = 0; i < types->items().size(); ++i) tt += (i ? ", " : "") + std::to_string((long long) types->items()[i].as_int());
            tt += "]";
        }
        Json cfg = Json::object();
        cfg["model"] = "gpt2";
        cfg["pre"] = pre;
        cfg["vocab_size"] = (int64_t) tokens->items().size();
        cfg["n_merges"] = (int64_t) last.size();
        Json special = Json::object();
        for (const auto& [k, v] : g.kv)
            if (k.rfind("tokenizer.ggml.", 0) == 0 && k.size() >= 9 && k.compare(k.size() - 9, 9, "_token_id") == 0) special[k] = v.as_int();
        cfg["special_ids"] = special;
        cfg["add_bos_token"] = false;
        if (pre == "qwen2" || pre == "llama-bpe" || pre == "glm4" || pre == "glm5") {
            Json pats = Json::array();
            pats.push_back(pre == "qwen2" ? QWEN2_PATTERN : GLM4_PATTERN);
            cfg["pre_patterns"] = pats;
            cfg["pre_pattern_source"] = std::string("llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_") +
                                        (pre == "qwen2" ? "QWEN2" : pre == "llama-bpe" ? "LLAMA3" : "CHATGLM4") + "), applied in order";
        } else {
            cfg["pre_pattern"] = QWEN35_PATTERN;
            cfg["pre_pattern_source"] = "llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_QWEN35)";
        }
        std::vector<Section> sections;
        if (const std::string tpl = text("tokenizer.chat_template"); !tpl.empty()) sections.push_back({"tokenizer/chat_template.jinja", tpl});
        sections.push_back({"tokenizer/merges.txt", merges_txt});
        sections.push_back({"tokenizer/token_type.json", tt});
        sections.push_back({"tokenizer/tokenizer.json", cfg.dump_py(false, 1)});
        sections.push_back({"tokenizer/vocab.json", vocab});
        // meta: the GGUF named as the weights' source, its metadata and tensors (convert.py convert_companion)
        const uint64_t size = (uint64_t) fs::file_size(src, ec);
        Json meta = Json::object();
        meta["format"] = "basalt";
        meta["version"] = 2;
        meta["name"] = !text("general.name").empty() ? text("general.name") : src.stem().string();
        Json conv = Json::object();
        conv["tool"] = "basalt serve --native";
        conv["mode"] = "companion";
        meta["converter"] = conv;
        Json source = Json::object();
        source["path"] = src.filename().string();
        source["size"] = size;
        Json sources = Json::array();
        sources.push_back(source);
        meta["sources"] = sources;
        Json gs = Json::object();
        gs["path"] = src.string();
        gs["size"] = size;
        gs["mtime_ns"] = (int64_t) mtime_ns(src);
        meta["gguf_source"] = gs;
        Json kv = Json::object();
        for (const auto& [k, v] : g.kv) kv.members().emplace_back(k, v);
        meta["gguf_kv"] = kv;
        Json tj = Json::object();
        for (const GgufHeader::Tensor& t : g.tensors) {
            uint64_t n = 1;
            for (const uint64_t d : t.shape) n *= d;
            const char* tn = type_name(t.type);
            const std::string name = tn ? tn : "type" + std::to_string(t.type);
            Json e = Json::object();
            e["type"] = name;
            e["type_id"] = (int64_t) t.type;
            Json shape = Json::array();
            for (const uint64_t d : t.shape) shape.push_back(d);
            e["shape"] = shape;
            e["bytes"] = tensor_bytes(name, n);
            e["offset"] = t.offset;
            tj.members().emplace_back(t.name, e);
        }
        meta["tensors"] = tj;
        // Python truth: a non-empty string or array, a non-zero number, true
        const auto truthy = [](const Json& v) {
            return v.is_string() ? !v.str().empty() : v.is_array() ? !v.items().empty() : v.is_bool() ? v.as_bool() : v.is_null() ? false : v.as_int() != 0;
        };
        Json lic = Json::object();
        std::string ln = text("general.license");
        if (ln.empty()) ln = text("general.license.name");
        lic["name"] = ln.empty() ? std::string("see the model card") : ln;
        if (const Json* link = get("general.license.link"); link && truthy(*link)) lic["link"] = link->is_string() ? link->str() : link->dump();
        if (const Json* q = get("general.quantized_by"); q && truthy(*q)) lic["quantized_by"] = *q;
        meta["license"] = lic;
        sections.push_back({"meta", meta.dump(false)});
        fs::create_directories(fs::path(out).parent_path(), ec);
        return write_pack(out, sections, err);
    } catch (const std::exception& e) {
        err = gguf + ": " + e.what();
        return false;
    }
}

}  // namespace basalt::front
