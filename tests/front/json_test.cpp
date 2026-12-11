// tests/front/json_test.cpp - the native front's JSON (include/basalt/front/json.hpp): strict parsing, member order,
// and writers that match Python's json.dumps byte for byte (the expected strings are what CPython 3 prints).
#include "basalt/front/json.hpp"

#include <cstdio>
#include <string>

namespace {

using basalt::front::Json;

int fails = 0;

void expect(const char* name, const std::string& got, const std::string& want) {
    const bool ok = got == want;
    if (!ok) ++fails;
    std::printf("%-30s %s\n", name, ok ? "ok" : ("FAIL: got [" + got + "] want [" + want + "]").c_str());
}

std::string round(const std::string& text, bool py, bool ascii) {
    Json v;
    std::string err;
    if (!Json::parse(text, v, err)) return "ERR " + err;
    return py ? v.dump_py(ascii) : v.dump(ascii);
}

bool rejects(const std::string& text) {
    Json v;
    std::string err;
    return !Json::parse(text, v, err);
}

}  // namespace

int main() {
    // order kept, compact and Python separators
    expect("order compact", round(R"({"b":1,"a":[1,2,{"c":null}],"d":true})", false, false), R"({"b":1,"a":[1,2,{"c":null}],"d":true})");
    expect("order python", round(R"({"b":1,"a":[1,2,{"c":null}],"d":true})", true, false), R"({"b": 1, "a": [1, 2, {"c": null}], "d": true})");
    // floats as Python's repr
    expect("float 1.0", round("1.0", true, false), "1.0");
    expect("float 0.1", round("0.1", true, false), "0.1");
    expect("float 1e-5", round("0.00001", true, false), "1e-05");
    expect("float 1e-4", round("0.0001", true, false), "0.0001");
    expect("float 1e15", round("1e15", true, false), "1000000000000000.0");
    expect("float 1e16", round("1e16", true, false), "1e+16");
    expect("float 123.456", round("123.456", true, false), "123.456");
    expect("float -2.5e-10", round("-2.5e-10", true, false), "-2.5e-10");
    expect("float 3.141592653589793", round("3.141592653589793", true, false), "3.141592653589793");
    expect("int big", round("12345678901234", true, false), "12345678901234");
    expect("int as float", round("1e2", true, false), "100.0");
    // strings: escapes, unicode both ways, surrogate pairs
    expect("escapes", round(R"("a\"b\\c\n\t\u0001/")", true, false), R"("a\"b\\c\n\t\u0001/")");
    expect("unicode utf8", round(R"("\u00e9\u4e2d")", true, false), "\"\xC3\xA9\xE4\xB8\xAD\"");
    expect("unicode ascii", round("\"\xC3\xA9\xE4\xB8\xAD\"", true, true), R"("\u00e9\u4e2d")");
    expect("surrogates", round(R"("\ud83d\ude00")", true, true), R"("\ud83d\ude00")");
    expect("emoji utf8", round(R"("\ud83d\ude00")", false, false), "\"\xF0\x9F\x98\x80\"");
    // indent as json.dumps(indent=2)
    {
        Json v;
        std::string err;
        Json::parse(R"({"a":[1,{"b":2}],"c":{}})", v, err);
        expect("indent 2", v.dump_py(false, 2), "{\n  \"a\": [\n    1,\n    {\n      \"b\": 2\n    }\n  ],\n  \"c\": {}\n}");
    }
    // duplicate keys: the last value, the first place (as a Python dict)
    expect("duplicate key", round(R"({"a":1,"b":2,"a":3})", false, false), R"({"a":3,"b":2})");
    // building
    {
        Json o = Json::object();
        o["model"] = "x";
        o["n"] = 2;
        o["arr"] = Json::array();
        o["arr"].push_back(1.5);
        o["arr"].push_back(Json());
        expect("built", o.dump(), R"({"model":"x","n":2,"arr":[1.5,null]})");
    }
    // strictness
    const char* bad[] = {"", "{", "[1,]", "{\"a\":1,}", "01", "1.", ".5", "+1", "\"a", "\"\t\"", "nul", "[1] 2", "{'a':1}", "\"\\x\""};
    int rejected = 0;
    for (const char* b : bad) rejected += rejects(b) ? 1 : 0;
    expect("rejects bad input", std::to_string(rejected), std::to_string(sizeof bad / sizeof bad[0]));
    {
        std::string deep(300, '[');
        deep += std::string(300, ']');
        expect("depth limit", rejects(deep) ? "rejected" : "accepted", "rejected");
    }
    std::printf("%s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
