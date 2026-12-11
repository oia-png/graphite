// include/basalt/front/jinja.hpp - a Jinja2 interpreter for chat templates (docs/design/native-front.md): the
// statements, expressions, filters, tests and methods the shipped and GGUF templates use, rendered over JSON values
// with the settings transformers uses (trim_blocks, lstrip_blocks, loop controls, no autoescape, a sandbox: no
// attribute but data's). Values print as Python prints them (True, None, 1.0, {'a': 1}), so prompts stay byte-equal
// to jinja2's. An undefined value prints as nothing and chains (a.b of an undefined a is undefined).
#pragma once

#include "basalt/front/json.hpp"

#include <memory>
#include <string>
#include <string_view>

namespace basalt::front::jinja {

class Template {
public:
    Template();
    ~Template();
    Template(Template&&) noexcept;
    Template& operator=(Template&&) noexcept;
    Template(const Template&) = delete;
    Template& operator=(const Template&) = delete;

    /// Parses `source`; false with `err` (with its line) on a syntax error.
    bool parse(std::string_view source, std::string& err);
    bool parsed() const;
    /// Renders over `vars` (an object: messages, tools, add_generation_prompt, bos_token, ...). Globals: range,
    /// namespace, dict, raise_exception (fails the render with its message), strftime_now (local time).
    /// False with `err` on a runtime error.
    bool render(const Json& vars, std::string& out, std::string& err) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::front::jinja
