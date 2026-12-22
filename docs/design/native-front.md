# The native front: the HTTP server in C++, no Python

Status: built. Since 2026-12-13 `basalt serve` runs this front by default (phases 0-3 below are done), and Basalt's
Python front runs with `--python` for the models whose dialects this one does not speak. "Where it stands" lists what
is still missing.

## What the front does today (serve/, Python)

`basalt serve` runs `python -m serve.server`, which spawns the engine (`basalt --serve`) per model and drives it over a
line protocol on the engine's stdin/stdout (`serve/engine/process.py`, `src/program/serve/protocol.cpp`,
`commands.cpp`). About 22 thousand lines of Python besides the tests:

| Part | Python | What it does |
| --- | --- | --- |
| HTTP | handler.py, server.py, security.py | `ThreadingHTTPServer` (HTTP/1.0, a thread a connection), routes, API key, Host/Origin checks, CORS, SSE, client-gone watch |
| APIs | api/*.py, handler.py | OpenAI chat/completions, Anthropic messages, OpenAI Responses (stateless), llama.cpp routes, KoboldCpp routes |
| Prompts | frontend.py, prompt.py, models/*.py | chat templates in jinja2; hand-written encoders for Qwen4 and DeepSeek 4.1; literal-tag protection |
| Output | frontend.py, models/*.py, util/text.py | detokenizing, reasoning / content / tool-call parsing per model, stop strings |
| Generation | service.py | the run loop: thinking budgets, answer-now, forced tool choice, heartbeats, accounting |
| Engine | engine/process.py, slots.py, lifeline.py | spawn, READY/INFO, line pump, GEN/GENT/BGEN, STOP, restarts, batch admission |
| Router | router.py, parking.py, startup.py | one model loaded at a time, a turn queue, swaps, sleep/park |
| Status | monitor.py, prometheus.py, totals.py, util/telemetry.py, util/ui_state.py, web/ | the stats page (a dashboard, not a chat), /metrics, request monitor, totals |
| Media | engine/vision.py, image_source.py, api/documents.py | image fetch and normalisation (Pillow for rotated JPEG and odd formats), PDF text (pypdf) |

Already in C++: the tokenizer (`include/basalt/program/tokenizer.hpp`, text prompts are tokenized by the engine), the
sampler chain, grammars from JSON schemas and tools (`src/program/grammar`), logprobs, image and video decoding and
resizing, the vision encoders. Third-party Python in the front: jinja2, regex (the Python BPE), Pillow, pypdf, psutil.

## End state

`basalt serve` is the front itself, in C++, in the same executable. It keeps the process split: the front spawns one
engine child per model (`basalt --serve`) and speaks the existing line protocol, so an engine crash does not take the
server down and the engine needs no change. Code under `src/front/` (headers `include/basalt/front/`):

| Module | Job |
| --- | --- |
| `json` | a JSON value with member order kept; strict parser with a depth limit; compact writer (ASCII-escaped or UTF-8) |
| `http` | sockets (Winsock / BSD), a thread a connection, HTTP/1.1 with keep-alive for plain answers, bodies by length or chunks with a size cap, SSE, a client-gone probe |
| `jinja` | a Jinja2 interpreter for chat templates over `json` values: the statements, filters, tests and methods the shipped and GGUF templates use (list below), sandboxed (no attribute access beyond data) |
| `engine_client` | spawn and supervise an engine, READY/INFO, the stdout pump, GENT/GEN with the sampling keys, T/P/PP/RESUME/DONE/ERR, STOP, QUIT, restarts; batch slots later |
| `dialect` | per model family: prompt rendering (a template, or a hand-written encoder for Qwen4 and Mistral 5), the output parser (reasoning, content, tool calls), stop texts, thinking controls |
| `service` | the run loop: render, generate, detokenize (UTF-8 safe), parse, stop strings, budgets, accounting |
| `api_*` | OpenAI chat and completions, Anthropic messages, Responses, the llama.cpp routes, models/health/metrics |
| `server` | config v2, flags, routing, auth, the router (one model loaded at a time), the stats page's feeds, static files |

The web pages (serve/web: HTML, JS, CSS) stay as they are, served by the C++ front.

### Jinja features to support

From `serve/chat_template.jinja` and the pack and GGUF templates (llama 3, Qwen 2.5/3, Gemma, GLM, Hy4, Inkling):
`if/elif/else`, `for` with `loop.index0/index/first/last/length/previtem/nextitem` and `else`, `set` (also block set),
`namespace()` with attribute set, `macro` (called as an expression, piped), `break`/`continue`, `{% generation %}`
(a no-op), whitespace control (`-`), `trim_blocks` and `lstrip_blocks`; operators `in`, `not in`, `~`, `+`, `-`, `*`,
`/`, `//`, `%`, comparisons, `and/or/not`, conditional expressions, slicing `[a:b:c]`, attribute and item access;
filters `trim, tojson, string, safe, items, default/d, length/count, upper, lower, capitalize, title, dictsort, map,
list, first, last, join, replace, float, int, round, abs, select, reject, selectattr, rejectattr, unique, reverse, sort,
indent, wordcount`; tests `string, iterable, mapping, sequence, number, integer, boolean, none, undefined, defined,
true, false, even, odd, in`; methods `startswith, endswith, strip, lstrip, rstrip, split, upper, lower, replace, get,
items, keys, values, format`; globals `raise_exception, strftime_now, range, namespace, bos_token, eos_token`.

## Verification

- C++ tests for `json`, `jinja` (the shipped templates rendered over fixed conversations) and the output parsers.
- A differential run against the Python front while it exists: the same requests (chat, tools, streaming, reasoning,
  Anthropic, apply-template, tokenize) to both fronts over one model at temperature 0; the token ids, texts and event
  sequences must match. When everything matches for the decoder family and Qwen4, `basalt serve` switches and the Python
  front goes.

## Order of work

0. `json`, `http`, `engine_client`; routes `/v1/completions` (raw prompt), `/tokenize`, `/detokenize`, `/v1/models`,
   `/health`.
1. `jinja`, the decoder family's dialect (Hermes JSON and Llama 3 tool calls, `<think>`), `/apply-template`,
   `/v1/chat/completions` with SSE, stop strings; the differential run on Qwen3-8B and Llama-3.2-1B.
2. Tools and `tool_choice`, structured output (the grammar spec the engine already reads), logprobs, logit bias;
   `/v1/messages`, `/v1/responses`.
3. Qwen4 (its encoder and parser), images, the batch slots (BGEN), the router and model swaps, `/metrics`, the stats
   page's SSE feeds, config completeness; then `basalt serve` runs the native front. (2026-12-13: it does, and the
   Python front stays behind `--python` for the Basalt models whose dialects the native one does not speak.)
4. The rest by need: other dialects (Gemma 4, GLM, Hy4, DeepSeek, ERNIE, Inkling), documents, KoboldCpp routes,
   Prometheus text, sleep/park.

## Where it stands (2026-12-13)

`basalt serve --config FILE` or `basalt serve MODEL [--name value ...]` runs it (the first model of a version-2
config, or the model and the options on the command line); `basalt serve --python ...` runs the Python front instead.
In C++ now:

| Part | State |
| --- | --- |
| HTTP, JSON, Jinja2 | done; a request is judged by its head (Host, API key, route, Origin) before its body is read; limits: 256 MiB a body, 4 Mi JSON values, 512 connections, 30 s for a head, 10 min for a body; `/apply-template` byte-equal to the Python front on Qwen3-8B (9/9), the plain routes equal (33/33) |
| Lifecycle | the model loads in the background; `POST /unload` (QUIT: the engine writes what it holds), `/load`, auto-load on the next request; `/health`, `/v1/models` (status, n_ctx, modalities), `/slots`, `/props`, `/v1/status` (the engine's state and counters) |
| Config | the API key from the command line or the first line of a file (a key asked for and not there stops the start), model options, engine words, sampling defaults (the model's general.sampling.* under the config's), the conversation folder, GGUF companion packs made natively (byte-equal to the Python tool's) |
| Prompts | the decoder family's templates, the encoders of Qwen4 and Mistral 5; text in messages and tools that spells a special token stays text; what every request goes through: tool results in call order, late system messages as user, tools in their first-seen order, tool and call checks |
| Chat run | one run for every API: passes over one reply, the thinking budget and its wrap-up, a thinking loop ended, an end inside the thinking closed, forced calls (`tool_choice`), the grammar (tools, JSON formats), stop strings, logprobs by channel, `logit_bias`, images (the engine's encoder), the reply started once the prompt is counted |
| APIs | `/v1/chat/completions`, `/v1/completions`, `/v1/messages` (+ `count_tokens`), `/v1/responses`, `/tokenize`, `/detokenize` |

Also: answer now (`/v1/answer_now`, requests named in `X-Request-Id`), idle unload, the Host/Origin checks, Ctrl+C
sending the engine QUIT. Tests without a GPU: `front_mock_engine` (tests/front/mock_engine.cpp) stands in for the engine
with a scripted reply, so the whole path (chat, Messages, Responses, tools, logprobs, budgets, answer now, stop strings,
unload) runs on the CPU.

A request that waits for a lane keeps its place while its client is there and leaves the queue when the client does; a
stream that waits is opened and gets a comment every 10 s. A prompt that does not fit the context is a 400 in the words
of the API it came by.

Encoded images are kept in a `graphite-vision-*` folder of the temp folder, which the server removes when it ends. A
server that crashed leaves it; the next one to start removes it, going by the process the folder names and its lock.

The batch slots: a lane per slot of the engine (`--max-running`, the decoder models' default 16), a request in the lane
of the conversation it continues, else of one it shares a long start with, else an empty one, else the least recently
used (serve/engine/process.py pick_slot's order); a lone request runs in its lane's slot (BGEN). A model whose state is
its cells (the decoder models) goes on from any start it shares with what the slot holds (Request::restore,
ModelSession::rewinds_to), so an edited last message or another question about the same document reads only the rest.

Not yet: the router (one model per server), `/metrics` and the stats page with its feeds, documents and videos (refused
with a 400, not dropped), http(s) image URLs and EXIF rotation, KoboldCpp routes, idle sleep and parking, `grammar` /
`grammar_schema` (GBNF) requests, the `server` options besides `host` and `port` (a start with one of them warns), other
dialects. Known differences from the Python front: a turn-end marker the model
writes inside a quote ends the reply (Python continues it), the thinking budget and answer now stop the engine at once
(Python lets it stop within 32 tokens), a request registers for answer now when its run starts (Python: before the
load). The differential run against the Python front with a live engine (chat, tools, streams, logprobs, Messages,
Responses) decided the switch.
