"""The Llama-like dense decoders (architectures llama, qwen2 and qwen3; docs/design/families.md): the model's own Jinja
chat template, given the BOS text it writes first (Llama 3's), the end-of-turn tokens as stop texts, Qwen3's <think>
block, and tool calls in the forms the templates ask for:
    Qwen2.5 and Qwen3 (Hermes): <tool_call>\\n{"name": NAME, "arguments": {...}}\\n</tool_call>, one block per call
    Llama 3: the reply is one JSON object {"name": NAME, "parameters": {...}} (after <|python_tag|> for its built-in tools)
"""
from __future__ import annotations

import json

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

LLAMA3_BOS = "<|begin_of_text|>"
LLAMA3_STOPS = ("<|eot_id|>", "<|eom_id|>", "<|end_of_text|>")
QWEN_STOPS = ("<|im_end|>", "<|endoftext|>")
THINK, THINK_END = "<think>", "</think>"
CALL, CALL_END = "<tool_call>", "</tool_call>"
PYTHON_TAG = "<|python_tag|>"


def _call_of(text: str, args_key: str) -> ToolCall | None:
    """A call written as a JSON object {"name": .., args_key: {..}}, or None when the text is not one."""
    if not text.startswith("{") and "{" in text:   # a name written ahead of the object: the object counts
        text = text[text.index("{"):]
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None
    args = obj.get(args_key, obj.get("arguments", obj.get("parameters", {})))
    if isinstance(args, str):   # some fine-tunes write the arguments as a JSON string
        try:
            args = json.loads(args)
        except ValueError:
            return None
    return ToolCall(obj["name"], args if isinstance(args, dict) else {})


class DecoderParser:
    """Incremental parser of the model's text. `state` is "reasoning", "content" or "call" (Hermes: inside a
    <tool_call> block; Llama: a reply that opens with "{" and may be a call, held until it ends)."""

    def __init__(self, thinking: bool, tools: list[dict] | None, stream_tools: bool, llama: bool):
        self.state = "reasoning" if thinking else "content"
        self.buf = ""
        self.tools = bool(tools)
        self.stream_tools = stream_tools
        self.llama = llama
        self.lead = True          # nothing of the answer written yet: its leading newlines are format

    def _emit(self, out: list, upto: int) -> None:
        if upto > 0:
            if self.state == "content" and self.buf[:upto].strip():
                self.lead = False
            out.append(Event(self.state, self.buf[:upto]))
            self.buf = self.buf[upto:]

    def _call(self, out: list, call: ToolCall) -> None:
        if self.stream_tools:
            out.append(Event("tool_start", call=call))
            out.append(Event("tool_args", json.dumps(call.arguments, ensure_ascii=False), call=call))
        out.append(Event("tool_call", call=call))

    def _step(self, out: list, final: bool) -> bool:
        if self.state == "reasoning":
            if self.buf.startswith(THINK):
                self.buf = self.buf[len(THINK):]
            end = self.buf.find(THINK_END)
            if end >= 0:
                self._emit(out, end)
                self.buf = self.buf[len(THINK_END):].lstrip("\n")
                self.state = "content"
                return True
            # a tag split across pieces waits: the opener the model may write itself, and the close
            self._emit(out, len(self.buf) - (0 if final else frontend.hold_back(self.buf, (THINK_END, THINK))))
            return False
        if self.state == "content":
            if self.lead:
                self.buf = self.buf.lstrip("\n")
                if self.buf.startswith(THINK_END):   # a template that opened the block itself
                    self.buf = self.buf[len(THINK_END):].lstrip("\n")
                if not self.buf:
                    return False
            if self.tools and self.llama and self.lead:
                head = self.buf[len(PYTHON_TAG):] if self.buf.startswith(PYTHON_TAG) else self.buf
                if head.lstrip().startswith("{") or (not final and PYTHON_TAG.startswith(self.buf)):
                    self.state = "call"            # a reply that may be a call: held until it ends
                    return True
            if self.tools and not self.llama:
                at = self.buf.find(CALL)
                if at >= 0:
                    head = self.buf[:at].rstrip("\n")
                    if head:
                        self.lead = False
                        out.append(Event("content", head))
                    self.buf = self.buf[at + len(CALL):]
                    self.state = "call"
                    return True
                if final:
                    self._emit(out, len(self.buf))
                    return False
                # the newlines ahead of a call are the format's: they wait for what follows
                keep = frontend.hold_back(self.buf, (CALL,))
                self._emit(out, len(self.buf[:len(self.buf) - keep].rstrip("\n")))
                return False
            self._emit(out, len(self.buf))
            return False
        # state "call"
        if self.llama:
            if not final:
                return False
            text = self.buf[len(PYTHON_TAG):] if self.buf.startswith(PYTHON_TAG) else self.buf
            call = _call_of(text.strip(), "parameters")
            self.buf = ""
            self.state = "content"
            if call is None:                       # it was text after all
                out.append(Event("content", text))
            else:
                self._call(out, call)
            return False
        end = self.buf.find(CALL_END)
        if end < 0:
            if final:                               # a block the reply never closed: its text as it was written
                call = _call_of(self.buf.strip(), "arguments")
                if call is not None:
                    self._call(out, call)
                else:
                    out.append(Event("content", CALL + self.buf))
                self.buf = ""
                self.state = "content"
            return False
        body = self.buf[:end].strip()
        self.buf = self.buf[end + len(CALL_END):].lstrip("\n")
        self.state = "content"
        call = _call_of(body, "arguments")
        if call is None:
            out.append(Event("content", CALL + body + CALL_END))
        else:
            self._call(out, call)
        return True

    def feed(self, delta: str) -> list:
        self.buf += delta
        out: list = []
        while self.buf and self._step(out, False):
            pass
        return out

    def finish(self) -> list:
        out: list = []
        while self.buf and self._step(out, True):
            pass
        if self.buf:
            self._step(out, True)
        return out


class Decoder(Dialect):
    name = "decoder"

    def __init__(self, arch: str):
        self.arch = arch
        self.llama = arch == "llama"
        self.stop_texts = LLAMA3_STOPS if self.llama else QWEN_STOPS
        self.thinks = arch == "qwen3"   # Qwen3 opens a <think> block unless the template's enable_thinking is false
        self.reasoning_close = "\n</think>\n\n" if self.thinks else ""
        # the templates render tools; Hermes blocks may follow one another, Llama 3 writes one call a reply
        self.caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": not self.llama,
                     "supports_reasoning_effort": False, "supports_system_role": True, "supports_preserve_reasoning": False}

    def template(self, source):
        specials = {"bos_token": LLAMA3_BOS, "eos_token": LLAMA3_STOPS[0]} if self.llama else \
            {"bos_token": "", "eos_token": QWEN_STOPS[0]}
        return frontend.ChatTemplate(source, specials=specials)

    def parser(self, thinking, tools, stream_tools=True):
        return DecoderParser(thinking=thinking and self.thinks, tools=tools, stream_tools=stream_tools, llama=self.llama)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def video_text(self, times, rows):
        raise ValueError("this model reads no video")

    def forced_opening(self, name):
        if self.llama:
            return '{"name": "' + name + '", "parameters": ' if name else '{"name": "'
        return CALL + '\n{"name": "' + name + '", "arguments": ' if name else CALL + '\n{"name": "'
