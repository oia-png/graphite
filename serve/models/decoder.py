"""The Llama-like dense decoders (architectures llama, qwen2 and qwen3; docs/design/families.md): the model's own Jinja
chat template, given the BOS text it writes first (Llama 3's), the end-of-turn tokens as stop texts, and Qwen3's
<think> block. Tool calls are not parsed into calls yet: the template still renders the tools, and a call comes back as
text."""
from __future__ import annotations

from serve import frontend
from serve.models import Dialect

LLAMA3_BOS = "<|begin_of_text|>"
LLAMA3_STOPS = ("<|eot_id|>", "<|eom_id|>", "<|end_of_text|>")
QWEN_STOPS = ("<|im_end|>", "<|endoftext|>")


class Decoder(Dialect):
    name = "decoder"
    caps = {"supports_tool_calls": False, "supports_parallel_tool_calls": False, "supports_reasoning_effort": False,
            "supports_system_role": True, "supports_preserve_reasoning": False}

    def __init__(self, arch: str):
        self.arch = arch
        self.llama = arch == "llama"
        self.stop_texts = LLAMA3_STOPS if self.llama else QWEN_STOPS
        self.thinks = arch == "qwen3"   # Qwen3 opens a <think> block unless the template's enable_thinking is false
        self.reasoning_close = "\n</think>\n\n" if self.thinks else ""

    def template(self, source):
        specials = {"bos_token": LLAMA3_BOS, "eos_token": LLAMA3_STOPS[0]} if self.llama else \
            {"bos_token": "", "eos_token": QWEN_STOPS[0]}
        return frontend.ChatTemplate(source, specials=specials)

    def parser(self, thinking, tools, stream_tools=True):
        return frontend.OutputParser(thinking=thinking and self.thinks, tools=None, stream_tools=False)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def video_text(self, times, rows):
        raise ValueError("this model reads no video")

    def forced_opening(self, name):
        raise ValueError("tool calls are not parsed for this model yet")
