"""The Llama-like dense decoders (GGUF architectures `llama`, `qwen2`, `qwen3`): the engine's `decoder` family
(docs/design/families.md). Every tensor keeps the GGUF's type and bytes; the pack has no drafter, hc8 or vision sections.
The adapter (src/models/decoder) reads the geometry from the GGUF metadata, which the pack keeps whole.

A model with routed experts (`<arch>.expert_count` > 0) is family B and refused here, as is a sliding attention window.
"""
from __future__ import annotations

from . import Arch, gguf_stem, register

ARCHITECTURES = ("llama", "qwen2", "qwen3")
# metadata every model of the family must carry (`<arch>.` prefixed)
REQUIRED = ("block_count", "embedding_length", "feed_forward_length", "attention.head_count")


class Decoder(Arch):
    name = "decoder"
    side_sections = False

    def license(self, kv):
        """The license the GGUF declares (the model card has its text)."""
        lic = {"name": str(kv.get("general.license") or kv.get("general.license.name") or "see the model card")}
        if kv.get("general.license.link"):
            lic["link"] = str(kv["general.license.link"])
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        return str(kv.get("general.name") or gguf_stem(first_gguf))

    def check(self, kv, own):
        from model_sections import ConvertError
        arch = str(kv.get("general.architecture", ""))
        if arch not in ARCHITECTURES:
            raise ConvertError(f"architecture {arch!r} is not one of the decoder family's ({', '.join(ARCHITECTURES)})")
        missing = [k for k in REQUIRED if f"{arch}.{k}" not in kv]
        if missing:
            raise ConvertError(f"the GGUF lacks {', '.join(arch + '.' + k for k in missing)}")
        if int(kv.get(f"{arch}.expert_count", 0) or 0) > 0:
            raise ConvertError(f"{arch} with routed experts is the MoE family, not converted yet")
        if int(kv.get(f"{arch}.attention.sliding_window", 0) or 0) > 0:
            raise ConvertError("a sliding attention window is not supported yet")


register(Decoder(), *ARCHITECTURES)
