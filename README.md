# graphite

**What is graphite?** It is a fork of the popular [Basalt](https://github.com/jesdga95/basalt) that keeps its engine, models
and API, but is designed to run models that do not fit into VRAM, with a long context, at an acceptable speed and with
little or no loss of accuracy. The original Basalt README is stored in [docs/basalt-readme.md](docs/basalt-readme.md); its
documentation applies everywhere unless otherwise specified on this page. The current branch is `alpha`: graphite based on
Basalt 0.10.0.

> **This is the alpha**: the newest code, tried on one Windows laptop so far. Expect rough edges and changes without
> notice. The branches `beta` and `release` stay empty until it has earned them.
>
> **New: Mistral 5 Nano (95B) runs from the SSD at 26 to 32 tok/s**, with the pack's own weights, on a laptop with an 8 GB
> card and 32 GB of RAM (before: 6 to 7). A prompt of 8,000 tokens is read in about 15 seconds.
> [How to run it](docs/models/mistral5.md#with-less-ram-than-the-experts-need),
> [how it works](docs/design/expert-executor.md).
>
> Before you try it:
> - The speed follows the RAM that is free at the start: the figures are with about 24 GB free. Close other programs.
> - The pack takes 59 GB; keep it on an NVMe SSD.
> - Keep one conversation at a time (the default).

Basalt is the local inference engine for NVIDIA Blackwell GPUs by Jesús Gulfo. graphite aims it at consumer Blackwell cards
with little memory: a model or a context larger than the card runs from the card, RAM and disk, and the engine plans its
memory from what the machine it runs on has. The server speaks the OpenAI and Anthropic APIs, as Basalt's does.

## What graphite adds

- **Experts from the SSD, for every model with routed experts.** Experts that fit neither the card nor RAM stay in the pack,
  and the engine reads them itself, around the system's file cache, into one pool of RAM places that follows the text; when
  other programs need RAM, it gives places back ([how](docs/design/expert-executor.md)). On the laptop below, without drafts:
  Mistral 5 Nano (95B) at 26 to 32 tok/s with one 32 GB memory module and 51 to 53 with two, Qwen3.8-Flash-Next (a 123 GiB
  pack) at 24 to 28 with two. ERNIE, GLM, DeepSeek, Hy4-flash and Gemma 4 run on it too, tested on small random packs only.
- **Mistral 5 Nano (95B) with a context of a million tokens on an 8 GB card.** With `--kv-window 16384` the newest rows of
  its attention stay on the card and the older ones lie in RAM; nothing is coded or dropped, a token gets the same bits as
  with everything on the card ([far rows](docs/design/far-rows.md)). With two memory modules: 905,418 tokens read in 8.5 to
  9.4 minutes, 32 of 32 single facts found in them, answers at 28 to 49 tok/s. Chains of three facts are its weak side that
  deep (4 of 20 in the conversation itself), so the server reads the pages it finds for a question alone and writes their
  facts in front of it ([side reading](docs/design/side-reading.md)): 6 of 6 chains at 76K tokens, not measured at a million.
- **Qwen4-35B-A3B to a million tokens on an 8 GB card.** The newest window of K/V stays exact on the card; older blocks
  go to RAM and disk, coded with KVTC (about 1 bit a value) when a codec file is given, and at a read's first and last
  chunk and every 8K tokens between, a magnifier scores the archived blocks with the model's own indexer and brings the
  wanted ones back ([kv-tiers](docs/design/kv-tiers.md): in the engine core, the attention selection reading the hidden
  blocks from a block table; the reasoning behind it: [kv-archive](docs/design/kv-archive.md)). With the codec, a
  finished conversation is kept on disk as a part that later conversations search (memory across conversations). The
  indexer's pooled keys are FP16, so the K/V of a full 1M context takes 1.42 GiB of the card instead of 2.04. While an
  answer is written the magnifier goes on choosing beside it: a million tokens deep, with two memory modules and recall
  on, 38 of 40 chains of three facts right at 92 tok/s (median). 930,000 tokens are read in 6 to 7.5 minutes there.
- **MEMORY mode: earlier conversations stay searchable** (needs `--kv-archive-codec`). A finished conversation is kept once,
  as a part on disk of about 1.9 KB a token, and every new question brings back the blocks it needs, out of up to 4M
  tokens. Two books of 930,000 tokens each, read one after the other, no search by words, 60 questions a book: 56 right
  about the first and 60 about the second; none without the texts. Known faults, both being repaired: a new conversation with
  nothing in it yet uses this memory badly (26 of 60) until it holds about a thousand tokens, and ordinary questions can
  get answers about those earlier texts. `"kv-archive-memory": "off"` turns it off and leaves the magnifier on.
- **Pages read again.** When a question needs something from far back in a conversation, the native server finds the page
  and puts its text in front of the question, for any model ([recall](docs/design/recall.md)). `recall-dir` names a folder
  of texts searched the same way for every message: of 30 facts hidden in 20 million tokens all 30 were answered when the
  question used the text's words and 24 when it did not, about a second a question (Qwen4).
- **Long prompt reads.** A long prompt reads layer by layer when the card has room for it, and chunk by chunk otherwise.
- **A dense decoder family**: Llama, Qwen2 and Qwen3 GGUF models ([families](docs/design/families.md)), with prompt lookup
  drafts, a small model drafting for a big one (`--draft-model`), a Markov table of the model's own text
  (`--draft-table`, built in C++), batched slots, and a far tier for long contexts (older pages coded on the card in
  Kitty's 2-bit format, the magnifier bringing the needed ones back exact). Qwen3-8B with its Qwen3-0.6B draft model fits the 8 GB card: free
  memory is read through NVML (the driver's own figure overstates it on Windows) and the prompt chunk is sized from it.
- **The tile format for GGUF weights** (Q4_K, Q6_K): at load the dense decoder lays the layers' matrices out for the
  tensor cores' 8-bit integer `mma`, moving the GGUF's own numbers without requantizing them
  ([design](docs/design/tile-format.md)), so that a verify window of 8 drafts costs about what one token does. On by
  default with `--draft-model`; `--exp tile_gemm=1` or `=0` forces it.
- **A native C++ server** (`basalt serve MODEL` or a config file), the default; Basalt's Python front stays available
  with `--python` ([native front](docs/design/native-front.md)). Conversation lanes reuse the longest shared prefix.
  It reads text and images: a request with a document, a file or a video is answered with a 400 that says so, and needs
  `--python`. Of the config's `server` block it reads `host` and `port`. Serving a network (`--host 0.0.0.0`) needs a
  key: `--api-key-file FILE`.
- **Resource control for a shared PC**: `--resident-budget-gib` is a ceiling, `--ram-mode fixed` plans the engine's RAM
  from the machine instead of what other programs leave free, and `--expert-cache N` with it keeps N experts on the card
  for the whole run ([running](docs/running.md)).
- **Drafting in Russian**: `"draft-vocab": "cyrillic"` gives Qwen4's DFlash 2 drafter the Cyrillic tokens its base
  vocabulary lacks.
- **Diagnostics**: `--draft-log` writes, per verify window, where its time went (GPU, CPU experts, file reads)
  ([diagnostics](docs/configuration/diagnostics.md)).

## Measured

On one laptop: RTX 5070 Laptop 8 GB, i7-14650HX, 32 GB DDR5 (one module), Windows 11. Each figure is
one run unless two are given.

| Qwen4-35B-A3B NVFP4, `--kv nvfp4` | graphite |
| --- | --- |
| 1,027,794-token prompt with six facts at 2-90% of its depth, KVTC codec | read in 10.1 min (1,688 tok/s), all six right (one written "4780" for 4,780); with the codec file of graphite's own calibrator 11.7 min, the same six |
| 383,333-token prompt with the same six facts | 1.7 min with exact records (one of the six, a password, declined); 2.5 min with the codec and its error check, all six |
| Three facts of an earlier conversation, asked in new ones | all three recalled, also after a restart (needs the codec) |
| Decode, ten short prompts, DFlash 2 drafts | 54 and 78 tok/s with the 128K configuration, 81 tok/s with the 1M one |
| 3,800-token prompt read | 2,062 and 3,170 tok/s with the 128K configuration, 2,624 tok/s with the 1M one |

Mistral 5 Nano from the SSD, on the same machine: [the design page](docs/design/expert-executor.md#measured).

## Limits

- Measured on one machine: Windows 11, an RTX 5070 Laptop GPU (sm_120, 8 GB) and 32 GB of single-channel DDR5. Like
  Basalt, graphite needs an NVIDIA Blackwell GPU; the Linux build follows Basalt's but is not tested here.
- The 1M configuration runs on `--kv nvfp4`, with or without `--kv-archive-codec`
  ([kv-tiers](docs/design/kv-tiers.md)). Codec files are made by graphite's own calibrator over NVFP4 pages
  ([kvtc-native](docs/design/kvtc-native.md)): on 4,096 held-out positions of a calibration of 716K positions the
  relative error is 0.21 (K) and 0.25 (V) at 1 bit a value, 0.30 and 0.36 at 0.5 bit, 0.38 and 0.46 at 0.25 bit.
- The 1M configuration and the dense far tier keep one conversation at a time. On small dense models (1-3B) the far
  tier's compressed pages lose facts the full cache keeps; Qwen3-8B and Qwen4 keep them.
- The dense decoder family keeps an fp16 K/V cache; the tile format runs with one session, and its sums run in another
  order than plain decoding's, so a long greedy answer can part from the one without drafts. Qwen3-8B with its draft model
  at a 4K context needs about 7 GiB of the card free.
- No codec file ships with the repository: it is made per model (below). Without one the archive keeps the K/V pages
  as they are, about 4.5 times the disk, and conversations are not kept as parts (no memory across conversations).
- The benchmark scripts are not in this repository yet, and the long-context checks are synthetic facts in long text,
  not RULER or LongBench.
- Basalt's own models (DeepSeek, GLM, Gemma, Muse Glimmer and the others) run as in Basalt 0.10.0, through its Python front
  (`--python`, with the build's `-DBASALT_PYTHON_ENV=ON`). Mistral 5 Nano is the exception: the native server speaks its
  chat format.

## Build and run (Windows)

Git, Visual Studio 2022 Build Tools (17.14 or later, with the C++ workload), CUDA 13, CMake and Ninja; from an x64 VS
prompt:

```sh
git clone -b alpha https://github.com/oia-png/graphite
cd graphite
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS="qwen4exp;mistral5;llama;qwen2;qwen3"
cmake --build build -j
bin\basalt.exe serve --config config.json
```

The build and the server need no Python; `basalt doctor`, `basalt config check` and Basalt's Python front do
(`-DBASALT_PYTHON_ENV=ON` makes their environment with uv).

Mistral 5 Nano needs no config, only [its pack](docs/models/mistral5.md#pack) (without `--max-context` a conversation
holds 8,192 tokens):

```sh
bin\basalt.exe serve models\Mistral-5-Nano-Preview-MXFP4.basalt --max-context 32768
```

Qwen4-35B-A3B: its pack is `Qwen4-35B-A3B-NVFP4.basalt` (39 GiB) from
[jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) on Hugging Face. A `config.json` for it
at 128K (paths are examples):

```json
{
  "version": 2,
  "models": [{
    "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4-35b-a3b", "gpu": "0",
    "max-context": 131072, "max-running": 1, "kv": "nvfp4"
  }],
  "engine": { "draft-vocab": "cyrillic" },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

On a machine shared with other programs, `"vram-reserve-mib"` keeps that much of the card for them and
`"resident-budget-gib"` caps the RAM the engine holds ([running](docs/running.md)); without them the engine plans from
what is free when it starts. `"draft-vocab": "cyrillic"` only matters for Russian text.

For a million tokens, the model entry adds the window and the archive (one conversation at a time):

```json
"max-context": 1048576, "max-running": 1, "kv": "nvfp4",
"kv-window": 65536, "kv-archive-dir": "D:/kv-archive", "kv-archive-codec": "qwen4-1.0.kvtc"
```

Without `kv-archive-codec` the archive keeps the K/V as it is (about 4.5 times the disk of the 1-bit KVTC records)
and conversations are not kept as parts. The KVTC codec file (`--kv-archive-codec`) is a calibration of the model's K/V:
serve with `"kv-window": 16384, "kv-archive-codec": "none", "exp": "kvtc_moments=1"`, send a few long prompts (well over
16,384 tokens each) of the kind of text the model will read, and stop the server with Ctrl+C: it then writes
`kvtc-moments.bin` to the archive folder.
`bin\basalt.exe kvtc fit qwen4-1.0.kvtc D:/kv-archive/kvtc-moments.bin --bits 1` makes the codec file of it on the CPU in
a few minutes ([kvtc-native](docs/design/kvtc-native.md)).

## References

- [Basalt](https://github.com/jesdga95/basalt) 0.10.0, the engine graphite is a fork of, itself based on
  [Strata](https://github.com/Niko1221/Strata).
- KVTC: *KV Cache Transform Coding for Compact Storage in LLM Inference*, [arXiv 2511.01815](https://arxiv.org/abs/2511.01815):
  the archive codec (one PCA basis for the keys and one for the values, then bit packing).
- Kitty: *Accurate and Efficient 2-bit KV Cache Quantization with Dynamic Channel-wise Precision Boost*,
  [arXiv 2511.18643](https://arxiv.org/abs/2511.18643): the dense far tier's page format follows its reference
  implementation.
- [llama.cpp](https://github.com/ggml-org/llama.cpp): the MMVQ and MMQ kernels the dense decoder uses (MIT, through Basalt).
- [Marlin](https://github.com/IST-DASLab/marlin) lays GPTQ weights out for the tensor cores in the same spirit as the tile
  format does for Q4_K and Q6_K.
- The magnifier belongs to the family of query-aware block selection over a compressed or offloaded cache (Quest,
  InfLLM): here the scores come from the model's own sparse-attention indexer.

## License

graphite is licensed under the [Apache License 2.0](LICENSE). Basalt, which it is a fork of, is MIT-licensed, © 2026 Jesús
Gulfo: its license is kept in [LICENSE-BASALT](LICENSE-BASALT) and stays with every file graphite takes from Basalt, and
[NOTICE](NOTICE) says what graphite takes. Third-party code keeps its own terms ([THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)).
