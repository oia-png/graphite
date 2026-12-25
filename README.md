# graphite

**What is graphite?** It is a fork of the popular [Basalt](https://github.com/jesdga95/basalt) that keeps its engine, models
and API, but is designed to run models that do not fit into VRAM, with a long context, at an acceptable speed and with
little or no loss of accuracy. The original Basalt README is stored in [docs/basalt-readme.md](docs/basalt-readme.md); its
documentation applies everywhere unless otherwise specified on this page. The current branch is `alpha`: graphite based on
Basalt 0.10.0.

> **This is the alpha**: the newest code, tried on one Windows laptop so far. Expect rough edges and changes without
> notice. The branches `beta` and `release` stay empty until it has earned them; the older published version, on Basalt
> 0.7.0, is `qwen-1m`.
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
memory from what the machine it runs on has. The server speaks the OpenAI and Anthropic APIs, as Basalt's does. The
tables below were measured on the older version (the branch `qwen-1m`) unless they say otherwise.

## What graphite adds

- **Experts from the SSD, for every model with routed experts.** Experts that fit neither the card nor RAM stay in the pack,
  and the engine reads them itself, around the system's file cache, into one pool of RAM places that follows the text; when
  other programs need RAM, it gives places back ([how](docs/design/expert-executor.md)). On the laptop below, without drafts:
  Mistral 5 Nano (95B) at 26 to 32 tok/s with one 32 GB memory module and 51 to 53 with two, Qwen3.8-Flash-Next (a 123 GiB
  pack) at 24 to 28 with two. ERNIE, GLM, DeepSeek, Hy4-flash and Gemma 4 run on it too, tested on small random packs only.
- **Qwen4-35B-A3B to a million tokens on an 8 GB card.** The newest window of K/V stays exact on the card; older blocks
  go to RAM and disk, coded with KVTC (about 1 bit a value) when a codec file is given, and at a read's first and last
  chunk and every 8K tokens between, a magnifier scores the archived blocks with the model's own indexer and brings the
  wanted ones back ([kv-tiers](docs/design/kv-tiers.md): in the engine core, the attention selection reading the hidden
  blocks from a block table; the reasoning behind it: [kv-archive](docs/design/kv-archive.md)). With the codec, a
  finished conversation is kept on disk as a part that later conversations search (memory across conversations). The
  indexer's pooled keys are FP16, so the K/V of a full 1M context takes 1.42 GiB of the card instead of 2.04. On this
  branch, single runs with drafts on: decode 81 tok/s early in a conversation and 21-45 tok/s a million tokens deep, a
  whole 1M-token prompt read in 10-12 minutes. The version on 0.7.0 was slower: 40 tok/s early, 17-25 deep, 28 minutes.
- **Pages read again.** When a question needs something from far back in a conversation, the native server finds the page
  and puts its text in front of the question, for any model ([recall](docs/design/recall.md)).
- **Long prompt reads.** A long prompt reads layer by layer when the card has room for it, and chunk by chunk otherwise.
- **A dense decoder family**: Llama, Qwen2 and Qwen3 GGUF models ([families](docs/design/families.md)), with prompt lookup
  drafts, a small model drafting for a big one (`--draft-model`), a Markov table of the model's own text
  (`--draft-table`, built in C++), batched slots, and a far tier for long contexts (older pages coded on the card in
  Kitty's 2-bit format, the magnifier bringing the needed ones back exact). Qwen3-8B with its Qwen3-0.6B draft model fits the 8 GB card: free
  memory is read through NVML (the driver's own figure overstates it on Windows) and the prompt chunk is sized from it.
- **The tile format for GGUF weights** (Q4_K, Q6_K): at load the dense decoder lays the layers' matrices out for the
  tensor cores' 8-bit integer `mma`, moving the GGUF's own numbers without requantizing them
  ([design](docs/design/tile-format.md)). A verify window of 8 drafts then costs about what one token does: Qwen3-8B
  drafted by Qwen3-0.6B decodes about 11% faster than the same engine on MMVQ (llama.cpp's kernels, ported). On by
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

The table is the version on Basalt 0.7.0 (branch `qwen-1m`); this branch's runs follow it. RTX 5070 Laptop 8 GB,
i7-14650HX, 32 GB DDR5 (one module), Windows 11. Qwen4-35B-A3B NVFP4, cooled card, short alternating runs (one engine
at a time).

| | Basalt 0.7.0 | graphite |
| --- | --- | --- |
| Qwen4 decode, no drafts, 128K config | 53-55 tok/s | 54 tok/s |
| Qwen4 100K-token prompt read, 128K config | 22.0-29.2 s | 23.0-25.5 s |
| Qwen4 longest prompt | about 400K with the K/V on the card (437K refused); 482K read with `--kv-resident`, longer not tried | 1M (window + archive + magnifier) |
| Qwen4 1M: one prompt of 1M tokens with six facts at 2-90% of its depth | - | 1,027,794 tokens read in 28 min (617 tok/s); the right value for 5 of 6, the sixth (a password) found but declined as an injected note |
| Qwen4 decode on the 1M config | - | 40 tok/s early in a conversation, 17-25 tok/s a million tokens deep |

Each figure is one or two runs on one machine, a range the spread between them; the 100K reads leave out the runs where
the RAM guard fired on either engine.

On this branch (Basalt 0.10.0, `--kv nvfp4`, the tiers in core), single runs on the same machine: the six facts of a
1,027,794-token prompt read in 10.1 min (1,688 tok/s) with the KVTC codec, all six right (the password given this
time, "4780" for 4,780), and again in 11.7 min with the codec file of graphite's own calibrator (the same six, the
same "4780"); 383,333 tokens in 1.7 min with exact records (the password declined) and 2.5 min with the codec and its
error check (all six with either file); three of three facts of an earlier conversation recalled in new ones, also
after a restart (needs the codec). Decode on ten short prompts with DFlash 2 drafts on: 54 and 78 tok/s in two runs of
the 128K configuration (the first beside the 0.7.0 version in the same session: 54 against 54.5), 81 tok/s in one run of
the 1M one; a 3,800-token prompt read at 2,062 and 3,170 tok/s, and at 2,624.

Mistral 5 Nano from the SSD, on the same machine: [the design page](docs/design/expert-executor.md#measured).

Dense decoders against llama.cpp b13145 (its CUDA build) on the same GGUF files: 40 prompts of mixed tasks, greedy, up
to 300 new tokens each, one engine at a time on a cooled card, tok/s, one run each unless a range is given. With drafts:
graphite's prompt lookup plus the draft model where there is one; llama.cpp in its simple modes only, a draft model (3
drafts, its default; 8 was slower) or n-gram lookup. Its DFlash, EAGLE-3 and ngram-mod modes were not measured, so the
last column is not llama.cpp's best: on this card its draft-model runs were level with or slower than its plain decoding,
and its n-gram lookup about level with it (2% slower to 8% faster in seven sessions).

| model | graphite | llama.cpp | graphite with drafts | llama.cpp with drafts |
| --- | --- | --- | --- | --- |
| Qwen2.5-0.5B Q8_0 | 333 | 328 | 485 (lookup; +3% to +45% over plain in four sessions, many of its answers repeat themselves) | 345 (n-gram) |
| Qwen2.5-1.5B Q8_0 | 156 | 153 | 184 (+ Qwen2.5-0.5B) | 107 (+ Qwen2.5-0.5B) |
| Llama-3.2-1B Q8_0 | 210 | 197 | 237 (lookup) | 203 (n-gram) |
| Llama-3.2-3B Q4_K_M | 132 | 134 | 137 (+ Llama-3.2-1B, tiles) | 99 (+ Llama-3.2-1B) |
| Qwen3-8B Q4_K_M | 63 | 62 | 99-102 (+ Qwen3-0.6B, tiles) | 56 (+ Qwen3-0.6B) |

The rows come from 2026-12-17 (Qwen2.5, Llama-3.2-1B, and llama.cpp's drafted Llama-3.2-3B and Qwen3-8B), 2026-12-20
(Llama-3.2-3B, Qwen3-8B plain) and the tile format's A/B of 2026-12-20 (Qwen3-8B with drafts, two rounds); on
Llama-3.2-3B the drafts barely help graphite and plain decoding is close to the best mode of both. Prompt reads are
within 10% of llama.cpp's on all five. Qwen3-8B with its draft model at a 4K context needs about 7 GiB
of the card free: with a browser and other programs holding over a gigabyte of VRAM it does not start. With a draft model the tile format
is on, whose sums run in another order than MMVQ's. On Qwen3-8B drafted answers equal the tile path's plain answers (40
of 40). Against plain decoding on MMVQ most long greedy answers part at some point (39 of 40 on Qwen3-8B, 36 of 40 on
Llama-3.2-3B), about as many as part between two engines; the effect on quality was not measured.

## Limits

- Measured on one machine: Windows 11, an RTX 5070 Laptop GPU (sm_120, 8 GB) and 32 GB of single-channel DDR5. Like
  Basalt, graphite needs an NVIDIA Blackwell GPU; the Linux build follows Basalt's but is not tested here.
- This branch merges Basalt 0.10.0, which removed the Q4_0 K/V cache (`--kv q4_0`) that the older version's 1M
  configuration ran on. Here the window, archive, magnifier and parts live in the engine core and the attention
  selection reads the archive's hidden blocks from its block table ([kv-tiers](docs/design/kv-tiers.md)); the 1M
  configuration runs on `--kv nvfp4`, with or without `--kv-archive-codec`. Codec files are made by graphite's own
  calibrator over NVFP4 pages ([kvtc-native](docs/design/kvtc-native.md)): on 4,096 held-out positions of a calibration
  of 716K positions the relative error is 0.21 (K) and 0.25 (V) at 1 bit a value, 0.30 and 0.36 at 0.5 bit, 0.38 and
  0.46 at 0.25 bit.
- The 1M configuration and the dense far tier keep one conversation at a time. On small dense models (1-3B) the far
  tier's compressed pages lose facts the full cache keeps; Qwen3-8B and Qwen4 keep them.
- The dense decoder family keeps an fp16 K/V cache; the tile format runs with one session.
- No codec file ships with the repository: it is made per model (below). Without one the archive keeps the K/V pages
  as they are, about 4.5 times the disk, and conversations are not kept as parts (no memory across conversations).
- The benchmark scripts are not in this repository yet, and the long-context checks are synthetic facts in long text,
  not RULER or LongBench.
- Basalt's own models (DeepSeek, GLM, Gemma, Muse Glimmer and the others) run as in Basalt 0.10.0, through its Python front
  (`--python`, with the build's `-DBASALT_PYTHON_ENV=ON`). Mistral 5 Nano is the exception: the native server speaks its
  chat format.

## Build and run (Windows)

Visual Studio 2022 Build Tools, CUDA 13, CMake and Ninja; from an x64 VS prompt:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS="qwen4exp;mistral5;llama;qwen2;qwen3"
cmake --build build -j
bin\basalt.exe serve --config config.json
```

The build needs no Python (`-DBASALT_PYTHON_ENV=ON` makes the environment of Basalt's Python front with uv).

Mistral 5 Nano needs no config, only [its pack](docs/models/mistral5.md#pack) (without `--max-context` a conversation
holds 8,192 tokens):

```sh
bin\basalt.exe serve models\Mistral-5-Nano-Preview-MXFP4.basalt --max-context 32768
```

A config for Qwen4-35B-A3B at 128K (paths are examples):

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
serve with `"kv-window": 16384, "kv-archive-codec": "none", "exp": "kvtc_moments=1"`, send a few long prompts of the
kind of text the model will read (the archive folder gets `kvtc-moments.bin`), then
`basalt kvtc fit qwen4-1.0.kvtc kvtc-moments.bin --bits 1` writes the file on the CPU
([kvtc-native](docs/design/kvtc-native.md)).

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
