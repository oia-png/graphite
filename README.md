# graphite

graphite is a fork of [Basalt](https://github.com/jesdga95/basalt) 0.10.0, the local inference engine for NVIDIA Blackwell
GPUs by Jesús Gulfo. It keeps Basalt's engine, models and API, and aims it at consumer Blackwell cards with little
memory: a model or a context larger than the card runs from the card, RAM and disk, and the engine plans its memory
from what the machine it runs on has. The server speaks the OpenAI and Anthropic APIs, as Basalt's does. Basalt's own
README is kept in [docs/basalt-readme.md](docs/basalt-readme.md); its documentation applies unless this page says
otherwise. This branch is graphite on Basalt 0.10.0; the release on Basalt 0.7.0 is the branch `qwen-1m`, and the
figures below were measured there.

## What graphite adds

- **Qwen4-35B-A3B to a million tokens on an 8 GB card.** The newest window of K/V stays exact on the card; older blocks
  go to RAM and disk, coded with KVTC (about 1 bit a value) when a codec file is given, and before each prompt chunk a
  magnifier scores the archived blocks with the model's own indexer and brings the wanted ones back
  ([kv-tiers](docs/design/kv-tiers.md): in the engine core, the attention selection reading the hidden blocks from a
  block table; the reasoning behind it: [kv-archive](docs/design/kv-archive.md)).
  With the codec, a finished conversation is kept on disk as a part that later
  conversations search (memory across conversations). The indexer's pooled keys are FP16, so the K/V of a full 1M
  context takes 1.42 GiB of the card instead of 2.04. The price of the 1M configuration: decode about 40 tok/s early in a
  conversation and 17-25 tok/s a million tokens deep, instead of 51-55 at 128K; short prompts read at 490-870 tok/s, and
  a whole 1M-token prompt took about 28 minutes to read on the release, 10 on this branch.
- **Long prompt reads.** A long prompt reads layer by layer, which keeps the 1M configuration's archive and magnifier fed.
- **A dense decoder family**: Llama, Qwen2 and Qwen3 GGUF models ([families](docs/design/families.md)), with prompt lookup
  drafts, a small model drafting for a big one (`--draft-model`), a Markov table of the model's own text
  (`--draft-table`, built in C++), batched slots, and a far tier for long contexts (older pages coded on the card in
  Kitty's 2-bit format, the magnifier bringing the needed ones back exact). Qwen3-8B with its Qwen3-0.6B draft model fits the 8 GB card: free
  memory is read through NVML (the driver's own figure overstates it on Windows) and the prompt chunk is sized from it.
- **The tile format for GGUF weights** (Q4_K, Q6_K): at load the dense decoder lays the layers' matrices out for the
  tensor cores' 8-bit integer `mma`, moving the GGUF's own numbers without requantizing them
  ([design](docs/design/tile-format.md)). A verify window of 8 drafts then costs about what one token does: Qwen3-8B
  drafted by Qwen3-0.6B decodes about 11% faster than the same engine on MMVQ (llama.cpp's kernels, ported). On by
  default with `--draft-model`;
  `--exp tile_gemm=1` or `=0` forces it.
- **A native C++ server** (`basalt serve MODEL` or a config file), the default; Basalt's Python front stays available
  with `--python` ([native front](docs/design/native-front.md)). Conversation lanes reuse the longest shared prefix.
- **Resource control for a shared PC**: `--resident-budget-gib` is a ceiling, `--ram-mode fixed` plans the engine's RAM
  from the machine instead of what other programs leave free, and `--expert-cache N` with it keeps N experts on the card
  for the whole run ([running](docs/running.md)).
- **Drafting in Russian**: `"draft-vocab": "cyrillic"` gives Qwen4's DFlash 2 drafter the Cyrillic tokens its base
  vocabulary lacks.
- **Diagnostics**: `--draft-log` writes, per verify window, where its time went (GPU, CPU experts, file reads)
  ([diagnostics](docs/configuration/diagnostics.md)).

## Measured

The table is the release based on Basalt 0.7.0 (branch `qwen-1m`); this branch's runs follow it. RTX 5070 Laptop 8 GB,
i7-14650HX, 32 GB DDR5 (one module), Windows 11. Qwen4-35B-A3B NVFP4, cooled card, short alternating runs (one engine
at a time).

| | Basalt 0.7.0 | graphite |
| --- | --- | --- |
| Qwen4 decode, no drafts, 128K config | 53-55 tok/s | 54 tok/s |
| Qwen4 100K-token prompt read, 128K config | 22.0-29.2 s | 23.0-25.5 s |
| Qwen4 longest prompt on the card | about 400-480K, by K/V format (longer ones are refused: the K/V takes the expert cache's room) | 1M (window + archive + magnifier) |
| Qwen4 1M: one prompt of 1M tokens with six facts at 2-90% of its depth | - | 1,027,794 tokens read in 28 min (617 tok/s); the right value for 5 of 6, the sixth (a password) found but declined as an injected note |
| Qwen4 decode on the 1M config | - | 40 tok/s early in a conversation, 17-25 tok/s a million tokens deep |
| Qwen4: facts from earlier conversations, in a new one | - | 6 of 6, also after a restart (needs the KVTC codec) |

Each figure is one or two runs on one machine, a range the spread between them; the 100K reads leave out the runs where
the RAM guard fired on either engine.

On this branch (Basalt 0.10.0, `--kv nvfp4`, the tiers in core), single runs on the same machine: the six facts of a
1,027,794-token prompt read in 10.1 min (1,688 tok/s) with the KVTC codec, all six right (the password given this
time, "4780" for 4,780), and again in 11.7 min with the codec file of graphite's own calibrator (the same six, the
same "4780"); 383,333 tokens in 1.7 min with exact records (the password declined) and 2.5 min with the codec and its
error check (all six with either file); three facts of an earlier conversation recalled in new ones, also after a
restart. Decode
on ten short prompts 78 tok/s on the 128K configuration and 81 tok/s on the 1M one; a 3,800-token prompt read at 3,170
and 2,624 tok/s.

Dense decoders against llama.cpp b13145 (its CUDA build) on the same GGUF files: 40 prompts of mixed tasks, greedy, up
to 300 new tokens each, one engine at a time on a cooled card, tok/s, one run each unless a range is given. With drafts:
graphite's prompt lookup plus the draft model where there is one; llama.cpp in its simple modes only, a draft model (3
drafts, its default; 8 was slower) or n-gram lookup. Its DFlash, EAGLE-3 and ngram-mod modes were not measured, so the
last column is not llama.cpp's best: on this card its simple drafts are slower than its plain decoding.

| model | graphite | llama.cpp | graphite with drafts | llama.cpp with drafts |
| --- | --- | --- | --- | --- |
| Qwen2.5-0.5B Q8_0 | 333 | 328 | 485 (lookup) | 345 (n-gram) |
| Qwen2.5-1.5B Q8_0 | 156 | 153 | 184 (+ Qwen2.5-0.5B) | 107 (+ Qwen2.5-0.5B) |
| Llama-3.2-1B Q8_0 | 210 | 197 | 237 (lookup) | 203 (n-gram) |
| Llama-3.2-3B Q4_K_M | 132 | 134 | 137 (+ Llama-3.2-1B, tiles) | 99 (+ Llama-3.2-1B) |
| Qwen3-8B Q4_K_M | 63 | 62 | 99-102 (+ Qwen3-0.6B, tiles) | 56 (+ Qwen3-0.6B) |

The rows come from 2026-12-17 (Qwen2.5, Llama-3.2-1B, and llama.cpp's drafted Llama-3.2-3B and Qwen3-8B), 2026-12-20
(Llama-3.2-3B, Qwen3-8B plain) and the tile format's A/B of 2026-12-20 (Qwen3-8B with drafts, two rounds); on
Llama-3.2-3B the drafts barely help graphite and plain decoding is close to the best mode of both. Prompt reads are
within 10% of llama.cpp's on all five. Qwen3-8B with its draft model at a 4K context needs about 7 GiB
of the card free: with a browser and other programs holding over a gigabyte of VRAM it does not start. With a draft model the tile format
is on, whose sums run in another order than MMVQ's: drafted answers equal the tile path's plain answers, and a few
greedy answers differ from plain decoding on MMVQ.

## Limits

- Measured on one machine: Windows 11, an RTX 5070 Laptop GPU (sm_120, 8 GB) and 32 GB of single-channel DDR5. Like
  Basalt, graphite needs an NVIDIA Blackwell GPU; the Linux build follows Basalt's but is not tested here.
- This branch merges Basalt 0.10.0, which removed the Q4_0 K/V cache (`--kv q4_0`) that the release's 1M configuration
  ran on. Here the window, archive, magnifier and parts live in the engine core and the attention selection reads the
  archive's hidden blocks from its block table ([kv-tiers](docs/design/kv-tiers.md)); the 1M configuration runs on
  `--kv nvfp4`, with or without `--kv-archive-codec`. Codec files are made by graphite's own calibrator over NVFP4
  pages ([kvtc-native](docs/design/kvtc-native.md)): at 1 bit a value its records came back from a 400K-token read with
  a relative error of 0.24 (K) and 0.27 (V) against the exact pages, where the Python file made on Q4_0 pages gave 0.26
  and 0.35.
- A new conversation chooses its memory zone only from a read of 64 tokens or more: a shorter first message does not
  recall earlier conversations.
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
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS="qwen4exp;llama;qwen2;qwen3"
cmake --build build -j
bin\basalt.exe serve --config config.json
```

The build needs no Python (`-DBASALT_PYTHON_ENV=ON` makes the environment of Basalt's Python front with uv). A config for
Qwen4-35B-A3B at 128K (paths are examples):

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
  the archive codec (a PCA basis per layer, then bit packing).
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
