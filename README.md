# graphite

graphite is a fork of [Basalt](https://github.com/jesdga95/basalt) 0.7.0, the local inference engine for NVIDIA Blackwell
GPUs by Jesús Gulfo. It keeps Basalt's engine, models and API, and aims it at an ordinary machine: everything here is
tuned and measured on one laptop with an 8 GB RTX 5070 Laptop GPU (sm_120), an i7-14650HX and 32 GB of single-channel
DDR5. The server speaks the OpenAI and Anthropic APIs, as Basalt's does. Basalt's own README is kept in
[docs/basalt-readme.md](docs/basalt-readme.md); its documentation applies unless this page says otherwise.

## What graphite adds

- **Qwen4-35B-A3B to a million tokens on an 8 GB card.** The newest window of K/V stays exact on the card; older blocks
  go to RAM and disk coded with KVTC (1 bit a value), and before each prompt chunk a magnifier scores the archived blocks
  with the model's own indexer and brings the wanted ones back ([design](docs/design/kv-archive.md)). A finished
  conversation is kept on disk as a part that later conversations search (memory across conversations). The indexer's
  pooled keys are FP16, so the K/V of a full 1M context takes 1.42 GiB of the card instead of 2.04.
- **Faster long prompt reads.** Q4_0 K/V attention runs on NInfer's block-union kernel (half the attention time of a
  100K read), the 256-wide indexer scores on tensor cores, a long prompt reads layer by layer.
- **A dense decoder family**: Llama, Qwen2 and Qwen3 GGUF models ([families](docs/design/families.md)), with prompt lookup
  drafts, a small model drafting for a big one (`--draft-model`), a Markov table of the model's own text
  (`--draft-table`, built in C++), batched slots, and a far tier for long contexts (older pages coded on the card, the
  magnifier bringing the needed ones back exact). Qwen3-8B with its Qwen3-0.6B draft model fits the 8 GB card: free
  memory is read through NVML (the driver's own figure overstates it on Windows) and the prompt chunk is sized from it.
- **The tile format for GGUF weights** (Q4_K, Q6_K): at load the dense decoder lays the layers' matrices out for the
  tensor cores' 8-bit integer `mma`, moving the GGUF's own numbers without requantizing them
  ([design](docs/design/tile-format.md)). A verify window of 8 drafts then costs about what one token does: Qwen3-8B
  drafted by Qwen3-0.6B decodes about 11% faster than on llama.cpp's MMVQ kernels. On by default with `--draft-model`;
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

RTX 5070 Laptop 8 GB, i7-14650HX, 32 GB DDR5 (one module), Windows 11. Qwen4-35B-A3B NVFP4, cooled card, short
alternating runs (one engine at a time).

| | Basalt 0.7.0 | graphite |
| --- | --- | --- |
| Qwen4 decode, no drafts, 128K config | 54.5 tok/s | 54.5 tok/s |
| Qwen4 100K-token prompt read, 128K config | 22.8-24.3 s | 18.8 s |
| Qwen4 longest prompt on the card | ~400K (longer ones are refused: the K/V takes the expert cache's room) | 1M (window + archive + magnifier) |
| Qwen4 1M: a 1,027,794-token read | - | 1,038 tok/s; 6 of 6 facts found, the deepest ~1M tokens back |
| Qwen4: facts from earlier conversations, in a new one | - | 6 of 6 (also after a restart) |

Dense decoders against llama.cpp b13145 (its CUDA build) on the same GGUF files: 40 prompts of mixed tasks, greedy, up
to 300 new tokens each, one engine at a time on a cooled card, tok/s. With drafts: graphite's prompt lookup plus the
draft model where there is one; llama.cpp's draft model (3 drafts, its default; 8 was slower) or its n-gram lookup.

| model | graphite | llama.cpp | graphite with drafts | llama.cpp with drafts |
| --- | --- | --- | --- | --- |
| Qwen2.5-0.5B Q8_0 | 333 | 328 | 485 (lookup) | 345 (n-gram) |
| Qwen2.5-1.5B Q8_0 | 156 | 153 | 184 (+ Qwen2.5-0.5B) | 107 (+ Qwen2.5-0.5B) |
| Llama-3.2-1B Q8_0 | 210 | 197 | 237 (lookup) | 203 (n-gram) |
| Llama-3.2-3B Q4_K_M | 132 | 134 | 137 (+ Llama-3.2-1B, tiles) | 99 (+ Llama-3.2-1B) |
| Qwen3-8B Q4_K_M | 63 | 62 | 99-102 (+ Qwen3-0.6B, tiles) | 56 (+ Qwen3-0.6B) |

Prompt reads are within 10% of llama.cpp's on all five. Qwen3-8B with its draft model at a 4K context needs about 7 GiB
of the card free: with a browser and other programs holding over a gigabyte of VRAM it does not start. With a draft model the tile format
is on, whose sums run in another order than MMVQ's: drafted answers equal the tile path's plain answers, and a few
greedy answers differ from plain decoding on MMVQ.

## Limits

- Measured on one machine: Windows 11, an RTX 5070 Laptop GPU (sm_120, 8 GB) and 32 GB of single-channel DDR5. Like
  Basalt, graphite needs an NVIDIA Blackwell GPU; the Linux build follows Basalt's but is not tested here.
- graphite is based on Basalt 0.7.0; Basalt's later releases are not merged yet.
- The 1M configuration and the dense far tier keep one conversation at a time. On small dense models (1-3B) the far
  tier's compressed pages lose facts the full cache keeps; Qwen3-8B and Qwen4 keep them.
- The dense decoder family keeps an fp16 K/V cache; the tile format runs with one session.
- The KVTC calibrator (the codec file for `--kv-archive-codec`) is not in this release: without it the archive keeps
  Q4_0 pages, about 4.5 times the disk.
- Basalt's own models (DeepSeek, GLM, Gemma and the others) run as in Basalt 0.7.0, through its Python front (`--python`).

## Build and run (Windows)

Visual Studio 2022 Build Tools, CUDA 13, CMake and Ninja; from an x64 VS prompt:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS="qwen4exp;llama;qwen2;qwen3"
cmake --build build -j
bin\basalt.exe serve --config config.json
```

A config for Qwen4-35B-A3B with a 1M context (paths are examples):

```json
{
  "version": 2,
  "models": [{
    "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4-35b-a3b", "gpu": "0",
    "max-context": 1048576, "max-running": 1, "kv": "q4_0",
    "kv-window": 65536, "kv-archive-dir": "kv-archive"
  }],
  "engine": { "vram-reserve-mib": 256, "resident-budget-gib": 11, "draft-vocab": "cyrillic" },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

Without `kv-archive-codec` the archive keeps the K/V as it is (about 4.5 times the disk of the 1-bit KVTC records)
and conversations are not kept as parts. The KVTC codec file (`--kv-archive-codec`) is a calibration of the model's K/V;
graphite's own C++ calibrator is not in this release yet.

## License

graphite is licensed under the [Apache License 2.0](LICENSE). Basalt, which it is a fork of, is MIT-licensed, © 2026 Jesús
Gulfo: its license is kept in [LICENSE-BASALT](LICENSE-BASALT) and stays with every file graphite takes from Basalt, and
[NOTICE](NOTICE) says what graphite takes. Third-party code keeps its own terms ([THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)).
