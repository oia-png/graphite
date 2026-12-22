# How the engine uses the GPU and memory (historical map, 2026-12-11)

**History, not the current state.** This is how the fork stood before its native front and before MMVQ in the dense stack.
Since then `basalt serve` runs the server in C++ with no Python ([native-front.md](native-front.md)), and the dense stack
reads windows of up to 8 rows with MMVQ or the tile kernels ([tile-format.md](tile-format.md)). The passages this changed
are marked below; the rest was not re-checked against the present code.

Written before finishing the fork for an 8 GB laptop card (RTX 5070 Laptop: sm_120, about
384 GB/s, 36 SMs class) with 32 GB of single-channel DDR5. Line numbers drift; the file names hold.

## Processes

(Now only `basalt serve --python`: the native front does all of this in C++.)

- `basalt serve` starts `python -m serve.server` (src/program/cli/serve.cpp), which starts the engine as a child
  (`basalt --serve`) and talks to it in text lines over stdin/stdout (serve/engine/process.py header, dispatch in
  src/program/serve/commands.cpp). The engine receives token ids or raw text (GENT, tokenized in C++) and answers with
  token ids only (`T <id>`). It owns the GPU; the server holds no CUDA context.
- In C++ already: the BPE tokenizer (src/program/tokenizer, SentencePiece mode too), GBNF grammars and JSON-schema
  conversion (src/program/grammar), the sampler on the GPU (src/kernels/cuda/sampler.cu), GGUF reading, stb_image.
- In Python only: HTTP and the OpenAI/Anthropic APIs, chat templates (jinja2 or per-model encoders), detokenizing,
  stop strings, parsing reasoning and tool calls, thinking budgets and re-feeds, slot scheduling, routing between
  models, GGUF companion packs (tools/convert/convert.py --companion), stats. The goal is a runtime without Python.

## Memory

- Weights of the dense stack: one cudaMalloc per model (decoder adapter: every on-card tensor in one block, each
  matrix followed by the zeroed bytes MMQ reads past a row). The token embedding of the decoder models is BF16 in
  mapped page-locked host memory, read over PCIe at the start of each window.
- KV: each session reserves a virtual range for the whole context (core ElasticArray, VMM) and maps 2 MiB granules on
  demand from a shared byte budget (KvPool); every granule costs a map, a memset and a stream sync. Without VMM it is
  one cudaMalloc of the whole range.
- Free VRAM on Windows is NVML's card-wide figure (gpu_mem_info.hpp), read at start. Another program taking VRAM later
  makes WDDM fall back to system memory silently.
- Page-locked RAM on Windows is capped by the DXGI non-local budget (about half of RAM, platform/memory.cpp pin_budget);
  what does not fit stays pageable. The checkpoint pool (up to 4 GiB by default) is pinned before the expert tiers are
  sized.
- Two expert systems: qwen4exp uses ExpertCache + FileExpertSource (VRAM slots, a pinned RAM complement, the mmap as
  the SSD tier, a CPU pool fed through a mapped ring and a doorbell); deepseek41, ernie55, gemma4, glm5next and hy4flash
  use core::ExpertTier (VRAM LRU, peer card, pinned RAM, file, CPU pool, PCIe fetch and promotion). A fix in one does
  not reach the other.
- Captured graphs and kernel arguments hold fixed addresses: buffers exist before capture and never move; growth only
  through VMM ranges. Never device-synchronize, cudaMalloc/cudaFree or let a module load lazily while a kernel may spin
  on a host-written word (doorbells): it can hang.

## The dense stack (src/dense), decode of one token

- Host: kv_back (maybe a VMM map), 4 small pageable H2D copies, one graph launch per window size T (graphs keyed by T,
  positions read from the device), then the sampler outside the graph, a D2H of the picks and one stream sync.
- In the graph, per layer of a GGUF model: norm, quantize, q/k/v as three MMQ products (each MMQ with an 8-row tile
  plus a stream-k fixup kernel on a small card), bias kernels (Qwen2), q/k prepare with rope writing the fp16 cell,
  decode attention plus merge, quantize, o product, residual add, then the FFN the same way: about 26-29 kernels a
  layer, about 700 for Qwen2.5-0.5B. MMQ, quantize and the norms launch without PDL.
- The engine has MMVQ (native_mmvq: llama.cpp's matrix-vector kernels, 1-8 columns, PDL, an exact mode where every
  column equals a one-column call) but the dense stack never called it then (it does now: `src/dense/forward_ops.hpp`). Small models are launch-bound: Qwen2.5-0.5B
  uses 46% of the bandwidth (334 tok/s), llama.cpp 56% (408 tok/s).
- WindowScratch is sized for 128 rows whatever the sessions; the attention part was sized for 256-wide heads.
- Prompt chunks: 4096 rows (halving to 512 when short of memory) on their own stream, MMQ with tiles by T, fp32
  scratch; the last token of a prompt runs as a decode window.
- Drafts: verification samples every row on the device; for attention-only models a rewind is free. A draft model is
  a second dense Model with one slot (two host syncs a draft token); the Markov table walks on the host.

## Kernels and formats

- Products: MMQ (int8 MMA, 20 GGUF types; no Q4_0/Q4_1 instance), MMVQ (dp4a), window GEMM (F8 / NVFP4 / Q8 planes
  decoded to bf16, sm_120a), FP8 and FP4 tensor-core prompt GEMMs (pack formats only), grouped expert kernels for MoE
  (fast paths for a few shapes, generic fallbacks), CPU AVX2/AVX-512 experts.
- F16/BF16 weight matrices are refused by the dense stack. MXFP4 runs through int8 paths only.
- Attention gqa_attn: head widths 64/128/256 on the fp16 cache; int8 / NVFP4 / K8V5 caches only at 256. No sliding
  window in the shared decode/prompt attention (the window code exists but is not wired), no sinks, no softcap.
- Built for one architecture (sm_120 / 120a), CUDA 13+. Tile tables were tuned on an RTX 5090.

## What blocks the next models

- Mistral (head 128): no new kernel; a SentencePiece decoder tokenizer path, and quantized KV at width 128 for memory.
- Gemma 3: windows, sandwich norms, GELU, query scale; the gemma4 kernels cover most of it but take only pack formats.
- GPT-OSS-20B: width 2880 (several % 128 / % 256 rules), attention sinks, 128-token windows at head 64, per-expert
  biases, its SwiGLU (alpha 1.702, up + 1), MXFP4 experts (supported through int8).
- Qwen3-30B-A3B: passes the shared checks (hidden 2048, 128 experts top-8, expert width 768); build it on the dense
  stack plus core::ExpertTier following glm5next. Decode will be RAM-bound like Qwen4.
- Mixtral: 8 experts (the shared router wants multiples of 32), expert width 14336 (CPU path caps at 2304).

## Order of work

1. Dense decode: MMVQ for windows of 1-8 rows (exact mode), fused norm/SwiGLU quantize, scratch sized by real rows
   and head width. Then the llama.cpp comparison on five models again.
2. Shared attention: sliding windows with ring cells, sinks; quantized KV at widths 64/128; Q4_0/Q4_1 and F16/BF16
   products.
3. Models: Mistral, Gemma 3, Qwen3-30B-A3B (family B on ExpertTier), GPT-OSS-20B.
4. Drafting in C++/CUDA: a GRU drafter on the model's state (offline it kept 0.52 drafts a step against the Markov
   table's 0.20 on Qwen3-8B).
5. A runtime without Python: companion packs in C++, then a C++ front (HTTP, JSON, engine client, chat templates).
