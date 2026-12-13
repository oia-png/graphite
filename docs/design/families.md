# Architecture families: design

Status: plan. Today every supported model is one release with its own converter rules, adapter and fingerprint
(`src/models/registry_table.cpp`). This page says how the engine runs the common open-weight decoders from their GGUF
files instead, one family at a time.

## What exists to build on

- **The pack is a wrapped GGUF.** A `.basalt` file holds the GGUF's metadata (`meta.gguf_kv`), its tensor table and bytes
  (the `gguf` section, exposed to adapters as a virtual GGUF by `ModelFile::register_gguf_view`) and the tokenizer files.
  `tools/convert/convert.py --gguf` writes it; the per-architecture rules are `tools/convert/arch/*.py` (an `Arch` entry:
  float forms, own sections, license, name). The tokenizer, the dense pool and the container are shared.
- **The adapter is found by `general.architecture`** (`model::find_adapter`). An adapter validates the GGUF, describes the
  model and loads it.
- **The dense stack** (`src/dense`, `include/basalt/dense/model.hpp`) runs a decoder from a `Geometry` and `Weights`:
  attention (GQA, head width 128 or 256, `attn_qk_prepare` with optional q/k norms and a `gated` flag) and gated
  delta-net mixers, a SwiGLU FFN or routed experts with a shared expert, a head, the drafters, the prompt and layer splits,
  the KV pool and K/V streaming. Its products take F8, NVFP4 planes and Q8 planes on the window GEMM and every other ggml
  type through MMQ (llama.cpp's kernels, k-quants included). Today only the Qwen3.5 family uses it (`src/models/qwen35`):
  gated attention, norms with the `1 + w` offset folded, mixed GDN and attention layers.
- **Tokenizers**: byte-level BPE (GPT-2 style: Llama 3, Qwen, Mistral Nemo) and SentencePiece with byte fallback
  (`src/program/tokenizer/bpe.cpp`).

## Family A: the Llama-like dense decoder

GGUF architectures `llama` (Llama 2/3, Mistral 7B, most fine-tunes), `qwen2` (Qwen2/2.5), `qwen3` (Qwen3 dense), later
`mistral3`/`gemma` variants. One adapter, `decoder`, registered under each of these names.

| Feature | Llama | Qwen2 | Qwen3 | How |
| --- | --- | --- | --- | --- |
| Attention | GQA, ungated | GQA, ungated | GQA, ungated | `gated = false` per model |
| q/k RMS norm | no | no | yes | a null `q_norm`/`k_norm` leaves the head unnormed (`attn_qk_prepare`) |
| q/k/v bias | no | yes | no | a bias add after the q, k, v products (new) |
| RoPE pairs | interleaved (GGUF `NORM`) | split halves (`NEOX`) | `NEOX` | Llama: the q and k rows permuted at load so that the NEOX kernels apply (a row permutation works for every quant type) |
| Norm weight | `w` | `w` | `w` | stored as is (the Qwen3.5 packs fold `1 + w`; these have no offset) |
| FFN | SwiGLU | SwiGLU | SwiGLU | the dense stack's |
| Embedding | any type | any | any | dequantized to BF16 once at load (the stack reads BF16 rows) |
| Head | own or tied | tied (small) | tied (small) | `output.weight`, else `token_embd.weight` in its own type |
| RoPE frequencies | Llama 3: `rope_freqs` divide each pair | - | - | `RopeSpec::freq_factors` |
| Sliding window | Mistral 7B v0.1 only | no | no | refused at first |
| Head width | 128 (64 below 3B) | 128 (64 at 0.5B) | 128 | 128 on the fp16 cache (the prompt kernel is a template of the width; decode was); int8 and K8V5 caches stay 256; 64 refused |

What the adapter reads from `gguf_kv`: `block_count`, `embedding_length`, `feed_forward_length`, `attention.head_count`,
`attention.head_count_kv`, `attention.key_length` (head width), `rope.freq_base`, `rope.dimension_count`,
`attention.layer_norm_rms_epsilon`, `context_length`, and `rope.scaling.*` into the existing `RopeScaling`.

## Family B: top-k MoE

`qwen3moe`, `mixtral` (and `llama` with `expert_count`): routed experts without a shared one, softmax or sigmoid routing,
top-k renormalised or not. The dense stack's MoE path takes a shared expert and NVFP4 expert blobs; this family needs the
routed-only case and experts in the GGUF's own types (MMQ), the expert cache and RAM tier as Qwen4 has them later.

## Family C: MLA (DeepSeek-V2/V3 style)

The compressed latent K/V and its attention; after A and B.

## Testing

- Small models of each variant with the head width of the common 7-8B models (128; the attention kernels take 128 or
  256, and the smallest Llama and Qwen2.5 have 64): Qwen3-0.6B Q8_0 (q/k norm, tied head), Qwen2.5-1.5B-Instruct Q8_0
  (q/k/v bias), Llama-3.2-3B-Instruct Q4_K_M (interleaved RoPE pairs permuted at load, k-quants through MMQ).
- A reference forward pass in numpy from the same GGUF (`tools/family_reference.py`): the logits of a fixed prompt, compared
  with the engine's (top-1 equal on every position, small relative error); the reference itself is checked by greedy text.
- Then speed and memory on a 7-8B model at Q4_K_M, the size people run on 8 GB cards.

## Status (2026-12-10)

Family A runs: the converter rules (`tools/convert/arch/decoder.py`), the qwen2 pre-tokenizer (`pretok_qwen2`, the qwen35
rules with a mark as punctuation; Llama 3 uses `pretok_glm4`, the same regex), the `decoder` adapter
(`src/models/decoder/adapter.cpp`: one card, one slot, fp16 cache, no drafter), the dense stack's `attn_gated` flag,
q/k/v biases, optional q/k norms, rope frequency factors and width-128 attention, and the server's `decoder` dialect
(the model's template with its BOS text and the date, its end-of-turn stops; tool calls not parsed yet).

Checked on an RTX 5070 Laptop (8 GB): `gqa_attn128_parity` (rope 5e-7, prompt attention 8e-4, decode 1e-4 against
double); the engine's top-5 next-token log-probabilities against `tools/family_reference.py` on the same token ids
(experiments: family_parity.mjs, family_follow.mjs), and speed with a 3,800-token prompt and a 400-token answer:

| Model | Top-5 vs reference | Greedy answer followed | Prompt | Decode |
| --- | --- | --- | --- | --- |
| Qwen3-0.6B Q8_0 | same order, gap <= 0.10 | - | 24,400 tok/s | 295 tok/s |
| Qwen2.5-1.5B-Instruct Q8_0 | same order, gap <= 0.36 (tail at -7) | 39 of 40 tokens | 13,400 tok/s | 161 tok/s |
| Llama-3.2-3B-Instruct Q4_K_M | same order, gap <= 0.04 | - | 6,800 tok/s | 122 tok/s |

The existing `gqa_attn_parity` fails its frozen decode hashes on this card before and after these changes alike (the
same four hashes): the kernel splits its work by the card's SMs, so its bits are the card's.

### Drafts and batches (2026-12-10)

- **Prompt lookup.** A decoder model has no drafter of its own; its windows hold the server's suffix-drafter proposals
  (`dense::Options::lookup`, `--suffix-draft`, on by default: windows of up to 8 rows, 1 row when nothing matches).
  Qwen2.5-1.5B, greedy: copying a paragraph 514 tok/s (162 without), renaming a variable in code 488 (162), a free story
  168 (162); the three answers are the same with and without, to the character.
- **Batches.** The batch kernels take 128-wide and ungated heads (`attn_qk_prepare_segs_dev` and
  `gqa_decode_attn_segs_dev` take the width and the gate), so a decoder model runs up to 16 slots from the KV pool.
  Qwen2.5-1.5B, eight 200-token stories: 149 tok/s one by one, 881 tok/s all at once (5.9x); each answer the same.
- **A draft model** (`--draft-model PACK`): a smaller model of the same vocabulary drafts with its greedy picks. Each
  session holds a session of it (`dense::Options::draft_model`, its own cells, no pool), fed the tokens the target
  accepted before it drafts; a draft's chance is its probability under the draft model. One slot while drafting. An
  attention-only session may go back to any earlier position (`settle`), which the draft session needs after rejected
  drafts. Checked with Qwen3-0.6B drafting for itself: 92-100% of the drafts kept, the answers the same as without.
  The chain ends at a draft the draft model gives less than 0.4 (`kDraftStop`), and a session whose drafts cost
  another model's passes (`ModelSession::drafts_cost_passes`) takes a prompt-lookup match of 8 tokens instead of
  drafting (the solo and the slot loops).
- **Memory on a small card.** The prompt chunk shrinks until the KV pool keeps one conversation of the whole context
  (`Model::chunk_keep`), and one slot keeps 256 MiB for its graphs instead of the batch windows' 1 GiB.

Qwen3-8B Q4_K_M with Qwen3-0.6B Q8_0 drafting, context 4096, an RTX 5070 Laptop (8 GB), greedy; every answer the same
as without drafts, to the character:

| Task | No drafts | Prompt lookup | Draft model + lookup |
| --- | --- | --- | --- |
| Copy a paragraph | 61 tok/s | 352 | 314-335 |
| Rename a variable in code | 62 | 220 | 235-244 |
| A free story (300 tokens) | 61 | 61 | 77-78 |

Llama-3.2-3B with prompt lookup: copy 717 tok/s, code 408, story 125 (107, 122, 124 without).

### A Markov table of the model's own text (2026-12-10)

A drafter that needs no training and no device memory, for a model without a drafter of its own
(`spec::MarkovTable`, `--draft-table FILE`): the model writes text on many topics (task templates x topics, sampled),
`markov_build` (src/spec/markov_build.cpp) counts it into a table of the most frequent next token after every context of 1..4 tokens, and a
draft is a walk of the table from the conversation's last tokens (the longest context it holds decides each step; the
walk ends after a step whose share is below 0.4, the share being the draft's chance for the draft policy). The server's
prompt lookup still takes long matches.

Reading the weights alone does not give such a chain: with every layer left out (the output head times the
embedding) the next token is the token itself, or a spelling of it (Qwen2.5-1.5B ties the two matrices), right 0% of the
time; the layers hold what follows what.

Qwen2.5-1.5B, a table from 183k tokens of its own text (8.6 MiB), 40 held-out prompts on topics the table never saw,
greedy, 300 tokens each:

| Drafts | Decode | Drafts kept |
| --- | --- | --- |
| none | 146 tok/s | - |
| prompt lookup | 170 tok/s | 473 of 1865 |
| Markov table + prompt lookup | 202 tok/s | 1937 of 10334 |

Qwen3-8B Q4_K_M, a table from 244k tokens of its own text (11.6 MiB), the same 40 held-out prompts, context 4096:

| Drafts | Decode | Drafts kept |
| --- | --- | --- |
| none | 57.9 tok/s | - |
| prompt lookup | 59.5 tok/s | 320 of 1616 |
| Markov table + prompt lookup, windows of up to 8 rows | 72.3 tok/s | 2186 of 13164 |
| the same, windows of 3 rows (2 drafts, `--spec 3`) | 72.7 tok/s | 2101 of 11264 |

Two drafts a window are as fast as up to seven: the windows the policy picks are mostly short, and on this card a window
of 3 rows costs about what one of 8 does. A chain whose step is a pair of tokens keeps about as many drafts offline as
the walk (0.37 against 0.38 per window).

Every answer is the same as without drafts. Offline, the drafts kept per window grew from 0.27 to 0.44 as the text grew
from 28k to 183k tokens; replacing a context token the table never saw by its nearest token by input embedding did not
help (0.41).

### A GGUF as the model, and tool calls (2026-12-10)

- **No conversion.** A config's model (or `--draft-model`) may be the GGUF itself. The server makes its companion pack
  once (`tools/convert/convert.py --companion`: the tokenizer files, the chat template and the metadata, about 18 MiB, in
  ~/.cache/basalt/gguf, named by the GGUF's path, size and time) and gives the engine that; `ModelFile::tensor_source`
  reads meta.gguf_source and the adapter reads the weights from the GGUF itself, so nothing is copied. A GGUF that
  changed since its companion was made is refused. The decoder family only (its tensors are served as they are).
- **Tool calls.** The server's decoder dialect parses Hermes blocks (Qwen2.5, Qwen3: `<tool_call>{"name", "arguments"}
  </tool_call>`, several a reply) and Llama 3's reply-as-object (`{"name", "parameters"}`); the engine's grammar holds
  a call to the tool's schema once it opens (`ToolForm::name_in_args_only`: the name only inside the object).

Checked: Qwen2.5-1.5B and Llama-3.2-3B from their GGUF match the reference as their packs did; Qwen2.5-1.5B and
Qwen3-8B call a weather tool and answer from its result; Llama-3.2-3B calls it but calls it again after the result (its
template asks for a call whenever tools are given). Qwen3-8B from its GGUF with Qwen3-0.6B's GGUF drafting gives the
same answers and speed as the packs (copy 349 tok/s, code 226, story 76).

## Order of work

1. The converter's `Arch` entry for these architectures: tensors stored as they are, the tokenizer from the GGUF, the
   chat template kept.
2. The `decoder` adapter on the dense stack: geometry and weights from the GGUF, ungated attention, no GDN layers.
3. The dense stack: q/k/v bias; the Llama row permutation at load; BF16 embedding from any type.
4. The numpy reference and the parity test on the three small models.
5. Family B, then C.
