# K/V archive, magnifier and conversation memory: design

Status: design of the end state, partly done; superseded by [kv-tiers.md](kv-tiers.md) (one implementation in core and
the shared kernels for every model). The parts folder (`PartStore`) and the page bookkeeping (`BlockRing`) are engine
components under `src/core/kv_archive/`; the rest lives in the Qwen4 model (`src/models/qwen4exp/decode/kv_archive.*`,
`kvtc_codec.*`, `magnifier.*`). This page says what it becomes so that every model family can use it.

## What it does

A long conversation does not fit the card. The archive keeps the newest **window** of K/V cells in VRAM and moves older
blocks to RAM and disk, coded smaller. Before each prompt chunk the **magnifier** scores the archived blocks against the
chunk's queries and brings the most wanted ones back into VRAM, so attention sees them again. When a conversation ends
it is kept on disk as a **part**; a later conversation searches the parts the same way (memory across conversations).

```
            VRAM                                RAM / disk
  +--------------------------+        +------------------------------+
  | window (newest cells)    |        | archived blocks, coded       |
  | magnifier pages ---------+<-------+ (records + pooled keys)      |
  +--------------------------+        | parts: earlier conversations |
                                      +------------------------------+
```

## Today

| Piece | Where | Model-specific? |
| --- | --- | --- |
| Which blocks hold a VRAM page, free pages, changed entries | `BlockRing` (`src/core/kv_archive/block_ring.*`, CPU test) | no |
| Writing the page table and the bias to the card | `kv_archive.cpp` (`upload`) | no |
| Writing and reading coded blocks | `kv_archive.cpp` (`archive_to`, `read_blocks`) | no (the codec is) |
| KVTC codec (PCA basis per layer, bit packing) | `kvtc_codec.*`, `kernels/kvtc.cu` | yes: calibrated per model, head shape fixed |
| Block scoring for the magnifier | `magnifier.cpp` (`probe`, heat) and `zone_probe` | yes: uses the QSA indexer of Qwen4 |
| Parts on disk (files, budget, formats) | `PartStore` (`src/core/kv_archive/part_store.*`, CPU test) | no |
| The parts searched, the memory zone | `kv_archive.cpp` (`search_parts`, `keep_part`, `zone_probe`) | yes: indexer keys |
| Conversation boundaries | a read from position 0: `serve/qfn_session.cpp`; shutdown: the server (`keep_conversations`) | no |
| Settings | flags `--kv-window`, `--kv-archive-dir`, `--kv-archive-codec`, `--kv-magnifier-cells` | no |

## End state

Engine code under `src/core/kv_archive/` (headers in `include/basalt/core/kv_archive/`), one object owned by the engine
per model instance (not a global), and a small interface each model family implements.

### Shared components

- **PartStore** - the parts folder. One exclusive lock file per folder (a second engine on the same folder refuses to
  start). Files written through the platform layer (`pwrite_all`, `sync_fd`, `rename_replace`); the meta is written last,
  through a temporary file and a rename, and holds the lengths and a hash of the other files. Records sit at offsets
  relative to the part's first block (format 2; format 1 parts, with the zero-filled lead, are still read). The budget
  counts every `part-*` file; leftovers without a meta are deleted; an unreadable part is skipped, never an error of a
  request. Files are opened when a part is read, not kept open.
- **BlockRing** - per attention layer: which blocks of the conversation are resident, the free VRAM pages, the window
  and the magnifier's share. Pure host logic, testable on the CPU.
- **Magnifier** - heat per archived block from the scores the model gives, decay between chunks, the hottest blocks
  chosen within the magnifier's pages. Host logic, testable on the CPU.
- **Conversation boundaries** - decided once in the shared serving loop (`src/program/serve`), not inside a model: a new
  conversation keeps the old one as a part (best effort, at idle or shutdown too, not only at the next request).

### What a model family provides (`ArchiveModel`)

| Hook | Qwen4 (QSA + indexer) | Standard attention (GQA) | MLA (DeepSeek family) |
| --- | --- | --- | --- |
| Block codec | KVTC, calibrated | lossless copy of the cells first (fp16/q8), KVTC after a calibration | the compressed latent row is already small: copy |
| Block scores for a query | indexer keys, pooled per block | a per-block key summary (min/max per channel, as in Quest) | the latent keys, pooled per block |
| Reading K/V through a page table | the QSA kernels do | a paged variant of the attention kernel | a paged variant of the latent attention |
| Positions of stored keys | RoPE removed on store, applied on load (one exact angle function) | the same | the rope part of the key, the same |

### Settings (flags only, no environment variables)

`--kv-window N` (cells in VRAM), `--kv-archive-dir DIR`, `--kv-archive-codec FILE` (or `none`: lossless copy),
`--kv-magnifier-cells N`, `--kv-parts on|off`, `--kv-parts-gib N` (disk budget). Without `--kv-archive-dir` parts are off.

## Known problems to fix on the way (from the reviews of 2026-12-09)

- Fewer visible cells than the selection's width: a window smaller than one selection plus a block is refused at start
  (done). Still open: a prompt chunk longer than the ring's margin (16384 cells) archives window blocks below the chunk
  and may give their pages up, so its first queries can see fewer cells than a selection; non-resident blocks should
  point at an empty page rather than at another block's page.
- RoPE: the stored keys are un-rotated with the rope table's own angles (the configured base, float64, the table's
  order) and the codec refuses RoPE scaling (done). Still open: the decode path computes angles with fast math, the
  prompt path exactly; one exact angle function for every path.
- A deep rewind restores window blocks from the coded records; they are not coded a second time: the archive keeps
  the boundary of valid records (`disk_hi`) apart from the boundary of evictable blocks (`arch_hi`) (done).
- `max_context` is lowered after loading for the memory zone, which moves the vision position table: the zone must be
  part of the context plan from the start.
- KVTC is lossy: its precision page (`docs/precision/`) and a parity test of every kernel.

## Order of work

1. PartStore and BlockRing as engine components with CPU tests; Qwen4 switched to them, behaviour unchanged (done).
2. Magnifier settings from flags (`BASALT_LUPA_SIM` removed), the experiment code gone (done).
3. Conversation boundaries in the shared serving loop. Done for shutdown: the server calls
   `ModelSession::keep_conversation()` for every slot when it ends (QUIT, the input pipe closed), so the last
   conversation becomes a part; a new conversation still ends the one before inside the model (a read from position 0).
   Open: keeping at idle. Keeping moves the live records file into the part, so a conversation that goes on after an
   idle keep would have to read its archived blocks from the part (or the part be replaced when it is kept again).
4. A second family: standard-attention MoE (Qwen3.6-35B-A3B) with the lossless codec and key summaries.
5. Dense standard attention, then MLA.

## The dense family: the far tier (Kitty pages) and the magnifier

Done for the decoder family (llama, qwen2, qwen3 GGUFs) with the pooled fp16 cache at head widths 64 and 128
(`src/dense/far_tier.*`, flags `--kv-window`, `--kv-magnifier-cells`, `--kv-archive-dir`).

- The newest `--kv-window` cells stay exact in the pooled range. Every older page of 128 positions is coded on the
  card (`kitty_encode_page`, byte for byte the CPU codec's blocks: `kitty_encode_parity`) as Kitty blocks (keys per channel at 2 bits with the loudest quarter of the channels at 4, values per row at 2 bits: 22.5 KiB
  a position against 144 for Qwen3-8B) into a pool beside the KV pool, and its exact cells go to an archive file
  (`graphite-far-*.bin`, removed when the session ends), written by a thread of its own from pinned buffers. The front of the pooled range is then given back to the KV
  pool (`PooledKv::release_front`, one VMM extent a step); the pages between the true front and the window stay exact.
- Attention reads the pages straight from the coded blocks with tensor cores (`kitty_attn_partials`): the decode
  window kernel merges them as one more split, the prompt kernel starts its online softmax from them (parts of 512
  rows). A residency map (`KvFar::res`, a byte a page) makes both kernels skip the archived cells.
- **The magnifier** (`--kv-magnifier-cells`): a probe (`kitty_attn_probe`: each coded page its own split, only its
  largest logit and sum written) scores every coded page by its share of each row's and head's attention to the pages,
  summed over the layers; the last 16 rows of every prompt chunk and every 32nd decode window (run outside its graph)
  probe. Scores decay by half from probe to probe into a heat; the hottest units come back exact from the archive to
  their own addresses, as islands of the pooled range below its front (`ElasticArray::map_island`), and leave the
  Kitty list; a held unit keeps its place against a new one within 25%. A unit is the fewest pages that are whole VMM
  granules (1 page for Qwen3-8B and Llama-3.2-1B, 4 for Qwen2.5-1.5B); beyond 8 pages the magnifier keeps the newest
  coded pages exact instead. The probe scores the held pages too (its own list), so they do not flicker.
- Rewinds: a write below the window brings its pages back from the archive (`FarTier::rewind`, the window exact again,
  the magnifier chosen again from the heat); a new prompt goes on from where it parts from the held conversation when
  that brings back no more than twice the positions it saves (`FarTier::rewind_cost`, `ModelSession::rewinds_to`); a new conversation drops every cell (`PooledKv::drop_cells`) and the next
  chunk backs what it writes. A trim into a released front keeps no cell nor island (`PooledKv::trim`), and the pool is
  credited with the mapped bytes only.
- A conversation whose front is coded is not captured by the conversation cache (it is read again when it comes back);
  a cached conversation longer than the exact cells is read again rather than restored. A regenerated answer may differ
  from the first: the re-read tail of the prompt probes again.
- One conversation at a time (`--max-running` 1); the batched windows read no pages.

Measured on the RTX 5070 Laptop (8 GB). Needles: three codes at 10%, 45% and 80% of a haystack, then follow-up turns.

| Model | Prompt | Full cache | Window 2048, newest 1024 exact | Window 2048 + magnifier 1024 |
| --- | --- | --- | --- | --- |
| Qwen3-8B Q4_K_M | 8.4k | 3/3, follow-ups 2 of 2 | 3/3, follow-ups 1 of 2; long answer equal to the full cache's for 8 chars | 3/3, 2 of 2; equal for 357 chars (95 of 192 words in place) |
| Qwen3-8B | 28k | does not fit (about 11k at most) | 3/3; 1377 tok/s read, 49 tok/s decode | - |
| Qwen3-8B + GRU drafter | 21k | does not fit | 3/3, 1 of 2; 81-86 tok/s long answer | 3/3, 1 of 2; 80 tok/s; read 3% slower |
| Llama-3.2-1B Q8_0 | 25k | 3/3, follow-ups as below | 1/3 (window 4096: 1/3) | 2/3; **window 4096 + magnifier 1024: 3/3, every answer as the full cache's** |

Small models want a window of 4096. The kernels match the codec's own decoding (`kitty_attn_parity`, the probe to
1e-5 of a CPU reference); the loss is the codec's, and the magnifier takes back what matters.

Prompt read with the far tier (pages coded on the card since 2026-12-13; on the CPU before, about 6.5 ms a page),
~25k tokens, window 4096 + magnifier 1024:

| Model | Full cache | Far tier, CPU coding | Far tier, card coding |
| --- | --- | --- | --- |
| Llama-3.2-1B | 2.13 s | 3.33 s | 2.71 s |
| Qwen2.5-0.5B | 1.55 s | 2.54 s | 2.10 s |
| Qwen2.5-1.5B | 3.44 s | 4.95 s | 4.35 s |
| Llama-3.2-3B | 6.39 s | 9.70 s | 8.20 s |
| Qwen3-8B (window 2048 + magnifier 1024) | does not fit | 20.4 s | 16.7 s |

Is the magnifier real? Passages of 50 random words at 5%, 40% and 75% of a long haystack, each asked back word for
word (only attention can copy them; experiments: magnifier_check.mjs). With every far page magnified Llama-3.2-3B at
~24k tokens copies as the whole cache does, and the pages the magnifier holds for a passage include the passage's page:
the probe finds it and the restore is exact. With 8 or 32 pages magnified among ~150 coded ones it copied 1 and 0 of 6
first passages (whole cache 3 of 6, Kitty pages alone 0): on a small model the 2.5-bit pages beside the exact ones
still lead the attention astray. Qwen3-8B copies 5 of 6 passages at ~26k tokens with 92% of them in Kitty pages, with
or without the magnifier.

Open:

1. KL and top-1 agreement against the full cache on long prompts (teacher-forced), per model, in `docs/precision/`.
2. Coding the pages on the card (the CPU codec is the prompt's bottleneck on small models).
3. The conversation cache through the archive: capture the coded front from the archive file rather than refusing.
4. The quantized caches (q8, k8v5) and width 256.
