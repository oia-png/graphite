# K/V archive, magnifier and conversation memory: design

Status: design of the end state, partly done. The parts folder (`PartStore`) and the page bookkeeping (`BlockRing`) are
engine components under `src/core/kv_archive/`; the rest lives in the Qwen4 model (`src/models/qwen4exp/decode/kv_archive.*`,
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

## The dense family: the far tier (Kitty pages)

Done for the decoder family (llama, qwen2, qwen3 GGUFs) with the pooled fp16 cache at head widths 64 and 128
(`src/dense/far_tier.*`, flags `--kv-window`, `--kv-magnifier-cells`, `--kv-archive-dir`).

- The newest `--kv-window` cells and `--kv-magnifier-cells` under them stay exact in the pooled range. Every older page
  of 128 positions is coded as Kitty blocks (keys per channel at 2 bits with the loudest quarter of the channels at 4,
  values per row at 2 bits: 22.5 KiB a position against 144 for Qwen3-8B) into a pool beside the KV pool, and its
  exact cells go to an archive file (`graphite-far-*.bin`, removed when the session ends). The front of the pooled
  range is then given back to the KV pool (`PooledKv::release_front`, one VMM extent a step).
- Attention reads the pages straight from the coded blocks with tensor cores (`kitty_attn_partials`): the decode
  window kernel merges them as one more split, the prompt kernel starts its online softmax from them (parts of 512
  rows). A residency map (`KvFar::res`, a byte a page) makes both kernels skip the archived cells.
- Rewinds: a write below what was coded brings the pages back from the archive (`FarTier::rewind`); a new conversation
  drops every cell (`PooledKv::drop_cells`) and the next chunk backs what it writes. A trim into a released front keeps
  no cell (`PooledKv::trim`), and the pool is credited with the mapped bytes only.
- A conversation whose front is coded is not captured by the conversation cache (it is read again when it comes back);
  a cached conversation longer than the exact cells is read again rather than restored.
- One conversation at a time (`--max-running` 1); the batched windows read no pages.

Measured on the RTX 5070 Laptop (8 GB), window 2048 + 1024 under it:

| Model | Prompt | Full cache | Far tier |
| --- | --- | --- | --- |
| Qwen3-8B Q4_K_M | 28k tokens | does not fit (about 11k at most) | 3 of 3 codes found; 1377 tok/s read, 49 tok/s decode, 53 with nothing coded |
| Qwen3-8B + GRU drafter | 21k | does not fit | 3 of 3; 81-86 tok/s on a long answer (52 without drafts) |
| Qwen3-8B | 8.4k | 3 of 3, follow-ups right | 3 of 3; one follow-up of two wrong |
| Llama-3.2-1B Q8_0 | 25k | 3 of 3 | 1 of 3 (window 8192: 3 of 3, a follow-up wrong) |

The loss is the codec's, not the kernels' (they match the codec's own decoding, `kitty_attn_parity`; the part size
of the prompt path changes nothing): small models need the magnifier proper.

Open:

1. The magnifier proper: per chunk and every few windows, score the coded pages against the queries (the attention mass
   the Kitty kernel already computes per page) and bring the hottest pages back exact from the archive into magnifier
   slots, so a question about one fact reads that fact's page exactly.
2. KL and top-1 agreement against the full cache on long prompts (teacher-forced), per model, in `docs/precision/`.
3. The conversation cache through the archive: capture the coded front from the archive file rather than refusing.
4. The quantized caches (q8, k8v5) and width 256.
