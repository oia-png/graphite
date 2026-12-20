# K/V tiers in the cache-reading kernels: design

Status: design, not implemented. It replaces graphite's two copies of one idea, the Qwen4 K/V archive
(`src/models/qwen4exp/decode/kv_archive.*`, `magnifier.*`, `kvtc_codec.*`, `kernels/kvtc.cu`, `kernels/archive_mask.cu`)
and the dense far tier (`src/dense/far_tier.*` with the Kitty pages), by one implementation in the engine core and the
shared kernels. Upstream Basalt keeps cache memory in core (`PooledKv`, `KvPool`, `ElasticArray`, `KvReservoir`,
`kv_floor`) and tells its kernels where a cell lives (`kv_cells.cuh`, `KvFar`, the QSA page table and its streaming
residency map, `kv_stream.hpp`); the tiers extend exactly that, so no model keeps a cache path of its own.

## What the tiers do

A long context does not fit the card. The newest **window** of cells stays exact in VRAM. Older blocks live in a
cheaper form: a compressed page on the card that attention reads in place (Kitty), an exact copy in page-locked host
memory (upstream's streaming), or a record in RAM/disk (exact page bytes, or a KVTC record). The **magnifier** scores
the blocks that are not exact and brings the wanted ones back exact. A finished conversation stays on disk as a
**part**; a later conversation searches the parts and loads the blocks it wants into a **memory zone** before its own
positions.

## Terms

- **block**: the unit of residency of a layer: the QSA page (4 cells = one indexer block) for Qwen4's QSA layers; 128
  positions (one Kitty page, a multiple of the decode chunk) for the shared GQA kernels. A model states its block in
  cells; everything below counts blocks.
- **form** of a block, per layer:
  - `exact`: its cells in a VRAM slot, in the layer's own cache format (fp16, int8, NVFP4, ...);
  - `packed`: a compressed page in the card's packed pool, read in place by the attention (Kitty: about 2.5 bits a
    value; fp16 GQA caches at head widths 64 and 128 first);
  - `host`: an exact copy in pinned device-mapped memory (upstream's KV streaming: a selection that names it copies it
    into a slot on the device, `kv_stream_resolve`);
  - `hidden`: on no tier a kernel can reach (archived in RAM/disk only); no query sees it until it is restored.
- **slot**: a VRAM place for one exact block. Two slot strategies stay, both behind the same table: ring slots with an
  indirection (QSA: the page table) and identity addressing (GQA: slot == block inside the pooled range, the block's
  memory mapped or unmapped with `ElasticArray` islands, so the GQA kernels keep their contiguous addressing as the
  fast path).

## The block table (what a kernel reads)

One `int32` per logical block and layer, in device memory at a fixed address (captured graphs read it), owned by
`core::kv_tiers`:

| Entry | Form | The kernel |
| --- | --- | --- |
| `>= 0` | exact, slot `e` | reads the cells at the slot (QSA: as its page table today; GQA identity: `e == block`, its own address) |
| `-1` | host | QSA: `kv_stream_resolve` copies it into a slot first (upstream, unchanged); GQA: reads the host copy (`KvFar`) |
| `-2` | claimed by a resolve in flight | upstream's value, unchanged |
| `-3` | hidden | selection and attention skip it: no score, no cell read, no softmax weight |
| `<= -16` | packed, page `-16 - e` of the packed pool | GQA: read as one more split of the attention (`kitty_attn_partials`) |

A device header `include/basalt/kernels/kv_blocks.cuh` beside `kv_cells.cuh` gives the lookups (`kv_block_form`,
`kv_block_slot`, `kv_block_packed`). A layer with no tiers has no table (null): every kernel keeps today's path and
bits, so models and runs without `--kv-window` are untouched.

## The kernels that change

- **QSA selection** (`qsa_select*`, the block scores `qsa_block_scores*`, the decode indexer in `qsa_dec_fused` and
  `record_qsa`): a hidden block scores `-inf`, read from the table beside the pooled key row each block already loads.
  This replaces the archive bias array and `archive_mask.cu`.
- **QSA attention** (`qsa_decode_attn*`, the `qsa_dec_attn` bodies, the prompt kernels including upstream's NVFP4 gated
  split-D union, `kv_gather*`): unchanged reads through the table as a page table; they never meet a hidden or packed
  block because the selection does not pick one (a debug build asserts it).
- **GQA decode** (`gqa_decode.cuh`, `gqa_decode_mma.cuh`, `gqa_window_attn`): the residency byte map `KvFar::res` and
  the separate Kitty list become the table: an exact block is read where `kv_cells` says, a hidden one is skipped, a
  packed one goes to the Kitty split pass (the list of packed pages is derived on the device from the table, so a
  captured window follows it as it changes). Streaming (`KvFar::at`) stays as upstream has it.
- **GQA prompt** (`gqa_prompt_f16.cuh`, `gqa_prompt_i8.cuh`): the same, the online softmax started from the packed
  pages' partials as the far tier does today.
- **Writers** (`kv_append*`, the dense cache writes): unchanged; only window blocks are written, and they are exact.
- **Codecs**, shared: Kitty encode and attention (`src/kernels/cuda/kitty_*.cu`, already shared) and KVTC
  (`kernels/kvtc.cu` moves from qwen4exp to `src/kernels/cuda/`), its page decoder and encoder chosen by the layer's
  cache format: NVFP4 first (below), fp16 for GQA.

## Where the rest lives

`src/core/kv_tiers/` (headers `include/basalt/core/kv_tiers/`), one object per model instance, not a global:

- `BlockRing` (exists, `core/kv_archive`): a layer's slots, the free ones, the window and the magnifier's share.
- `TierTable`: owns the block tables, writes entries (host) and uploads the changed ranges; their only writer.
- `ArchiveStore`: the RAM/disk tier. One records file per sequence (a block's record for every layer: the exact page
  bytes of each pool array, or one KVTC record), a pinned RAM cache of recent records, a writer thread behind the
  forward passes (the far tier's), reads checked by length.
- `PartStore` (exists): parts on disk, their budget, the codec identity (below).
- `Magnifier`: heat per non-exact block from scores, decay between probes, the hottest chosen within the magnifier's
  slots, a held block keeping its slot against a new one within 25%. Host code, CPU tests.
- `Mover`: carries out a choice: archive -> exact slot (page bytes, or the codec's decode), exact -> packed (encoded on
  the card), exact -> archive (copied out); on a stream of its own, ordered against the session's stream by events.
- `Zone`: the memory zone before a conversation (the position shift, which parts' blocks fill it).

Scores reach the magnifier from two sources, both kernels:

- the model's own block scores when it has them: Qwen4's indexer scores over the pooled FP16 keys, taken from the
  selection pass of the probe rows (no second scoring pass);
- a generic attention probe over packed pages (`kitty_attn_probe`) for GQA caches, from the last rows of each prompt
  chunk and every 32nd decode window.

When a probe runs (prompt chunk boundaries, every N decode windows) is decided by core through a session hook, not by
each model.

## What a model adapter still provides

Only what upstream keeps per model:

| Hook | Qwen4 (QSA) | Dense family (GQA) |
| --- | --- | --- |
| block geometry: cells per block, pool arrays and page bytes, cache format | 4 cells, K/V arrays, NVFP4 | 128 positions, the pooled range, fp16 |
| block scores for the magnifier | the indexer's (from its selection) | none: the generic probe |
| positional transform of stored keys (codec, zone) | RoPE removed and applied with the rope table's angles | the same function |
| conversation boundary | the server's (`keep_conversation`, a read from 0), unchanged | the same |

## NVFP4 pages (Qwen4; `--kv q4_0` is gone upstream)

NVFP4 K/V keeps q4_0's layout: a page is `[2 heads][4 cells][144 B]` = 1152 bytes per array (K, V), a cell-head row is
8 slots of 18 bytes; in each slot the two "scale" bytes are the E4M3 scales of values 0..15 and 16..31 and the 16 code
bytes E2M1 nibbles (value j the low nibble of byte j, j + 16 the high one); value = e2m1 x e4m3; K and V after the
256-point Hadamard. So:

- exact records (no codec file) copy page bytes: free of the format, as now;
- KVTC records hold PCA coefficients of the float K (RoPE removed) and V with the Hadamard undone: free of the format.
  The codec's encoder decodes NVFP4 (in fp32) before the transform; its decoder writes NVFP4 with upstream's group rules
  (`kv4_group_scale`, `kv4_group_code`, the lane layout of `kv_q4.cu`'s `fp4_group`). Its q4_0 encoder and decoder go.
- The existing calibration file loads unchanged (KVTCQW40 v1); its bit allocation was fitted on q4_0-noised values, so
  quality is measured again and a C++ calibrator over NVFP4-decoded pages follows. `--kv-archive-codec` needs
  `--kv nvfp4` on Qwen4.
- Codec identity: `Codec::id()` = FNV-1a 64 of the calibration file. A part gets a sidecar `part-<id>.codec`; the meta
  stays format 2 (the 0.7.0-based build reads such parts and leaves the sidecar). A part that names another codec is
  not searched; a part without a sidecar is adopted under the codec loaded at the first start that reads it.

## Flags (one set, every model that implements the hooks)

`--kv-window N`, `--kv-magnifier-cells N`, `--kv-archive-dir DIR`, `--kv-archive-codec FILE|none`,
`--kv-archive-memory on|off` (parts and the memory zone), `--kv-packed kitty|off` (the packed form; GQA fp16 first).
Rows in `data/flags.toml` for the models that implement the hooks (qwen4exp, qwen35, qwen35moe, llama, qwen2, qwen3).
No environment variables.

## What goes from the models

- qwen4exp: `decode/kv_archive.*`, `decode/magnifier.*`, `decode/kvtc_codec.*`, `kernels/kvtc.cu`,
  `kernels/archive_mask.cu`, the archive bias arrays; the session keeps only the zone's position shift (core `Zone`) and
  its indexer score hook.
- src/dense: `far_tier.*`; the `KvFar::res` map and the Kitty list plumbing in the GQA kernels (replaced by the table).
  `PooledKv::release_front` and the islands stay as the identity strategy's memory moves, called by core.
- Already removed: qwen4exp's Q4_0 block-union prompt path (q4_0 K/V is gone; upstream's NVFP4 split-D union kernel
  reads NVFP4).

## Tests

- CPU: `BlockRing` and `PartStore` (exist; plus the codec sidecar), `Magnifier` (heat, decay, hysteresis), `TierTable`
  (entries, changed ranges).
- GPU parity, every changed kernel against itself on an all-exact copy of the same cells with the same blocks masked:
  QSA block scores and selection with hidden blocks; QSA decode and prompt attention (fp16, int8, NVFP4) through a
  permuted table; GQA decode, decode MMA, window and prompt (f16, i8) with blocks exact by identity, exact in a ring
  slot, packed, hidden and host, at head widths 64, 128 and 256. The packed form against a CPU reference over the
  decoded pages (`kitty_attn_parity`, exists).
- Codecs: the KVTC NVFP4 round trip against upstream's NVFP4 writer and reader (`kv_append_q4` / `kv_gather_q4_step`
  with `fp4`); Kitty encoding on the card against the CPU encoder (`kitty_encode_parity`, exists).
- Long context: needles and passages at 10, 45 and 80% of 128K and 1M (Qwen4, `--kv nvfp4`) and 25K (Llama-3.2,
  Qwen3-8B); facts from earlier conversations in a new one, also after a restart; KL and top-1 against the full cache
  where it fits.

## Order of work

1. The merge builds and passes its parity tests; the two current implementations stay as they are until then.
2. `TierTable` and `kv_blocks.cuh`; the QSA selection reads hidden blocks from the table (the archive bias and
   `archive_mask.cu` go); Qwen4's archive moves to core on NVFP4 (exact records, then KVTC), behaviour as before.
3. The GQA kernels read the table (the res map and the Kitty list go); the dense far tier moves to core.
4. One magnifier, one archive store and one set of flags for both families; the old files removed.
5. More forms and formats: GQA int8 and NVFP4 caches, packed pages for QSA, the host form beside the archive.
