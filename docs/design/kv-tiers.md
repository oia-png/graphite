# K/V tiers in the cache-reading kernels: design

Status: steps 1 and 2 built (the QSA selection reads the block table; Qwen4's window, archive, magnifier and parts run
in core on NVFP4 pages, with exact records or KVTC). Steps 3-5 are the design below. It replaces graphite's two copies of
one idea, the Qwen4 K/V archive and the dense far tier (`src/dense/far_tier.*` with the Kitty pages), by one
implementation in the engine core and the shared kernels. Upstream Basalt keeps cache memory in core (`PooledKv`,
`KvPool`, `ElasticArray`, `KvReservoir`, `kv_floor`) and tells its kernels where a cell lives (`kv_cells.cuh`, `KvFar`,
the QSA page table and its streaming residency map, `kv_stream.hpp`); the tiers extend exactly that, so no model keeps a
cache path of its own.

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
- **slot**: a VRAM place for one exact block. Two slot strategies, both behind the same table: ring slots with an
  indirection (QSA: the page table; `BlockRing`) and identity addressing (GQA: slot == block inside the pooled range, the
  block's memory mapped or unmapped with `ElasticArray` islands, so the GQA kernels keep their contiguous addressing as
  the fast path).

## The block table (what a kernel reads)

One `int32` per logical block and layer, in device memory at a fixed address (captured graphs read it), written only
through `core::kv_tiers::TierTable` (its host copy; the changed range is uploaded on the tiers' own stream):

| Entry | Form | The kernel |
| --- | --- | --- |
| `>= 0` | exact, slot `e` | reads the cells at the slot (QSA: the table is its page table; GQA identity: `e == block`) |
| `-1` | host | QSA: `kv_stream_resolve` copies it into a slot first (upstream, unchanged); GQA: reads the host copy (`KvFar`) |
| `-2` | claimed by a resolve in flight | upstream's value, unchanged |
| `-3` | hidden | selection and attention skip it: no score, no cell read, no softmax weight |
| `<= -16` | packed, page `-16 - e` of the packed pool | GQA: read as one more split of the attention (`kitty_attn_partials`) |

`include/basalt/kernels/kv_blocks.cuh` gives the lookups (`kv_block_form`, `kv_block_slot`, `kv_block_packed`,
`kv_block_hidden`, `kv_block_score`). A layer with no tiers has no table (null): every kernel keeps today's path and
bits, so models and runs without `--kv-window` are untouched. The K/V writers already skip a negative entry (upstream's
streaming rule), so a write to a hidden block is dropped, never out of the pool.

## The kernels

Built (step 2):

- **QSA selection**: every block scorer takes the table (`blocks`, null: none) and writes `-inf` for a hidden block where
  it writes the score: the decode rows (`block_scores_rg_kernel`), the warp, 3xTF32 and BF16 MMA scorers, the segment
  scorer of batch windows (a slot's table in `QsaSegSlot::tier_blocks`), and the 256-wide warp, 3xTF32, FP16 and segment
  scorers. The top-k kernels are unchanged and follow the scorer directly again; `archive_mask.cu` and the bias arrays
  are gone. The two-pass prompt scorer does not run under the tiers (its candidate bands do not read the table; the
  3xTF32 scorer it falls back to does). The magnifier's probe scores with no table: it sees the hidden blocks.
- **QSA attention** (`qsa_decode_attn*`, the `qsa_dec_attn` bodies, the prompt kernels, `kv_gather*`): unchanged, they
  read the table as their page table and meet no hidden block while a query sees more cells than one selection
  (`--kv-window` at least a selection plus a block, checked at start). The decode kernels mask a negative entry anyway
  (upstream's streaming rule: no read, weight 0); the prompt kernels do not. A read prepares a chunk's blocks before
  its layers run, and a layered read prepares a whole group of chunks first, so under the tiers a chunk is at most the
  ring's margin and a group at most one window past its first chunk (Tiers::read_chunk_max, read_group_fits): each
  chunk's window then starts at or below the group's first position. Tiers::prepare takes that first position and
  never archives or gives up a block from it on; a plan that breaks the bound is refused instead of archiving blocks
  no layer has written.
- **Codecs**: `src/kernels/cuda/kvtc.cu` (moved from qwen4exp) reads NVFP4 pages in fp32 and writes them with the NVFP4
  writer's rules; `src/kernels/cuda/kv_pages.cu` copies exact records.

Next (step 3):

- **GQA decode** (`gqa_decode.cuh`, `gqa_decode_mma.cuh`, `gqa_window_attn`): the residency byte map `KvFar::res` and
  the separate Kitty list become the table: an exact block is read where `kv_cells` says, a hidden one is skipped, a
  packed one goes to the Kitty split pass (the list of packed pages is derived on the device from the table, so a
  captured window follows it as it changes). Streaming (`KvFar::at`) stays as upstream has it.
- **GQA prompt** (`gqa_prompt_f16.cuh`, `gqa_prompt_i8.cuh`): the same, the online softmax started from the packed
  pages' partials as the far tier does today.
- **Writers** (`kv_append*`, the dense cache writes): unchanged; only window blocks are written, and they are exact.
- **KVTC** for fp16 GQA pages: a page decoder and encoder chosen by the layer's cache format beside the NVFP4 one.

## Core (`src/core/kv_tiers/`, library `kv_tiers`)

Built, one object per model instance (`Tiers`, no global inside core):

- `BlockRing`: a layer's slots, the free ones, the window and the magnifier's share (host).
- `TierTable`: a layer's block table, its only writer (host; the upload is the tiers').
- `Magnifier`: heat per block from a probe's votes (the share of probe rows whose selection named it), decay between
  probes, the hottest within the magnifier's slots, a held block ranked with a margin (`hold`, 0 for Qwen4 as before);
  `count_votes` turns selections into votes and `add_row_best` puts each probe row's own best 16 blocks before them (a
  common vote loses what one row of many looks for), for the memory zone's choice too; `zone_swap` fills the zone's empty
  slots whole and replaces only so many held blocks a probe; `ProbeSchedule` decides when a prompt read probes. The zone:
  at a conversation's first read, at the first chunk of a new turn (16 tokens or more), at the end of the part that ends
  with the prompt's last message (`ReadOf::Question`: of any length, whatever was read before it), every 16K tokens and at
  a long read's end. The own archive: at a read's first and last chunk and every 8K tokens. Host.
- `FollowRule`, `Chooser`, `RecordReads` and the private `Follow` (`follow.hpp`): the magnifier follows an answer beside
  its windows (below).
- `PartStore`: parts on disk, which of them hold a conversation's blocks, their budget, the codec mark
  `part-<id>.codec` (below), the live files (below). `PartPool`: the parts' block keys in RAM and the ones a conversation
  may take from. `PartSearch` (`part_search.hpp`, private): their scoring and the pick on the card.
- `kvtc::Codec`: the calibration, compress and decompress batches, `id()`, and a diagnostic (`--exp kvtc_error=1`:
  every compressed batch decoded again and compared with its exact pages, logged as relative RMS).
- `Tiers`: the layers, the records (exact: one file a layer; KVTC: one record a block for every layer), the moves
  between slots and records, the parts searched and the memory zone. `ArchiveStore`, `Mover` and `Zone` of the end state
  are still inside it; they separate when the dense far tier joins (step 4).

### Following the answer

A prompt's probes choose for the prompt. While the model answers, the newest rows of the answer itself choose again
(`--kv-magnifier-follow N`: every N accepted positions, the first time after half of that), and the windows do not wait
for it:

1. **Ask**, at the boundary between two windows: the queries of the newest accepted rows (at most 16) are copied and
   scored against the keys of every block on a stream of their own, ordered behind the work that writes those keys. The
   serving thread waits for nothing.
2. **Work**, beside the next window: one thread waits for each layer's scores in turn, counts votes, plans the heat
   beside the one in use and names the blocks to bring back and the pages they get. Reader threads read those records,
   neighbours in one piece, into page-locked memory. Nothing in use changes.
3. **Land**, at the next boundary: the planned heat becomes the heat, pages pass from the blocks nobody wants to the
   chosen ones, records and changed table entries are copied to the card, one wait for all layers. A record that cannot
   be read leaves its block hidden and is warned about once a conversation.

Rules that hold whatever the drive, the card and the threads take:

- Positions alone decide when a choice is asked for, lands or is dropped, never a clock: the same tokens in the same
  windows see the same blocks. A landing whose choice is not ready waits for it.
- Between ask and landing the rings, the tables, the heat in use, the archive's bounds and its files stay as they are.
  What must change them lands the choice first (`ensure`, when the slots run out) or drops it without a trace: a prompt
  read, a rewind, a new or kept conversation, `magnify`, `zone_probe`, a layer that goes. A slot that moves regardless
  is an internal error, not a wrong page.
- The asked rows are the answer's own. A model keeps the last 64 positions' queries in a ring (`answer_rows`); a window
  that would write over a row still being copied lands the choice first, and one too long for that asks for nothing.
  Rows of a refused draft are never asked, a batch window keeps none, and a prompt read in windows (`reading`) asks
  nothing until the answer's first window, whose choice lands at once.
- Every buffer is allocated when the layers are built. A choice brings back at most 2,048 blocks a layer, the hottest
  first; the others wait for the next one.

`--exp` values, for tests: `kv_follow_lag` (the positions between an ask and its landing at least, 1; 0: at once),
`kv_follow_fresh` (the most blocks a layer), `kv_follow_readers` (threads, 0: the worker reads), `kv_follow_slow` (ms the
worker sleeps at most before each layer), `kv_follow_check=1` (after each landing the card's tables and pages are read
back and compared).

### Earlier conversations

A part keeps the token chain of its conversation beside its records and keys: a hash a block of all tokens up to the
block's end (`token_chain.hpp`), so two conversations have in common exactly the blocks before the first number that
differs. The server hands the tokens over (`ModelSession::prompt_tokens`: the whole prompt before it is read, a picture's
rows as ids made of its content; the decode windows bring the answer's). From the chains follows:

- **Nothing is stored twice** (`PartStore::plan`). A conversation that goes on from a part takes its place; one that
  repeats a part, or a beginning of it, keeps nothing; one that leaves a part for an ending of its own keeps that ending
  alone when both endings are worth a part (4,096 cells), and otherwise the later of the two stays. The new part is
  whole on disk, its meta last, before the reading of the folder deletes what it holds: a run that ends between the two
  leaves a double, which the next reading finds.
- **What a conversation holds itself is no memory.** The zone's candidates are the searched blocks less those of its own
  prompt and answer, and less those a newer part holds as well. They are worked out at each probe, so a conversation
  that grows into an earlier one, or is taken back out of it, sees the right ones.
- **The zone keeps its size.** It has room for the candidates there were when the conversation began, 4,096 blocks at
  most, since its own positions follow it and no slot of it may stay empty. A conversation cut back out of an earlier
  one, in an archive that holds little else, would have no room for what it was cut out of; the server asks
  (`Tiers::begins_anew`) and reads it from its start as a new one when a new zone takes a part's worth of blocks more
  and the text it was cut out of is no shorter than what is read again. Otherwise it goes on with the zone it has.
- **The order of use, not of birth**, decides which parts the disk budget (20 GiB) drops and which are searched first. A
  part is used when a conversation that holds a part's worth of its blocks (or half of them) is kept, or found kept
  already. The blocks a zone takes are no use: a full zone has some of every part, so they would tell nothing. A book
  read once and only asked about from other conversations therefore goes with its age. A part is in use while one that
  goes on from its blocks is, so an ending goes before the beginning it needs.
- **A part holds its own conversation's records only**: the live file is cut at the conversation's end before it moves,
  and a new conversation starts with an empty one.

Stored keys and values have no RoPE in them, so a block means the same whatever its place, and an ending can lie alone.
Parts of formats 1 and 2 know no tokens: they are searched as before, never told apart, and go with age.

The search takes the newest 1,048,576 blocks (4M positions), a part of a part too, bounded by a quarter of the RAM that
is free past the engine's reserve but never under 262,144 blocks; the log says how many are searched and how many are
not. Their keys go through page-locked memory in pieces of 32,768 blocks, one filled while the other goes up and is
scored; `best_rows_take` holds each probe row's best 512 on the card from piece to piece, and only these come back.

### Exact copies beside a codec

With a codec a layer's exact records are written too (`--kv-archive-exact on`, the default): `live-<pid>-L<layer>.bin`
beside `live-<pid>.kvtc`. The two serve different readers. The coded record is what attention reads in place in the
MEMORY mode, what a part keeps and what the memory zone loads; the exact record is what the magnifier and a rewind bring
back, so a block that returns to a slot holds the bytes it had. Records on disk cost bandwidth, not VRAM, so the codec's
rate can be chosen for the faint view alone. `off` keeps only the coded records, and blocks come back with the codec's
error. The exact files live as long as the conversation: parts stay coded.

### Live files

A run writes its records of the conversation in progress to live files named by its process: `live-<pid>.kvtc` (KVTC)
and `live-<pid>-L<layer>.bin` (exact records). The engine's normal exit (`Engine::at_exit`, after the shutdown's parts
are kept) closes and removes them; a start removes the live files of processes that have ended (a run killed without its
exit), and the unnamed live files of earlier builds once they are a minute old. Parts stay, bounded by their disk
budget. The dense far tier's `graphite-far-<pid>-<id>.bin` follows the same rule (`remove_stale_archives`).

## What a model adapter provides

Only what upstream keeps per model:

| Hook | Qwen4 (QSA), built | Dense family (GQA), step 3 |
| --- | --- | --- |
| block geometry (`LayerSpec`): block table, pool arrays and slot bytes, cache format | the page table, K/V arrays, NVFP4 | the pooled range, fp16 |
| block scores for the magnifier | the indexer's selection of a chunk's probe rows (`Tiers::magnify` takes its ids) | the generic probe |
| the answer's queries for the magnifier | the decode windows keep the last 64 positions' indexer queries (`answer_rows`), the indexer scores the newest 16 (`FollowScore`), the session calls `before_window` between windows | the far tier's probe during decode |
| keys of the zone (`ScoreKeys`) | the indexer's pooled FP16 keys, scored by the indexer | none (no zone) |
| positional transform of stored keys | RoPE removed and applied with the rope table's angles | the same function |
| conversation boundary | the server's (`keep_conversation`, a read from 0) | the same |

Qwen4's glue is `src/models/qwen4exp/decode/kv_tiers.*`: its QSA layers join from `qsa_state_init`, its prompt path asks
core's schedule and hands over the probe rows' selections.

## NVFP4 pages (Qwen4)

NVFP4 K/V keeps q4_0's layout: a page is `[2 heads][4 cells][144 B]` = 1152 bytes per array (K, V), a cell-head row is
8 slots of 18 bytes; in each slot the two "scale" bytes are the E4M3 scales of values 0..15 and 16..31 and the 16 code
bytes E2M1 nibbles (value j the low nibble of byte j, j + 16 the high one); value = e2m1 x e4m3; K and V after the
256-point Hadamard. So:

- exact records copy page bytes: free of the format;
- KVTC records hold PCA coefficients of the float K (RoPE removed) and V with the Hadamard undone. The encoder decodes
  NVFP4 in fp32 (exact); the decoder writes NVFP4 with the writer's group rules (`kv4_group_scale`, `kv4_group_code`,
  the lane layout of `kv_q4.cu`'s `fp4_group`). Writing NVFP4 again from decoded values rounds a second time (the
  scale follows the decoded group's largest value): a block brought back from KVTC carries the codec's error plus that.
- Calibration files (KVTCQW40 v1) come from the engine's own tap over NVFP4-decoded pages and `basalt kvtc fit`
  ([kvtc-native](kvtc-native.md)); a file fitted on q4_0 pages also loads. `--kv-archive-codec` needs `--kv nvfp4`;
  `none` is exact records.
- Codec identity: `Codec::id()` = FNV-1a 64 of the calibration file. A part gets the mark `part-<id>.codec`. A part
  marked by another codec is not searched, nor is a part without a mark (its codec is not known; a warning names the
  folder, and a part-<id>.codec holding the id of the codec it was made with makes it searchable). The meta is format 3;
  a build from before it does not search such parts, and deletes them first when the folder is over its budget. One
  engine per parts folder: the first holds `parts/.lock`, a second runs without parts (a warning).

## Flags (one set, every model that implements the hooks)

`--kv-window N`, `--kv-magnifier-cells N`, `--kv-magnifier-follow N` (QSA models: a choice every N answered tokens beside
the windows, 0: only prompts choose; the dense far tier always follows), `--kv-archive-dir DIR`,
`--kv-archive-codec FILE|none`, `--kv-archive-exact on|off` (exact records beside the codec's),
`--kv-archive-memory on|off` (parts and the memory zone), `--kv-packed kitty|off` (the packed form, step 3). Rows in
`data/flags.toml` for the models that implement the hooks. No environment variables.

## Tests

Built:

- CPU: `kv_tiers_block_ring_test`, `kv_tiers_tier_table_test` (start from the ring, entries, changed ranges, sync,
  a random run), `kv_tiers_magnifier_test` (heat, decay, ties, the held margin, votes, the schedule),
  `kv_tiers_part_store_test` (every format, codec marks, live files, what is kept of a conversation that repeats, goes on
  or branches off, runs that end between two steps, the size of a part's file, the order the budget drops parts in),
  `kv_tiers_part_pool_test` (what is searched and what a conversation may take, against a plain list; keys that cannot be
  read), `kv_tiers_follow_rule_test` (when a choice is asked for, lands and is dropped), `kv_tiers_chooser_test` (an
  answer's choice against the pieces of a prompt's, bit for bit), `kv_tiers_record_reads_test` (pieces, short files,
  second tries, cancel, stop).
- GPU: `qsa_tier_select_parity`: every QSA scorer with a table of hidden, host and permuted exact entries against itself
  with no table and the same blocks masked on the host (scores bitwise, hidden `-inf`, top-k ids bitwise, no cell of a
  hidden block). `kvtc_nvfp4_parity`: the codec's pages against `kv_append_q4` / `kv_gather_q4_step` with `fp4` (writer
  byte for byte, reader exact), RoPE off and on, a round trip through an identity basis.
  `kv_tiers_group_test` (a layered group past the window refused before anything is archived; a rewind inside the
  window), `kv_tiers_union_test` (the MEMORY mode's prompt path: a chunk's packed blocks decoded into the reserved
  slots byte for byte as `Codec::decompress` decodes them, every entry back after; past the slots nothing changed, or
  when asked the most chosen decoded and the rest hidden), `kv_tiers_exact_test` (blocks the magnifier brings back
  against what was archived: byte for byte with the exact records, not without them), `kv_tiers_parts_test`
  (conversations that become parts in turn: each part's file, the zone's size and its slots, when to begin anew),
  `kv_tiers_follow_test` (random
  conversations on tiers that follow the answer beside tiers that get the same choices between two windows: the same
  blocks visible and the right cells in them after every step, with delays in the scores, the choosing and the reads;
  lost records, failed asks, layers that go under a choice). `kv_pages_parity`: the page copies and the table updates
  against the CPU. `qsa_scores_parity` scores 16 rows of 245,152 blocks with every scorer. `best_rows_parity`: the picks,
  the cuts and the order on the card against the pick on the CPU after every piece, ties and NaN included;
  `kv_tiers_part_search_test`: a whole search against the one that picked on the CPU, and the time of both.

Step 3: GQA decode, decode MMA, window and prompt (f16, i8) with blocks exact by identity, exact in a ring slot, packed,
hidden and host, at head widths 64, 128 and 256; the packed form against a CPU reference over the decoded pages
(`kitty_attn_parity`, exists); Kitty encoding on the card against the CPU encoder (`kitty_encode_parity`, exists).

Long context: facts at 2-90% of 100K, 400K and 1M (Qwen4, `--kv nvfp4`) and 25K (Llama-3.2, Qwen3-8B); facts from
earlier conversations in a new one, also after a restart; KL and top-1 against the full cache where it fits.

## Order of work

1. The merge builds and passes its parity tests. Done.
2. `TierTable` and `kv_blocks.cuh`; the QSA selection reads hidden blocks from the table; Qwen4's archive in core on
   NVFP4 (exact records, then KVTC), behaviour as before; live files removed. Done.
3. The GQA kernels read the table (the res map and the Kitty list go); the dense far tier moves to core, its archive
   file under the live-file rule.
4. One magnifier, one archive store and one set of flags for both families; `ArchiveStore`, `Mover` and `Zone` out of
   `Tiers`; the old files removed.
5. More forms and formats: GQA int8 and NVFP4 caches, packed pages for QSA (KVTC records read natively and the
   MEMORY mode: [kvtc-native](kvtc-native.md)), the host form beside the archive.
