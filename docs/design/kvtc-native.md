# KVTC calibrated in the engine, read natively by the kernels, and the MEMORY mode: design

Status: (a) the calibrator is built; (b) decode, (c) the MEMORY mode on the card and the prompt path's reading of packed
blocks are built; the zone of packed part blocks is the next step. It builds on the K/V tiers
([kv-tiers.md](kv-tiers.md): window, archive, magnifier, parts, the block table) and the KVTC codec
(`core/kv_tiers/kvtc_codec.hpp`, file KVTCQW40 v1).

## The codec in one paragraph

A block's keys (RoPE undone) and values of every attention layer and head are coded together: for each of K and V one
row per position, `layers x heads x head_dim` values (Qwen4: 10 x 2 x 256 = 5120), the mean subtracted, projected on a
PCA basis `[kept][dims]`, each component quantized uniformly with its own bit width (`lo + (s + 0.5) * step`), the
symbols packed LSB first. A record holds a block's 4 positions; at 1 bit a value it is 5120 bytes for every layer
(exact NVFP4: 23040). Coding the layers together is what compresses: one head's 256 dims alone keep most of their energy
in 140 to 216 components.
Every reader takes a symbol back with one rounding, `fma(s, step, lo + step / 2)`: the codec's unpacking (one thread a
component, from a table of each group of eight components' first bit and widths), the decode attention's loaders and
the calibrator's held-out check.

## (a) The calibrator

Two steps, so the model runs once and a calibration of any rate is made from its statistics without the card.

**The tap** (`--exp kvtc_moments=1`, with `--kv-window` and `--kv nvfp4`). Every block the archive takes
(`Tiers::State::archive_to`, exact records or KVTC) is gathered exactly as the codec's encoder sees it
(`kvtc_gather`: NVFP4 decoded in fp32, Hadamard undone, keys turned back by RoPE) into `kvtc::Tap`:

- a pseudo-random sixteenth of the blocks (a generator with a fixed seed, so a passage read twice can fall on both
  sides) is held out: a reservoir of 1024 blocks
  (algorithm R over the run) kept as rows on the host, never in the sums;
- the rest go into the sums: around a shift (the first batch's mean) on the card, `sum x` in fp64 and `X^T X` in fp32
  over the upper 64 x 64 tiles (`kvtc_gram`), added into fp64 tiles on the host every 16 batches;
- block 0 (the attention sinks) and the memory zone's blocks are left out.

The tap writes `kvtc-moments.bin` in the archive folder (KVTCMOM1: geometry, then for K and V the count, mean and
centered scatter matrix in fp64, the held-out rows in fp32) after every 64K positions and at the engine's exit.

**The fit** (`basalt kvtc fit OUT.kvtc MOMENTS... [--bits B] [--compare FILE]`, CPU only). Several moments files merge
(Chan's formula). For K and for V:

1. The covariance's eigen decomposition, our own (`core/kv_tiers/sym_eigen`): Householder tridiagonalization and the
   implicit QL iteration in fp64; the rotations are recorded and applied to column slices of the eigenvector rows by
   the threads. No cuSOLVER (the toolkit's runtime does not ship it).
2. The held-out rows split in two: the tuning half and the test half.
3. Each component's quantizer, measured: for every width 1-8 the step that minimises the squared error over the tuning
   half's coefficients (a symmetric mid-rise quantizer, `lo = -2^(b-1) * step`, the decoder's rule unchanged), so
   heavy tails and the wide 1-bit cells get the step they need.
4. Bits by greedy marginal return on those measured distortions (`lambda_c * d_c(b)`), `B * dims` bits a position.
   The old Python fit used `+-3 sigma` and `d = 4^-b`, which places a 1-bit component's levels at `+-1.5 sigma`.
5. The components with bits are kept in PCA order; the file is KVTCQW40 v1, the reader unchanged.

It then codes the test half as the engine does (fp16 basis, the same symbols) and prints the relative RMS error per
table and per layer, the components kept and the record size; `--compare` prints the same for another calibration on
the same rows.

Qwen4 on NVFP4, 702K positions of mixed text (papers, government notices, encyclopedia, Russian notes, C++), 1 bit a
value (5120 B a block): K 0.28, V 0.30 on 4096 held-out positions, where the Python file gives 0.35 and 0.38; in the
engine at a 400K-token read, K 0.24 and V 0.27 against 0.26 and 0.35. The error is uneven over the layers (V of
layers 0, 1 and 4 near 0.4): one budget for all layers spends it where the variance is.

## (b) Native reading

**The block form.** On the card a coded block is a record slot of a **packed pool** of KVTC records: the table's
existing `<= -16` packed form (`kv_blocks.cuh`), page `-16 - e` of the pool. One record holds every layer, so all the
layers' tables point at the same slot. The record bytes are the archive's: no second encoding. The selection already
scores every block from the indexer's keys (kept on the card for the whole context); a packed block is scored and can be
selected, a hidden one (`-3`) cannot. Kernels that do not read the packed form treat a negative entry as weight 0
(upstream's rule), so a layer without it loses those cells, never reads out of the pool.

**Decode** (built: `kernels/kvtc_attn.hpp`, folded into the verify windows' merge `qsa_dec_attn`): a selection's cells
split into exact cells (today's chunks; a packed entry is negative, so they skip it) and packed cells, read in
coefficient space as one more chunk of the merge (log-sum-exp in the log2 domain, as the exact chunks). With the
layer's slices `B_K[c]`, `B_V[c]` (`[kept][2 heads][256]`) and the query brought out of the Hadamard domain once per
row:

- keys, split at the rotation: `q . k = q_pass . (mu_pass + Y B_pass) + q_rot . R(pos) (mu_rot + Y B_rot)`. The pass
  part (192 dims a head) is the coefficients times `P = B_pass q_pass` (`[kept][16]`, once per row); the rotated part
  (64 dims a head) is rebuilt once per window for the union of the rows' blocks (`Y B_rot`, `[kept][128]`) and turned
  by each cell's own position. The turn is composed from two small tables (`cos`/`sin` of the position's high bits
  times 1024 and of its low ten bits, 256 KiB each, in the L2), so the RoPE table itself may live in page-locked host
  memory (`--exp rope_host=1`: 256 bytes a cell, 256 MiB per million cells off the card), where the other readers
  take only the rows of the current positions, while these cells are anywhere in the context (read across the bus
  they cost three times the partial). It stays on the card by default until decode and prompt reads are shown not
  to be slower with it in host memory.
- values in coefficient space: `z = sum_j p_j y_j` (`P [16][cells] x Y_V [cells][kept]`), then once per row
  `out = l (mu_V + (z / l) B_V)` with `B_V` taken into the Hadamard domain at load, so the partial joins the exact
  ones as they are (`z / l` keeps the fp16 operand in range).
- every product is a tensor-core GEMM (fp16 operands, fp32 sums) whose loader unpacks the coefficients from the pool's
  records into shared memory, eight components at a time: a group's symbols are contiguous within a position, so a
  table of each group's first bit and widths and one of each component's levels is all it reads besides the record.
  No unpacked copy of a record is stored.
- a row's arithmetic is fixed by its own cells (bit for bit the same alone as in its window); the union holds every
  row's blocks of a window, so none is dropped.
- the bound at a whole selection of packed cells (2048, 1 bit, about 2400 components kept): about 2.5 MiB read and
  2 GFLOP per layer per token (exact NVFP4: 1.1 MiB). Only packed cells pay it.

**Prompt** (built: `Tiers::prompt_union`, prefill/qsa.cpp): packed blocks are shown to the prompt path's selection
too. A chunk's rows share their blocks, so rebuilding a block is cheaper than projecting each row: after a layer's
selection the packed blocks the rows chose are counted on the card (`kernels/kvtc_union.hpp`), their records copied
out of the pool and decoded exactly as the magnifier restores a block (`Codec::decompress_device`: GEMM, RoPE at the
block's position, Hadamard, NVFP4) into slots the ring reserves at its end (2048 a layer), and their table entries point
there for the attention, then every entry goes back. The prompt kernels run unchanged and never meet a packed entry.
A chunk's rows choose more packed blocks than the slots hold once the read is long, so the attention runs in row
groups: a group whose blocks do not fit is halved (nearby queries share most blocks), down to a quarter of the chunk
or a tile of eight rows (rows far apart share few blocks: smaller groups would decode the same blocks many times); a
group of that size that still does not fit decodes its most chosen blocks, hides the rest and selects again. The log line at
each prepare counts the groups and the hidings. The reserved slots are used once the whole ring is backed (else the
chunk hides its packed blocks).

**GQA kernels** (step 3 of kv-tiers.md): the dense family's packed form stays Kitty (no calibration needed); KVTC on a
GQA layer needs that model's calibration, and the tap and the fit are format-free once a page decoder exists.

## (c) MEMORY mode

`--memory N` (tokens; flags and config keys only): the context the engine keeps for the attention, past the exact
window. It needs `--kv-window`, `--kv nvfp4` and `--kv-archive-codec`.

**Two copies.** When a block leaves the exact window it is coded once (`Codec::compress`, as now) and kept twice:

1. **archive**: the record into the live records and, at the conversation's end, a part (RAM cache, disk), as now;
2. **card**: the same bytes into a slot of the packed pool; the block's entries become packed instead of hidden.

**On the card** (built). The packed pool holds up to `C = N / 4` records (1 bit: 5120 B a block, 1.25 GiB per 1M
tokens; 0.5 bit half that), allocated while the layers are built, so before the expert cache is sized from what is
left, and logged with its rate and size per 1M cells. The rate is the calibration file's: both copies are the same
bytes. The pool is a ring (`core/kv_tiers/packed_ring.hpp`): past `N` the oldest packed block leaves the card (hidden
again), its record stays in the archive; a rewind drops the copies of the stale blocks, a new conversation empties it.
The table shows a packed block as packed to decode (`Tiers::ensure`) and to the prompt path's selection
(`Tiers::prepare`); the prompt kernels meet it only decoded (**Prompt**, above). A start that cannot place the pool is refused with the largest `N` that fits. The verify windows'
scratch for the packed path is counted with their arena before the cache is sized.

**Earlier conversations.** A record has no position (its keys are stored without RoPE; the kernel applies the cell's),
so a part's block placed in the memory zone is just a table entry and its indexer keys turned to the zone's position.
With packed zone blocks the zone grows from 16K cells to what `N` leaves after the current conversation (a 1M-position
model: up to 1M less the conversation), filled by the zone's probe as now. Parts stay bounded by their disk budget.

**The magnifier** stays the source of exact cells: the blocks the probes vote for most come back into exact slots of
the ring, decoded from the archive. With one rate for both copies that restores the same values in the exact kernels'
format; with a finer archive rate (same basis, more bits: `basalt kvtc fit --bits` twice from one moments file, or a
refinement layer of extra bits on the card's symbols) it restores more precise ones. Measured before chosen.

**At the limits.** Past `N` the oldest blocks leave the card; past the model's positions (max context) the conversation
ends as today (rollover to new positions with the old part in the zone is a later step); the parts' budget bounds the
disk.

## (d) Tests and the numbers that decide

- CPU: `kv_tiers_sym_eigen_test` (random, repeated, rank-deficient and diagonal matrices: residual, orthonormality,
  order), `kv_tiers_kvtc_fit_test` (moments round trip and merge, the allocation's budget, steps against the Gaussian
  optimum, the writer read back, the evaluation against a direct CPU reference).
- GPU: `kvtc_gram_parity` (the tiles against fp64 on the CPU, random rows and the real width); for (b) the coefficient
  decode attention against a CPU reference over the decoded pages, and against today's kernel when every block is exact
  (bitwise); the prompt path with packed blocks against the same blocks restored exact.
- Reconstruction error (rel. RMS, per table and per layer) of the new calibration against the old file on the same
  held-out rows, and in the engine (`--exp kvtc_error=1`) against the old file's K 0.26 / V 0.35.
- KL and top-1 against the full NVFP4 cache where it fits (128K), MEMORY against exact tiers at the same window.
- Facts at 2-90% of 100K, 400K and 1M (`lupa_long.mjs`), MEMORY recall across conversations and a restart.
- Speed: decode at depth with every selected block packed against exact, prompt read with packed unions; VRAM taken.

## Order of work

1. The calibrator and a calibration on NVFP4 pages. Done.
2. The packed pool and its table entries for QSA layers; decode reads packed cells (coefficient path) with the parity
   tests; `--memory N` with both copies. Done.
3. Prompt unions decode their packed blocks (row groups, at most four a chunk). Done. The zone of packed part blocks:
   next.
4. Measurements (recall at 285K and 1M by rate and with the magnifier; KL; read times), then defaults.
