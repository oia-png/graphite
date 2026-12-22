# Tile format: GGUF weights laid out for the tensor cores

Status: in the dense decoder (Llama, Qwen2, Qwen3 GGUF models) for Q4_K and Q6_K matrices. On by default for a model
with a draft model (`--draft-model`), off otherwise; `--exp tile_gemm=1` or `--exp tile_gemm=0` forces it. It runs
with one session (`max-running` 1): its products share one workspace.

## The idea

1. Split each weight matrix into the smallest blocks the tensor cores multiply: one block is one `mma` instruction's
   share of the weights (16 rows x 32 values for 8-bit integers).
2. Group the blocks in pairs: two neighbouring blocks along a row travel together, so each thread of a warp loads its
   share of both in one 16-byte read, and the pair is multiplied as two instructions.
3. Multiply asynchronously: the next pairs are already on their way from memory into shared memory while the current
   ones are multiplied.
4. Assemble the result: the pieces of one output row computed by different warps and blocks are added in a fixed order
   into the full output.
5. To make this cheap, convert the GGUF weights once into a format laid out exactly for steps 1-3: graphite's tile
   format.

Without it the dense decoder multiplies a decode window of up to 8 tokens with llama.cpp's MMVQ kernels on the CUDA
cores (`src/kernels/cuda/native_mmvq.cu`), which read the matrix again for every row of the window, and longer ones
with MMQ. Qwen4 has a kernel of this shape for NVFP4 (`window_gemm.cuh`).

## Why it is lossless

The 8-bit integer instruction `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32` adds 32 products per output exactly in
32-bit integers. A Q4_K row has one 6-bit scale and one 6-bit minimum for every 32 weights: a block of the instruction is
exactly one Q4_K sub-block. So the integer sum of a block is exact, and the sub-block's scale and minimum are applied to
it afterwards:

    y[r][t] += d8[t][c] * ( d[r] * sc[r][c] * S[r][t][c]  -  dmin[r] * m[r][c] * A[t][c] )

`S` the block's integer sum (the instruction's result), `A` the sum of the token's 32 activation integers, `d8` the
token's activation scale for that sub-block (activations quantized to 8 bits per 32 values, as MMVQ does now). The
weights, scales and minimums are the GGUF's own numbers: the tile format moves them, it does not requantize them.

Rule for the other types: the block's K is the type's scale group. Q4_K, Q5_K, Q8_0: 32 (`m16n8k32`); Q6_K, whose
scales cover 16 values: 16 (`m16n8k16`, signed weights).

## The format (Q4_K)

A matrix of R rows and K columns becomes three arrays. R is padded to a multiple of 16 (rows of zeros, never written
out); K is a multiple of 256 as in Q4_K.

**Weights.** For each row tile (16 rows) and each pair (64 values along the row), 512 bytes: 32 chunks of 16 bytes, one
per lane of the warp, in lane order. Lane `l` (group `g = l / 4`, `q = l % 4`) holds the 16 weights the instruction's
A fragment gives it in the first block of the pair and the same 16 positions in the second block:

| byte j of the lane's chunk | j = 0..3 | 4..7 | 8..11 | 12..15 |
| --- | --- | --- | --- | --- |
| row | g | g + 8 | g | g + 8 |
| column within the block | 4q + j | 4q + (j - 4) | 16 + 4q + (j - 8) | 16 + 4q + (j - 12) |
| low nibble | first block of the pair | | | |
| high nibble | second block of the pair | | | |

One `uint4` read gives a lane 32 weights; `w & 0x0F0F0F0F` and `(w >> 4) & 0x0F0F0F0F` on each of its four words are the
A registers of the two instructions (8 integer operations for 32 weights; no shuffles, no bit-field decoding).
Order of the 512-byte pairs: row tile major, then pair along K, so a warp walking its row tile along K reads memory
straight through.

**Scales.** For each row tile and each 256 values: 16 rows x 20 bytes (`d`, `dmin` as half2, then 8 scales and 8
minimums as bytes, unpacked from Q4_K's 6-bit packing): 320 bytes.

**Size.** 4 + 0.5 + 0.125 bits a weight = 4.625, against Q4_K's 4.5: 2.8% more VRAM (about 130 MB for Qwen3-8B
Q4_K_M), the price of dropping the 6-bit unpacking from every product.

## The format (Q6_K)

Q6_K's scales cover 16 values, so a block is one `mma.m16n8k16` with signed weights: the stored values minus 32
(-32..31), exact as signed bytes. A row tile's super-block (256 values) takes 3072 bytes in 4 segments of 64 values,
each 512 bytes of low nibbles (32 lanes x 16) then 256 of the two top bits (32 lanes x 8), laid out so a lane builds
its A registers with a few word operations (`include/basalt/kernels/tile_format.hpp`). Scales: 16 rows x 18 bytes (the
row's `d`, then its 16 int8 scales). 6.5625 bits a weight, Q6_K's own size.

## The kernel

Two kernels on the same tiles (`src/kernels/cuda/tile_gemm.cu`, templated on the format): a narrow one for windows of 1
to 16 tokens (the window's tokens are the instruction's 8 columns, up to 2 column tiles reusing the same A registers,
so weights are read once for the whole window) and a wide one for 17 to 128 in calls of 64. The narrow one:

- **Work.** A block is 4 warps on 4 row tiles (64 rows) over the same run of super-blocks, so the window's
  activations are staged once per block and shared by its warps; each warp's sums are its rows' whole answers for that
  run. When a matrix has too few row tiles to keep every one of the 36 SMs busy (K/V projections), K is split across
  blocks.
- **Async pipeline.** Everything a super-block needs goes through one ring of 3 stages in shared memory with
  `cp.async` 16-byte copies: each warp's 2048 bytes of weights (4 pairs) and 320 of scales, and every token's 8 Q8_1
  blocks (288 bytes). The weights and scales of the first stages are issued before the programmatic-dependent-launch
  wait (they do not depend on the previous kernel), the activations after it. While the tensor cores multiply one
  stage, the next ones are on their way.
- **Assembly.** Without a split, each warp writes its rows. With one, every block writes its run's sums to a workspace
  and the last to finish (a ticket counter) adds them in block order. The order never depends on timing, so the result
  is the same bits every run.
- **Exactness for drafts.** Every token column goes through the same sequence of integer sums and float steps whatever
  the window's width, so a token's output in a window of 8 or 32 is bit for bit its output alone: drafted windows keep
  verifying exactly against plain decoding. (It is not bit for bit llama.cpp's MMVQ, which adds in another order;
  MMVQ stays as the reference and the fallback.)

## Prompt chunks

A prompt chunk (hundreds to thousands of tokens) is a wide GEMM, where llama.cpp's MMQ is faster than the tile kernels.
MMQ reads Q4_K and Q6_K in their own layout, and keeping both copies of the weights does not fit an 8 GB card, so a
chunk of more than 16 tokens unpacks each tiled matrix back to its GGUF bytes (`tiles_to_raw`, byte for byte the
inverse of the conversion) into a buffer of the largest matrix and runs MMQ on it. Unpacking streams memory at
310-335 GB/s (one warp per row tile and super-block through shared memory), about 26 ms for all of Qwen3-8B's
matrices a chunk. Chunks of up to 16 tokens and every decode window stay on the tile kernels. Unpacking on a side
stream beside the previous product, into two buffers by turns, measured slower: the second buffer shrinks the chunk
and the two kernels compete for the card. With a draft model on an 8 GB card the tiles' extra 2.8% leave room for
chunks of 512 tokens instead of 1024, so a prompt unpacks the weights twice as often: that read is about 12% slower.

## The conversion

At model load, on the card: each Q4_K and Q6_K matrix of the layers is copied to a scratch buffer and rewritten into
its slot as the tile arrays (`tiles_on_device`, byte for byte the CPU converter `q4k_to_tiles` / `q6k_to_tiles`); the
GGUF file is untouched and nothing is written to disk. Matrices of other types (Q5_K, Q8_0, the embedding and the
output head) stay on MMVQ / MMQ.

## Measured

RTX 5070 Laptop on mains power (a read-only kernel streamed 339 GB/s in this run), `tile_gemm_test --bench`, each matrix
cycling through copies larger than the L2, microseconds a product:

| matrix | MMVQ 1 token | MMVQ 8 | tiles 1 | tiles 8 | tiles 16 | unpack |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B q, o Q4_K 4096 x 4096 | 32.1 | 69.5 | 36.5 | 36.7 | 40.2 | 65.6 |
| Qwen3-8B gate, up Q4_K 12288 x 4096 | 86.2 | 194.8 | 92.3 | 92.6 | 93.7 | 189.6 |
| Qwen3-8B down Q4_K 4096 x 12288 | 87.7 | 198.9 | 96.9 | 95.3 | 101.8 | 188.3 |
| Qwen3-8B down Q6_K 4096 x 12288 | 125.4 | 266.6 | 134.8 | 135.9 | 144.3 | 270.2 |
| Llama-3.2-3B gate, up Q4_K 8192 x 3072 | 41.7 | 112.8 | 47.4 | 49.0 | 53.2 | 94.1 |

A window of 8 tokens costs what one does (MMVQ: 2.1-2.7 times one), 16 tokens 2-12% more. One token alone is 7-14%
slower than MMVQ, which already streams most of the ceiling on the large matrices. Small matrices (K/V projections,
1024 rows) reach a third to a half of the ceiling on either kernel. Unpacking runs at 300-335 GB/s of a 370 GB/s
ceiling when the card is cool.

In the decoder, 40 prompts of mixed tasks (greedy, up to 300 new tokens each), tok/s, the two paths alternating in one
session:

| | tiles | MMVQ / MMQ |
| --- | --- | --- |
| Qwen3-8B Q4_K_M, plain decode | 61.5-61.6 | 64.0-65.0 |
| Qwen3-8B with Qwen3-0.6B drafting | 98.6-102.2 | 88.3-92.6 |
| Qwen3-8B prompt read, plain (3.8K tokens) | 2416-2419 | 2381-2489 |
| Qwen3-8B prompt read, drafted (chunks of 512 / 1024) | 2214-2418 | 2580-2695 |
| Llama-3.2-3B Q4_K_M, plain decode | 125.8 | 136.7 |
| Llama-3.2-3B with Llama-3.2-1B drafting | 136.1 | 128.4 |

Plain decode is single rows, where MMVQ is a few percent faster: so the tiles are on by default only with a draft
model, whose verify windows are where they win. Answers with tiles are not bit for bit those of MMVQ (another order of
the sums), so most long greedy answers part from MMVQ's at some point: 39 of the 40 on Qwen3-8B (half of them within the
first 189 characters) and 36 of 40 on Llama-3.2-3B. The KL divergence and top-1 agreement between the two paths have not
been measured. Within the tile path a token's output is the same bits alone and in any window, so drafted answers equal
plain ones where the prompt was read in the same chunks: checked on Qwen3-8B (40 of 40). The saved Llama-3.2-3B runs had
different slot counts, so they do not show it for that model.

## What is left

1. MMQ reading the tiles directly (a load stage for the tile layout), so prompt chunks skip unpacking.
2. Q5_K and Q8_0 in the format (Q8_0 draft models, Q5_K_M models).
3. More than one session: a workspace per stream.
4. Wider windows for tree drafts (several continuations checked in one window).
