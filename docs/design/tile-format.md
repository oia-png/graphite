# Tile format: GGUF weights laid out for the tensor cores

Status: design (2026-12-17), not built. Idea: the user's; this page writes it down as it will be built.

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

Today the dense decoder (Llama, Qwen2, Qwen3 GGUF models) multiplies a decode window of up to 8 tokens with llama.cpp's
MMVQ kernels on the CUDA cores (`src/kernels/cuda/native_mmvq.cu`) and longer ones with MMQ. Qwen4 already has a kernel
of this shape for NVFP4 (`window_gemm.cuh`: one window of 8 tokens costs 8.3 ms against 7.1 ms for one token); the GGUF
quantizations have none.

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

## The kernel

One kernel for 1 to 32 tokens (the window's tokens are the instruction's 8 columns, up to 4 column tiles reusing the
same A registers, so weights are read once for the whole window):

- **Work.** A warp owns one row tile and a slice of K. A block is 4 warps on the same row tile, each a quarter of K
  (their sums added in shared memory in warp order). When a matrix has too few row tiles to give every one of the 36
  SMs several blocks (K/V projections), K is also split across blocks.
- **Async pipeline.** Each warp streams its pairs (512 bytes of weights, the pair's scales, the window's 64 activation
  bytes per token) through a ring of 4 stages in shared memory with `cp.async` 16-byte copies; the first stages are
  issued before the programmatic-dependent-launch wait, since weights do not depend on the previous kernel.
- **Assembly.** Within a block, warps add in warp order; across blocks, each writes its partial row tile to a
  workspace and the last to finish (a ticket counter) adds them in block order and writes the output. The order never
  depends on timing, so the result is the same bits every run.
- **Exactness for drafts.** Every token column goes through the same sequence of integer sums and float steps whatever
  the window's width, so a token's output in a window of 8 or 32 is bit for bit its output alone: drafted windows keep
  verifying exactly against plain decoding. (It is not bit for bit llama.cpp's MMVQ, which adds in another order;
  MMVQ stays as the reference and the fallback.)

## The conversion

At model load, on the CPU: each Q4_K tensor is rewritten into the three arrays (all threads of the pool, in chunks
through the pinned staging buffer) and uploaded; the GGUF file is untouched and nothing is written to disk. About a
second per few GB. The tensors of types the format does not cover yet stay on MMVQ / MMQ. `--exp tile_gemm=0` turns the
whole path off (the current kernels).

## Order of work and the measurements that decide it

1. **Baseline.** A copy kernel's GB/s on this card (the ceiling); MMVQ's GB/s on every matrix shape of Qwen3-8B and
   Llama-3.2-3B for 1 and 8 tokens; plain and drafted decode tok/s. The gap to the ceiling is what this can win.
2. **The instruction.** A micro-benchmark of `m16n8k32` u8 x s8 on sm_120 (the engine has no 8-bit integer `mma` yet;
   its tensor-core kernels use bf16).
3. **Q4_K tiles.** The repacker with a round-trip test (tiles back to Q4_K, byte equal); the kernel with tests against
   a float64 dequantized reference and bitwise equality of a column alone and in windows of 2..32; the kernel alone
   against MMVQ, per shape, for 1, 8, 16, 32 tokens.
4. **In the decoder.** Qwen3-8B, Llama-3B, Qwen2.5-1.5B: plain decode, drafted decode, answers with drafts identical to
   answers without.
5. **Q6_K** (Q4_K_M models keep some tensors in Q6_K), then Q5_K and Q8_0.
6. **Wide windows.** Windows of 16-32 tokens for tree drafts (several continuations checked in one window).

Targets, to be checked against step 1: one-token decode near 85-90% of the memory ceiling (Qwen3-8B Q4_K_M runs 58-61
tok/s today, about 70-75% of its ceiling of about 82), and a window of 32 tokens for little more than one.
