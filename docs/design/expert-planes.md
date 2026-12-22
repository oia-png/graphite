# Expert planes: MXFP4 experts split into a base and a refinement

Status: design, nothing built. The user's idea (2026-12-21): keep the "bare" weights of the experts in fast memory and
fetch the rest of each weight from the SSD only when it is needed. Published systems that do this: MoE-Lego (ATC 2026,
bit-plane experts), SliceMoE (arXiv 2512.12990, bit-sliced expert cache), HOBBIT (arXiv 2411.01433, low-precision
stand-ins for unimportant missing experts), APRO-MoE (arXiv 2612.16084, a resident low-precision base for every expert
and refinement bits read from the SSD for the important ones).

## Where Mistral 5 Nano stands on a 32 GB laptop with an 8 GB card (measured 2026-12-21)

- Experts: 28 layers x 512, plus the MTP block's 512. One expert blob is 3,342,336 bytes: 6,291,456 E2M1 codes and one
  E8M0 scale per 32 codes (4.25 bits a weight). All experts: 46.2 GiB.
- Placement, automatic: RAM 169 experts a layer, file (SSD) 343, VRAM copies 15. With `--resident-budget-gib 11`: RAM 126.
- Decode without the drafter: 18.1 tok/s (conv), 19.0 (prose); 41-53% of expert lookups hit the VRAM copies.
- Prompt: 64 tok/s on 15K tokens. The chunked prompt path needs two whole layers of experts staged on the card (about
  3.4 GB); the card is 3.7 GB short, so the prompt is read in 16-row decode windows.
- SSD, random expert-sized unbuffered reads: 3.3-3.7 GB/s on the freshly written Mistral pack, 1.9-2.4 GB/s on an older
  pack (QLC drive without DRAM; recently written data still sits in its SLC cache).
- **Where decode time goes (the tier's final report):** the CPU pool computes 58-87% of expert lookups and reads about
  800 MB of expert weights a token; the file tier is 8-17% of lookups. A warm run (the pack's pages left in the OS file
  cache by the run before) promotes about 2,000 experts to the card, gets 42% VRAM hits and the pool runs at 12.4 GB/s:
  18 tok/s. A cold run gets 20% VRAM hits and 6.8 GB/s: 8.6 tok/s. So the bytes the CPU reads decide decode speed; the SSD
  is part of it, not all of it.
- **Two engine faults seen on this machine:** the RAM guard counts the pack's own mapped file pages as other programs and
  stops a second request while 1.8 GB are still free (worked around with `--ram-reserve-mib 1024`); and an engine whose
  request was stopped can keep running after `basalt-bench` exits, holding VRAM, so the next start pins nothing.

## A nested code for E2M1

The 16 E2M1 values are 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives. The code is already nested: bit 3 is the sign
and bit 2, the high exponent bit, says the magnitude is 2 or more. So the top two bits `sign | big` split the values into
the bins {0, 0.5, 1, 1.5} and {2, 3, 4, 6}, and the low two bits `sub` pick one of the four magnitudes of the bin. No
re-indexing is needed. Then:

- **Base plane:** `sign | big`, 2 bits a weight. It decodes alone as `+-c[big] x scale`, with two magnitudes `c[0]`, `c[1]`
  stored per output row (FP16; the mean magnitude of the row's codes in each bin), as APRO-MoE's row codebooks do.
- **Refinement plane:** `sub`, 2 bits a weight. Base and refinement side by side are the original E2M1 code, so the
  full-precision result is bit-for-bit today's.
- **Sizes per expert:** scales and row magnitudes plus the base plane: 1.77 MB; refinement plane: 1.57 MB.
- **Layout:** each expert blob becomes `[scales + row magnitudes | base plane | refinement plane]`, so a base read is one
  contiguous 1.77 MB read and a full read is the whole 3.34 MB blob, as today.

## What fits in 32 GB

- **APRO-MoE's premise, a resident base for every expert, does not fit here.** The base of all 28 x 512 experts is 25.4 GB;
  with Windows, the user's programs and the engine's own pages, about 18-21 GB of RAM are free for experts.
- **With a second 32 GB module** the full 4-bit set (46.2 GiB) nearly fits in RAM. Mistral would then need no planes at all.
- So on this machine the planes are a way to **read less from the SSD**, not a way to hold everything.

## Uses, in order of risk

1. **A drafter that costs nothing (exact).** The release's MTP drafter already runs only the experts on the card
   (`moe_start(..., ring=false)`: those in RAM add nothing to a draft). Its cost is in verification: each extra row of a
   window brings about 10 more experts a layer, mostly computed by the CPU pool. Two exact fixes: (a) **miss-aware
   truncation**: while a window runs its layers, a draft row whose new off-card experts would cost more than its chance of
   acceptance is worth is dropped from the off-card work (and every row after it is rejected), so a window never costs
   much more than its anchor alone; (b) **base-plane verification is not allowed** (it would change the output), but the
   draft rows themselves may compute missing experts from base planes to raise acceptance.
2. **Lossy decode (HOBBIT-like).** On a miss, an expert whose gate weight is small is computed from its base plane only.
   This halves the SSD bytes for those misses. The output changes, so it ships only behind a flag and a quality gate.
3. **Lossy prompt read.** In prompt chunks, file-tier experts read only their base plane. This halves the SSD bytes per
   chunk; the K/V cells change, so the same quality gate applies.
4. **Not planes but related: a prompt path that fits 8 GB.** Stream each layer's off-card experts through a small ring of
   staging slots (groups of 32-64 experts, double-buffered, about 0.2-0.4 GB) instead of staging two whole layers. Chunks
   can then be 4-16K rows, and each chunk passes over the SSD once. This is exact and probably the biggest single win for
   Mistral's prompt read (64 tok/s now).

## Row fingerprints (the user's idea: keep the scales and the expert's address resident, load only the codes)

An MXFP4 block is 17 bytes, one E8M0 scale and 16 bytes of codes, so the scales are 5.9% of an expert (196,608 of
3,342,336 bytes). Kept resident for every expert they would take 2.6 GiB and make each load 5.9% lighter. That trade is
about even: the same 2.6 GiB hold about 830 whole experts in RAM.

The scales themselves, measured on 200 random experts of the Mistral 5 pack (`experiments/basalt/scale_stats.mjs`):

| Blocks | up | down |
| --- | ---: | ---: |
| at least 4 times below the expert's largest scale | 56% | 79% |
| at least 16 times below the expert's largest scale | 2.8% | 27.6% |
| at least 4 times below their row's largest scale | 0.6% | 3% |

10.8% of the codes are zero. So the scale is nearly constant along a row and varies across rows.

- **The useful form is one byte per row:** the row's largest scale, 4,864 bytes an expert and about 70 MB for the whole
  model. That fits even on the card.
- **Use for HOBBIT:** before an expert is loaded, gate weight x row magnitudes x the input's magnitude bounds the
  expert's contribution, so the policy can choose between base and full precision without loading anything.
- **Use for partial loading (lossy):** quiet down rows (27.6% of the down blocks are 16 times below the loudest) need not
  be loaded. That saves up to about 14% of an expert's bytes and ships only behind the same quality gate.

## Steps and gates

- **S0, measure (no engine change beyond a diagnostic):** the share of decode lookups served by VRAM, RAM and the file;
  how much of the gate mass the lowest 3-5 of the 10 chosen experts carry. Via the route tap of the expert-lookahead
  work, given a Mistral hook. Gate for uses 2-3: the file tier serves at least 25% of lookups and the lowest 5 experts
  carry at most 25% of the gate mass.
- **S1, quality probe without new kernels:** a C++ tool writes a copy of the pack in which every code of a chosen set of
  experts is replaced by its bin's representative E2M1 code (fixed representatives, so this underestimates the row
  magnitudes' quality). Run `basalt-bench` decode fixtures and one context-bench set against the original pack. Gate: at
  least 99% top-1 agreement on the fixtures and context-bench accuracy within its interval.
- **S2, pack v2 with planes:** a C++ repack tool (about 46 GiB written; 250 GB are free) and a loader that can read the base
  plane alone.
- **S3, kernels:** the GPU expert kernels and the CPU pool decode two planes (exact) or the base alone (row magnitudes).
- **S4, policy:** which misses get the base only, from accumulated gate weight (APRO-MoE's signal), with a flag
  `--expert-planes off|draft|decode|prompt` (default off).
- **Use 1** goes first, in the Mistral MTP drafter: `--spec-resident-only` (draft routing over resident experts), measured
  with the alternating spec A/B (`basalt\mistral_ab.ps1`).
- **Use 4** is its own design once use 1 is measured.

## Open questions

- Does the release's MTP block accept a top-k restricted to resident experts without a large acceptance drop? S0 and the
  A/B answer this.
- Row magnitudes vs fixed representatives: how much quality the base gains from per-row `c[0]`, `c[1]`.
- The drive's SLC cache: the Mistral pack's 3.5 GB/s will likely fall toward 2 GB/s once the drive folds it into QLC;
  every SSD-bound estimate here should be rechecked then.
