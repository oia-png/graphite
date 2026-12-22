# One expert executor in core

Status: the file path of the visits (core `ExpertTier::read_visit`, one pool of RAM places; Mistral 5 behind
`--exp file-path=N`), the read stream and the bus copies are written and wait for their A/B runs on the card. The
executor class is not built yet. Goal: every MoE model in Basalt runs its routed experts through one core executor that
chooses, per expert and per window, between the card's copy, a bus copy to the card, the CPU pool and the file, with
one policy. A model declares its routing and its expert formats; it no longer wires the tier itself. Driven by the user's target: a 95-125B MoE at 40 tok/s with 1M context on a 32 GB laptop with an
8 GB card and one RAM module.

## Today

- Core has the pieces: `ExpertTier::lookup` (where each expert is), `fetch` (bus copies to card slots, with an adaptive
  share between bus and CPU), `start_cpu_window` / `finish_cpu` (the CPU pool), `promote` (copies of experts a
  conversation keeps using), `read_visit` (a visit's file experts into RAM places), the peer card, the file tier.
- Each model glues them in its own session code, 200-600 lines each, and they differ:
  - ERNIE 5.5, DeepSeek 4.1, GLM 5 Next and Hy4 Flash use lookup, fetch, CPU and promote from the host, layer by layer;
    a lookup reads its file experts into RAM places and the CPU computes them there.
  - Mistral 5 uses a doorbell: the card's graph rings a host thread per layer, and the pool computes everything that is
    not on the card. The tier's lookups run a window late, on the serving thread while the next window runs.
  - Qwen4 has its own path.

## Measured on Mistral 5 Nano

- Per token: 280 expert lookups (28 layers, top-10 of 512). One MXFP4 blob is 3,342,336 bytes.
- Bus (`basalt-bench --hardware`): RAM read 32.2 GB/s, PCIe 5.0 x8, pinned host-to-device 15.6 GB/s. The pool's reads
  and the copy engine's reads share the one RAM module. SSD (`basalt-io-bench`, unbuffered, 2-4 blobs in flight):
  3.7 GB/s on the freshly written pack.
- Routing on healthy greedy text (2,458-row traces of looping answers gave 80% reuse and must not be used): 28-31% of a
  token's experts were used by the token before; one more window row adds 6.4-7.2 distinct experts a layer. Hit
  ceilings of a per-layer card cache of S slots, LRU / by use / oracle: 15 slots 34/38/54%, 30: 50/53/69%, 60: 67/69/81%.
  The engine's promotions reach 12-30%, so admitting every miss is worth about ten points, not a jump.
- Healthy decode (greedy, the drafter on, budget 10): 7.4-9.3 tok/s, 12-14% of lookups on the card.
- RAM places (out of sample on the same trace): 118 places a layer with the card's copies duplicated in RAM send 19.9%
  of lookups to the file (186 MB a token); 165 places and 15 exclusive card slots a layer, 12.1% (114 MB); the same
  places as one LRU pool over all layers, 8.6% (81 MB).
- Pinning on Windows: the RAM tier is pinned through host VMM up to min(host budget, (card free by NVML - 512 MiB) x
  24). A start alone on the card pins about 9 GiB; a start beside another process holding the card pins nothing.

## The file path of the visits (built)

Today a doorbell visit computes a file expert from the mapped pack, by page faults inside the pool's threads (about
1 GB/s), and the window-late lookup then reads the same expert again into a RAM place. With `visit_reads`:

- The visit starts the reads of its file experts first (`read_visit`): each takes a free place, else the place of an
  expert a card holds, else the least recently used place of any layer (the places are one pool), never one the visit
  uses or a copy reads (a queued promotion, a copy under way). The reads go out at once, unbuffered.
- The pool computes the visit's RAM experts meanwhile, then the file experts from their places once the reads land
  (another round if the visit's experts held every place). Same bytes, same kernels: exact.
- The lookups read nothing, so one owner writes the places; the visit drops the experts whose places it took from its
  view (`visit_evicted`), and a later visit reads them again.
- The experts section is not mapped (NTFS runs the unbuffered reads of a mapped file one at a time), and the file
  cache keeps no floor beside the tier (at least 4 GiB before): that RAM goes to places.
- Steps, each behind the A/B gate: 1 visit reads, each layer's own places, the floor kept; 2 without the floor; 3 one
  pool of places; 4 the places of experts a card holds give way first.

The decode fault this path removes: on the old path a window-late lookup gives a file expert the place of a least
recently used expert and starts its read at once, while the window in flight may route to that expert and have the
pool compute it from the place being overwritten (Mistral 5: NaN mid-answer at spec 0 with the automatic budget). With
visit reads the visits own the places: the lookups move none, a visit takes a place only on the doorbell's thread and
never one it uses, so the old path's layer locks are off (`--exp race-lock=0` brings the race back on the old path for
the A/B, `--exp split-stage=1` the slow unbuffered refills that widened it). Test: expert_tier_visit_reads_test.

`ExpertTierSpec::split_stage` says that a tier is one card's stage of a `--gpu-mode split` (its RAM share, refills
around the file cache with no budget given); `profile_layers` alone only slices the expert profile. Mistral's spec 0
set profile_layers and was taken for a split stage.

Not measured yet: no state of this path has an A/B.

## The read stream (built, off by default)

The reads of a visit are one stream of pieces (`core::FileReads`): blobs queue in an urgent lane (a visit waits for
them) and a later lane (reads ahead of need), and the reader keeps up to `depth` pieces in flight from the head of the
lanes, the first blob whole before the second. With visit reads:

- `--exp read-landed=1`: the pool computes a visit's file experts as they land (`ExpertTier::await_visit`) while the
  drive reads the others, not once all of them have. Same bytes, same kernels: exact.
- `--exp read-depth=N`, `--exp read-piece=KIB`: the pieces in flight (32) and their size (1024).
- `--exp read-ahead=N,ahead-layers=D`: at each visit, up to N predicted file experts of each of the next D layers
  queue in the later lane. The visit they were read for takes the ones that landed as RAM experts, waits for the ones
  under way and takes the queued ones it does not need back (`take_ahead`).

What bounds the pieces and the queue, from `basalt-io-bench` on the pack (1 MiB pieces, blobs of 3.34 MB):

- From below, the bytes in flight must cover the drive's rate times the time a read takes, or the drive idles between
  reads. One blob alone (four pieces) takes 1.53 ms, 2.2 GB/s; two in flight run at 3.7 GB/s. So a visit with a single
  file expert does not fill the drive with 1 MiB pieces; the piece must be small enough that one blob does.
- From above, a piece in flight cannot be called back. Past two blobs the rate does not grow (3.7 GB/s at two and
  four, 3.4 at eight) but a blob's own time does: 1.8, 3.6, 7.9 ms. All blobs in flight land together at the end,
  so starting on the landed ones needs a depth of about one or two blobs (4-8 pieces of 1 MiB).
- The later lane has its own bound, 2 MiB in flight: what an urgent read finds ahead of it, about half a millisecond.
- The piece's own floor is the 4 KiB alignment and the cost of a request (`--piece-kib` of the bench shows it).

What it can buy on Mistral 5 Nano, computed from the healthy trace (one LRU pool of places), not measured:

| places a layer | file experts a token | beyond a visit's first | visits with exactly one |
|---|---|---|---|
| 118 | 52.4 (175 MB) | 31.6 | 26% |
| 168 | 32.0 (107 MB) | 15.5 | 29% |

- Starting on landed experts saves at most the pool's time for the experts beyond the first, about 0.12 ms each: 3.8
  ms a token at 118 places, 1.9 at 168.
- If smaller pieces bring a single blob to the drive's full rate, each one-expert visit saves about 0.6 ms: 4-5 ms a
  token.
- Reading ahead does not pay with a predictor that costs nothing. The last token's experts and the most looked up
  ones (`predict_reads`): 0-5% of the misses gone at 118 places, at most 2% at 168, while the file reads grow by half
  to three times. A table of which experts follow which from one layer to the next: one guess a layer
  finds 10% of the misses, 74 MB read in vain for 17 useful; four guesses 26%, 318 for 43. The later lane is there for
  the learned lookahead (S3), whose guesses go to the same `read_ahead`; until then `read-ahead` stays 0.
- The stream does not cross the end of a window: the tables take the places there, so settle waits for the blobs under
  way (one or two, since the visits take the rest back).

## Bus copies in decode (built, off by default)

`--exp expert-bus=1`: of a visit's experts in RAM places, the doorbell's host sends a share over the bus while the pool
computes the rest. Each goes into a card slot the tier gives way (`ExpertTier::claim_now`, the copy stays for the next
windows) or into one of 16 slots of the bus's own; the card computes them on a side stream once they landed and the
merge leaves their pairs. The share is measured: it grows when the bus was idle as the pool joined and shrinks when it
was still copying (`core::policy::update_bus_share`). File experts always stay the pool's.

The two sides do not give the same bits. The card's kernel rounds an expert's inputs to Q8_1 and the pool's to Q8_0, and
they add their sums in different orders; each stays within its rounding of the float reference (rel 2e-2 in
native_expert_parity --gateless, which now holds them to that against each other too). So an answer depends on where
each expert is computed, as it already does with the card's copies, and with a measured split it depends on timing:
two greedy runs may part. The gate is therefore not equal text against the bus off, but:

1. native_expert_parity_gateless passes on the card.
2. With `bus-share=PERCENT` (the split stands, nothing measured) and a frozen placement, two runs give the same text: no
   copy is read before it landed and no slot changes under a window.
3. Fed the picks of a run without the bus, the top-1 agreement and the KLD per step are no worse than between two
   placements without it (more card copies against fewer).

What it can buy: the pool alone reads RAM at 27-32 GB/s, and one RAM module gives 32 to the pool and the copy engine
together. Once the visits no longer fault the file in, about 190-210 RAM experts a token are 24-26 ms of the pool at
27 GB/s and 20-22 at the module's limit, so the split itself saves about 4 ms a token at best, and nothing if the
pool already runs at the limit. The copies that stay on the card (admission, S5) are the larger part of its worth.

## The executor

`core::ExpertExecutor`, one per model instance, over the existing `ExpertTier`:

```
struct ExpertCall {            // one layer of one window
    int layer, rows, k;
    const int32_t* ids;        // [rows * k] routed experts, -1 = none
    const float* gates;        // [rows * k] their weights
    const void* x;             // the rows' expert input on the card (and its host mirror for the CPU)
    float* out;                // [rows * k * width] each pair's output, merged by the model
    uint8_t row_limit;         // rows past this one may be dropped (drafts), see truncation
};
```

- `plan(call)`: lookup and placement for every distinct expert of the window: card copy; bus copy (pinned RAM expert,
  copied to a spare slot on the copy stream); CPU (RAM, or the file read into a place at the visit); peer.
- `launch(call)`: starts the reads and copies, rings the CPU pool, and launches the card's own experts.
- `finish(call)`: the merge point. Every pair's output is in `out`.
- `learn(call, kept_rows)`: stamps, admissions, the uses that drive the bus/CPU split and the copy cache.
- Two sync styles behind the same calls: **host-driven** (the host runs each layer, as ERNIE does today) and
  **graph-driven** (the doorbell style, where the card's graph rings a host thread, as Mistral does today).

## Policy, in order of what it buys (healthy text)

1. **The file path (exact):** file experts read once, around the cache, into places of one pool; the card's experts'
   places reused. At about 81 MB a token and 3.5 GB/s the drive takes about 23 ms a token instead of about 170.
2. **Bus copies in decode (exact weights, not the same bits):** then the token is bound by the pool's RAM experts;
   part of them goes over the bus to card slots and the card computes them in the same window (above: about 4 ms at best).
3. **Lookahead for file experts (exact):** the next layer's router on this layer's input predicts its experts; the
   predicted file experts are read a layer early (`docs/design/expert-lookahead.md`).
4. **Admission:** every expert the pool computes is copied to the card for the next window (about ten points of
   hits at 15 slots).
5. **Drafter windows:** a row costs 6-7 new experts a layer, so the window policy must choose width 1 when rows cost
   this much.

## Steps and gates

- **S0:** done (above).
- **S1, the file path:** built; gate: greedy text identical at a fixed placement (exactness traces at
  `--diag-tier-ram 120 --diag-tier-vram 12 --diag-tier-frozen`), and faster decode on healthy greedy text at the
  default budget and at `--resident-budget-gib 11`. Then it becomes Mistral's default and the old path goes.
- **S2:** exclusive card slots with a card-to-host copy when an expert leaves the card, if experts the card dropped
  are read again often.
- **S3:** lookahead for file experts; **S4:** bus copies; **S5:** admission; **S6:** the executor class, Mistral then
  ERNIE moved onto it (bit-identical greedy traces at a frozen tier).

The core's own fix for the same race (ExpertTierSpec::reads_after_window, graphite-0100: a late lookup only promises
its reads, which start once issue_after has waited on the host for the window's merge of the layer) stays off for
Mistral 5 here: the doorbell's layer locks already keep the old path's reads off the window's places, and its
issue_copies holds tier_mu, so a host wait for a merge there would stall a visit that needs tier_mu (the bus pass) and
with it the merge. With visit reads no lookup reads at all, so neither is needed.

## Room on the card (Mistral 5 Nano, from the pack's tensor list)

The 4.20 GiB of weights besides the experts: gdp_in 1.74 GiB (32 mixers, 8-bit), the output head 0.77 GiB (8-bit),
the shared experts 0.68, dense MLP 0.29, latent projections 0.25, attention 0.21, gdp_out 0.14, routers 0.08. All are
the pack's own precision. The MTP block costs about 0.18 GiB with its expert copies and draft head (12 -> 14 copies a
layer). The plan: about 24 copies a layer with drafts off; the reserve stays at 512 MiB until a run at less shows no
spill with the desktop open.

A screened exact head (not started; after the RAM rate is settled) would free about 0.55 GiB: the card keeps a 2-bit
copy of every head row and, per row, the norm of its error e_i = w_i - w~_i (by 32-value blocks for a tighter bound);
the exact 8-bit rows stay in RAM. For a hidden state h the screen gives z~_i and the bound |z_i - z~_i| <= b_i =
sum over blocks of |e_i,blk| |h_blk|. Greedy is exact: every row whose upper bound z~_i + b_i reaches the best lower
bound max_j (z~_j - b_j) is scored exactly from its 8-bit row; no other row can be the largest. Sampling needs more
than the largest: top-k and top-p need the exact logits of every row whose bound reaches the cutoff (the candidate
set grows until the rest cannot cross it), and plain temperature sampling is exact by rejection: draw i with weight
exp((z~_i + b_i) / T), score it exactly, keep it with probability exp((z_i - z~_i - b_i) / T), else draw again (no
normalizer needed). The cost is the exact rows read per token; it is worth it only if the screen's bounds keep the
candidate set to tens of rows.

## RAM kinds (host_ram_probe, 2 GiB buffers, 15 threads)

The CPU reads every pinned kind at 30-35 GB/s (host VMM 30.7, cudaHostAlloc 30.6, malloc + cudaHostRegister 35.4,
pageable 31.5; write-combined 4.2 as the known bad case), so the pool's 3-7 GB/s is not a memory limit. The card
copies from host VMM at 12.8 GB/s, from cudaHostAlloc at 17.9 and from registered malloc at 18.8 (pageable 8.0):
the RAM tier's host VMM costs the copies about 30%.

`--exp ram-kind=N` picks the kind of every RAM tier (`core::RamKind`, for the tiers and for Qwen4's cache complement):

- 0, host VMM as before; 1, cudaHostAlloc. Both are pinned as they are allocated and share one account: at most
  min(the shared-memory budget less a reserve, (card free by NVML - 512 MiB) x 24), about 9 GiB on this machine. The
  spans past it are pageable. So 0 against 1 pins the same bytes and compares only the copy rate.
- 2, ordinary memory registered with the driver after the read, bounded by the shared-memory budget alone, which is the
  larger bound. More of the tier may come out pinned, so against 0 it changes two things at once; the start logs what
  each kind pinned ("CUDA-pinned through"). A driver that no longer allocates after the pinning ends the start.

The kind changes no byte of an expert and no kernel. It pays only through copies to the card (promotions, the bus): at
the 12-30% of lookups the card answers it is worth little, with the bus copies on more. Test: host_registration_test
(the three kinds on every card).

## Open questions

- Copies compete with the card's own memory traffic (dense weights 4.2 GiB a token); the copy engine is separate.
- Only about 9 GiB of the RAM tier is pinned on Windows: places in pageable spans are copied to the card through the
  driver's staging. Places of experts likely to go to the card should be the pinned ones.

## Lent slots taken back in decode (ruled out)

`takes back 0.00 of its 0.18 GiB lent` is not a lost chance: the card has no room for them any more. In 11 runs with
the 512 MiB reserve, 15 take-backs that returned nothing had 227 MiB lent out on average and found 65 MiB free above
the reserve (8 to 129). A whole 128 MiB segment fitted once. What took the room is not logged; grown caches and the
kernel modules loaded meanwhile are the likely takers.

- With segments fine enough to use all of it, 65 MiB are 20 experts, 0.7 slots a layer: about 2 more lookups a token
  on the card (one point of hits a slot, the slope between 15 and 30 slots), 0.3 ms.
- Every lent slot back would be 2.5 a layer, 0.9 ms a token, and there is no memory for it.
- One run, with the drafter on, lent the whole arena, took back 3 of 12 slots a layer and then ran with 357 MiB free
  above the reserve. Reclaim keeps the kernel modules' room free, and nothing took it afterwards in that run; in
  another the free memory did fall by about that much. If this shows up again, that room is the place to look.
- With visit reads the prompt runs in decode windows and lends nothing; only a growing cache does.
