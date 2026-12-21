# Expert lookahead and the SSD + GPU tier: design

Status: step 1 built (the tap, the evaluator, the drive bench); step 2 measured on Qwen4-35B-A3B
([measured](#measured-qwen4-35b-a3b)), which says no lookahead engine work for it yet. It works for every MoE model the
engine runs: a model gives data and one call in its forward pass; core owns the predictor, the reads, the ring, the card
slots and the fallback.
Upstream keeps expert placement in core (`core::ExpertTier`, `ExpertCache`, `FileReads`, `PeerExperts`); lookahead
extends that code and adds no per-model path.

## What it does

Each MoE layer's router is a small matrix that already lives on the card (Qwen4-35B-A3B: 256 x 2048 BF16, 1 MiB a
layer). At visit N, the vector its router reads (the **input**) is also fed to the routers of visits N+1 .. N+D; their
top-k is a **prediction** of the experts those visits will pick. The experts the card does not hold are then read early,
from the SSD into a small pinned **ring** in RAM and from the ring into **lookahead slots** on the card, while visits
N .. N+D-1 compute. When visit N+D runs, its router decides as always: an expert that landed is read from its slot,
any other takes today's path. A prediction only moves bytes and never feeds the routing; a wrong guess costs SSD time,
never an answer.

The **SSD + GPU mode** builds on it: the experts' homes are the card cache and the model file, RAM holds only the ring
(no copy of the experts), so a model larger than RAM runs, and so does a machine with little RAM.

A **visit** is one run of an MoE layer in forward order: a model's MoE layers in order, or Inkling 2's 48 looped visits.
A dense layer is not a visit.

**Lookahead hides latency; it adds no bandwidth.** The limits for one token:

    t_token >= max( t_gpu,  bytes_ssd / B_ssd,  bytes_bus / B_bus )
    bytes_ssd = (real misses + wrong guesses) x blob bytes

Without lookahead every layer also waits for the reads of its own misses; at distance D a read has D x t_layer to land.
Qwen4-35B-A3B on the target laptop, assuming 5 GB/s sustained until the drive is measured: 460 us a layer carries
2.3 MB from the SSD, 1.3 experts of 1.77 MB. The card cache today (about 1150 experts, 60-77% hits) misses 1.8-3.2
experts a layer, which is SSD-bound at 22-38 tok/s even with perfect guesses; holding 54 tok/s from the SSD alone needs
at least 84% hits. The bus (1.77 MB in 90 us, about 20 GB/s) is not the limit; every SSD byte crosses RAM twice (DMA in,
DMA out), which single-channel DDR5 carries. So the card cache's hit rate decides the mode, and prediction decides
whether its reads overlap the compute.

## Prior art in the tree (per model, unmeasured)

qwen4exp guesses layer l+1 from layer l's FFN input three times: the prompt's `copy_ahead` (`prefill/routing.cpp`,
`prefill/ahead.cpp`), the peer card's L2 warm-up `dm_warm` with int8 routers (`kernels/dec_moe_ring.cuh`), the CPU pool's
`CpuWarm` with 4-bit routers (`decode/verify/cpu_warm.*`). inkling2 runs the next visit's router on this visit's input
and prefetches 8 experts into L2 on cards with 64 MiB of L2 or more (`session_forward.cpp`). ernie55 predicts DSpark
stage s+1's routing from stage s and warms the CPU pool (`dspark_internal.hpp`). Prompts already stream every expert
ahead (hy4flash's ring, deepseek41's read-ahead, gemma4 and mistral5 staging two layers ahead) and need no prediction.
`ExpertSource::prefetch` exists and nothing calls it. No doc reports how often any of these guesses is right.

## Inventory

| Model (dir) | Visits x experts, top-k, shared | Selection (weights) | Router input, width | Routed expert blob | Experts reach the GPU today |
| --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B (qwen4exp) | 40 x 256, top-8, 1 shared; MTP has its own router | softmax top-k; no bias, no groups (renormalized) | `mixed`: the FFN hyper-connection read of 4 streams (per-stream norm, low-rank sigmoid gate, mean), 2048 | NVFP4 [gate\|up\|down] + 16 B tail, 1,769,488 B; 16.9 GiB | own tier: `ExpertCache` slots, `FileExpertSource` (pinned complement or mmap = the SSD tier), CPU pool via mapped ring; device plan when all resident, else `dec_moe_route` rings |
| Qwen3.8-Flash-Next (qwen4exp) | 48 x 512, top-10, 1 shared | as above | as above, 2560 | NVFP4, 2,764,816 B; 63.3 GiB | as above |
| Qwen3.6-35B-A3B (qwen35, src/dense) | 40 x 256, top-8, 1 shared; MTP | softmax top-k (renormalized) | RMSNorm of the single residual, 2048 | NVFP4, 1,769,616 B; 16.9 GiB | all experts in VRAM, one card; no tier, no CPU path |
| DeepSeek-V4.1-Flash (deepseek41) | 40 x 384, top-6, 1 shared; DSpark routers | sqrt(softplus) + selection bias (unbiased weights, renormalized x 1.5); picture rows another bias | mHC collapse of 4 streams with the attention sublayer's coefficients, RMSNorm, 5120 | MXFP4, 18,800,640 B; 268.9 GiB | core `ExpertTier`: card homes/copies, peers, pinned RAM, file -> RAM -> CPU; ids to host every layer (`await_ids`) |
| GLM-5.3-Flash (glm5next) | 42 x 288 (3 dense first), top-8, 1 shared; MTP block | sigmoid + bias (renormalized x 2.5); group count must be 1 | mHC (FFN's own Sinkhorn mix) of 4 streams, RMSNorm, 4096 | UD-IQ1_S ~6.6 MiB, NVFP4 14,155,792 B; 78 GiB | core `ExpertTier`, RAM homes + card copies; ids D2H + sync every layer |
| Mistral 5 Nano (mistral5) | 28 x 512 (of 72 sublayers), top-10, 1 shared; MTP | sigmoid + bias (renormalized x routed scale) | fixed sigmoid mix of 3 streams + RMSNorm, read **before** the block's mixer, 3072 (experts in a 768 latent) | MXFP4 [up\|down], 3,342,336 B; 44.6 GiB | core `ExpertTier` via `TierExperts`: device plan from a blob table, off-card pairs to the CPU by doorbell; tier moves a window late |
| ERNIE-5.5-Flash (ernie55) | 42 x 512 (1 dense first), top-10, 1 shared; DSpark | two routers: sigmoid(l0) + sigmoid(l1) + bias (renormalized x per-expert scale) | mHC of 4 streams + RMSNorm, 4096 (experts in a 2048 latent) | MXFP4, 6,684,672 B; 133.9 GiB | core `ExpertTier`, host-planned (`await_ids`, `moe_group`) |
| Hy4-flash (hy4flash) | 41 x 512 (1 dense first), top-16, 1 shared | sigmoid + bias (renormalized x scale) | mHC of 4 streams + RMSNorm, 3072 (1536 latent); Engram rows at layers 1, 11, 21, 31 | NVFP4 + tail, 3,981,328 B; 77.8 GiB | core `ExpertTier`, host-planned; decode file -> RAM -> CPU |
| Inkling 2 Mini (inkling2) | 48 visits of 24 layers (6 + 12 x 3 + 6) x 128, top-8, no shared | sigmoid + bias (renormalized x route scale) | block attention-residual mix (+ loop messages), RMSNorm, 2304 | NVFP4 4,478,992 B (layers 0-19), MXFP8 8,211,456 B (20-23); ~14.6 GiB | own placement: device range + `blob_table`, spill to pinned RAM, CPU for RAM experts; no file tier |
| Gemma 4 26B-A4B (gemma4) | 30 x 128, top-8, no shared (a dense MLP beside) | softmax, no bias (renormalized over the 8) | unweighted RMS of the residual after attention, 2816 | NVFP4 + tail, 3,345,424 B; ~12 GiB | core `ExpertTier` via `TierExperts` (`keep_homes`): card + pinned RAM, device plan, CPU by doorbell, a window late |

Muse Glimmer is dense; the decoder adapter refuses MoE. Every rule above is one description: a gate (softmax, sigmoid,
sqrt-softplus, or ERNIE's two-router sum), an optional selection-only bias, k, and a renormalization; renormalization and
weight scales do not change the ranking. No model uses group-limited selection; the rule keeps a group field for one that
will.

What makes prediction harder: a layer-specific read of several streams (qwen4exp, deepseek41, glm5next, ernie55,
hy4flash), so layer N's input is not what layer N+d's read would make of the same streams; recurrent state between layers
(GDN, KDA, DeltaProduct); token-history inputs (Engram, PLE); Inkling 2's loops, which revisit a router three times a
token. Mistral 5 is the easy case: it reads its router input before the block's mixer, so even visit N's own routing is
known one mixer early. The lossy flags (`--route-prior`, `--route-tail-skip`) make selection depend on residency; the
predictor ignores them and predicts the unbiased choice.

## What a model provides (`include/basalt/core/expert_lookahead.hpp`)

    struct RouteRule {                  // data, no code: every rule in the inventory
        enum class Gate { Softmax, Sigmoid, SqrtSoftplus, SigmoidPair } gate;
        int n_expert, top_k;
        int groups = 1, top_groups = 1; // group-limited selection (none in the tree today)
    };
    struct LookaheadVisit {
        int tier_layer;                 // the layer's index in its expert tier (Inkling 2: the visited layer)
        const void* router; WeightKind kind;   // on the card: [n_expert (x2 for SigmoidPair)][n_in], BF16 or F32
        const float* bias;              // the selection-only bias on the card, or null
        int n_in;                       // the width the router reads
        RouteRule rule;
    };

`LookaheadSpec{visits, per_token}` is filled once at load. The forward makes one call,
`lookahead.input(visit, x, rows, stream)`, where the model's router reads `x`, captured into the graphs like any other
launch. It is the point the tap (step 1) records, so the adapter work is done once for both. Optional, phase 2:
`router_input_for(visit + d, streams, out)` applies visit N+d's own read to the current streams, only for a multi-stream
model whose distance-1 accuracy fails with the plain input. No router copy is needed: every model keeps its routers on
the card; an int8 copy (qwen4exp's `dm_warm` has one) halves the predictor's reads.

## What core owns

1. **`RoutePredictor`**: one kernel on a side stream (a fork/join inside the captured graph, never a sync). For visit N's
   input it computes the logits of N+1 .. N+D as one multi-segment GEMV, selects by `RouteRule`, and keeps the top
   k' = k + slack ids with their gate scores. The record (token sequence, visit, distance, ids, scores) goes to a mapped
   host ring the host reads without a sync. A window of T rows takes the union over its rows, ranked by summed score.
   Qwen4-35B-A3B at D = 3 reads 120 MiB of routers a token, about 0.3 ms of an 18 ms token (half with int8 routers).
2. **`ExpertStream`**, one host thread: a priority queue by distance (nearest first), then score. It skips experts the
   card holds or that are in flight. A refinement replaces a visit's queued guesses, and a guess the real routing refuted
   is dropped before submission: only `--expert-io-depth` reads are on the drive at a time. Reads go through
   `platform::DirectFile` (Windows IOCP with `FILE_FLAG_NO_BUFFERING`, Linux io_uring with `O_DIRECT`) in 1 MiB pieces
   rounded out to 4 KiB. The experts section is 2 MiB-aligned, but a blob of 1,769,488 B starts off a page boundary, so
   a ring slot keeps the blob's offset inside it.
3. **The pinned ring**: slots of the largest blob plus 8 KiB, states free -> reading -> read -> copying -> landed ->
   free. A slot is freed once its copy event passed, or once the CPU computed from it. In this mode the ring is also the
   CPU's blob source (an `ExpertSource`, so qwen4exp's pool reads it unchanged).
4. **Lookahead slots on the card**: a scratch pool beside the cache, like `ExpertTierSpec::fetch_scratch`. An expert is
   published only after it lands: the copy stream writes the table entry behind the blob's bytes in stream order (the
   blob table of a device-planned model), or the next `lookup` answers it (`Lookup.dev`, host-planned), so a kernel sees
   an expert complete or absent, never half-written. A slot is reused only after the main stream passed the visit it was
   fetched for (an event). Nothing is evicted inside a window: promotions into permanent cache slots and evictions stay
   where the tiers make them today (`promote` for host-planned models, the window boundary for gemma4, mistral5 and
   qwen4exp). An expert that landed and was used counts as a use (`admit_uses`) and can swap roles with its victim's
   slot without a copy when both live in one arena. A victim is never an expert predicted for the next D visits.
5. **The fallback**, per expert at its visit: landed on the card -> the GPU; in the ring -> the CPU from the ring, or a
   bus copy now, picked by `ExpertTier::bus_by_rows`'s rate model; read in flight -> it joins the CPU's share once read;
   never asked for -> read at the front of the queue, then as "in the ring". The GPU never waits on the SSD: a
   device-planned model already sends off-card pairs to the CPU by doorbell. The bytes and the kernels are today's; as
   with any placement change today (`--reproducible`), only which path computes an expert can differ.
6. **The token table**: visits 0 .. D-1 have no earlier visit in their own token. A table from token id to the hottest
   experts of each of those visits, learned online with decaying counts (or built from the tap and shipped beside the
   expert profile), is read when a token is sampled, or for the top two logits before sampling ends. The previous token's
   set for the same visit is the free baseline. Early layers also keep more permanent slots (`layer_weights`, as hy4flash
   does).
7. **Both expert systems**: qwen4exp's `ExpertCache` + `FileExpertSource` and core `ExpertTier` each answer one small
   `Residency` view (card slot or none, a layer's slot table) and accept lookahead slots. The predictor, the stream and
   the ring are shared, so a fix reaches both (gpu-memory.md: "A fix in one does not reach the other").

## The SSD + GPU mode

One set of flags for every model that implements the hooks: rows in `data/flags.toml` (`models = [...]`), the same names
as config keys under `engine`, no environment variables.

| Flag | Default | What it does |
| --- | --- | --- |
| `--expert-lookahead N` | 0 (off) until step 2's numbers; then `auto`, per model from its measured table | Visits ahead the routers run. |
| `--expert-lookahead-slack S` | `auto` (k/2) | Extra guesses per visit beyond k. |
| `--file-experts cpu\|gpu` | `cpu` (today) | `gpu`: experts the card does not hold come from the file through the ring onto the card (SSD + GPU). The pack is not mapped, and the RAM tier is off unless `--resident-budget-gib N` is given; then it is a second level whose predicted misses also cross the bus early. |
| `--expert-ring-mib N` | `auto`: 2 x (D+1) x (k + slack) x largest blob, 64 MiB to 1 GiB | The pinned ring; Qwen4-35B-A3B at D = 3 takes about 170 MiB. |
| `--expert-io-depth N` | 32 | Reads on the drive at a time. |
| `--diag-route-tap DIR` | off | The measuring tap (below). Changes timing, never results. |

The RAM tier (`--resident-budget-gib`) and CPU compute stay; `--file-experts cpu` is today's engine. With lookahead on
and a RAM tier, a predicted RAM-held miss is copied over the bus during the layers before it: the case where on-demand
bus fetches lost 14-25% to the CPU, because the copy sat on the critical path. The CPU warm-ups (`CpuWarm`, ERNIE's
`warm_next`) take the predictor's records instead of scoring routers themselves. Peer cards come after the main card.
Prompts are unchanged (they stream every expert already); short prompt tails run as decode windows and get lookahead.

Memory: VRAM holds the dense weights, the caches, the permanent slots, the lookahead slots ((D+1) x (k + slack) blobs,
85 MB for Qwen4-35B-A3B at D = 3) and the predictor's scratch. `--expert-cache auto` takes the lookahead slots off the
top; an exact `--expert-cache N` counts them beside N. RAM holds the ring and the engine's own buffers. In `gpu` mode no
expert copy is pinned and the file-cache floor for experts left in the file does not apply, since nothing is read through
the cache; the RAM guard keeps its reserve.

Windows: NTFS runs the unbuffered reads of a file one at a time while it has a mapped view or cached reads
(`platform/direct_file.hpp`). So in `gpu` mode nothing maps the pack: the tier's file view (`MappedFile::open_ro` when
experts stay in the file) is not opened, the CPU's fallback reads the ring, and `FileReads` opens with
`mapped_elsewhere = false`. Other readers of the pack (the dense sections at load, the n-gram table with `ple-io direct`)
must be finished or unbuffered; the start checks it and refuses with one line. GeForce on Windows has no GPUDirect
Storage, so the path is always SSD -> pinned ring -> card, with copies on their own stream (the copy engine). The ring is
far below the pin budget (DXGI non-local, about half the RAM). Measure on AC: on battery a laptop may cap the drive's
link and power states.

## Measuring before building

**The tap, `--diag-route-tap DIR`.** At `lookahead.input`, per decode row and visit, a writer thread stores from a
pinned ring: the token id, position and visit; the router input (BF16, n_in values); the router's real ids and gate
scores (its own output, read after it); and where each chosen expert was at its lookup (card / peer / RAM / file). A
header holds the model, its `RouteRule`s, the routers and biases (BF16, once) and the blob bytes per layer, so the tap
needs no pack reader and the evaluator is model-free. A phase-2 option records the pre-collapse streams of the
multi-stream models. Sizes: Qwen4-35B-A3B 160 KiB a token (3.2 GB for 20k tokens), Flash-Next 240 KiB, DeepSeek
400 KiB. Corpus: the 139 agent dialogs, a code task and a Russian text, about 20k decode tokens per model, greedy and at
T = 0.7.

**The evaluator, `basalt-route-eval DIR`**: C++, CPU only, part of the build, no Python, using the same `RouteRule`
selection as the kernel's CPU reference. Per model, visit and distance d = 1, 2, 3 it reports:

- recall@k and recall@(k + slack), for slack 0, k/2 and k;
- miss recall: of the real ids the card did not hold, the share predicted, both from the tap's homes and from a
  simulated cache of C slots (LRU and count-with-half-life, C = 500 .. 3000);
- wrong bytes a token (guessed, not routed, not held), and SSD bytes a token at each C;
- baselines: the previous token's set, the profile's hottest experts, the token table for visits 0 .. 3 (trained on one
  half of the corpus, tested on the other);
- a replay: a discrete-event model of a token from the layer time, the drive's measured throughput and latency at depth
  and the bus rate, giving the stall per token and tok/s on demand and at D = 1, 2, 3.

**The drive bench, `basalt-io-bench FILE`**: random blob-sized reads over the experts section through `DirectFile` at
depths 8, 16, 32 and 64 for 10 minutes: MB/s each second, p50/p99 latency, latency after 5 s idle (power states), and
the SMART temperature before and after. It needs no GPU, but it needs the drive to itself.

### Go / no-go

Decided per model, Qwen4-35B-A3B first, then Flash-Next and Mistral 5 Nano if their packs are here:

- **G1 prediction**: miss recall at d = 1 of at least 70% with slack <= k/2, and at d = 2 of at least 55%. A model below
  50% at d = 1 gets no lookahead; its SSD tier runs on demand.
- **G2 waste**: wrong bytes at most half of the useful bytes, at the chosen slack.
- **G3 bandwidth**: SSD bytes a token x target tok/s at most 70% of the drive's hot, 10-minute blob-read rate.
- **G4 hidden latency**: the replay hides at least 80% of the predicted misses' read time at the chosen D, and its tok/s
  with lookahead is at least 1.3x on demand.
- **G5 the point**: for a model larger than RAM, replayed SSD + GPU tok/s is at least today's file -> RAM -> CPU on this
  machine. For Qwen4-35B-A3B on 32 GB, the RAM-tier variant (bus prefetch) must not lose to today's default; the `gpu`
  mode is judged with the engine held to 12 GB of RAM (`--ram-reserve-mib`).

If G1 fails everywhere, what is left of the idea is the token table, the previous-token set and bigger early-layer
caches. If G3 fails, the SSD + GPU mode only pays with a larger card cache (short contexts, more slots) or a RAM tier
beside it.

**After building**, on the same machine with the laptop benchmark method (cooled card, short alternating runs, launched
through WMI): A today's default; B `--file-experts gpu` without lookahead; C B with D = 1, 2, 3; D the RAM tier with
lookahead bus prefetch; E C with the engine held to 12 GB of RAM; each at short context and at 100K. Recorded: tok/s,
the main stream's stall per token, SSD MB/s and the wrong-read share (the stream's counters), card and lookahead hit
rates, drive temperature and throttling, CPU and GPU power.

## Measured: Qwen4-35B-A3B

The tap took 14,409 decode rows, 10,540 of them kept. They came from 56 prompts (Russian and English, 60 domains, code
among them), 150 tokens each, with the 128K config (`--kv nvfp4`, `--resident-budget-gib 10`, drafting on). The card held
61.4% of the chosen experts, 124 misses a row. Distance 0 gives back every recorded choice (the check).

| d | recall, slack 0 | miss recall, slack 0 / k/2 / k | MB a row useful / wrong, slack 0 | the same, slack k/2 |
| --- | --- | --- | --- | --- |
| 1 | 63.1% | 54.5% / 67.3% / 74.5% | 115 / 131 | 143 / 277 |
| 2 | 53.3% | 44.3% / 55.6% / 63.0% | 91 / 169 | 114 / 318 |
| 3 | 50.9% | 41.5% / 52.3% / 59.5% | 83 / 171 | 104 / 317 |

At d = 1, layers 28-34 guess best (75-80%) and layers 1-2, 14, 18-19, 22 and 26 worst (22-49%). In the first layers a
token id table beats d = 1: layer 0 gets 67.6% recall (59% of misses) at slack k/2, layer 1 58.8% against 27.7%. The
previous token's set gets 42-55% recall and 26-40% of the misses, worse than d = 1 from layer 3 on.

The replay uses a per-layer LRU card of C experts and the design's queue (nearest layer first, refuted guesses dropped
before they start), a 460 us layer, a 5 GB/s drive with 100 us latency and a 20 GB/s bus. GPU alone: 54.3 tok/s.

| C | card hits | SSD MB a token | tok/s on demand | D = 1 | D = 3 | RAM tier to bus: on demand / D = 1 (slack 0) |
| --- | --- | --- | --- | --- | --- | --- |
| 1000 | 68.8% | 177 | 16.6 | 19.5 | 19.2 | 36.4 / 42.0 |
| 1500 | 76.0% | 136 | 19.5 | 22.6 | 22.2 | 39.4 / 44.3 |
| 2000 | 81.4% | 105 | 22.4 | 25.6 | 25.3 | 41.9 / 46.2 |
| 3000 | 87.7% | 69 | 27.6 | 30.8 | 30.5 | 45.4 / 48.6 |

D = 1 against on demand: +10-19% at 5-7 GB/s, +3% at 3 GB/s. D = 2-3 add nothing on the drive and hurt on the bus.
Slack 0 runs as fast as k/2 with half the wrong reads.

**Decisions:** G1 fails narrowly (d = 1 reaches 67.3% < 70% at k/2; d = 2 passes at 55.6%). G2 fails (wrong reads
outweigh useful ones at every slack). G3 fails at 54 tok/s from the drive alone (136 MB × 54 = 7.3 GB/s at C = 1500).
G4 fails (at most 1.19x). So: no SSD lookahead for Qwen4 on this laptop now; its RAM tier stays faster than any SSD +
GPU mode. Next candidates: the phase-2 read (the next layer's own hyper-connection read of the current streams), the
bus prefetch of RAM-held misses measured in the engine against today's CPU path, and Mistral 5 Nano (its router input
comes before the mixer).

## Order of work

1. The tap, in core plus Qwen4's hook, `basalt-route-eval` and `basalt-io-bench`; the runtime does not change. Built.
2. Measure Qwen4-35B-A3B (and the other packs on disk); decide G1-G5. Stop here if they say so. Qwen4 measured.
3. `RoutePredictor`, `ExpertStream`, the ring and the lookahead slots in core, on qwen4exp's decode path first (the
   device plan's blob table, the ring as its `ExpertSource`): that is what the 8 GB laptop runs. Then core `ExpertTier`
   (`Lookup.dev` for host-planned models, the `TierExperts` table).
4. `--file-experts gpu`: no map, no RAM copy, the ring only; the RAM tier as an optional second level.
5. The token table, refinement, automatic slack and D; then peers.
6. The other adapters, each a `RouteRule`, its router pointers and one call: mistral5, gemma4, glm5next, deepseek41,
   ernie55, hy4flash. qwen35moe needs a tier first (today every expert is in VRAM); inkling2 needs file homes (its own
   placement has none), so it comes last.

Tests. CPU: `RouteRule` selection against references for every gate (ties to the lower index), the queue's order and
drops, the ring's states, the slot reuse rule. GPU: the predictor at d = 0 gives the model's own router's ids bitwise,
for every model (it reproduces each rule); with `--file-experts gpu` and the GPU computing every expert, lookahead on and
off give the same tokens bitwise (lookahead changes when bytes arrive, never which kernel computes); a fault-injection
read delay (like `ple-delay-us`) exercises every fallback case.

## Risks

- **Misses are the hard guesses.** The experts the card lacks are the cold tail, where the router input says least, so
  aggregate recall overstates; G1 counts miss recall only.
- **Hyper-connections.** A layer-specific read of 4 streams may make "the same input for the next router" much worse
  than on single-residual models. The phase-2 hook applies the next layer's own read where its coefficients come from
  the streams (glm5next, mistral5, qwen4exp); it cannot for DeepSeek, whose FFN reuses the attention's coefficients.
- **Bandwidth, not latency.** Lookahead cannot lift a drive limit. At about 5 GB/s the card's hit rate decides, and wrong
  guesses spend the same bandwidth.
- **The earlier on-demand result.** On-demand fetches were 14-25% slower than computing on the CPU. When a guess is late
  (D x t_layer shorter than queue + read + copy) that loss comes back, which is why late experts go to the CPU from the
  ring: the fallback must never be slower than today's CPU path.
- **The drive.** Most client QLC drives have no DRAM of their own (a host memory buffer holds the mapping table), so
  random 1.8-19 MB reads spread over 17-270 GB may miss that table. Long reads heat an M.2 drive in a laptop until it
  throttles; power states add latency after idle (the first token after a pause); other readers share the drive (K/V
  archive parts, the n-gram table, the pagefile). `basalt-io-bench` measures all of it before any engine work.
- **Laptop power.** SSD reads and bus copies use the CPU package's memory controller, and the laptop shares its power
  budget between CPU and GPU; GPU clocks may drop.
- **Windows I/O.** The no-mapping rule must hold for every reader of the pack, or NTFS serializes the reads or the file
  cache grows into the RAM guard.
- **Graphs.** The predictor and the table writes live inside captured graphs: no syncs, fixed addresses, the doorbell
  rules of gpu-memory.md.
- **Two expert systems.** Unless lookahead stays behind the small `Residency` view, it doubles the work.
