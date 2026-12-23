# One expert executor in core

Status: the file path of the visits is Mistral 5's way to run when not all of its experts fit in RAM and the card holds
copies only. The pieces live in core (`ExpertTier`, `ExpertSweep`, `FileReads`, `TokenTable`, `ElasticRam`, the CPU
pool), so a model only declares its routing and its expert formats. The executor class that would replace each model's glue is not built yet. Goal: every MoE model runs its
routed experts through one core executor that chooses, per expert and per window, between the card's copy, a bus copy,
the CPU pool and the file.

## Who computes an expert

- The card holds copies of the experts a conversation keeps using. RAM holds as many of the others as fit, one pool of
  places for all layers. The rest stay in the pack on the SSD.
- Mistral 5 uses a doorbell: the card's graph rings a host thread at each MoE layer (a **visit**), the CPU pool computes
  every routed expert that is not on the card, and the card computes its own and merges. The tier's lookups, which
  count the uses and promote experts to the card, run a window late on the serving thread (`learn`).
- ERNIE 5.5, DeepSeek 4.1, GLM 5 Next and Hy4 Flash look up, fetch, compute and promote from the host, layer by layer;
  a lookup reads its file experts itself. Qwen4 has its own path.

## The file path of the visits

With `ExpertTierSpec::visit_reads` the visits own the RAM places:

- A visit starts the reads of its file experts first (`read_visit`). Each takes a free place, else the place of an
  expert a card holds, else the one that gives way first (below), of any layer; never one the visit uses, a copy reads
  or a read still fills. The pool computes the visit's RAM experts meanwhile, then the file experts from their places.
  Same bytes, same kernels: exact.
- The lookups read nothing and move no place, so one thread writes the places and no layer locks are needed. A visit
  drops the experts whose places it took from its tables (`visit_evicted`); a later visit reads them again.
- The experts section is neither mapped nor read through the file cache, and the cache keeps no floor beside the tier:
  that RAM goes to places.

The tier takes this path on one card when some experts stay in the file, some have RAM places and the card holds no homes
(an expert that lives on the card alone would have no place to come back to). With `--resident-budget-gib` it does so only
where the system's file cache cannot hold half of the rest: a cache that holds the most used of them is faster than any
read. Otherwise the lookups read, as before, and the settings below that belong to the visits are off.

### The reads

`core::FileReads` is one stream of pieces with two lanes: what a visit waits for, and what is read ahead of need. A
visit drives its own reads (`read_own`: `drive_reads`, `await_visit`), so no other thread has to wake up between a
piece's end and the next one's start.

- NTFS completes the unbuffered reads of a file **one at a time** while the file has a mapped view or a cached handle
  with pages read through it. Any open cached handle to the pack halves the rate, in this process or another. So the
  pack is not mapped, its cached descriptor is closed when the load ends (`release_fd`), and nothing else may keep it
  open beside a run.
- The completion port has no concurrency limit. With a limit of one, a thread that waits for something else while it
  counts as running leaves completed reads undelivered: a hang.
- Pieces of 512 KiB: one expert alone then fills the drive's queue. From above the queue is bounded because a piece in
  flight cannot be called back.

### Which places give way

`place_age`: a free place first, then one whose expert a card holds, then by age. The age is an expert's last use, made
younger by two things the routers tell:

- **Near misses** (`near_misses`, `--exp keep-near=TOKENS`): an expert whose score lacked `g` to be chosen counts as
  used `TOKENS * g` tokens ago. The card works the ages out from the routers' scores of the window (kernels/router).
- **Use counts** (`keep_use`): every doubling of an expert's use count, halved every 512 tokens, is worth that many
  tokens of recency.

Simulated on a recorded route (Mistral 5 Nano, 250 places and 17 card copies a layer), file experts a token: last use
alone 10.8, near misses 9.5, near misses and counts 9.0, a rule learned from the same signals 9.0, the best any rule
could do 4.6. So the rule is at what these signals can give.

### The card's copies

- A copy's slot goes to an expert used clearly more (`victim_half_life`, `admit_margin`), and the one that leaves the
  card takes a RAM place of its layer instead of being read again (`card_back`).
- Only part of the places can be known to the driver (page-locked). Promotions from the others go through a few
  page-locked buffers (`card_stages`), filled off the window's path.

### Down matrices by hidden unit

An expert's hidden values are zero for most units of many rows, and its down matrix is stored by output row, so the pool
reads all of it. With `down_by_unit` a RAM place keeps that matrix by hidden unit (32 outputs to a tile), and the
product reads only the live units' tiles. The sums run over the same terms in the same order, so the bits are the same
(`pool_native_test`). A file read fills a place with rows; the pool turns it while a later visit waits for its reads
(`turn_start`, `turn_stop`), tile by tile with the count of turned tiles beside the place, so a half-turned place
computes too. A promotion turns the bytes back on their way to the card.

### The places follow the free RAM

`platform::ElasticRam`: the tier plans its places from the memory free at the start, and other programs take theirs
later. Near the RAM guard's floor the oldest unregistered places go back to the system and their experts to the file;
with room for a while they are taken again. The visits call it (`follow_ram`), so nothing computes from a place that
goes.

### The token table on demand

`core::TokenTable`: a token reads one row of its embedding table and dozens of experts, so where some experts stay on
the SSD the table does too, with as many rows in page-locked memory as a window can name (`--exp word-rows=N`). A
window's rows are in place before it is launched. The tokens a drafter picks on the card go through a map the card
reads: a row that is not kept reads as zeros there, which can only make a draft worse.

## Prompts: the experts pass the card once a chunk

A prompt's rows choose most of a layer's experts, so in decode windows the same experts are read again and again.
`core::ExpertSweep` turns it around: a chunk of as many rows as the card holds is routed at once, its (row, expert) pairs
are sorted by expert, and the chosen experts that no card slot holds pass a small staging of two halves, a group in each:
one group computes while the next comes in. The card's copies are lent to the chunk's buffers meanwhile.

- The drive is the slow part and never waits: its buffers take the experts of the groups to come and then the next
  layer's, before that layer's rows are routed. An expert no row chose is dropped (about one in a hundred).
- Experts in RAM places go to the card directly where the driver knows the place, else through page-locked buffers that
  the pool's workers fill, turning a down matrix by hidden unit back to rows on the way.
- The sweep only reads the tier: places, copies and ages stay as they were.
- A pass takes about as long for 500 rows as for 3,000, so the chunk is as wide as the card allows. For width a chunk's
  steps share one buffer: the experts' part of a block is finished before its mixer starts, so what the one needs is free
  for the other. A short prompt (`Session::chunk_from`) still goes through decode windows, which leave its experts in the
  tier for the answer.
- The bits do not depend on the group's size (`--exp sweep-group=N`). `--exp prompt-windows=1` reads every prompt in
  windows.

The same way serves a card that cannot stage two whole layers while the pack is mapped.

## Faults this path had, and what holds them now

- **A window-late read into a place in use.** On the old path a lookup gave a file expert the place of an old one while
  the window in flight could still compute from it: NaN in the middle of an answer. The visits own the places now;
  other models promise the place and read once the window has passed the layer (`reads_after_window`).
- **A deadlock** between a visit that needs the tier's lock and a lookup that holds it across a wait for the card.
  Nothing waits for the card under that lock.
- **Host code in a captured window.** From the third window of a shape on, a window is a launched graph: what the host
  did while it was recorded does not happen again. The near misses' rows were set there, and a measurement compared
  a feature with itself. A feature's log line must say how often it ran.
- **Reads ahead that kept the buffers from an earlier expert.** Places go back to the system between two layers of a sweep,
  so an expert of a layer's first group may be in the file by the time the buffers hold only later ones, and the group
  would wait for ever. A layer keeps the reads ahead that are among its first file experts and gives up the others.
- **A slow drive taken for a hang.** The server ends an engine that shows no progress for a minute (`--stall-seconds`). A
  sweep shows it with every group that lands, not once a chunk.
- **An open read path beside decode windows.** Windows give card slots to other experts, and a path opened before them
  read an evicted expert's rows with the weights that took its slot. Windows close it now, a chunk after them opens it.
- **A failed read** is reported by the visit that waits for it, also when another call heard of it first.

`--exp nan-check=1` checks every visit's rows; `--exp tier-verify=1` compares every place and slot with the pack at the
end. Tests: `expert_tier_visit_reads_test`, `expert_tier_late_reads_test`, `expert_sweep_test`, `file_reads_test`,
`token_table_test`, `router_near_test`, `pool_native_test`.

## Measured

Mistral 5 Nano (46.6 GiB of experts), exact weights, greedy, no drafting, on a laptop with an 8 GB card, one 32 GB memory
module and a PCIe 4 SSD. "Before" is the path where the lookups read (`--exp file-path=0,prompt-windows=1`).

| | before | now |
|---|---|---|
| answer, dialogue / prose, tok/s | 5.6 to 6.7 / 6.6 to 7.2 | 26 / 32 |
| the same, `--ram-reserve-mib 1024 --vram-reserve-mib 256` | | 29 / 37 |
| prompt of 2,000 tokens | 42 s | 5 to 8 s |
| prompt of 7,900 tokens | | 14 to 15 s |
| prompt of 14,000 tokens | | 27 s |

The answer's speed follows the RAM that is free at the start, since that is the number of places: about 24 GB in the table.
With 20 GB free it was 22 / 27: 193 places a layer and 20 file experts a token, against 253 and 9 in the best run.
The first ten tokens or so after a long prompt run at about 20 tok/s.

## What was tried and is off

- **Computing experts as they land** (`read-landed=1`): saves the pool's time of the experts beyond a visit's first,
  one to three percent at most.
- **Reading ahead by use** (`read-ahead=N`): the last token's experts and the most used ones bring back at most 2% of
  the misses and grow the reads by half to three times.
- **Reading ahead by learned routers** (`core/route_ahead`, `basalt-route-fit`): ridge regressions from a layer's input
  to the next layers' choices find most of the misses while RAM holds few experts. With the places above the experts
  left to the file are the rare ones, which they cannot tell: they stay an option.
- **Bus copies in decode** (`expert-bus=1`): a share of a visit's RAM experts goes over the bus while the pool computes
  the rest. One RAM module feeds both, so the split saves little, and the card rounds inputs differently from the
  pool, so the text depends on timing.
- **Keeping the experts of a prompt's last rows** in RAM as they pass: a simulation saved half of the reads at the start of
  the answer, the runs showed no gain beyond their noise, so it was taken out again.
- **Half an expert in RAM, the live units alone from the file, lossless compression of experts:** the parts that could
  be left out are too few.

## The executor

`core::ExpertExecutor`, one per model instance, over the existing `ExpertTier`:

```
struct ExpertCall {            // one layer of one window
    int layer, rows, k;
    const int32_t* ids;        // [rows * k] routed experts, -1 = none
    const float* gates;        // [rows * k] their weights
    const void* x;             // the rows' expert input on the card (and its host mirror for the CPU)
    float* out;                // [rows * k * width] each pair's output, merged by the model
    uint8_t row_limit;         // rows past this one may be dropped (drafts)
};
```

- `plan(call)`: lookup and placement for every distinct expert of the window: card copy; bus copy; CPU (RAM, or the
  file read into a place at the visit); peer.
- `launch(call)`: starts the reads and copies, rings the CPU pool, and launches the card's own experts.
- `finish(call)`: the merge point. Every pair's output is in `out`.
- `learn(call, kept_rows)`: stamps, admissions, near misses.
- Two sync styles behind the same calls: **host-driven** (the host runs each layer, as ERNIE does today) and
  **graph-driven** (the doorbell, as Mistral does).

Steps left: the other models' lookups moved onto visit reads (their windows are host-driven, so the visit is the lookup
itself), then the class, Mistral and ERNIE on it with bit-identical greedy traces at a frozen tier.

## Room on the card (Mistral 5 Nano, from the pack's tensor list)

The 4.20 GiB of weights besides the experts: gdp_in 1.74 GiB (32 mixers, 8-bit), the output head 0.77 GiB (8-bit),
the shared experts 0.68, dense MLP 0.29, latent projections 0.25, attention 0.21, gdp_out 0.14, routers 0.08. All are
the pack's own precision. Every token reads all of it, which the card's memory rate bounds.

A screened exact head (not started) would free about 0.55 GiB and most of the head's reads: the card keeps a 2-bit
copy of every head row and, per row, the norm of its error e_i = w_i - w~_i (by 32-value blocks for a tighter bound);
the exact 8-bit rows stay in RAM. For a hidden state h the screen gives z~_i and the bound |z_i - z~_i| <= b_i =
sum over blocks of |e_i,blk| |h_blk|. Greedy is exact: every row whose upper bound z~_i + b_i reaches the best lower
bound max_j (z~_j - b_j) is scored exactly from its 8-bit row; no other row can be the largest. Sampling needs the
exact logits of every row whose bound reaches the top-k or top-p cutoff; plain temperature sampling is exact by
rejection: draw i with weight exp((z~_i + b_i) / T), score it exactly, keep it with probability
exp((z_i - z~_i - b_i) / T), else draw again. It is worth it only if the bounds keep the candidates to tens of rows.

## RAM kinds

The CPU reads every pinned kind at the same rate; the card copies from host VMM at about two thirds of the rate it
copies from `cudaHostAlloc` or registered memory. `--exp ram-kind=N` picks the kind of every RAM tier
(`core::RamKind`):

- 0, host VMM; 1, `cudaHostAlloc`. Both are pinned as they are allocated and share one account: at most min(the
  shared-memory budget less a reserve, (card free by NVML - 512 MiB) x 24). The spans past it are pageable.
- 2, ordinary memory registered with the driver after the read, bounded by the shared-memory budget alone. More of the
  tier may come out pinned; a driver that no longer allocates after the pinning ends the start.

The kind changes no byte of an expert and no kernel. It pays only through copies to the card. Test:
host_registration_test.

## Lent slots taken back in decode (ruled out)

`takes back 0.00 of its 0.18 GiB lent` is not a lost chance: grown caches and the kernel modules loaded meanwhile took
the room.
