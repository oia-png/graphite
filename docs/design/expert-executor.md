# One expert executor in core

A MoE model whose experts do not all fit in RAM runs from the SSD through core: `ExpertTier` keeps the card's copies and
the RAM places and reads the rest from the pack, `TierExperts` runs a graph's routed experts (Mistral 5, Gemma 4),
`ExpertSweep` passes a prompt's experts through the card, `NearMisses`, `TokenTable`, `TableRows`, `FileReads` and
`ElasticRam` do what their names say. A model declares its routing and its expert formats; "What a model does" lists the
calls. The numbers on this page were measured on Mistral 5, the first model on this path.

## Who computes an expert

- The card holds copies of the experts a conversation keeps using. RAM holds as many of the others as fit, one pool of
  places for all layers. The rest stay in the pack on the SSD.
- Mistral 5 and Gemma 4 use a doorbell (`core::TierExperts`): the card's graph rings a host thread at each MoE layer (a
  **visit**), the CPU pool computes every routed expert that is not on the card, and the card computes its own and
  merges. The tier's lookups, which count the uses and promote experts to the card, run a window late on the serving
  thread (`learn`).
- ERNIE 5.5, DeepSeek 4.1, GLM 5 Next and Hy4 Flash look up, fetch, compute and promote from the host, layer by layer;
  a lookup reads its file experts itself and is this page's visit there.
- Qwen3.8-Flash-Next and Qwen4-35B-A3B keep their own card cache and dispatcher and take the same reads through
  `core::FilePlaces` ("Without the tier" below).

## The file path of the visits

With `ExpertTierSpec::visit_reads` the visits own the RAM places; with `lookup_reads` the lookups do, and what follows
holds for a lookup of a host-driven model. `read_file_experts(lookups, batch_rows)` sets either with its settings:

- A visit starts the reads of its file experts first (`read_visit`). Each takes a free place, else the place of an
  expert a card holds, else the one that gives way first (below), of any layer; never one the visit uses, a copy reads
  or a read still fills. The pool computes the visit's RAM experts meanwhile, then the file experts from their places.
  Same bytes, same kernels: exact.
- With `visit_reads` the lookups read nothing and move no place, so one thread writes the places and no layer locks are
  needed. A visit drops the experts whose places it took from its tables (`visit_evicted`); a later visit reads them again.
- The start puts the experts ranked first on the card and the next ones in RAM, so none is in memory twice while others are
  only in the file (but for the copies in slots past the fewest, where the card has room for them), and leaves one free place
  a layer.
- The experts section is neither mapped nor read through the file cache, and the cache keeps no floor beside the tier:
  that RAM goes to places.

The tier takes this path on one card when some experts stay in the file and some have RAM places. The visits also take it
where RAM holds every expert and nothing is read (`--exp ram-visits=0` turns that off): the RAM places and the card's
quicker exchange below serve such a machine as well, and a place given back to the system is read again. The card's slots
are copies then, never homes (an expert that lives on the card alone would have no place to come back to);
`main_card_homes()` is 0 whatever the plan said. With `--resident-budget-gib` it does so only where the system's file cache
cannot hold half of the rest: a cache that holds the most used of them is faster than any read. Beside a second card's
homes, on a card without memory of its own or without room for copies of one token's experts, or with fewer places than a
lookup may ask for, the file stays mapped and the lookups read, as before; the settings below that belong to the visits are
off, and the start says why.

### The reads

`core::FileReads` is one stream of pieces with two lanes: what a visit waits for, and what is read ahead of need. A
visit drives its own reads (`read_own`: `drive_reads`, `await_visit`), so no other thread has to wake up between a
piece's end and the next one's start.

- NTFS completes the unbuffered reads of a file **one at a time** while the file has a mapped view or a cached handle
  with pages read through it. Any open cached handle to the pack halves the rate, in this process or another. So the
  pack is not mapped, the loader closes its files (`Loader::close_files`), the model's cached descriptor is closed when the
  load ends (`release_fd`, or `release_shared_fd` once every tier that shares it has attached), and nothing else may keep
  it open beside a run.
- The completion port has no concurrency limit. With a limit of one, a thread that waits for something else while it
  counts as running leaves completed reads undelivered: a hang.
- Pieces of 512 KiB: one expert alone then fills the drive's queue. From above the queue is bounded because a piece in
  flight cannot be called back.

### Which places give way

`place_age`: a free place first, then one whose expert a card holds, then by age. The age is an expert's last use, made
younger by two things the routers tell:

- **Near misses** (`core::NearMisses`, `--exp keep-near=TOKENS`): an expert whose score lacked `g` to be chosen counts as
  used `TOKENS * g` tokens ago. The card works the ages out from the routers' scores of the window (kernels/router).
- **Use counts** (`keep_use`): every doubling of an expert's use count, halved every 512 tokens, is worth that many
  tokens of recency.

At the start nothing has been used yet: an expert is as old as the profile ranks it low, so each layer's last ones give way
first and the card's, which are ranked first, find places when a first long prompt borrows their room.

Simulated on a recorded route (Mistral 5 Nano, 250 places and 17 card copies a layer), file experts a token: last use
alone 10.8, near misses 9.5, near misses and counts 9.0, a rule learned from the same signals 9.0, the best any rule
could do 4.6. So the rule is at what these signals can give.

### The card's copies

- A copy's slot goes to an expert used clearly more (`victim_half_life`, `admit_margin`), and the one that leaves the
  card takes a RAM place of its layer instead of being read again (`card_back`).
- Only part of the places can be known to the driver (page-locked). Promotions from the others go through a few
  page-locked buffers (`card_stages`), filled off the window's path.
- A prompt, a growing cache or a picture's encoder borrows the card's room. The experts that leave with it take RAM places,
  those of the experts used longest ago (`bring_home`), and are on the card again when the loan ends.

### Down matrices by hidden unit

An expert's hidden values are zero for most units of many rows, and its down matrix is stored by output row, so the pool
reads all of it. With `down_by_unit` a RAM place keeps that matrix by hidden unit (32 outputs to a tile), and the
product reads only the live units' tiles. The sums run over the same terms in the same order, so the bits are the same
(`pool_native_test`). A file read fills a place with rows; the pool turns it while a later visit waits for its reads
(`turn_start`, `turn_stop`), tile by tile with the count of turned tiles beside the place, so a half-turned place
computes too; a visit that reads nothing turns one place at its end. A promotion turns the bytes back on their way to the
card.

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

`core::TableRows` is the same for a model whose host stages its windows' rows: it reads the rows a call names, side by side
and around the file cache, and keeps the ones named last.

### Without the tier

`core::FilePlaces` is the pool of places by itself: the same reads, the same order of giving way (free, a card holds the
expert, age, use counts), the same following of the free RAM. `FileExpertSource::open_places` puts it where the mapping
of the pack was, for every expert neither the card nor a RAM copy holds, and unmaps the file.

- A layer's visit names all its file experts at once (`FilePlaces::visit`), computes those that lie in places, then each
  as it lands. A layer with more of them than places runs in rounds.
- A copy to the card (a swap, a refill, a prompt's staging) comes from the expert's place or from the file into a few
  page-locked buffers (`queue_card_copy`, `flush_card_copies`): a place may go to another expert while a copy still
  runs, so it is never a copy's source.
- An expert that leaves the card takes a place too (`FileExpertSource::bring_home`), if its uses, counted on the card as
  well, are worth more than the oldest place's. Its bytes go through page-locked buffers and a thread of their own, beside
  the windows. Until they are there the file serves it, and one that finds no buffer stays in the file
  (`--exp card-home=0`: all of them).
- It opens where the experts left over are more than the RAM can hold, on one card, and takes that room whole: a fixed
  copy of the hottest experts beside it held the same bytes to fewer uses. Where every expert fits there is that copy, page-
  locked, and no places. `--resident-budget-gib` bounds the places, and leaves the rest to the file cache where the tier
  would.
- For comparisons: `--exp file-path=0` the mapping as before, `--exp places-gib=N` at most N GiB for the places,
  `--exp places-copy=S` the share S of them for a fixed copy.

## Prompts: the experts pass the card once a chunk

A prompt's rows choose most of a layer's experts, so in decode windows the same experts are read again and again.
`core::ExpertSweep` turns it around: a chunk of as many rows as the card holds is routed at once, its (row, expert) pairs
are sorted by expert, and the chosen experts that no card slot holds pass a small staging of two halves, a group in each:
one group computes while the next comes in. The card's copies are lent to the chunk's buffers meanwhile.

- The drive is the slow part and never waits: its buffers take the experts of the groups to come and then the next
  layer's, before that layer's rows are routed. An expert no row chose is dropped (about one in a hundred).
- Experts in RAM places go to the card directly where the driver knows the place, and the card itself puts a down matrix by
  hidden unit back to rows (`kernels/mxfp4_units_rows.hpp`). The others go through buffers the pool's workers fill. The
  kind of memory decides the rate ("RAM kinds" below).
- The sweep only reads the tier: places, copies and ages stay as they were.
- A pass takes about as long for 500 rows as for 3,000, so the chunk is as wide as the card allows. For width a chunk's
  steps share one buffer: the experts' part of a block is finished before its mixer starts, so what the one needs is free
  for the other. A short prompt (`Session::chunk_from`) still goes through decode windows, which leave its experts in the
  tier for the answer.
- Several chunks can share one sweep of each layer's experts. A chunk's fixed buffers (the scores' scratch, the products'
  workspace, the mixer's rows) then stay narrow, and each further chunk takes only its residual streams and its rows of the
  experts: about 80 KB a row instead of 200. A block routes chunk after chunk, runs the experts once over all their rows, and
  goes on chunk after chunk. `PromptPath::begin_swept` takes the shape that serves the most rows of the read in the room there
  is. A row's bits are those of the same chunks one at a time (`--exp pass-chunks=1`; `--exp chunk-rows=N` fixes their width).
- What only an answer reads can make room too. Where a read takes several passes, Mistral 5's output head goes to page-locked
  RAM for its length, at the same addresses (`core::ElasticArray::front_to_host`), and the passes are wider for it. It comes
  back before the keys and the experts' copies; `--exp head-aside=0` leaves it on the card.
- The bits do not depend on the group's size (`--exp sweep-group=N`). `--exp prompt-windows=1`: windows for every prompt.

The same way serves a card that cannot stage two whole layers while the pack is mapped.

## Faults this path had, and what holds them now

- **A window-late read into a place in use.** On the old path a lookup gave a file expert the place of an old one while
  the window in flight could still compute from it: NaN in the middle of an answer. The visits own the places now, and a
  host-driven model computes a layer after its lookup. Where the pack stays mapped, a doorbell's lookup holds the layer
  against its visit.
- **A loan that emptied the card.** The card's experts have no second copy in RAM, so after a long prompt had borrowed their
  room the restore found nothing to put back and the answer ran without the card. They come home first now. A partial loan
  also forgot the experts whose kept slot a hotter one took.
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
- **A failed read** is reported by the visit that waits for it, also when another call heard of it first. It ends the request
  and nothing more: the doorbell's bell opens again for the first window after the session heard of it.

`--exp nan-check=1` checks every visit's rows; `--exp tier-verify=1` compares every place and slot with the pack at the
end. Tests: `expert_tier_visit_reads_test`, `expert_tier_lookup_reads_test` (`WindowUses` too), `expert_tier_test` (loans),
`file_places_test`, `file_expert_places_test`, `tier_experts_test`, `moe_bell_parity`, `expert_sweep_test`,
`file_reads_test`, `token_table_test`, `table_rows_test`, `router_near_test`, `pool_native_test`. A model whose weights are
not at hand is run on a small pack of random ones (`tests/support/tiny_pack.hpp`, `tiny_run.hpp`; the models' own tests:
`tests/models/file_experts`), `--exp file-path=0` against the default at a frozen placement, which must leave the same
bits. With the places free the same tests compare the bytes of every place and slot with the pack at the end, and the logits
of three windows in four with the mapped run's, within what the card and the pool round apart (`tests/support/tiny_tier.hpp`).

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
With a second 32 GB module RAM holds every expert: 51 to 53 tok/s, and a prompt of 14,900 tokens takes 13 s.

Qwen4-35B-A3B in NVFP4 (16.9 GiB of experts, 3.1 of them on the card), drafts on, the same laptop with about 11 GB of RAM free:
43 to 47 tok/s over three texts, 25 to 35 with the pack mapped (`--exp file-path=0`). With 18 GB free the two are equal.

Qwen3.8-Flash-Next in NVFP4 (a pack of 123 GiB, 63 of them experts, 14 of those beyond RAM), no drafts, the laptop with two
32 GB modules: 24 to 28 tok/s over three texts, 14 to 24 with a fixed copy in RAM and the rest of the pack mapped.

## What was tried and is off

- **Computing experts as they land** (`read-landed=1`): one to three percent at most.
- **Reading ahead by use** (`read-ahead=N`): at most 2% of the misses, for half as many reads more or three times as many.
- **Reading ahead by learned routers** (`core/route_ahead`, `basalt-route-fit`): ridge regressions from a layer's input
  to the next layers' choices find most misses while RAM holds few experts, but not the rare ones the places leave.
- **Bus copies in decode** (`expert-bus=1`): a share of a visit's RAM experts goes over the bus while the pool computes
  the rest. One RAM module feeds both, so the split saves little, and the card rounds inputs differently from the
  pool, so the text depends on timing.
- **Keeping the experts of a prompt's last rows** in RAM as they pass: no gain beyond the runs' noise.
- **Half an expert in RAM, the live units alone from the file, lossless compression of experts:** too little to leave out.
- **A kernel that reads a sweep's experts from RAM itself:** slower than the copy engine wherever the memory is fast.

## What a model does

Every model, whichever side drives its windows:

1. **The spec.** Its layers' formats and where the experts lie, `top_k`, `lookup_rows` (the rows of its widest window: the
   tier refuses the path when a window's experts may outnumber the places) and
   `read_file_experts(lookups, batch_rows)`, with `lookups` for a host-driven model. Several tiers on one pack must all
   take the path, or the one that maps it slows the others' reads: a split's stages (`split_stage`) divide the RAM by their
   layers, and a tier leaves `leave_ram` for one the model opens after it.
2. **Nothing else reads the pack through the file cache while it answers.** Token rows come through `TokenTable` (the card
   gathers them) or `TableRows` (the host stages them), n-gram rows through `PleReader::open(..., beside_cached_reads =
   false)`, a prompt's file experts through the tier's own `file_reads()`. The descriptor the tier was opened on goes with
   `release_fd`; several tiers on one descriptor leave that empty and call `release_shared_fd` after all have attached.
   Every one of these is decided by `visit_reads()` after `open()`: false (the budget rule, `--exp file-path=0`, a lookup
   family with all experts in RAM) leaves the model as it was.
3. **Prompts.** Chunks go through `ExpertSweep` where `ExpertSweep::fits`: route and sort the chunk's pairs, `plan` with the
   bounds on the host, `run` with the products of a range of experts. Without it a prompt is read in windows of at most
   `lookup_rows` rows: a wide lookup names more experts than there are places. A family whose chunks walk the layers
   themselves asks `ram_short()` at the top of each and then calls `follow_ram()` with its copies out of the places done:
   at rest is too late for a chunk that takes minutes.
4. **Near misses.** `NearMisses::open` after the load, the routers' logits into `logits(layer, rows)`, `end_window` behind
   the window's work and outside a captured graph, `note` for each row the session kept, `done`. The gate's kind matters
   (`kernels::RouterGate`); a router with several logits an expert needs an age kernel of its own.
5. **At rest** `ModelSession::follow_ram` answers with the tier's `follow_ram()`: -1 when it reads nothing.
6. **Room.** `Reserve.copies` covers the sweep's staging, and `--gpu-plan` counts it.

A **host-driven** model calls, for each layer of a window: `lookup` (it lands earlier reads, joins a running CPU batch, takes
places and starts the reads), the card's own experts, `start_cpu` / `finish_cpu` for the experts that lay in RAM,
`await_reads` and the same two with `reading` set for the ones the lookup reads, `promote` and `pump`. An error return joins
the batch first: its workers read RAM places and the caller's rows. A lookup counts every row's picks as used, a rejected
draft's too: `core::WindowUses` (`begin` and `add` at the window's start, `before` each lookup, `keep` in
`ModelSession::decode_kept`) leaves the kept rows' alone and notes their near misses.

A **graph-driven** model makes a `TierExperts` and calls, in this order: `begin_window`; for each layer `ring` after the
router, the card's own pairs, `merge`; `issue_copies` once the window is launched (it learns the window before);
`end_window`; and `settle_rows` with the rows kept. `prompt_begin` comes before a prompt. The class writes its tables again
when the placement moved or the card's slots were allocated anew.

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
copies from the others. `--exp ram-kind=N` picks the kind of every RAM tier (`core::RamKind`), which changes no byte of an
expert and no kernel (host_registration_test):

- 2, ordinary memory registered with the driver after the read, bounded by the shared-memory budget less what the model
  leaves for its own rows (`pinned_beside`). The default with one visible card; several would each count it.
- 0, host VMM, the default with several visible cards; 1, `cudaHostAlloc`. Both are pinned as they are allocated and share one
  account: at most min(that budget less a reserve, (card free by NVML - 512 MiB) x 24). The spans past it are pageable.
