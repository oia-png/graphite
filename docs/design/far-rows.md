# Far rows: a long context kept exactly, most of it in RAM

Status: built for Mistral 5 (`--kv-window N`); the parts in `core` know no model.

A sparse attention that picks its keys has two kinds of cells. Its **keys** are small and every one of them is scored for
every token. Its **rows** (the keys and values the attention then reads) are large, and a token reads the few thousand the
scores chose, wherever in the conversation they lie. So the two need not lie in the same place: the keys stay on the card,
and the rows older than a window lie in page-locked RAM, where the card reads the chosen ones over its link.

Nothing is coded, dropped or hidden: a token finds and reads the same rows as with the whole cache on the card, and its
result has the same bits. This is what sets far rows apart from the archive and the magnifier ([kv-tiers.md](kv-tiers.md)),
which serve attentions that read all of their cells.

## What it saves

Mistral 5's eight sparse layers and its drafter's one take 5,264 bytes of rows and 1,188 of keys a position.

| Context | Everything on the card | Keys on the card | Rows in RAM, all but 16,384 positions |
| ---: | ---: | ---: | ---: |
| 131,072 | 0.80 GiB | 0.15 GiB | 0.56 GiB |
| 262,144 | 1.60 GiB | 0.29 GiB | 1.20 GiB |
| 1,048,576 | 6.41 GiB | 1.16 GiB | 5.06 GiB |

A window of 16,384 positions keeps 82 MiB of rows on the card. The room goes to the experts. The start leaves room for the
first 65,536 positions' cells; a longer conversation's keys take the experts' copies as it grows.

## One range of addresses

The rows of all layers lie side by side in one reserved range, a position's `cs` bytes after the last one's; each layer's keys
lie end to end in a range of their own (`SdsaCache::cs`, `ics`). `core::ElasticArray` backs a range in steps, each step an
allocation of its own, and a step can be backed by the card's memory or by host memory (`core::vmm::create_host`,
`map_host_handle`): both are mapped into the same reserved range. So no kernel, table or captured graph knows where a row
lies. The kernels are the ones a cache on the card uses, and a position keeps its address for as long as it lives.

- `PooledKv::add_rows` makes such a range, `keep_window(N)` says how many of the newest positions stay on the card.
- `PooledKv::back(positions)`, the call by which a conversation grows, first moves the whole steps that fall behind the
  window (`ElasticArray::front_to_host`): the card's work ends, the step is copied into host memory mapped at an address of
  its own, then the host memory takes the step's place in the range and the card's memory is given back. The step's old
  memory is released only after that, so a move that fails leaves the step where it was.
- New steps wholly behind the window (a long prompt's) are backed by host memory at once and written over the link.
- A trim gives back the last steps wherever they lie. A conversation that grows again after it maps them anew by the same
  rule.
- Saving and restoring a conversation copies the ranges from wherever their steps lie (`PooledKv::copy`).

A step is four granules (8 MiB, about 1,590 positions), so the card stops for one move every 1,590 tokens.

## Reading a long text

An answer's window reads few rows, so its kernels read them where they lie. A prompt's chunk has thousands of rows whose picks
overlap: read in place, the same old row would cross the link again and again. `Session::attend_far` brings it over once.

- The picks of all the chunk's rows come first. `rows_mark` marks the positions they name, the host counts them, `rows_fetch`
  packs those rows into the scores' scratch, `rows_point` turns each pick into its place there, and the attention runs over
  the packed rows as over a cache. When the chunk names more rows than the scratch holds, its rows go in several parts.
- A row with no more keys than it may pick has no picks: it reads every row before it, by position. Those rows, the first of a
  conversation, are attended apart, over the first positions packed in their order.
- While a long text is read, the keys lie in RAM too (`PooledKv::add_whole`, `set_aside`). A layer needs its own keys alone
  and only once a chunk, so they cross the link then, into the room of the mixer's rows, which are not live yet. The card's
  room for the keys of every layer goes to the chunk instead, and a pass over the experts serves more rows. The keys return
  to the card, at the addresses they had, when the prompt path gives its room back and before the experts take it.

The bits do not depend on either: the kernels read the same bytes from another place.

## Picking the keys of a chunk

Every row scores every key before it, and the `top_k` best scores name the rows it reads. Written out, a chunk's scores are
gigabytes a layer, and finding each row's best reads them again. `idx_select` (sdsa_select.cuh) never writes them:

1. It scores one key in so many, at an uneven step, for each row and takes from that sample a **floor**: a score that somewhat more
   than `top_k` of all the keys should reach.
2. It scores all the keys and keeps only those at or above the row's floor, with their positions.
3. It takes the exact best `top_k` of the kept ones, equal scores by the older position as before.

The sample only decides how many keys are kept, never which ones are right. A row that kept fewer than `top_k`, or more than there
is room for, was misjudged; it goes the old way, over all its scores, and the log counts such rows. The scores are summed in the
order the old kernels sum them, so the picks are theirs bit for bit (`--exp idx-select=0`: the old way for every row).

## RAM and the experts

Where experts wait in RAM too, the rows compete with them.

- The experts' page-locked share is sized at the start, and the driver limits how much memory a process may lock.
  `ExpertTierSpec::pinned_beside` leaves the rows' part of that limit free; experts past it stay in pageable places.
- The rows take RAM only as the conversation grows. Before a move the experts' places give way
  (`ExpertTier::follow_ram(wanted)`): the least recently used experts go back to the file on the SSD.
- When RAM would fall below the guard's floor even so, the request is refused with the numbers instead of the system
  starting to page.

## Limits

- `--kv-window` is at least 1,024 positions. At or above `--max-context` it does nothing.
- The driver has to map host memory into a reserved range (`core::vmm::host_granularity()`); a start without that is refused.
- The keys stay on the card while it answers: 1.16 GiB at the full context. Where they do not fit after a long read, they are
  read from RAM, which the log says: the answers are right and slow. The next prompt tries to bring them back.
- Every token still scores every key, with or without a window.
- An answer's rows still take the old way: a window has a few rows, and their scores fit.

## Tests

- `elastic_array_test`: steps moved, moved back, grown, trimmed and copied, with the bytes read back by the card and by the
  CPU, and a pool's count of the card's bytes; a cache set aside that grows meanwhile and comes back.
- `mistral5_sdsa_parity`: the picks of `idx_select` against the scores' and top-k's, over ties, dense runs and a past built so
  that the sample misjudges it.
- `mistral5_kernels_parity`: the attention over rows in host memory and keys in a range of their own gives the bits it gives
  over one range on the card, and so do the rows brought to the card once.
