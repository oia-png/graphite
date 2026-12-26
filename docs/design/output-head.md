# The output head through a 2-bit copy

A decode window reads its model's output head whole for every token: Mistral 5's [262,144 x 3,072] head in MXFP8 is 0.77 GiB,
the largest single product of a token on a card bound by its memory rate. Yet a draw can only reach a few rows of it. So the
card keeps a 2-bit copy of the head, scores every row from it, and reads the exact bytes of the rows that matter.
The token is the one the whole head gives, for greedy and for sampled draws, as long as the copy misses no row by more than
a guard set from measured errors.

## The logits of a screened window

`kernels::head_screen_logits` (`include/basalt/kernels/head_screen.hpp`, `src/kernels/cuda/head_screen.cu`) writes a full logits
array: the exact bits of the head's own product for the candidate rows, -infinity for every other. `sample_tokens` runs over
it unchanged. The stages, for 1 to N columns of q8_1 activations:

1. **Approximate scores.** The copy (`head_proxy.cuh`: two bits a weight, a scale per 32) is read once for all columns
   (`head_proxy_cols.cuh`, shared with the Q8_0 head's screen). Every row gets a score and a guard: how far the exact score is
   taken to lie above it at most.
2. **The floor.** The 64 rows the copy likes best are scored exactly. Their best score, or their k-th, less the distance the
   draw may look down, is a floor under every score the draw needs. An exact floor means the guard is counted once.
3. **The candidates.** Every row whose approximate score plus its guard reaches the floor is scored exactly.

The guard of a row is `2.8 * sqrt(sum over blocks of 32 of (stored scale * length of the state's block)^2)`
(`kHeadScreenGuard`). It comes from the scales the copy holds already, so it costs no memory, and it follows both the row and
the state. Over 1,043 states of real answers and every row of the head (273 million pairs) the largest error was 2.14 of these
units and the spread 0.39, and no row a draw needed was lost. One norm for a whole row's error does worse: a state holds up to
half of its length in one block.

The guard is an estimate with that margin, not a worst case. It counts on the blocks' errors having signs of their own. A state
that points along a row's own copy error (the row less its copy) makes them agree: the copy then scores that row low, it is
neither among the 64 nor a candidate, and the draw is made without it. Nothing in the window tells. `head_screen_parity` builds
such states and shows both sides: a needed row within its guard is never lost, one past it can be. A bound for every state
would add the blocks' lengths instead of their squares, and most of the head would be a candidate. `--exp head-screen=0` reads
the whole head.

## Which draws are screened

`kernels::head_screen_rule` reads a request's sampler settings in the order the sampler applies them and gives the floor's
rule, or says that the draw needs the whole head:

| Draw | Rows it can reach |
| --- | --- |
| greedy, temperature 0 | the best score's |
| `min_p`, with nothing before it that reads the whole list | down to `ln(min_p)` below the best |
| `top_k` up to 64, with any of `top_p`, `min_p`, `top_a`, tail-free, typical behind it | the k best |
| `top_p` or plain temperature alone, a longer `top_k` with `top_p` | the whole head |
| a logit bias, penalties, a mask, what a speculative round draws from | the whole head |

Plain temperature draws could be screened too, by rejection: draw a row by its guarded score, score it, keep it with the
probability `exp((score - guarded) / T)`, else draw again. Not done: the sampler's draw would change.

At most 1/16 of the head's rows are scored one by one for a draw. Past that the count says so with the pick, and the session runs
the whole head over the same rows and draws again with the same draw index. Whatever reads a window's logits after its draw (a
draw again under a grammar, log probabilities, a copy to the host) runs the whole head first, from the final states the window
kept. A request that needs this in every other window reads the whole head at once for the next 64 (`core::ScreenedHead`).

## In a model

A model gives its sessions a `core::HeadCopy` (the format, the head, the copy, the scratch); a session asks its
`core::ScreenedHead` before a window, launches `logits()` in the place of the head's product and checks `held()` after the
sync. The screen is part of a captured window's key, its rule goes to the card with every window and is read when the graph
runs. Another head format brings two functions of `head_screen.cu`: the copy's packing and the exact product of listed rows.

Mistral 5 screens the windows of one conversation. Batch windows (several slots) read the head whole, so a start with more than
one slot makes no copy. The copy takes 251 MiB, counted before the expert tier is sized. It stays for good, so there is none
where the card would lack room for the whole `--max-context` beside it (also when `--kv-window` lets the start back only the
first positions), or for a copy of each of a token's experts. With drafts from the whole head the drafter's own copy serves both.

- `--exp head-screen=0`: no copy, every window reads the whole head. `=1` with several slots: the copy for windows that run alone.
- `--exp head-screen-log=N`: every N windows a line of how many were screened, the rows scored, and how many needed the
  whole head after all.

## The exact head in RAM

While the draws are screened, the card reads a few dozen of the exact head's rows a token. With `--exp head-ram=1` these
bytes lie in page-locked RAM from the start, at the addresses they would have on the card (`core::ElasticArray`, as during a
long prompt), so no kernel changes: a listed row is read over the link. The 0.77 GiB go to the expert tier, which is sized with
them. The capacity bounds the traffic: at most 52 MB for a draw, where a whole head over the link would be 830.

A window that needs the whole head reads it over the link. After the second such window the head comes back to the card
(`PromptPath::head_home`): the tier lends the room, as before a long prompt. After 256 screened windows in a row it goes
to RAM again and the tier takes the room back. Both moves run between two windows and write the experts' tables anew.

The head stays on the card with several slots, several cards, without the screen, with a card that cannot map host pages, and
where the RAM has no room for it at the start. With `--diag-tier-frozen` it comes back into free room alone, so the slots stay as
they are; without that room every whole head is read over the link. The default is 0: the RAM the head takes may be what
the checkpoint pool would have had, and a move halts the answer, for up to a second or so.
Which experts lie on the card differs from a start without the key, and an expert's bits depend on whether the card or the
processor computed it, so texts differ as they do between two sizes of the tier; with the same frozen slots they are equal.

Tests: `head_screen_parity` (the bits of the candidates and the drawn tokens against the whole head, over widths, column counts
and draws, and heads and states made to break a screen; a session's windows whose memory goes and comes back),
`head_screen_rule_test` (the rule), `loader_test` (a tensor read into an array's host pages), `tier_policy_test` (the copy's
room).
