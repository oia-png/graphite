# One expert executor in core

Status: design, nothing built. Goal: every MoE model in Basalt runs its routed experts through one core executor that
chooses, per expert and per window, between the card's copy, a bus copy to the card, the CPU pool and the file, with
one policy. A model declares its routing and its expert formats; it no longer wires the tier itself. Driven by the
user's target: a 95-125B MoE at 40 tok/s with 1M context on a 32 GB laptop with an 8 GB card and one RAM module.

## Today

- Core already has the pieces: `ExpertTier::lookup` (where each expert is), `fetch` (bus copies to card slots, with an
  adaptive share between bus and CPU, `bus_share_`), `start_cpu_window` / `finish_cpu` (the CPU pool), `promote` (copies
  of experts a conversation keeps using), the peer card, the file tier through the OS cache or unbuffered reads.
- Each model glues them in its own session code, 200-600 lines each, and they differ:
  - ERNIE 5.5, DeepSeek 4.1, GLM 5 Next and Hy4 Flash use lookup, fetch, CPU and promote from the host, layer by layer.
  - Mistral 5 uses a doorbell: the card's graph rings a host thread per layer, and the pool computes everything that is
    not on the card. There is no bus path: off-card experts are always computed by the CPU.
  - Qwen4 has its own path.

## Measured on Mistral 5 Nano (2026-12-21, warm and cold runs, no drafter)

- Per token: 280 expert lookups. The card copies serve 20-42% of them, the CPU pool computes the rest, and 8-17% of all
  lookups come from the file.
- The CPU pool reads 540-800 MB of expert weights a token at 6.8-12.4 GB/s. It takes about 40 ms of a 55 ms token
  (warm) and 87 ms of a 96 ms token (cold). The card waits on it for 27-76 ms.
- The card holds only 12-15 copies a layer (3%); the dense weights take 4.2 GiB of the 8 GB.

So the bytes the CPU reads per token decide decode speed. Moving a share of them to the card over the bus, and moving
it early, is the largest lever that keeps the output exact.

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

- `plan(call)`: lookup and placement for every distinct expert of the window:
  - card copy;
  - bus copy (pinned RAM expert, copied to a spare slot on the copy stream);
  - CPU (RAM or file);
  - peer.

  The bus/CPU split comes from the measured rates (bytes per ms of the copy engine and of the pool, kept per regime as
  `bus_share_` does today), so both finish at about the same time.
- `launch(call)`: starts the copies, rings the CPU pool, and launches the card's own experts. The model's graph then
  waits on one event per layer, and a second card pass computes the bus-copied experts when their copies land.
- `finish(call)`: the merge point. Every pair's output is in `out`.
- `learn(call, kept_rows)`: stamps, promotions, the uses that drive the bus/CPU split and the copy cache.
- Two sync styles behind the same calls:
  - **host-driven:** the host runs each layer, as ERNIE does today;
  - **graph-driven:** the doorbell style, where the card's graph rings a host thread, as Mistral does today.

  A model picks the style; the policy is the same.

## Policy, in order of what it buys

1. **Bus copies in decode (exact).** For each layer, the CPU share is split between the pool and the bus by measured
   rates. The bus share uses spare slots: copies that serve this token and stay as cache entries. Mistral decode today
   sends all of it to the CPU.
2. **Lookahead copies (exact).** One layer ahead, the next layer's router is applied to the current router input (the
   expert-lookahead tap and tools, `docs/design/expert-lookahead.md`). The predicted experts that are in pinned RAM are
   copied to spare slots while this layer runs. A wrong guess costs only bus time. Only the share of the bus the current
   layer does not need is used.
3. **Copy cache policy.** The 12-15 slots a layer keep the experts with the most recent gate mass, as APRO-MoE's
   importance signal does, and the hit ceiling for a given slot count is measured from a routing trace before tuning.
4. **Drafter windows that never cost more than they return (exact).**
   - The window policy is given the executor's measured price of one more row.
   - The executor may drop draft rows from the off-card work at any layer. Every row from the first dropped one on is
     rejected, so the kept rows are unchanged.
   - The drafter's own VRAM (MTP weights, three copies a layer on Mistral) is returned to the copy cache when drafting
     stops paying.
5. **File tier.** Reads that the lookahead predicts are issued one layer early; cold experts go unbuffered.

## Steps and gates

- **S0:** measure the bus: `basalt-bench --hardware` (pinned host-to-device copy speed and PCIe link). Write a Mistral
  routing trace (the expert-lookahead tap gets a Mistral hook). From it, compute the hit ceiling of 15 slots a layer
  under LRU, gate-mass and oracle (Belady) caching.
- **S1, prototype on Mistral (bus copies only):** in the doorbell thread, send part of the off-card experts through
  `ExpertTier::fetch` into spare slots, and add a second card pass after the copies land.
  - Measure: tok/s, CPU pool ms per token, GPU share of lookups, with the alternating A/B (`basalt\mistral_ab.ps1`).
  - Gate: at least +20% warm decode.
- **S2, lift into core:** `ExpertExecutor` with both sync styles. Mistral moves onto it, then ERNIE, where the host-driven
  style already matches. The outputs must stay bit-identical to today's on each moved model (the existing parity tests,
  plus greedy decode on the bench fixtures).
- **S3:** lookahead copies (policy 2), measured the same way.
- **S4:** drafter windows with the row price and truncation (policy 4).
- **S5:** copy cache by gate mass (policy 3), if S0 shows headroom over today's promotions.

## Open questions

- PCIe link of this laptop's card and the pinned copy rate (S0). The S1 gate assumes about 20 GB/s.
- Copies compete with the card's own memory traffic. The dense weights are 4.2 GiB a token. The copy engine is separate,
  but the card's memory is shared.
- On Windows only part of the RAM tier is pinned (the host VMM cap, about 9 GiB here). Experts in unpinned layers cannot
  be bus-copied without staging, so the pinned share should go to the layers whose experts miss most.
