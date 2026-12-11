# The GRU drafter

A small recurrent network that drafts the tokens after each verify step from the model's own state (the idea of
ReDrafter, arXiv 2403.09919): no second model, about 110 MB beside an 8B model, trained on the GPU in minutes.

## What it reads and writes

- Input: the final hidden row after the output norm of the row that picked the bonus token, and that token. The dense
  session already keeps the window's normed rows (`SessionState::hid`); settle copies the last kept one to `tail`.
- The network (include/basalt/spec/gru_format.hpp): ph = W h, g0 = tanh(W' h); each step a GRU cell over the previous
  token's embedding (the model's own rows through a learned projection) and ph; the output goes back to the model's
  width and through the model's own head rows of a draft vocabulary (the most frequent tokens of the model's answers)
  plus a learned UNK row.
- The chain runs on the GPU (src/spec/gru_drafter.cu, four kernels a step) and stops on the device at the first draft
  under the floor (`--draft-gru-floor`, 0.2) or at UNK; the drafts verify like any other, so answers do not change.

## Training (src/spec/gru_train.cu)

1. The model writes its own answers (a few hundred prompts, sampled), as for the Markov table.
2. An engine run with `BASALT_DUMP_HIDDEN=<file>` reads each answer back as a prompt and writes the final hidden rows.
3. `gru_train --dump ... --index ... --gguf MODEL.gguf --out MODEL.bgru` takes the head and embedding rows from the GGUF,
   trains with its own backward pass (products on cuBLAS, TF32; all K steps' head product as one GEMM; no gradient for
   the frozen head) and checks the result by simulating the drafting loop on held-out answers.

Qwen3-8B, 230k training positions, RTX 5070 Laptop: 21 s an epoch with an 8192-token vocabulary (94% of the answer
tokens), 37 s with 16384 (99%); PyTorch took about 60 s an epoch for the same network.

## Results (Qwen3-8B Q4_K_M, 40 held-out prompts, greedy, decode tok/s)

| drafts | tok/s |
|---|---|
| none | 64.5 |
| Markov table (orders 1-4) | 73.9 |
| GRU, 8192 entries, 14 epochs, floor 0.2 | 82.6 |
| Qwen3-0.6B as a draft model | 85.7 |

Answers with the GRU's drafts equal the answers without drafts, 40/40. Offline, drafts kept per verify step on the
held-out answers: Markov table 0.20, nearest stored state 0.34, GRU 0.49 (8192 entries) and 0.52 (16384).
