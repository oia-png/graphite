"""A model's Markov table for drafting (include/basalt/spec/markov_table.hpp) from text the model wrote itself.

    python tools/markov_table.py CORPUS.jsonl OUT.bmkv [--order 4] [--vocab N]

CORPUS.jsonl: one JSON object per line with "ids", the token ids of one of the model's answers (its own tokenizer's).
For every context of 1..order tokens the table keeps the next token seen most often after it (ties: the smallest id),
that token's share of the context's followers and how often the context was seen.
"""
from __future__ import annotations

import argparse
import json
import struct
from collections import Counter, defaultdict
from pathlib import Path


def build(seqs, order):
    counts = [defaultdict(Counter) for _ in range(order + 1)]
    for seq in seqs:
        for i in range(len(seq) - 1):
            for o in range(1, order + 1):
                if i - o + 1 < 0:
                    break
                counts[o][tuple(seq[i - o + 1:i + 1])][seq[i + 1]] += 1
    out = []
    for o in range(1, order + 1):
        rows = []
        for ctx, c in counts[o].items():
            total = sum(c.values())
            top = max(c.items(), key=lambda kv: (kv[1], -kv[0]))
            rows.append((ctx, top[0], top[1] / total, total))
        rows.sort(key=lambda r: r[0])
        out.append(rows)
    return out


def write(path, orders, vocab):
    with open(path, "wb") as f:
        f.write(b"BMKV" + struct.pack("<III", 1, len(orders), vocab))
        for o, rows in enumerate(orders, start=1):
            f.write(struct.pack("<Q", len(rows)))
            f.write(struct.pack(f"<{len(rows) * o}i", *[t for r in rows for t in r[0]]))
            f.write(struct.pack(f"<{len(rows)}i", *[r[1] for r in rows]))
            f.write(struct.pack(f"<{len(rows)}f", *[r[2] for r in rows]))
            f.write(struct.pack(f"<{len(rows)}I", *[r[3] for r in rows]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("out")
    ap.add_argument("--order", type=int, default=4)
    ap.add_argument("--vocab", type=int, default=0, help="the model's vocabulary rows (recorded, checked by the engine)")
    a = ap.parse_args()
    seqs = [json.loads(l)["ids"] for l in open(a.corpus, encoding="utf-8") if l.strip()]
    orders = build(seqs, a.order)
    vocab = a.vocab or 1 + max(t for s in seqs for t in s)
    write(a.out, orders, vocab)
    print(f"{len(seqs)} answers, {sum(len(s) for s in seqs)} tokens -> {a.out}: contexts per order "
          + ", ".join(str(len(r)) for r in orders) + f", {Path(a.out).stat().st_size / 1048576:.1f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
