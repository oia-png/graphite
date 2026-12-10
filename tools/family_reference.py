"""A reference forward pass of the Llama-like dense decoders (GGUF architectures llama, qwen2, qwen3) in numpy, straight
from the GGUF and with llama.cpp's semantics, for checking the engine's `decoder` family (docs/design/families.md).

    python tools/family_reference.py MODEL.gguf --ids 1,2,3 [--top 5] [--generate 0]

Prints, for the last position, the top logits and their log-probabilities as JSON; with --generate N it continues
greedily for N tokens and prints the ids. Weights are dequantized one layer at a time (float32); every position of the
prompt runs in one pass. Llama's q and k rows stay in the GGUF order and rotate as llama.cpp's NORM rope does (adjacent
pairs), which is independent of how the engine reorders them; Qwen rotates split halves (NEOX). Needs numpy.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_reader import GGUFFile  # noqa: E402
import ggufq  # noqa: E402


class Model:
    def __init__(self, path: str):
        self.g = GGUFFile(Path(path))
        self.m = self.g.metadata
        self.arch = self.m["general.architecture"]
        if self.arch not in ("llama", "qwen2", "qwen3"):
            raise SystemExit(f"architecture {self.arch!r}: llama, qwen2 or qwen3")
        a = self.arch + "."
        self.n_layers = int(self.m[a + "block_count"])
        self.H = int(self.m[a + "embedding_length"])
        self.n_head = int(self.m[a + "attention.head_count"])
        self.n_kv = int(self.m.get(a + "attention.head_count_kv", self.n_head))
        self.hd = int(self.m.get(a + "attention.key_length", self.H // self.n_head))
        self.rot = int(self.m.get(a + "rope.dimension_count", self.hd))
        self.theta = float(self.m.get(a + "rope.freq_base", 10000.0))
        self.eps = float(self.m[a + "attention.layer_norm_rms_epsilon"])
        self.t = {t.name: t for t in self.g.tensors}
        self.f = open(path, "rb")
        ff = self.tensor("rope_freqs.weight") if "rope_freqs.weight" in self.t else None
        inv = self.theta ** (-np.arange(0, self.rot, 2, dtype=np.float64) / self.rot)
        self.inv_freq = inv / ff.astype(np.float64) if ff is not None else inv

    def tensor(self, name: str) -> np.ndarray:
        """float32, rows x cols (GGUF shape reversed)"""
        t = self.t[name]
        qt = ggufq.GGMLQuantizationType(t.type_id)
        n = t.expected_bytes()
        self.f.seek(self.g.data_start + t.offset)
        raw = np.frombuffer(self.f.read(n), dtype=np.uint8)
        shape = list(reversed(t.shape))
        if qt in (ggufq.GGMLQuantizationType.F32, ggufq.GGMLQuantizationType.F16):
            return ggufq.dequantize(raw, qt).astype(np.float32).reshape(shape)
        return ggufq.dequantize(raw.reshape(*shape[:-1], -1), qt).astype(np.float32).reshape(shape)

    def has(self, name: str) -> bool:
        return name in self.t

    def rms(self, x, w):
        return (x / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + self.eps)).astype(np.float32) * w

    def rope(self, x, pos):
        """x [T][heads][hd]: llama rotates adjacent pairs (its GGUF rows), qwen split halves"""
        ang = pos[:, None].astype(np.float64) * self.inv_freq[None, :]   # [T][rot/2]
        c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        y = x.astype(np.float64).copy()
        if self.arch == "llama":
            a, b = y[..., 0:self.rot:2].copy(), y[..., 1:self.rot:2].copy()
            y[..., 0:self.rot:2], y[..., 1:self.rot:2] = a * c - b * s, b * c + a * s
        else:
            h = self.rot // 2
            a, b = y[..., :h].copy(), y[..., h:self.rot].copy()
            y[..., :h], y[..., h:self.rot] = a * c - b * s, b * c + a * s
        return y.astype(np.float32)

    def forward(self, ids, all_rows=False):
        T = len(ids)
        pos = np.arange(T)
        embd = self.tensor("token_embd.weight")
        x = embd[np.array(ids)].astype(np.float32)
        G = self.n_head // self.n_kv
        mask = np.triu(np.full((T, T), -np.inf, dtype=np.float32), 1)
        for il in range(self.n_layers):
            p = f"blk.{il}."
            h = self.rms(x, self.tensor(p + "attn_norm.weight"))
            q = h @ self.tensor(p + "attn_q.weight").T
            k = h @ self.tensor(p + "attn_k.weight").T
            v = h @ self.tensor(p + "attn_v.weight").T
            if self.has(p + "attn_q.bias"):
                q, k, v = q + self.tensor(p + "attn_q.bias"), k + self.tensor(p + "attn_k.bias"), v + self.tensor(p + "attn_v.bias")
            q = q.reshape(T, self.n_head, self.hd)
            k = k.reshape(T, self.n_kv, self.hd)
            v = v.reshape(T, self.n_kv, self.hd)
            if self.has(p + "attn_q_norm.weight"):
                q = self.rms(q, self.tensor(p + "attn_q_norm.weight"))
                k = self.rms(k, self.tensor(p + "attn_k_norm.weight"))
            q, k = self.rope(q, pos), self.rope(k, pos)
            out = np.empty((T, self.n_head, self.hd), dtype=np.float32)
            for hh in range(self.n_head):
                kv = hh // G
                s = (q[:, hh, :] @ k[:, kv, :].T) / np.sqrt(self.hd) + mask
                s = np.exp(s - s.max(axis=1, keepdims=True))
                out[:, hh, :] = (s / s.sum(axis=1, keepdims=True)) @ v[:, kv, :]
            x = x + out.reshape(T, -1) @ self.tensor(p + "attn_output.weight").T
            h = self.rms(x, self.tensor(p + "ffn_norm.weight"))
            gate, up = h @ self.tensor(p + "ffn_gate.weight").T, h @ self.tensor(p + "ffn_up.weight").T
            silu = gate * 0.5 * (1.0 + np.tanh(0.5 * gate))   # gate * sigmoid(gate), without overflow
            x = x + (silu * up) @ self.tensor(p + "ffn_down.weight").T
        x = self.rms(x, self.tensor("output_norm.weight"))
        head = self.tensor("output.weight") if self.has("output.weight") else embd
        return x @ head.T if all_rows else x[-1] @ head.T


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--ids", required=True, help="comma-separated token ids")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--generate", type=int, default=0)
    ap.add_argument("--follow", type=int, default=0, help="the last N ids are an answer: the reference's pick before each")
    a = ap.parse_args()
    m = Model(a.gguf)
    ids = [int(x) for x in a.ids.split(",") if x.strip()]
    if a.follow:
        rows = m.forward(ids, all_rows=True)[len(ids) - a.follow - 1:len(ids) - 1].astype(np.float64)
        picks = [int(np.argmax(r)) for r in rows]
        print(json.dumps({"picks": picks, "answer": ids[len(ids) - a.follow:]}))
        return 0
    logits = m.forward(ids).astype(np.float64)
    lp = logits - (logits.max() + np.log(np.exp(logits - logits.max()).sum()))
    top = np.argsort(-logits)[: a.top]
    print(json.dumps({"top": [[int(i), float(lp[i])] for i in top]}))
    gen = []
    for _ in range(a.generate):
        nxt = int(np.argmax(logits))
        gen.append(nxt)
        logits = m.forward(ids + gen)
    if a.generate:
        print(json.dumps({"generated": gen}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
