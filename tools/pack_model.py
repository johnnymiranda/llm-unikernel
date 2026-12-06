#!/usr/bin/env python3
"""Pack a Qwen3 Q8_0 GGUF into the flat image the kernel reads (include/llm.h).

    python3 tools/pack_model.py models/Qwen3-0.6B-Q8_0.gguf build/model.bin
    python3 tools/pack_model.py --synthetic build/tiny.bin   # random tiny model for tests

The kernel does not parse GGUF. This script does, once, on the host: it
splits Q8_0 blocks into a scale array and a quant array per matrix,
precomputes the RoPE table, and turns the byte-level BPE vocabulary into raw
bytes with a sorted merge table.
"""

import argparse
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf  # noqa: E402

MAGIC = 0x00385155584D4C4C
VERSION = 1
HEADER_SIZE = 4096
ALIGN = 64

HEADER_FMT = ("<QIIQ" + "8I" + "ff" + "6I" + "5Q" + "4Q" + "II" + "Q")
LAYER_FIELDS = ["attn_norm", "wq", "wk", "wv", "q_norm", "k_norm", "wo",
                "ffn_norm", "w_gate", "w_up", "w_down"]
GGUF_LAYER = {"attn_norm": "attn_norm", "wq": "attn_q", "wk": "attn_k", "wv": "attn_v",
              "q_norm": "attn_q_norm", "k_norm": "attn_k_norm", "wo": "attn_output",
              "ffn_norm": "ffn_norm", "w_gate": "ffn_gate", "w_up": "ffn_up", "w_down": "ffn_down"}
MATRICES = {"wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down"}


def bytes_to_unicode():
    """GPT-2's byte <-> printable-unicode table, which byte-level BPE vocabularies use."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def quantize_q8(w):
    """f32 [rows, cols] -> (int8 quants, f32 scales), GGML's Q8_0 rounding."""
    rows, cols = w.shape
    blocks = w.reshape(rows, cols // 32, 32).astype(np.float32)
    amax = np.abs(blocks).max(axis=2)
    d = (amax / 127.0).astype(np.float16).astype(np.float32)
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1), 0)
    q = np.round(blocks * inv[:, :, None]).clip(-127, 127).astype(np.int8)
    return q.reshape(-1), d.reshape(-1)


class Writer:
    def __init__(self, path):
        self.f = open(path, "wb")
        self.f.write(b"\0" * HEADER_SIZE)
        self.pos = HEADER_SIZE

    def align(self):
        pad = (-self.pos) % ALIGN
        self.f.write(b"\0" * pad)
        self.pos += pad

    def put(self, data):
        self.align()
        off = self.pos
        b = data.tobytes() if hasattr(data, "tobytes") else bytes(data)
        self.f.write(b)
        self.pos += len(b)
        return off

    def put_q8(self, q, d):
        off = self.put(np.ascontiguousarray(d, dtype="<f4"))
        q_off = self.put(np.ascontiguousarray(q, dtype=np.int8))
        assert q_off == off + ((d.size * 4 + ALIGN - 1) // ALIGN) * ALIGN
        return off


class Source:
    """A model to pack: config, tensors, tokenizer."""

    def matrix(self, name):  # -> (q int8 flat, d f32 flat), shape [rows, cols]
        raise NotImplementedError

    def vector(self, name):
        raise NotImplementedError


class GGUFSource(Source):
    def __init__(self, path):
        g = self.g = gguf.GGUF(path)
        arch = g.meta["general.architecture"]
        if arch != "qwen3":
            raise SystemExit(f"{path}: architecture {arch}, expected qwen3")
        m = g.meta
        self.cfg = dict(
            dim=m["qwen3.embedding_length"], n_layers=m["qwen3.block_count"],
            n_heads=m["qwen3.attention.head_count"], n_kv_heads=m["qwen3.attention.head_count_kv"],
            head_dim=m.get("qwen3.attention.key_length",
                           m["qwen3.embedding_length"] // m["qwen3.attention.head_count"]),
            hidden_dim=m["qwen3.feed_forward_length"],
            rope_theta=float(m["qwen3.rope.freq_base"]),
            rms_eps=float(m["qwen3.attention.layer_norm_rms_epsilon"]))
        self.tokens = list(m["tokenizer.ggml.tokens"])
        self.cfg["vocab"] = len(self.tokens)
        self.types = list(m["tokenizer.ggml.token_type"])
        self.merges = list(m["tokenizer.ggml.merges"])

    def matrix(self, name):
        dims, ttype, b = self.g.raw(name)
        if ttype == gguf.GGML_Q8_0:
            return gguf.q8_0_split(b, dims)
        return quantize_q8(self.g.f32(name))

    def vector(self, name):
        return np.ascontiguousarray(self.g.f32(name), dtype="<f4").reshape(-1)

    def layer_name(self, i, field):
        return f"blk.{i}.{GGUF_LAYER[field]}.weight"


class SyntheticSource(Source):
    """A random Qwen3-shaped model, small enough for CI under TCG. Vocabulary:
    the 256 bytes, some merges, and the chat special tokens."""

    def __init__(self, seed=1, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=32,
                 hidden_dim=128):
        # The default is the 0.6B relationship: q_dim = n_heads * head_dim
        # is twice dim. --shape 1.7b passes q_dim == dim, 16/8 heads, and
        # a feed-forward of 3*dim, which is the 1.7B block.
        rng = np.random.default_rng(seed)
        b2u = bytes_to_unicode()
        tokens = [b2u[b] for b in range(256)]
        merges = []
        for pair in ["Ġ t", "h e", "Ġt he", "i n", "e r", "Ġ a", "o n", "r e", "Ġ s", "a t"]:
            l, r = pair.split()
            merges.append(pair)
            tokens.append(l + r)
        specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
        self.types = [1] * len(tokens) + [3] * len(specials)
        tokens += specials
        self.tokens, self.merges = tokens, merges
        self.cfg = dict(dim=dim, n_layers=n_layers, n_heads=n_heads, n_kv_heads=n_kv_heads,
                        head_dim=head_dim, hidden_dim=hidden_dim, vocab=len(tokens),
                        rope_theta=1000000.0, rms_eps=1e-6)
        q_dim, kv_dim = n_heads * head_dim, n_kv_heads * head_dim
        shapes = {"wq": (q_dim, dim), "wk": (kv_dim, dim), "wv": (kv_dim, dim), "wo": (dim, q_dim),
                  "w_gate": (hidden_dim, dim), "w_up": (hidden_dim, dim), "w_down": (dim, hidden_dim)}
        # Small embeddings and strong layers, so the greedy path wanders
        # instead of echoing the last token (tied heads favour that).
        self.t = {"embed": rng.normal(0, 0.05, (len(tokens), dim)).astype(np.float32),
                  "out_norm": (1 + 0.1 * rng.normal(size=dim)).astype(np.float32)}
        for i in range(n_layers):
            for f, shp in shapes.items():
                self.t[(i, f)] = rng.normal(0, 3 / np.sqrt(shp[1]), shp).astype(np.float32)
            for f, n in (("attn_norm", dim), ("ffn_norm", dim), ("q_norm", head_dim), ("k_norm", head_dim)):
                self.t[(i, f)] = (1 + 0.1 * rng.normal(size=n)).astype(np.float32)

    def matrix(self, name):
        return quantize_q8(self.t[name])

    def vector(self, name):
        return self.t[name]

    def layer_name(self, i, field):
        return (i, field)


def pack(src, out_path, rope_len):
    c = src.cfg
    w = Writer(out_path)
    real = isinstance(src, GGUFSource)
    print(f"model    dim {c['dim']}  layers {c['n_layers']}  heads {c['n_heads']}/{c['n_kv_heads']}"
          f"  head_dim {c['head_dim']}  ffn {c['hidden_dim']}  vocab {c['vocab']}")

    # Tokenizer: raw bytes per token.
    u2b = {v: k for k, v in bytes_to_unicode().items()}
    raw = []
    for tok, ttype in zip(src.tokens, src.types):
        if ttype in (3, 4):  # control / user-defined: literal text
            raw.append(tok.encode("utf-8"))
        else:
            try:
                raw.append(bytes(u2b[ch] for ch in tok))
            except KeyError:
                raw.append(tok.encode("utf-8", errors="surrogateescape"))
    index = {tok: i for i, tok in enumerate(src.tokens)}
    offs = np.zeros(len(raw) + 1, dtype="<u4")
    np.cumsum([len(r) for r in raw], out=offs[1:])
    tok_off = w.put(offs)
    tok_bytes = w.put(b"".join(raw))
    byte_tok = np.array([index[bytes_to_unicode()[b]] for b in range(256)], dtype="<u4")
    byte_tok_off = w.put(byte_tok)
    rows = []
    for rank, mline in enumerate(src.merges):
        l, r = mline.split(" ", 1)
        if l in index and r in index and (l + r) in index:
            rows.append(((index[l] << 32) | index[r], rank, index[l + r]))
    rows.sort()
    merges = np.array(rows, dtype=[("key", "<u8"), ("rank", "<u4"), ("result", "<u4")])
    merges_off = w.put(merges)

    def special(s):
        return index.get(s, 0xFFFFFFFF)

    # RoPE, NeoX layout: pair i with i + head_dim/2.
    half = c["head_dim"] // 2
    inv = 1.0 / (c["rope_theta"] ** (np.arange(half, dtype=np.float64) * 2 / c["head_dim"]))
    ang = np.arange(rope_len, dtype=np.float64)[:, None] * inv[None, :]
    rope_cos = w.put(np.cos(ang).astype("<f4"))
    rope_sin = w.put(np.sin(ang).astype("<f4"))

    out_norm = w.put(src.vector("output_norm.weight" if real else "out_norm"))
    q, d = src.matrix("token_embd.weight" if real else "embed")
    embed = w.put_q8(q, d)
    # 0 means the output head is the embedding. A GGUF with its own
    # output.weight (untied, or a duplicated tied head) is stored here.
    output = 0
    if real and "output.weight" in src.g.tensors:
        q, d = src.matrix("output.weight")
        output = w.put_q8(q, d)

    layer_offs = []
    for i in range(c["n_layers"]):
        lo = {}
        for f in LAYER_FIELDS:
            name = src.layer_name(i, f)
            if f in MATRICES:
                q, d = src.matrix(name)
                lo[f] = w.put_q8(q, d)
            else:
                lo[f] = w.put(src.vector(name))
        layer_offs.append(lo)
        print(f"\rlayer    {i + 1}/{c['n_layers']}", end="", flush=True)
    print()
    layers = w.put(np.array([[lo[f] for f in LAYER_FIELDS] for lo in layer_offs], dtype="<u8"))
    w.align()
    total = w.pos

    hdr = struct.pack(
        HEADER_FMT, MAGIC, VERSION, HEADER_SIZE, total,
        c["dim"], c["n_layers"], c["n_heads"], c["n_kv_heads"], c["head_dim"], c["hidden_dim"],
        c["vocab"], rope_len, c["rope_theta"], c["rms_eps"],
        special("<|endoftext|>"), special("<|im_start|>"), special("<|im_end|>"),
        special("<think>"), special("</think>"), 0,
        embed, out_norm, rope_cos, rope_sin, layers,
        tok_off, tok_bytes, merges_off, byte_tok_off, len(rows), 0, output)
    w.f.seek(0)
    w.f.write(hdr)
    w.f.close()
    print(f"wrote    {out_path}  {total / 2**20:.1f} MiB  {len(rows)} merges  rope {rope_len}"
          f"  {'untied head' if output else 'tied embeddings'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("gguf", nargs="?")
    p.add_argument("out")
    p.add_argument("--synthetic", action="store_true", help="pack a random tiny model instead")
    p.add_argument("--shape", choices=("0.6b", "1.7b"), default="0.6b",
                   help="synthetic geometry. 0.6b has q_dim = 2*dim. "
                        "1.7b has q_dim = dim, 16/8 heads, feed-forward = 3*dim")
    p.add_argument("--rope-len", type=int, default=4096, help="longest context the image supports")
    a = p.parse_args()
    if a.synthetic:
        if a.shape == "1.7b":
            # Shrunk Qwen3-1.7B: q_dim == dim, 16 query heads, 8 KV heads,
            # feed-forward three times the residual. Still tiny enough for TCG.
            src = SyntheticSource(dim=256, n_layers=2, n_heads=16, n_kv_heads=8,
                                  head_dim=16, hidden_dim=768)
        else:
            src = SyntheticSource()
        pack(src, a.out, min(a.rope_len, 512))
    else:
        if not a.gguf:
            p.error("a GGUF path is required unless --synthetic")
        pack(GGUFSource(a.gguf), a.out, a.rope_len)


if __name__ == "__main__":
    main()
