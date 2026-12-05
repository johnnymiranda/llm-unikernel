#!/usr/bin/env python3
"""Write a Qwen3 Q8_0 GGUF the packer can read.

    python3 training/export_q8.py --synthetic training/out/smoke.gguf
    python3 training/export_q8.py --hf training/out/smoke-hf --out training/out/smoke.gguf --vocab synthetic
    python3 training/export_q8.py --hf /path/to/Qwen3-0.6B --out tuned.gguf --vocab hf

--vocab synthetic is the 271-token stand-in pack_model's random model uses.
Real Qwen weights need --vocab hf. transformers 5 writes tokenizer.json
only: the BPE vocab, the merges, and the added chat tokens (<|im_start|>
and the rest). Those added ids are rows of the embedding. Leave them out
and the packed header's special-token id is all-ones, which faults in
embed_row. vocab.json plus merges.txt still work when tokenizer.json is
absent. If neither pair is there, the script names the llama.cpp converter.

Matrices are GGML Q8_0 (fp16 scale, 32 int8s), the same rounding as
tools/pack_model.py. Norms stay f32. No untied output head.
"""

import argparse
import glob
import json
import os
import struct
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from pack_model import SyntheticSource, quantize_q8  # noqa: E402

GGML_F32 = 0
GGML_Q8_0 = 8
V_U32, V_F32, V_STR, V_ARR = 4, 6, 8, 9
ALIGN = 32

def is_matrix(name):
    if name == "token_embd.weight":
        return True
    return name.endswith((
        ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
        ".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"))


def synth_vocab():
    src = SyntheticSource()
    return list(src.tokens), list(src.types), list(src.merges)


def fit_vocab(tokens, types, n):
    tokens, types = list(tokens), list(types)
    while len(tokens) < n:
        tokens.append(f"<extra_{len(tokens)}>")
        types.append(4)
    if len(tokens) > n:
        raise SystemExit(f"vocab has {len(tokens)} tokens but the embedding has {n} rows")
    return tokens, types


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        blob = f.read()
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        a, b = meta["data_offsets"]
        buf = blob[a:b]
        dt = meta["dtype"]
        if dt == "F32":
            arr = np.frombuffer(buf, dtype="<f4")
        elif dt == "BF16":
            u = np.frombuffer(buf, dtype="<u2").astype(np.uint32) << 16
            arr = u.view(np.float32)
        elif dt == "F16":
            arr = np.frombuffer(buf, dtype="<f2").astype(np.float32)
        else:
            raise SystemExit(f"{name}: dtype {dt} is not f32/f16/bf16")
        out[name] = np.array(arr, dtype=np.float32).reshape(meta["shape"])
    return out


def load_hf_weights(path):
    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    if not files:
        raise SystemExit(f"no safetensors in {path}")
    w = {}
    for fn in files:
        w.update(load_safetensors(fn))
    cfg = json.load(open(os.path.join(path, "config.json")))
    n_layers = cfg["num_hidden_layers"]
    head_dim = cfg.get("head_dim") or (cfg["hidden_size"] // cfg["num_attention_heads"])
    mapped = {
        "token_embd.weight": w["model.embed_tokens.weight"],
        "output_norm.weight": w["model.norm.weight"],
    }
    if "lm_head.weight" in w and not np.array_equal(w["lm_head.weight"], w["model.embed_tokens.weight"]):
        raise SystemExit("untied lm_head is not supported; the kernel uses the tied embedding")
    for i in range(n_layers):
        p = f"model.layers.{i}."
        pairs = {
            "attn_norm": "input_layernorm.weight",
            "attn_q": "self_attn.q_proj.weight",
            "attn_k": "self_attn.k_proj.weight",
            "attn_v": "self_attn.v_proj.weight",
            "attn_q_norm": "self_attn.q_norm.weight",
            "attn_k_norm": "self_attn.k_norm.weight",
            "attn_output": "self_attn.o_proj.weight",
            "ffn_norm": "post_attention_layernorm.weight",
            "ffn_gate": "mlp.gate_proj.weight",
            "ffn_up": "mlp.up_proj.weight",
            "ffn_down": "mlp.down_proj.weight",
        }
        for gg, hf in pairs.items():
            key = p + hf
            if key not in w:
                raise SystemExit(f"missing {key}")
            mapped[f"blk.{i}.{gg}.weight"] = w[key]
    shape = dict(
        dim=cfg["hidden_size"], n_layers=n_layers,
        n_heads=cfg["num_attention_heads"], n_kv_heads=cfg["num_key_value_heads"],
        head_dim=head_dim, hidden=cfg["intermediate_size"],
        rope_theta=float(cfg.get("rope_theta", 1000000.0)),
        rms_eps=float(cfg.get("rms_norm_eps", 1e-6)),
        vocab=mapped["token_embd.weight"].shape[0])
    return shape, mapped


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _merge_line(item):
    if isinstance(item, str):
        return item
    if isinstance(item, (list, tuple)) and len(item) == 2:
        return f"{item[0]} {item[1]}"
    return None


def load_hf_vocab(path, n):
    """Token strings, GGML types, and BPE merges for an HF checkpoint.

    Chat tokens often exist only in tokenizer.json's added_tokens, not in
    vocab.json. They have to land on those ids. special:true (and the chat
    tokens this kernel splices in) are control tokens, type 3. Other added
    tokens stay normal, type 1, so a user token is not treated as control.
    """
    vpath = os.path.join(path, "vocab.json")
    mpath = os.path.join(path, "merges.txt")
    tjson = os.path.join(path, "tokenizer.json")
    vocab, merges = None, None
    added, added_special = {}, set()
    if os.path.exists(tjson):
        tj = _read_json(tjson)
        for t in tj.get("added_tokens") or []:
            content, tid = t.get("content"), t.get("id")
            if not isinstance(content, str) or tid is None:
                continue
            added[content] = int(tid)
            if t.get("special"):
                added_special.add(content)
        model = tj.get("model") or {}
        if model.get("type") == "BPE" and isinstance(model.get("vocab"), dict):
            vocab = model["vocab"]
            merges = []
            for item in model.get("merges") or []:
                line = _merge_line(item)
                if line:
                    merges.append(line)
    if vocab is None and os.path.exists(vpath) and os.path.exists(mpath):
        vocab = _read_json(vpath)
        merges = []
        with open(mpath, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    merges.append(line)
    if vocab is None:
        raise SystemExit(
            "this checkpoint has no tokenizer.json and no vocab.json plus merges.txt. "
            "Export with llama.cpp instead:\n"
            "  python convert_hf_to_gguf.py " + path + " --outtype q8_0 --outfile tuned.gguf")
    # added_tokens win on a shared id. A base string must not paint over them.
    base = {str(k): int(v) for k, v in vocab.items() if str(k) not in added}
    ids = list(base.values()) + list(added.values())
    if not ids:
        raise SystemExit(f"no tokens in {path}")
    size = max(ids) + 1
    tokens = [f"<extra_{i}>" for i in range(size)]
    for tok, i in base.items():
        tokens[i] = tok
    for tok, i in added.items():
        tokens[i] = tok
    specials = {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"}
    tcfg = os.path.join(path, "tokenizer_config.json")
    if os.path.exists(tcfg):
        tc = _read_json(tcfg)
        for key in ("bos_token", "eos_token", "unk_token", "pad_token"):
            v = tc.get(key)
            if isinstance(v, dict):
                v = v.get("content")
            if isinstance(v, str):
                specials.add(v)
        for s in tc.get("additional_special_tokens") or []:
            specials.add(s if isinstance(s, str) else s.get("content", ""))
    specials.update(added_special)
    types = [3 if t in specials else 1 for t in tokens]
    return fit_vocab(tokens, types, n), merges


def random_model(seed=0):
    tokens, types, merges = synth_vocab()
    rng = np.random.default_rng(seed)
    dim, layers, heads, kv, hd, hid = 64, 2, 4, 2, 16, 128
    vocab = len(tokens)
    shape = dict(dim=dim, n_layers=layers, n_heads=heads, n_kv_heads=kv, head_dim=hd,
                 hidden=hid, rope_theta=1e6, rms_eps=1e-6, vocab=vocab)
    t = {
        "token_embd.weight": rng.normal(0, 0.02, (vocab, dim)).astype(np.float32),
        "output_norm.weight": np.ones(dim, np.float32),
    }
    q_dim, kv_dim = heads * hd, kv * hd
    mats = {
        "attn_q": (q_dim, dim), "attn_k": (kv_dim, dim), "attn_v": (kv_dim, dim),
        "attn_output": (dim, q_dim), "ffn_gate": (hid, dim), "ffn_up": (hid, dim),
        "ffn_down": (dim, hid),
    }
    vecs = {"attn_norm": dim, "ffn_norm": dim, "attn_q_norm": hd, "attn_k_norm": hd}
    for i in range(layers):
        for name, shp in mats.items():
            t[f"blk.{i}.{name}.weight"] = rng.normal(0, 0.02, shp).astype(np.float32)
        for name, n in vecs.items():
            t[f"blk.{i}.{name}.weight"] = np.ones(n, np.float32)
    return shape, tokens, types, merges, t


def q8_bytes(w):
    if w.ndim != 2 or w.shape[1] % 32 != 0:
        raise SystemExit(f"Q8_0 wants a matrix whose columns are a multiple of 32, got {w.shape}")
    q, d = quantize_q8(np.ascontiguousarray(w, dtype=np.float32))
    dt = np.dtype([("d", "<f2"), ("q", "i1", 32)])
    blocks = np.empty(d.shape[0], dtype=dt)
    blocks["d"] = d.astype(np.float16)
    blocks["q"] = q.reshape(-1, 32)
    return blocks.tobytes()


class GGUFWriter:
    def __init__(self):
        self.kv = []

    def add(self, key, vtype, val):
        self.kv.append((key, vtype, val))

    def _str(self, s):
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def _val(self, vtype, val):
        if vtype == V_U32:
            return struct.pack("<I", int(val))
        if vtype == V_F32:
            return struct.pack("<f", float(val))
        if vtype == V_STR:
            return self._str(val)
        if vtype == V_ARR:
            et, items = val
            out = struct.pack("<IQ", et, len(items))
            for it in items:
                out += self._val(et, it)
            return out
        raise SystemExit(f"bad gguf type {vtype}")

    def write(self, path, tensors):
        """tensors: name -> (ggml_type, dims list, bytes). dims[0] is the row length."""
        meta = b""
        for key, vtype, val in self.kv:
            meta += self._str(key) + struct.pack("<I", vtype) + self._val(vtype, val)
        off = 0
        ordered = []
        for name, (tt, dims, blob) in tensors.items():
            pad = (-off) % ALIGN
            off += pad
            ordered.append((name, tt, dims, off, blob))
            off += len(blob)
        infos = b""
        for name, tt, dims, toff, blob in ordered:
            infos += self._str(name)
            infos += struct.pack("<I", len(dims))
            for d in dims:
                infos += struct.pack("<Q", int(d))
            infos += struct.pack("<IQ", tt, toff)
        header = b"GGUF" + struct.pack("<IQQ", 3, len(ordered), len(self.kv))
        raw = header + meta + infos
        file_pad = (-len(raw)) % ALIGN
        data = b""
        cursor = 0
        for name, tt, dims, toff, blob in ordered:
            gap = toff - cursor
            data += b"\0" * gap
            data += blob
            cursor = toff + len(blob)
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "wb") as f:
            f.write(raw + (b"\0" * file_pad) + data)
        print(f"wrote {path}  {os.path.getsize(path)} bytes  {len(ordered)} tensors")


def tensor_bytes(name, arr):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if is_matrix(name):
        rows, cols = arr.shape
        return GGML_Q8_0, [cols, rows], q8_bytes(arr)
    flat = arr.reshape(-1)
    return GGML_F32, [flat.shape[0]], flat.astype("<f4").tobytes()


def emit(path, shape, tokens, types, merges, weights):
    g = GGUFWriter()
    g.add("general.architecture", V_STR, "qwen3")
    g.add("general.alignment", V_U32, ALIGN)
    g.add("general.name", V_STR, "qwen3")
    g.add("qwen3.embedding_length", V_U32, shape["dim"])
    g.add("qwen3.block_count", V_U32, shape["n_layers"])
    g.add("qwen3.attention.head_count", V_U32, shape["n_heads"])
    g.add("qwen3.attention.head_count_kv", V_U32, shape["n_kv_heads"])
    g.add("qwen3.attention.key_length", V_U32, shape["head_dim"])
    g.add("qwen3.feed_forward_length", V_U32, shape["hidden"])
    g.add("qwen3.rope.freq_base", V_F32, shape["rope_theta"])
    g.add("qwen3.attention.layer_norm_rms_epsilon", V_F32, shape["rms_eps"])
    g.add("qwen3.context_length", V_U32, 2048)
    g.add("tokenizer.ggml.model", V_STR, "gpt2")
    g.add("tokenizer.ggml.tokens", V_ARR, (V_STR, tokens))
    g.add("tokenizer.ggml.token_type", V_ARR, (V_U32, [int(t) for t in types]))
    g.add("tokenizer.ggml.merges", V_ARR, (V_STR, merges))
    tensors = {}
    for name, arr in weights.items():
        tensors[name] = tensor_bytes(name, arr)
    g.write(path, tensors)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--hf")
    p.add_argument("--out", required=True)
    p.add_argument("--vocab", choices=("synthetic", "hf"), default="synthetic")
    a = p.parse_args()
    if a.synthetic:
        shape, tokens, types, merges, weights = random_model()
        emit(a.out, shape, tokens, types, merges, weights)
        return 0
    if not a.hf:
        p.error("pass --synthetic or --hf DIR")
    shape, weights = load_hf_weights(a.hf)
    if a.vocab == "synthetic":
        tokens, types, merges = synth_vocab()
        tokens, types = fit_vocab(tokens, types, shape["vocab"])
    else:
        (tokens, types), merges = load_hf_vocab(a.hf, shape["vocab"])
    emit(a.out, shape, tokens, types, merges, weights)
    return 0


if __name__ == "__main__":
    sys.exit(main())
