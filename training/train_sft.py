#!/usr/bin/env python3
"""Full fine-tune of Qwen3 on the flywheel JSONL.

The kept run is every parameter, BF16, AdamW, on CUDA. A CPU machine is
refused for that run. --smoke builds a tiny random Qwen3, takes one step,
and saves Hugging Face weights so export_q8.py can pack them. That proves
the pipeline. It is not a checkpoint to boot.

The user turn for a program is training/dialect.py's prefix plus the task.
A repair turn is the kernel's repair prompt, and the target is the one
replacement line. Loss is on those assistant tokens only, after the empty
think block kernel/model.c prefills for `ask`.

    uv run python train_sft.py --smoke --data out/sft.jsonl --out out/smoke-hf
    uv run python train_sft.py --base Qwen/Qwen3-0.6B --data out/sft.jsonl --out out/qwen3-0.6b
"""

import argparse
import json
import math
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "training"))
import dialect  # noqa: E402

ASSISTANT_OPEN = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def rows_of(path):
    out = []
    for part in path.split(","):
        if not part or not os.path.exists(part):
            continue
        with open(part) as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
    return out


def turns(row):
    if row.get("kind") == "repair":
        user, assistant = row["prompt"], row["repair"]
    else:
        user, assistant = dialect.user_text(row["prompt"]), row["program"]
    return user, assistant


def encode(tok, row, max_len):
    user, assistant = turns(row)
    pre = "<|im_start|>user\n" + user + ASSISTANT_OPEN
    post = assistant + "<|im_end|>"
    a = tok(pre)
    b = tok(post)
    # The tail is where a game calls vsync. Clipping it trains a prefix that
    # never reaches a frame. The log prints how many rows were cut.
    clipped = len(a) + len(b) > max_len
    ids = (a + b)[:max_len]
    labels = ([-100] * len(a) + b)[:max_len]
    if not any(x != -100 for x in labels):
        return None
    return ids, labels, clipped


def window(rows, tok, max_len):
    data = []
    clipped = 0
    for row in rows:
        encoded = encode(tok, row, max_len)
        if not encoded:
            continue
        ids, labels, was = encoded
        data.append((ids, labels))
        clipped += int(was)
    return data, clipped


def build_tiny(torch):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    # Same width the synthetic GGUF uses, so a --vocab synthetic export matches
    # once the embedding is padded up to the tokenizer the packer expects.
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from pack_model import SyntheticSource
    vocab = len(SyntheticSource().tokens)
    cfg = Qwen3Config(
        vocab_size=vocab,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        tie_word_embeddings=True,
        attention_dropout=0.0,
    )
    if hasattr(cfg, "_attn_implementation"):
        cfg._attn_implementation = "eager"
    model = Qwen3ForCausalLM(cfg)
    model.config.use_cache = False
    return model, vocab


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--base", help="Hugging Face id or directory. Required unless --smoke.")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = rows_of(a.data)
    if not rows:
        raise SystemExit(f"no rows in {a.data}")
    random.Random(0).shuffle(rows)
    if a.limit:
        rows = rows[:a.limit]

    if a.smoke:
        dev = "cpu"
        model, vocab = build_tiny(torch)
        model.to(dev)

        def tok(text):
            return [b if b < vocab else 0 for b in text.encode("utf-8")]

        # The shared prefix is a few hundred bytes. A 256 cap would drop every
        # program row and train only on the short repair lines.
        data, clipped = window(rows, tok, min(a.max_len, 1024))
        steps = 1
        lr = 1e-4
        accum = 1
    else:
        if not a.base:
            raise SystemExit("pass --base, or --smoke for the CPU pipeline check")
        if not torch.cuda.is_available():
            raise SystemExit(
                "full fine-tune wants CUDA. This process is on CPU. "
                "See docs/TRAINING.md for the GPU command. --smoke proves the pipeline here.")
        dev = "cuda"
        torch.manual_seed(0)
        tok_hf = AutoTokenizer.from_pretrained(a.base)

        def tok(text):
            return tok_hf(text, add_special_tokens=False)["input_ids"]

        model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16)
        model.to(dev)
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        data, clipped = window(rows, tok, a.max_len)
        steps = max(1, math.ceil(len(data) * a.epochs))
        lr = a.lr
        accum = a.accum

    if not data:
        raise SystemExit("every row was empty after tokenization")
    trained = sum(sum(1 for x in lab if x != -100) for _, lab in data)
    print(f"{len(rows)} records, {len(data)} fit in the window, {clipped} clipped, "
          f"{sum(len(i) for i, _ in data)} tokens, {trained} trained, {dev}",
          flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    model.train()
    t0 = time.time()
    opt.zero_grad()
    running = 0.0
    for step in range(steps):
        ids, lab = data[step % len(data)]
        x = torch.tensor([ids], device=dev)
        y = torch.tensor([lab], device=dev)
        loss = model(input_ids=x, labels=y).loss / accum
        loss.backward()
        running += loss.item()
        if (step + 1) % accum == 0 or step + 1 == steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            el = time.time() - t0
            print(f"step {step + 1}/{steps}  loss {running:.4f}  {el / (step + 1):.2f} s/step",
                  flush=True)
            running = 0.0

    if not a.smoke:
        model = model.to(torch.bfloat16)
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out, safe_serialization=True)
    if not a.smoke:
        tok_hf.save_pretrained(a.out)
    print(f"weights in {a.out}")


if __name__ == "__main__":
    main()
