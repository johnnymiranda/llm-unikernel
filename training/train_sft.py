#!/usr/bin/env python3
"""Full fine-tune of Qwen3 on the flywheel JSONL.

The kept run is every parameter on CUDA. Master weights stay fp32 so AdamW
at 2e-5 is a real update. The forward pass is bf16 autocast. The saved
checkpoint is bf16. A CPU machine is refused for that run. --smoke builds a
tiny random Qwen3, takes one step, and saves Hugging Face weights so
export_q8.py can pack them. That proves the pipeline. It is not a checkpoint
to boot.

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


def train_rows(rows):
    """Rows the optimizer sees. Held-back `split=val` rows are the GRPO prompts."""
    return [row for row in rows if row.get("split") != "val"]


def val_rows(rows):
    return [row for row in rows if row.get("split") == "val"]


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
    """Token windows. A row that does not fit is dropped, not trained as a prefix.

    The tail of a game is the frame loop. A clipped row would teach a listing
    that never reaches it.
    """
    data = []
    clipped = 0
    for row in rows:
        encoded = encode(tok, row, max_len)
        if not encoded:
            continue
        ids, labels, was = encoded
        if was:
            clipped += 1
            continue
        data.append((ids, labels))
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


def pad_batch(batch, pad_id):
    """Pad rows to the longest. Pad labels are -100 so they add no loss."""
    width = max(len(ids) for ids, _lab in batch)
    xs, ys = [], []
    for ids, lab in batch:
        pad = width - len(ids)
        xs.append(ids + [pad_id] * pad)
        ys.append(lab + [-100] * pad)
    return xs, ys


def plan_steps(n_rows, epochs, batch, accum, min_opt):
    """Forward count, optimizer steps, and the epoch count that produces them.

    `min_opt` lengthens the run by repeating rows. It does not raise the
    accumulation, which would make the step count smaller.
    """
    batch = max(1, int(batch))
    accum = max(1, int(accum))
    micro = max(1, math.ceil(n_rows * epochs / batch))
    opt_n = max(1, math.ceil(micro / accum))
    if min_opt and opt_n < min_opt:
        micro = int(min_opt) * accum
        opt_n = int(min_opt)
        epochs = (micro * batch) / n_rows
    return micro, opt_n, epochs


def lr_at(opt_i, opt_n, base):
    """Linear warmup over about 5% of optimizer steps, then cosine to zero.

    `opt_i` is 1-based.
    """
    warm = max(1, int(round(opt_n * 0.05)))
    if opt_i <= warm:
        return base * opt_i / warm
    span = max(1, opt_n - warm)
    prog = min(1.0, (opt_i - warm) / span)
    return base * 0.5 * (1.0 + math.cos(math.pi * prog))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--base", help="Hugging Face id or directory. Required unless --smoke.")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch", type=int, default=1,
                   help="rows per forward pass, padded to the longest")
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--min-opt-steps", type=int, default=0,
                   help="repeat rows until at least this many optimizer steps")
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = rows_of(a.data)
    if not rows:
        raise SystemExit(f"no rows in {a.data}")
    held = val_rows(rows)
    rows = train_rows(rows)
    if not rows:
        raise SystemExit(f"no train rows in {a.data}")
    random.Random(0).shuffle(rows)
    random.Random(1).shuffle(held)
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

        model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32)
        model.to(dev)
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        data, clipped = window(rows, tok, a.max_len)
        val_data, val_clipped = window(held, tok, a.max_len) if held else ([], 0)
        lr = a.lr
        pad_id = tok_hf.pad_token_id
        if pad_id is None:
            pad_id = tok_hf.eos_token_id if tok_hf.eos_token_id is not None else 0
        micro, opt_n, epochs = plan_steps(len(data), a.epochs, a.batch, a.accum, a.min_opt_steps)
        batch, accum = max(1, a.batch), max(1, a.accum)

    if not data:
        raise SystemExit("every row was empty after tokenization")
    if a.smoke:
        micro, opt_n, epochs = 1, 1, 1.0
        batch, accum, pad_id = 1, 1, 0
        lr = 1e-4
        val_data, val_clipped = [], 0
    trained = sum(sum(1 for x in lab if x != -100) for _, lab in data)
    warm = max(1, int(round(opt_n * 0.05)))
    print(f"{len(rows)} train records, {len(held)} held back, "
          f"{len(data)} fit in the window, {clipped} clipped, "
          f"{sum(len(i) for i, _ in data)} tokens, {trained} trained, {dev}",
          flush=True)
    print(f"optimizer steps {opt_n}  warmup {warm}  epochs {epochs:.2f}  "
          f"batch {batch}  accum {accum}", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    model.train()
    t0 = time.time()
    opt.zero_grad()
    running = 0.0
    idx = 0
    opt_i = 0
    for micro_i in range(micro):
        chunk = []
        for _ in range(batch):
            chunk.append(data[idx % len(data)])
            idx += 1
        xs, ys = pad_batch(chunk, pad_id)
        x = torch.tensor(xs, device=dev)
        y = torch.tensor(ys, device=dev)
        if dev == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(input_ids=x, labels=y).loss
        else:
            loss = model(input_ids=x, labels=y).loss
        loss = loss / accum
        loss.backward()
        running += float(loss.detach())
        if (micro_i + 1) % accum == 0 or micro_i + 1 == micro:
            opt_i += 1
            cur = lr_at(opt_i, opt_n, lr)
            for group in opt.param_groups:
                group["lr"] = cur
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            el = time.time() - t0
            print(f"opt {opt_i}/{opt_n}  lr {cur:.3e}  loss {running:.4f}  "
                  f"{el / opt_i:.2f} s/opt", flush=True)
            running = 0.0

    if val_data and not a.smoke:
        model.eval()
        total = 0.0
        with torch.no_grad():
            for ids, lab in val_data:
                x = torch.tensor([ids], device=dev)
                y = torch.tensor([lab], device=dev)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    vloss = model(input_ids=x, labels=y).loss
                total += float(vloss.detach())
        model.train()
        print(f"val loss {total / len(val_data):.4f} on {len(val_data)} rows, "
              f"{val_clipped} clipped", flush=True)

    if not a.smoke:
        model = model.to(dtype=torch.bfloat16)
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out, safe_serialization=True)
    if not a.smoke:
        tok_hf.save_pretrained(a.out)
    print(f"weights in {a.out}")


if __name__ == "__main__":
    main()
