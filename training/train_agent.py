#!/usr/bin/env python3
"""LoRA fine-tune of Qwen3-0.6B on the kernel's own tool-writing transcripts
(scripts/agent_data.py build), then merge and save Hugging Face weights.

Each conversation is rendered exactly the way kernel/model.c feeds the
model in agent mode: the system turn from `agentprompt`, then for each user
turn "\\n<|im_start|>user\\n" + text + "<|im_end|>\\n<|im_start|>assistant\\n<think>
\\n\\n</think>\\n\\n", tool calls as "<tool_call>\\n{json}\\n</tool_call>", and tool
results as a user turn of <tool_response> blocks. Loss is on the tokens the
model must produce (its tool calls, its reply, and each <|im_end|>), nothing
else. Runs on CUDA if present, otherwise on the CPU.

    python training/train_agent.py --data training/out/agent_sft.jsonl \\
        --base models/Qwen3-0.6B-hf --out training/out/agent-merged
"""

import argparse
import json
import math
import os
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ASSISTANT_OPEN = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def segments(sample):
    """(text, trained) pieces of one conversation, in order."""
    segs = [(sample["system"], False)]
    turns = sample["turns"]
    i = 0
    while i < len(turns):
        t = turns[i]
        if t["role"] == "user":
            segs.append(("\n<|im_start|>user\n" + t["content"] + ASSISTANT_OPEN, False))
        elif t["role"] == "assistant":
            if "tool_call" in t:
                segs.append(("<tool_call>\n" + json.dumps(t["tool_call"]) + "\n</tool_call><|im_end|>", True))
            else:
                segs.append((t["content"] + "<|im_end|>", True))
        elif t["role"] == "tool":
            # consecutive tool results share one user turn
            body = "\n<|im_start|>user"
            while i < len(turns) and turns[i]["role"] == "tool":
                body += "\n<tool_response>\n" + turns[i]["content"] + "\n</tool_response>"
                i += 1
            segs.append((body + ASSISTANT_OPEN, False))
            continue
        i += 1
    return segs


def encode(tok, sample, max_len):
    ids, labels = [], []
    for text, trained in segments(sample):
        piece = tok(text, add_special_tokens=False)["input_ids"]
        ids += piece
        labels += piece if trained else [-100] * len(piece)
    return ids[:max_len], labels[:max_len]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="one or more JSONL files, comma-separated")
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0, help="use only this many samples")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=dtype).to(dev)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    rows = [json.loads(l) for path in a.data.split(",") if os.path.exists(path) for l in open(path)]
    random.Random(0).shuffle(rows)
    if a.limit:
        rows = rows[:a.limit]
    data = [encode(tok, r, a.max_len) for r in rows]
    trained_tokens = sum(sum(1 for x in lab if x != -100) for _, lab in data)
    print(f"{len(data)} conversations, {sum(len(i) for i, _ in data)} tokens, "
          f"{trained_tokens} trained, on {dev}")

    steps = math.ceil(len(data) * a.epochs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr,
                            weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 4) * max(0.0, 1 - s / max(1, steps // a.accum)))
    model.train()
    t0 = time.time()
    run_loss = 0.0
    for step in range(steps):
        ids, lab = data[step % len(data)]
        x = torch.tensor([ids], device=dev)
        y = torch.tensor([lab], device=dev)
        loss = model(input_ids=x, labels=y).loss / a.accum
        loss.backward()
        run_loss += loss.item()
        if (step + 1) % a.accum == 0 or step + 1 == steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            el = time.time() - t0
            print(f"step {step + 1}/{steps}  loss {run_loss:.4f}  {el / (step + 1):.1f} s/conv  "
                  f"eta {el / (step + 1) * (steps - step - 1) / 60:.0f} min", flush=True)
            run_loss = 0.0

    model = model.merge_and_unload()
    model = model.to(torch.bfloat16)
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    print(f"merged weights in {a.out}")


if __name__ == "__main__":
    main()
