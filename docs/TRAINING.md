# Training

Fine-tune a small model so it emits the assembly dialect in `docs/DESIGN.md`. The kernel runs the result on the CPU. Training does not.

This is sized for one 32 GB NVIDIA GPU (RTX 5090 class) on Windows. The toolchain lives in WSL2. No hostnames, no machine names, no paths off this repo. `training/` holds the fine-tune. Weights, the JSONL, and GGUFs stay in `training/out/` and are not committed. Regenerate them with the commands below.

## Recommendation

Full fine-tune of **Qwen3-0.6B** in BF16. Export **Q8_0** GGUF. That is the quantizer the kernel will implement (groups of 32 int8 values and an fp16 scale), and 0.6B and 1.7B share the Qwen3 block, so the inference code does not fork.

Do not train from scratch. The base model already follows a prompt and already has a tokenizer. We need a dialect, not a language.

LoRA is for a one-day ablation, not the run we keep. QLoRA is the wrong tool at this size: a 4-bit base plus adapters saves VRAM we have. Use it only if an experiment goes past about 4B, and that experiment should not be the model inside the kernel.

If Pong `smoke_ok` is still near zero after a real data flywheel (seeds, mutations, oracle-filtered samples, repair pairs, a full fine-tune), step up to a full fine-tune of **Qwen3-1.7B**. Same architecture, same export path. Stop there. A 7B model decodes too slowly on the CPU this kernel has, and it does not fix a missing ABI.

The base checkpoint is Apache-2.0: [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and the official Q8_0 GGUF [Qwen/Qwen3-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF). `scripts/fetch-model.sh` downloads `Qwen3-0.6B-Q8_0.gguf` (about 610 MiB) into `models/`. That file is the inference-engine bring-up weight. The fine-tune replaces it after export. Neither file is committed.

## What fits in 32 GB

Numbers are BF16 weights, FP32 Adam moments, FP32 gradients, gradient checkpointing, sequence length 2048. They are planning numbers, not a benchmark.

| Model | Weights | Adam + grads | What to do |
| --- | --- | --- | --- |
| Qwen3-0.6B | ~1.2 GB | ~4 GB | Full fine-tune. Batch 4–8 fits with room. This is the run. |
| Qwen3-1.7B | ~3.5 GB | ~11 GB | Full fine-tune is tight. Batch 1–2. If it OOMs, drop the batch, then the sequence, and only then fall back to LoRA rank 64. |
| 4B and up | | | Not the plan. QLoRA would be how, and we should not be here. |

## Dataset

Everything the model emits is the dialect in `docs/DESIGN.md`: the mnemonic subset, the `start` label, and `call`s only to `putpixel`, `fillrect`, `getkey`, `vsync`, `ticks`, `rand`, `fb_width`, `fb_height`, `halt_guest`. Original programs. Do not scrape a game's source, and do not put an IWAD or any commercial asset in the set.

Four sources, in the order they become available:

1. **Seeds**, written by hand, once the host assembler exists. A filled rectangle. A rectangle that moves. Pong. Flappy. One DDA column. Tens of programs, not thousands.
2. **Mutations** of those seeds. Change a color, a speed, a position, add a second rectangle. The mutation has to pass the oracle or it does not enter the set.
3. **Samples** from the model at temperature. Keep a sample only when the oracle accepts it. A sample that fails becomes a repair pair if the failure names a line, otherwise it is dropped. Do not train on unfiltered model output. That is how a 2B model learns to unroll a loop until it hits the token cap. The inspiration measured pure supervised fine-tuning at 0 of 32 holdout prompts compiling, and reinforcement learning against a live oracle is what moved it.
4. **Repair pairs.** Take a known-good program and break one line: a register that was never set, a dereference of zero, a `ud2`, a divide by zero. Record the vector, `CR2`, and the line. The target is the corrected line, not a rewritten program. Real faults come from the sandbox: `make repair-pairs` breaks seeds one line at a time, runs them in the kernel's repair loop, and writes the kernel's own records to `training/out/repair_pairs.jsonl`. `#UD` is not in the current mutation set, because the assembler rejects every encoding that would raise it.

SFT on oracle-filtered programs first, with the repair pairs mixed in as a second objective (given the fault, emit the replacement line). GRPO against the QEMU oracle is the lever to pull if SFT plateaus the way it did for the inspiration. It is not the first trainer we write. The first code in this pipeline is the host assembler, not a training loop.

A record looks like this. It lives in `training/out/` once a script exists, and that directory is gitignored.

```json
{
  "prompt": "draw an 80 by 24 amber rectangle at 40,40 and stop",
  "program": "start:\n    mov rdi, 40\n    ...\n    call halt_guest\n",
  "fault": {
    "vector": "PF",
    "cr2": "0x0",
    "line": 12,
    "text": "mov eax, [rbx]"
  },
  "repair": "mov eax, 0xF0A202"
}
```

`fault` is omitted on a clean accepted program. `repair` is omitted unless the record is a repair pair.

## Eval

Held-out prompts are written down before the first training run and never mutated into the train set. Report all three numbers every run. Promote a checkpoint only when `assemble_ok` and `run_ok` both beat the previous checkpoint on that holdout. `smoke_ok` is the bar for closing a milestone, not a loss term to chase with a noisy reward.

| Metric | Pass |
| --- | --- |
| `assemble_ok` | The host assembler accepts the listing and the bytes match the golden file for any seed that has one. |
| `run_ok` | The sandbox accepts the listing. It halted through `halt_guest`, or it reached 300 `vsync`s, with no fault and no timeout, and it called `vsync` at least once. 300 is the cap the repair loop already uses. A finished drawing does not have to spin for three seconds. |
| `smoke_ok` | The task predicate below. |
| `patch_at_1` | One repair round turns a broken seed into `run_ok`. |

Smoke predicates, checked by the harness, not by eye:

- **Rectangle.** Screendump contains at least a few hundred pixels of the requested color inside the requested box, and the guest ended in `halt_guest`.
- **Pong.** The ball's bounding box moves across frames. An injected key moves a paddle. The score changes after a miss. The ball is not stuck against a wall.
- **Flappy.** An injected key changes the bird's y. A collision ends in `halt_guest`, not a fault.
- **Repair.** `patch_at_1` on a fixed set of broken programs: a null dereference, an illegal opcode, a divide by zero.

The harness is headless QEMU on `build/llm-unikernel.iso`, the same image `make test` boots. It injects the listing (a module, or a serial protocol once one exists), injects keys with the monitor, and reads the serial fault line. The screendump path is the one `scripts/boot_test.py` already uses.

## Tooling

Windows host, WSL2, `uv`. The NVIDIA driver is installed on Windows. WSL sees the GPU. Do not install a second CUDA toolkit as the primary path. Check with `nvidia-smi` inside WSL before spending time on a CPU torch wheel.

```sh
cd training
uv sync
```

`uv sync` on the committed `pyproject.toml` will pull a default torch build, which may be CPU-only. Install the CUDA build of torch that matches the driver WSL reports before a real run. Outputs go to `training/out/` and stay gitignored.

The pipeline:

1. `python3 scripts/flywheel.py` writes `training/out/sft.jsonl`. Seeds, mutations, temperature samples (when `--model-bin` is a packed image), and fixed repair pairs. A row is kept only when the host assembler accepts it and the sandbox halts cleanly or reaches the frame cap. The script prints a 5-word gram and verbatim-phrase check against `training/holdout.py` and exits non-zero on a hit.
2. `uv run --project training python training/train_sft.py --base Qwen/Qwen3-0.6B --data training/out/sft.jsonl --out training/out/qwen3-0.6b` is the full fine-tune. It refuses to start on CPU. `--smoke` is a one-step tiny Qwen3 used to prove the pipeline, not a checkpoint to boot.
3. `python3 training/export_q8.py --hf training/out/qwen3-0.6b --out training/out/qwen3-0.6b-q8.gguf --vocab hf` writes Q8_0. `llama.cpp`'s `convert_hf_to_gguf.py --outtype q8_0` is the other exporter if the checkpoint has no `vocab.json`.
4. `python3 tools/pack_model.py` turns that GGUF into the flat image. `make iso-model MODEL_GGUF=path` packs it into the ISO.
5. `python3 scripts/eval_holdout.py --model-bin training/out/qwen3-0.6b.bin` boots the ISO and prints `assemble_ok`, `run_ok`, `smoke_ok`, and `patch_at_1`, plus the leak check. `--self-test` scores the hand-written guests instead of a model.

`scripts/gpu_train.sh` is that sequence. `training/train_agent.py` is still the LoRA ablation for tool transcripts. It is not the run we keep.
