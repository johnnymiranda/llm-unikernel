# Training

Fine-tune a small model so it emits the assembly dialect in `docs/DESIGN.md`. The kernel runs the result on the CPU. Training does not.

This is sized for one GPU with about 32 GB. No hostnames, no machine names, no paths off this repo. `training/` holds the fine-tune. Weights, the JSONL, and GGUFs stay in `training/out/` and are not committed. Regenerate them with the commands below.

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

Everything the model emits is the dialect in `docs/DESIGN.md`: the mnemonic subset, the `start` label, and `call`s only to `putpixel`, `fillrect`, `getkey`, `vsync`, `ticks`, `rand`, `fb_width`, `fb_height`, `halt_guest`, `map_w`, `map_h`, `map_cell`, `spawn_x`, `spawn_y`, `spawn_ang`, `door_open`, `sprite_n`, `sprite_x`, `sprite_y`, `sprite_rgb`. Original programs. Do not scrape a game's source, and do not put an IWAD or any commercial asset in the set. The raycaster is linked from separate generations. Do not train one listing that is the whole view.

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

`uv`. The NVIDIA driver has to be visible to the process that runs torch. Do not install a second CUDA toolkit as the primary path. Check with `nvidia-smi` before spending time on a CPU torch wheel.

```sh
cd training
uv sync
```

`uv sync` on the committed `pyproject.toml` will pull a default torch build, which may be CPU-only. Install the CUDA build of torch that matches `nvidia-smi` before a real run. Outputs go to `training/out/` and stay gitignored.

The pipeline:

1. `python3 scripts/flywheel.py` writes `training/out/sft.jsonl`. Seeds, mutations, temperature samples (when `--model-bin` is a packed image), and fixed repair pairs. A row is kept only when the host assembler accepts it and the sandbox halts cleanly or reaches the frame cap. The script prints a 5-word gram and verbatim-phrase check against `training/holdout.py` and exits non-zero on a hit.
2. `uv run --project training python training/train_sft.py --base Qwen/Qwen3-0.6B --data training/out/sft.jsonl --out training/out/qwen3-0.6b` is the full fine-tune. It refuses to start on CPU. `--smoke` is a one-step tiny Qwen3 used to prove the pipeline, not a checkpoint to boot.
3. `python3 training/export_q8.py --hf training/out/qwen3-0.6b --out training/out/qwen3-0.6b-q8.gguf --vocab hf` writes Q8_0. It reads `tokenizer.json` (transformers 5 writes that file and not `vocab.json` / `merges.txt`) and overlays `added_tokens`, so `<|im_start|>` and the other chat ids are real rows. `vocab.json` plus `merges.txt` still work when `tokenizer.json` is absent. `llama.cpp`'s `convert_hf_to_gguf.py --outtype q8_0` is the other exporter if neither is there.
4. `python3 tools/pack_model.py` turns that GGUF into the flat image. `make iso-model MODEL_GGUF=path` packs it into the ISO.
5. `python3 scripts/eval_holdout.py --model-bin training/out/qwen3-0.6b.bin` boots the ISO and prints `assemble_ok`, `run_ok`, `smoke_ok`, and `patch_at_1`, plus the leak check. `--self-test` scores the hand-written guests instead of a model.

`scripts/gpu_train.sh` is that sequence. With no checkpoint in `training/out/` it is round 1. When `training/out/qwen3-0.6b.bin` and `training/out/qwen3-0.6b/` are already there, the same command is round 2. It re-scores the round-1 bin first (`training/out/holdout-r1-3072.json`, game prompts at 3072 tokens), samples from that packed model (`--sample-tokens 3072`, game prompts first), continues SFT from that Hugging Face directory, and writes `training/out/qwen3-0.6b-r2.bin` plus `training/out/holdout-r2.json`. It then full-fine-tunes `Qwen/Qwen3-1.7B` on the same JSONL into `training/out/qwen3-1.7b-r2.*` and `training/out/holdout-1.7b-r2.json`. The round-1 bin is not an output path. `TAG=r1` forces a fresh round 1. `BASE` overrides the 0.6B weights and `BASE_17` the 1.7B weights. `WHICH=0.6b` or `WHICH=1.7b` runs one of the two. `training/train_agent.py` is still the LoRA ablation for tool transcripts. It is not the run we keep.

## Round 1

Measured 5 Dec 2026. Full fine-tune of `Qwen/Qwen3-0.6B`, 1 epoch, 87 steps, lr `2e-5`, batch 1, grad accum 8. Peak GPU memory about 12.7 GB. Wall time 61 s. Loss 5.7884 at step 8, 0.6845 at step 87. The flywheel wrote 8 seeds, 18 mutations, 26 programs (32 prompt rows), 55 fixed repair pairs, 87 records. The sample stage was skipped (no `--model-bin`). Leak check clean: 11 holdouts, max 5-word overlap 0.

The packed image `training/out/qwen3-0.6b.bin` is not committed. sha256 `95a7d310795540d0de5fc53493c98fd7e667524e8b50ae7fe86b85f291aa87e8`.

Holdout, base Qwen3-0.6B Q8_0 against this checkpoint. Greedy. The 1024-token column is the same checkpoint with `--tokens 1024`.

| Metric | Base | Round 1, 160 tok | Round 1, 1024 tok |
| --- | --- | --- | --- |
| `assemble_ok` | 0/5 | 5/5 | 5/5 |
| `run_ok` | 0/5 | 2/5 | 2/5 |
| `smoke_ok` | 0/5 | 2/5 | 2/5 |
| `patch_at_1` | 0/2 | 1/2 | 1/2 |

`smoke_ok` is rect-a and rect-b. repair-null passed `patch_at_1` (the model emitted `mov rax, 40`). repair-div failed (the model emitted `mov r8, BG`).

Pong-a, pong-b, and flappy-a assemble and fault before the first vsync. At 160 tokens the listings are 18 lines. At 1024 tokens they are 114 lines, against 311 lines in `guest/pong.s`, and the pass/fail numbers do not move. That does not show the model can finish the game. The 1024-token budget can still cut the listing before `vsync`. The next score uses 3072 tokens for pong and flappy, and each row records whether generation stopped on `<|im_end|>` or hit the cap. `llm_host` and a 4 GiB guest both use a 4096 context, so that generation fits with room for the chat prefix.

Phase 7's bar is met: assemble_ok and run_ok both beat the base. Pong smoke_ok is still 0. Stay on 0.6B for round 2.

## Round 2

What round 1 did not teach:

- The mutation budget was spent on color equs, so no paddle listing was retargeted off w/s/q. Key triples are emitted first now. Held-out i/k/x stay out of the corpus.
- One 311-line Pong and one hopper were drowned by short rectangles and 55 repair lines. `training/seeds/bounce.s` is a block that reverses at the edges. `training/seeds/lifter.s` is a second fall-and-stop program. `training/seeds/volley.s` is a rally of 191 lines: the near bat answers `w` and `s`, the far bat follows, and a tally is drawn when the ball passes either side. Bounce, the hopper, the lifter, and volley are marked curriculum and written twice. `guest/pong.s` and `training/seeds/rally.s` stay in the set once. Rally now draws the near-side tally as well as the far one, and it applies a burst of keys in the same frame. Samples from `--model-bin` draw the curriculum prompts first, at 3072 tokens for a game, and still have to pass the oracle. With QEMU, a rectangle, a rally, or a hopper is kept only when `smoke_ok` passes.
- `train_sft.py` keeps fp32 master weights and runs the forward pass in bf16. AdamW is not applied to bf16 parameters. The schedule is a linear warmup of about 5% of optimizer steps, then cosine decay. The saved checkpoint is bf16. It prints the optimizer step count. Round 1 was 87 rows at grad accum 8, about 11 updates. Round 2 passes `--min-opt-steps 100`, which repeats rows until there are at least 100 optimizer steps. `--batch` pads to the longest row in the forward.
- `train_sft.py` clips a row at `--max-len` from the tail and prints how many rows were clipped. Round 2 trains at 4096 so `guest/pong.s` plus the chat prefix is not cut. Eval and sampling for game prompts use 3072 tokens. A rectangle stays at 160.

```sh
scripts/gpu_train.sh
```

Run that from a checkout that already has `training/out/qwen3-0.6b.bin` and `training/out/qwen3-0.6b/`, and does not yet have the round-2 weights. Do not start it on CPU. The script writes three holdout files: `training/out/holdout-r1-3072.json` (the round-1 checkpoint scored again at 3072), `training/out/holdout-r2.json` (the 0.6B round 2), and `training/out/holdout-1.7b-r2.json` (the 1.7B fine-tune on the same JSONL). Read `cap_hits` in each file before comparing `smoke_ok`. A 7B model is still not the next step.

Measured 5 Dec 2026, from the tree before volley and the smoke gate. The flywheel kept 0 of 8 samples (7 cap, 1 `<|im_end|>`) and wrote 108 records: 53 programs and 55 repair rows, 8 distinct repair lines. Both fine-tunes were 100 optimizer steps, 7.41 epochs, max length 4096. 0.6B loss 0.034 in 89 s. 1.7B was fp32, loss 0.028 in 1085 s, peak 32147 of 32607 MiB. Holdout is greedy at 3072 tokens for pong and flappy.

| Metric | Round 1 at 3072 | 0.6B round 2 | 1.7B round 2 |
| --- | --- | --- | --- |
| `assemble_ok` | 2/5 | 3/5 | 2/5 |
| `run_ok` | 2/5 | 3/5 | 2/5 |
| `smoke_ok` | 2/5 | 2/5 | 2/5 |
| `patch_at_1` | 1/2 | 1/2 | 1/2 |
| `cap_hits` | 3/7 | 2/7 | 0/7 |
| leak | `0xF0C020`, `spc` | clean | clean |

`smoke_ok` is still the two rectangles. 0.6B `pong-b` assembled, stopped on `<|im_end|>` at 21 lines, and halted after one vsync with nothing drawn. 0.6B `pong-a` and `flappy-a` hit the cap. 1.7B stopped on `<|im_end|>` for every prompt, and its pong and flappy listings (128, 168, and 114 lines) did not assemble. Both models answered `repair-div` with `mov rdx, 80`, which is one of the repeated rectangle repairs. `repair-null` passed with a line other than the reference. The judge only checks that the first repair round stopped faulting.

Packed bins, not committed. 0.6B round 1 sha256 `95a7d310795540d0de5fc53493c98fd7e667524e8b50ae7fe86b85f291aa87e8`. 0.6B round 2 sha256 `4cdd4661753988ee22323efdc05c5fce54c8512435e139a5997ce5fb5530cdbb`. 1.7B round 2 sha256 `95857122e0dba79844cdfd9dc454b7a0d88bcbd0f5218107d5e7947ed95c5a1c`.

Phase 7 stays met: 0.6B round 2 beats round 1 on `assemble_ok` and `run_ok`. Pong `smoke_ok` is still 0, so phase 8 is open. The 1.7B run did not beat the 0.6B checkpoint, so it is not the model to continue.

## Round 3

Continue from the 0.6B round-2 weights. Do not train 1.7B again.

The flywheel is the one on this tree: volley, bounce, lifter, and hopper are in the set, samples are drawn from the round-2 bin at 3072 tokens, and a rectangle, a rally, or a hopper is kept only when `smoke_ok` passes. Repair rows are collapsed to one copy of each distinct line. Training is two epochs with `--min-opt-steps 0`, so the run is not stretched to 100 steps. The holdout JSON stores the assembler error and the listing.

```sh
scripts/gpu_train.sh
```

That command is round 3 when `training/out/qwen3-0.6b-r2.bin` and `training/out/qwen3-0.6b-r2/` are already present and round 3 is not. It writes `training/out/qwen3-0.6b-r3.bin` and `training/out/holdout-r3.json`.

Measured from that round. One SFT from the round-2 weights, 2 epochs, 17 steps, loss 0.167 to 0.0054. The flywheel kept 0 of 8 samples. Repairs went from 55 fixed pairs to 8 distinct lines, 68 records. Holdout matched round 2, so the checkpoint stays unpromoted. sha256 `1d6ce4f9624de6658c4b3bff1ee2b37d4cb5c1671194d376a5377b124521786b`.

| Metric | 0.6B round 2 | 0.6B round 3 |
| --- | --- | --- |
| `assemble_ok` | 3/5 | 3/5 |
| `run_ok` | 3/5 | 3/5 |
| `smoke_ok` | 2/5 | 2/5 |
| `patch_at_1` | 1/2 | 1/2 |
| `cap_hits` | 2/7 | 2/7 |
| leak | clean | clean |

`pong-a` hit the cap at 329 lines and defined `ry_done` twice. `pong-b` assembled, stopped, and drew three rectangles with one `vsync` and `halt_guest`. `flappy-a` hit the cap at 415 lines and used `ticks` as a label. `repair-div` answered `mov rdi, 40`.

## Round 4

Do not train 1.7B. One SFT epoch from the round-3 weights, then GRPO. `smoke_ok` is the promotion gate: keep the packed bin when a holdout game passes it, and when `assemble_ok` and `run_ok` both beat 3/5.

The set adds `training/seeds/tap.s` and `training/seeds/swing.s`, closed loops of 91 lines: draw, read `w` and `s`, move, `jmp frame`, then the data. `guest/pong.s`, `training/seeds/rally.s`, and `training/seeds/volley.s` stay in the set once. Key retargets of those three are not written. The dialect prefix says a game jumps back to its `frame` label and that the reply ends after the data section.

Rows with a duplicate label or a label that is a register, keyword, or ABI name are dropped. Repair targets come from the short games: a duplicated `frame`, a `ticks` label renamed back, and `mov r13, 7` / `mov r13, 5`. The held-out line `mov r13, 9` stays out of the set.

GRPO samples the SFT checkpoint. The reward is 0 on a token cap, 1 for stopping, 2 for assembling, 3 for a back-edge to `frame`, and 4 for `smoke_ok`. A batch of all zeros is written to `training/out/grpo-samples.jsonl` and the run stops without an update. The SFT directory is still there. `runframes` waits 180 seconds unless `--run-timeout` says otherwise. A still picture stays at 20 seconds.

From a fresh checkout that already has `training/out/qwen3-0.6b-r3.bin` and `training/out/qwen3-0.6b-r3/`:

```sh
make iso
make build/host/asmc build/host/llm_host
python3 scripts/flywheel.py --out training/out/sft-r4.jsonl \
    --model-bin training/out/qwen3-0.6b-r3.bin \
    --sample-tokens 3072 --sample-prompts 8 \
    --run-timeout 180
( cd training && uv sync )
uv run --project training python training/train_sft.py \
    --base training/out/qwen3-0.6b-r3 \
    --data training/out/sft-r4.jsonl \
    --out training/out/qwen3-0.6b-r4 \
    --epochs 1 --max-len 4096 --min-opt-steps 0
uv run --project training python training/grpo.py \
    --base training/out/qwen3-0.6b-r4 \
    --ref training/out/qwen3-0.6b-r4 \
    --data training/out/sft-r4.jsonl \
    --out training/out/qwen3-0.6b-r4-grpo \
    --dump training/out/grpo-samples.jsonl \
    --game-tokens 3072
uv run --project training python training/export_q8.py \
    --hf training/out/qwen3-0.6b-r4-grpo \
    --out training/out/qwen3-0.6b-r4-q8.gguf \
    --vocab hf
python3 tools/pack_model.py \
    training/out/qwen3-0.6b-r4-q8.gguf training/out/qwen3-0.6b-r4.bin
python3 scripts/eval_holdout.py \
    --model-bin training/out/qwen3-0.6b-r4.bin \
    --out training/out/holdout-r4.json \
    --tokens 160 --game-tokens 3072 \
    --corpus training/out/sft-r4.jsonl
```

If GRPO prints `grpo batch scored 0`, stop there and read `training/out/grpo-samples.jsonl`. `scripts/gpu_train.sh` is the same sequence when the round-3 weights are already present. That script's GRPO step is one update (`--steps` defaults to 1).

Measured from that run. The checkpoint is not promoted. SFT was 8 optimizer steps on 61 records. GRPO was one step, 4 prompts by 4 samples: 11 rewards at 0, one at 1, and 4 at 2 on the same rectangle prompt. Game groups were flat.

| Metric | Round 3 | Round 4 SFT | Round 4 GRPO |
| --- | --- | --- | --- |
| `assemble_ok` | 3/5 | 3/5 | 3/5 |
| `run_ok` | 3/5 | 3/5 | 3/5 |
| `smoke_ok` | 2/5 | 2/5 | 2/5 |
| `patch_at_1` | 1/2 | 1/2 | 1/2 |
| `cap_hits` | 2/7 | 2/7 | 2/7 |

`pong-b` is still three rectangles, one `vsync`, and `halt_guest`. `flappy-a` no longer uses `ticks` as a label. It repeats `frame:` and `wide:` until the cap. `repair-div` produced no line.

A serial write now times out instead of blocking, and each model-eval task boots its own guest. `--task-timeout` defaults to 300 seconds. `--send-timeout` defaults to 30 seconds.

## Round 5

Continue from `training/out/qwen3-0.6b-r4`, the round-4 SFT checkpoint. That directory is both the policy and the KL reference. Do not train 1.7B, and do not run another SFT epoch.

`guest/pong.s`, `training/seeds/rally.s`, and `training/seeds/volley.s` stay on disk for the self-test and are left out of the loss. `tap`, `swing`, `bounce`, `walker`, and `hopper` are written four times. The flywheel does not sample the previous checkpoint.

GRPO runs 32 steps, group 8, 2 prompts, temperature 0.9, learning rate 5e-6, KL 0.02. Steps 1-8 sample rectangles at 128 tokens. Steps 9-32 sample the short loops at 512 tokens. A capped sample scores `0.5 * (1 - duplicate-label fraction)`. A completion that stops still scores the ladder: stop, assemble, back-edge to `frame`, `smoke_ok`. A flat step is redrawn up to 3 times and then counted. A batch of all zeros is written to `training/out/grpo-samples-r5.jsonl` and the run stops without saving. Holdout generation stays at 3072 tokens. Promote when a holdout game passes `smoke_ok` and `assemble_ok` and `run_ok` both beat 3/5.

From a checkout that already has `training/out/qwen3-0.6b-r4/`:

```sh
make iso
make build/host/asmc build/host/llm_host
python3 scripts/flywheel.py --out training/out/sft-r5.jsonl \
    --max-mutations 6 --seed 1 --run-timeout 180
( cd training && uv sync )
uv run --project training python training/grpo.py \
    --base training/out/qwen3-0.6b-r4 \
    --ref training/out/qwen3-0.6b-r4 \
    --data training/out/sft-r5.jsonl \
    --out training/out/qwen3-0.6b-r5 \
    --dump training/out/grpo-samples-r5.jsonl \
    --steps 32 \
    --group 8 \
    --prompts 2 \
    --temperature 0.9 \
    --lr 5e-6 \
    --kl 0.02 \
    --game-tokens 512 \
    --rect-steps 8 \
    --rect-tokens 128 \
    --resample 3 \
    --seed 1
uv run --project training python training/export_q8.py \
    --hf training/out/qwen3-0.6b-r5 \
    --out training/out/qwen3-0.6b-r5-q8.gguf \
    --vocab hf
python3 tools/pack_model.py \
    training/out/qwen3-0.6b-r5-q8.gguf training/out/qwen3-0.6b-r5.bin
python3 scripts/eval_holdout.py \
    --model-bin training/out/qwen3-0.6b-r5.bin \
    --out training/out/holdout-r5.json \
    --tokens 160 --game-tokens 3072 \
    --task-timeout 300 --send-timeout 30 \
    --corpus training/out/sft-r5.jsonl
```

`scripts/gpu_train.sh` runs this sequence when `training/out/qwen3-0.6b-r4/` is already present. `TAG=r4` still runs round 4.

Measured from that run. The checkpoint is not promoted. GRPO took 32 steps and 19 optimizer updates. No holdout game passes `smoke_ok`.

| Metric | Round 4 SFT | Round 5 |
| --- | --- | --- |
| `assemble_ok` | 3/5 | 4/5 |
| `run_ok` | 3/5 | 4/5 |
| `smoke_ok` | 2/5 | 1/5 |
| `patch_at_1` | 1/2 | 1/2 |
| `cap_hits` | 2/7 | 0/7 |

`rect-b` is the only smoke pass. `rect-a` fails to assemble. `pong-a`, `pong-b`, and `flappy-a` are a few calls ending in `halt_guest` after one `vsync`. `repair-null` passes. `repair-div` produces no line.

The assemble reward was the same 2 for that halt as for a long frame with no `jmp frame`. Rectangle smoke ran only when the listing also had a back-edge, so a rectangle could not score above 2. Once every sample assembled, steps 3-8 and 26-32 stayed flat at mean reward 2.0 after three resamples. The back-edge tier showed up in 2 of 16 samples at step 15 and did not stick. Cap rate fell from 62% at step 9 to about 6% by step 11. Assemble rose from 0.62 to 0.94 over steps 19-25. The higher assemble and run counts are that halt stub.

## Round 6

Start again from `training/out/qwen3-0.6b-r4`. The round-5 policy is the halt stub. There is no further SFT epoch and no 1.7B run. The data mix is the round-5 mix.

A stopped listing that does not draw and does not jump back to `frame` scores 0.25. Assemble pays only after `call fillrect` or `call putpixel`: 1 plus smoke progress, 2 plus progress with a back-edge, 4 for `smoke_ok`. Rectangle pixels are scored without a back-edge. A rally's progress is the fraction of moved, lifted, score growth, and not stuck. A flat step is still redrawn up to 3 times.

GRPO is 32 steps, group 8, 2 prompts, temperature 1.0, learning rate 1e-6, KL 0.05. Steps 1-8 are rectangles at 128 tokens. Steps 9-32 are the short loops at 1024 tokens. Holdout generation stays at 3072. A rolling checkpoint lands in `training/out/qwen3-0.6b-r6-ckpt` every 4 steps. `--resume` on that directory continues from `grpo_step.json`. The KL reference stays the round-4 SFT checkpoint.

Promote when a holdout game passes `smoke_ok`, both rectangles still pass smoke, and `assemble_ok` and `run_ok` stay at least 4/5.

```sh
make iso
make build/host/asmc build/host/llm_host
python3 scripts/flywheel.py --out training/out/sft-r6.jsonl \
    --max-mutations 6 --seed 1 --run-timeout 180
( cd training && uv sync )
uv run --project training python training/grpo.py \
    --base training/out/qwen3-0.6b-r4 \
    --ref training/out/qwen3-0.6b-r4 \
    --data training/out/sft-r6.jsonl \
    --out training/out/qwen3-0.6b-r6 \
    --dump training/out/grpo-samples-r6.jsonl \
    --steps 32 \
    --group 8 \
    --prompts 2 \
    --temperature 1.0 \
    --lr 1e-6 \
    --kl 0.05 \
    --game-tokens 1024 \
    --rect-steps 8 \
    --rect-tokens 128 \
    --resample 3 \
    --seed 1 \
    --ckpt training/out/qwen3-0.6b-r6-ckpt \
    --ckpt-every 4
uv run --project training python training/export_q8.py \
    --hf training/out/qwen3-0.6b-r6 \
    --out training/out/qwen3-0.6b-r6-q8.gguf \
    --vocab hf
python3 tools/pack_model.py \
    training/out/qwen3-0.6b-r6-q8.gguf training/out/qwen3-0.6b-r6.bin
python3 scripts/eval_holdout.py \
    --model-bin training/out/qwen3-0.6b-r6.bin \
    --out training/out/holdout-r6.json \
    --tokens 160 --game-tokens 3072 \
    --task-timeout 300 --send-timeout 30 \
    --corpus training/out/sft-r6.jsonl
```

Resume passes the same flags plus `--resume training/out/qwen3-0.6b-r6-ckpt`. `scripts/gpu_train.sh` adds that flag when `grpo_step.json` is already there, and it selects round 6 once `training/out/qwen3-0.6b-r5/` exists. `TAG=r5` still runs round 5.

`make llm_test` builds `build/host/llm_host` and the tiny ISO before `scripts/llm_test.py`. A fresh tree does not contain that binary.

Measured from that run. The checkpoint is not promoted. The holdout matches round 4 on every row. GRPO took 32 steps and 29 updates. Steps 3, 6, and 8 were flat. Rectangle steps reached mean reward 3.4 to 4.0. Loop steps, at 1024 tokens, assembled on about 0.00 of samples (best 0.06). The cap fraction rose from 0.76 to 0.92, and mean reward rose from 0.67 to 0.81. That reward was the capped tier `0.75 + 0.25 * (1 - duplicate-label fraction)`. The gradient was fewer duplicate labels. `sft-r6.jsonl` matches `sft-r5.jsonl` at 68 records, and neither round ran SFT on it. The policy is still the round-4 SFT checkpoint, whose loss included the long games.

| Metric | Round 4 SFT | Round 5 | Round 6 |
| --- | --- | --- | --- |
| `assemble_ok` | 3/5 | 4/5 | 3/5 |
| `run_ok` | 3/5 | 4/5 | 3/5 |
| `smoke_ok` | 2/5 | 1/5 | 2/5 |
| `patch_at_1` | 1/2 | 1/2 | 1/2 |
| `cap_hits` | 2/7 | 0/7 | 2/7 |

Round 6 passes `rect-a` and `rect-b`. `pong-a` and `flappy-a` hit the cap. `pong-b` is a still frame. `repair-div` produces no line.

## Round 7

Stay on the 0.6B checkpoint. SFT the round-4 weights on a set where closed loops are the loss, then run GRPO from that SFT directory. The round-6 policy is not the base. A cap scores 0, and a stopped halt scores 0, so the first positive reward is a draw. An assembled draw scores at least 1.

The flywheel keeps every key and color variant of the short loops (`--max-mutations 16`) and writes each closed-loop seed eight times (`--loop-copies 8`). Long games stay out. SFT is 4 epochs, learning rate 2e-5, context 4096. GRPO then samples the loop prompts at temperature 1.0 and 1024 tokens. It updates only when at least half of those samples assemble. Below that it saves nothing, packs the SFT checkpoint, writes `training/out/holdout-r7-sft.json`, and exits 3. The KL reference is the new SFT checkpoint. The other GRPO settings match round 6: 32 steps, group 8, 2 prompts, learning rate 1e-6, KL 0.05, rectangles for steps 1-8 at 128 tokens, then loops at 1024. Holdout generation stays at 3072. A rolling checkpoint is `training/out/qwen3-0.6b-r7-ckpt` every 4 steps.

Promote when a holdout game passes `smoke_ok`, both rectangles pass smoke, and `assemble_ok` and `run_ok` are at least 4/5.

```sh
make iso
make build/host/asmc build/host/llm_host
python3 scripts/flywheel.py --out training/out/sft-r7.jsonl \
    --max-mutations 16 --loop-copies 8 --seed 1 --run-timeout 180
( cd training && uv sync )
uv run --project training python training/train_sft.py \
    --base training/out/qwen3-0.6b-r4 \
    --data training/out/sft-r7.jsonl \
    --out training/out/qwen3-0.6b-r7-sft \
    --epochs 4 --lr 2e-5 --max-len 4096 --min-opt-steps 0
uv run --project training python training/grpo.py \
    --base training/out/qwen3-0.6b-r7-sft \
    --ref training/out/qwen3-0.6b-r7-sft \
    --data training/out/sft-r7.jsonl \
    --out training/out/qwen3-0.6b-r7 \
    --dump training/out/grpo-samples-r7.jsonl \
    --steps 32 \
    --group 8 \
    --prompts 2 \
    --temperature 1.0 \
    --lr 1e-6 \
    --kl 0.05 \
    --game-tokens 1024 \
    --rect-steps 8 \
    --rect-tokens 128 \
    --resample 3 \
    --seed 1 \
    --min-assemble 0.5 \
    --ckpt training/out/qwen3-0.6b-r7-ckpt \
    --ckpt-every 4
uv run --project training python training/export_q8.py \
    --hf training/out/qwen3-0.6b-r7 \
    --out training/out/qwen3-0.6b-r7-q8.gguf \
    --vocab hf
python3 tools/pack_model.py \
    training/out/qwen3-0.6b-r7-q8.gguf training/out/qwen3-0.6b-r7.bin
python3 scripts/eval_holdout.py \
    --model-bin training/out/qwen3-0.6b-r7.bin \
    --out training/out/holdout-r7.json \
    --tokens 160 --game-tokens 3072 \
    --task-timeout 300 --send-timeout 30 \
    --corpus training/out/sft-r7.jsonl
```

If GRPO prints `grpo assemble gate failed`, pack `training/out/qwen3-0.6b-r7-sft` and score that bin into `training/out/holdout-r7-sft.json`. Resume passes `--resume training/out/qwen3-0.6b-r7-ckpt` and skips the gate. `scripts/gpu_train.sh` runs this once `training/out/qwen3-0.6b-r6/` exists, and it reruns SFT only when that checkpoint sidecar is absent. `TAG=r6` still runs round 6.

Measured from that run. The checkpoint is not promoted. The flywheel wrote 98 records, 89 of them programs, with no cap hits. SFT ran 4 epochs and 49 optimizer steps, and the loss ended at 0.0009. The GRPO gate assembled 0 of 16 samples. All 16 stopped on `im_end` and scored 0.75, so the run exited 3 with no update. The holdout below is that SFT checkpoint.

| Metric | Round 4 SFT | Round 5 | Round 6 | Round 7 SFT |
| --- | --- | --- | --- | --- |
| `assemble_ok` | 3/5 | 4/5 | 3/5 | 2/5 |
| `run_ok` | 3/5 | 4/5 | 3/5 | 2/5 |
| `smoke_ok` | 2/5 | 1/5 | 2/5 | 2/5 |
| `patch_at_1` | 1/2 | 1/2 | 1/2 | 2/2 |
| `cap_hits` | 2/7 | 0/7 | 2/7 | 2/7 |

Both rectangles pass smoke. No game does. SFT emits closed loops, and both repairs are fixed. Every gate sample failed with `unknown label 'FIELD'` or `unknown label 'BIRD_W'`. The training programs write those `equ` lines before `start:`, and `extract_listing` was dropping that header before the assembler, the reward, and the holdout ever saw it.

Keeping the header does not make the holdout games assemble. `pong-a` stops with the data label `wide` undefined. `pong-b` hits the cap with `mark_row` defined twice. `flappy-a` hits the cap on `mov qword [bpf], 3.5`.

## Round 8

Do not SFT again. The round-7 SFT checkpoint already emits closed loops and the `equ` header. GRPO continues from `training/out/qwen3-0.6b-r7-sft` on `training/out/sft-r7.jsonl`. The KL reference is that same directory.

Re-score that checkpoint first. The round-7 holdout was measured with the header stripped. The corrected report is `training/out/holdout-r8-sft.json`.

A cap still scores 0, and a stopped halt still scores 0. A stopped listing that draws or jumps but does not assemble scores `0.5 * name coverage`. Coverage is the fraction of referenced names that are defined as a label or an `equ`, so a missing `wide:` or `FIELD equ` scores below a listing that defines them. The score is at most 0.5, and an assembled draw scores at least 1. The GRPO flags otherwise match round 7, including the 0.5 assemble gate, 1024-token loop steps, and a checkpoint every 4 steps at `training/out/qwen3-0.6b-r8-ckpt`. Holdout generation stays at 3072.

Promote when a holdout game passes `smoke_ok`, both rectangles pass smoke, and `assemble_ok` and `run_ok` are at least 4/5.

```sh
make iso
make build/host/asmc build/host/llm_host
( cd training && uv sync )
uv run --project training python training/export_q8.py \
    --hf training/out/qwen3-0.6b-r7-sft \
    --out training/out/qwen3-0.6b-r7-sft-q8.gguf --vocab hf
python3 tools/pack_model.py \
    training/out/qwen3-0.6b-r7-sft-q8.gguf training/out/qwen3-0.6b-r7-sft.bin
python3 scripts/eval_holdout.py \
    --model-bin training/out/qwen3-0.6b-r7-sft.bin \
    --out training/out/holdout-r8-sft.json \
    --tokens 160 --game-tokens 3072 \
    --task-timeout 300 --send-timeout 30 \
    --corpus training/out/sft-r7.jsonl
uv run --project training python training/grpo.py \
    --base training/out/qwen3-0.6b-r7-sft \
    --ref training/out/qwen3-0.6b-r7-sft \
    --data training/out/sft-r7.jsonl \
    --out training/out/qwen3-0.6b-r8 \
    --dump training/out/grpo-samples-r8.jsonl \
    --steps 32 \
    --group 8 \
    --prompts 2 \
    --temperature 1.0 \
    --lr 1e-6 \
    --kl 0.05 \
    --game-tokens 1024 \
    --rect-steps 8 \
    --rect-tokens 128 \
    --resample 3 \
    --seed 1 \
    --min-assemble 0.5 \
    --ckpt training/out/qwen3-0.6b-r8-ckpt \
    --ckpt-every 4
uv run --project training python training/export_q8.py \
    --hf training/out/qwen3-0.6b-r8 \
    --out training/out/qwen3-0.6b-r8-q8.gguf --vocab hf
python3 tools/pack_model.py \
    training/out/qwen3-0.6b-r8-q8.gguf training/out/qwen3-0.6b-r8.bin
python3 scripts/eval_holdout.py \
    --model-bin training/out/qwen3-0.6b-r8.bin \
    --out training/out/holdout-r8.json \
    --tokens 160 --game-tokens 3072 \
    --task-timeout 300 --send-timeout 30 \
    --corpus training/out/sft-r7.jsonl
```

If GRPO exits 3, the corrected SFT report is already `training/out/holdout-r8-sft.json`. Resume passes `--resume training/out/qwen3-0.6b-r8-ckpt` and skips that re-score. `scripts/gpu_train.sh` selects round 8 once `training/out/qwen3-0.6b-r7-sft/` exists. `TAG=r7` still runs round 7. Rebuild `training/out/sft-r7.jsonl` with the round-7 flywheel command only when that file is missing.

Measured from that run. No GRPO checkpoint was written. The re-scored round-7 SFT matches the round-7 holdout: assemble 2/5, run 2/5, smoke 2/5, patch 2/2, cap hits 2/7. Both rectangles pass smoke. `pong-a` leaves `wide` undefined, `pong-b` hits the cap with a duplicate label, and `flappy-a` hits the cap on a bad number. The assemble gate was 16/16, every sample scoring 4, and those 16 samples were 2 listings, both copied from `sft-r7.jsonl`. Rectangle step 1 then scored 0 on all 64 samples. Each one hit the 128-token cap on the two-block listing, including the one-block prompt, and that listing is 131 tokens, so it is cut before `halt_guest`. Temperature 1.0 produced no variance, and the run exited 2.

## Round 9

Stay on the 0.6B checkpoint. A larger model on the round-7 recipe would memorize the same set. SFT again from `training/out/qwen3-0.6b-r4`, not from the round-7 SFT checkpoint. That run was 4 epochs of eight identical copies and the loss ended at 0.0009. Round 9 writes each variant once (`--loop-copies 1 --max-mutations 16`) and trains for 2 epochs at learning rate 2e-5, about 14 optimizer steps. The KL reference is this new checkpoint, `training/out/qwen3-0.6b-r9-sft`.

Rectangle steps use 192 tokens, so a still picture of the two-block length can reach `halt_guest`. A step whose rewards are all 0 is counted and skipped. The run saves weights only when an update happened. Before any update, the loop samples must assemble at least half the time, and at least one assembled sample must not be a training listing. Otherwise the script packs the new SFT checkpoint into `training/out/holdout-r9-sft.json` and exits. The other GRPO settings match round 8: 32 steps, group 8, 2 prompts, temperature 1.0, learning rate 1e-6, KL 0.05, rectangles for steps 1-8, then loops at 1024, checkpoint every 4 steps. Holdout generation stays at 3072.

Promote when a holdout game passes `smoke_ok`, both rectangles pass smoke, and `assemble_ok` and `run_ok` are at least 4/5.

```sh
make iso
make build/host/asmc build/host/llm_host
python3 scripts/flywheel.py --out training/out/sft-r9.jsonl \
    --max-mutations 16 --loop-copies 1 --seed 1 --run-timeout 180
( cd training && uv sync )
uv run --project training python training/train_sft.py \
    --base training/out/qwen3-0.6b-r4 \
    --data training/out/sft-r9.jsonl \
    --out training/out/qwen3-0.6b-r9-sft \
    --epochs 2 --lr 2e-5 --max-len 4096 --min-opt-steps 0
uv run --project training python training/grpo.py \
    --base training/out/qwen3-0.6b-r9-sft \
    --ref training/out/qwen3-0.6b-r9-sft \
    --data training/out/sft-r9.jsonl \
    --out training/out/qwen3-0.6b-r9 \
    --dump training/out/grpo-samples-r9.jsonl \
    --steps 32 \
    --group 8 \
    --prompts 2 \
    --temperature 1.0 \
    --lr 1e-6 \
    --kl 0.05 \
    --game-tokens 1024 \
    --rect-steps 8 \
    --rect-tokens 192 \
    --resample 3 \
    --seed 1 \
    --min-assemble 0.5 \
    --ckpt training/out/qwen3-0.6b-r9-ckpt \
    --ckpt-every 4
uv run --project training python training/export_q8.py \
    --hf training/out/qwen3-0.6b-r9 \
    --out training/out/qwen3-0.6b-r9-q8.gguf --vocab hf
python3 tools/pack_model.py \
    training/out/qwen3-0.6b-r9-q8.gguf training/out/qwen3-0.6b-r9.bin
python3 scripts/eval_holdout.py \
    --model-bin training/out/qwen3-0.6b-r9.bin \
    --out training/out/holdout-r9.json \
    --tokens 160 --game-tokens 3072 \
    --task-timeout 300 --send-timeout 30 \
    --corpus training/out/sft-r9.jsonl
```

If GRPO exits 2 or 3, pack `training/out/qwen3-0.6b-r9-sft` and score it into `training/out/holdout-r9-sft.json`. Resume passes `--resume training/out/qwen3-0.6b-r9-ckpt` and skips the gate. `scripts/gpu_train.sh` selects round 9 once `training/out/qwen3-0.6b-r7-sft/` and `training/out/qwen3-0.6b-r4/` both exist. `TAG=r8` still runs round 8.

Measured from that run. GRPO exited 0 with 24 of 32 updates. It is not promoted. The holdout of the SFT checkpoint and of the GRPO checkpoint match: assemble 2/5, run 2/5, smoke 2/5, patch 1/2, cap hits 0/7. Both rectangles pass smoke. No game does. The fresh SFT was 56 records and lost the divide repair that round 7 had fixed.

The assemble gate was 0.56, with 15 distinct listings and 1 training copy. Rectangle steps 1-8 were flat at reward 4, so they did not update. Loop steps 9-32 made every update. Mean reward climbed from 0.96 into the 3.3-3.75 range, and the last two steps smoked 15/16 and 14/16. Across the loop phase, 384 samples, 275 distinct, 10 training copies, 191 smokes. That gain stayed inside the training games.

`wide` is the framebuffer-width slot. `tap.s`, `swing.s`, and `bounce.s` store `call fb_width` into `[wide]` and used to define `wide: dq 0` after the code. `rally.s` and `volley.s` use the same name and are not in the loss. The model copies the load and stops before the data block. Round 9's games failed that way: `pong-a` on the GRPO checkpoint was `cannot move into an immediate`, and `pong-b` and `flappy-a` were `unknown label 'wide'`.

## Round 10

Train Qwen3-1.7B on a wider set of short games, then GRPO from that SFT checkpoint. The 0.6B holdout has stayed at 2/5 to 4/5 assemble since round 4, and the round-9 loop reward did not move it. A 1.7B supervised run at context 4096 already filled the card (the measured peak in the round-2 note). Round 10 uses context 2048 for that SFT, and the GRPO reference is moved off the device before Adam and the backward pass. `WHICH=0.6b` is the same corpus, supervised from `training/out/qwen3-0.6b-r4` at context 4096, if the 1.7B step cannot allocate.

Storage labels now sit before `start:`, and `extract_listing` keeps a `name: dq` line in that header. `slide.s` is a diagonal ball and a left bat. `drop.s` is a falling square lifted by `b`, with a column. Both use colors and keys that are already in the training palette. Repair rows cover a move into an immediate, a memory operand with no size, a call with an extra operand, an unknown label, and two more nonzero divisors. `mov r13, 9` stays out. The divide repairs are repeated so two epochs do not drop them. One row per variant, 2 epochs, learning rate 2e-5. The other GRPO settings match round 9, including 192-token rectangles and the assemble gate.

The assembler keeps 112 records at these flags, 72 of them programs. The sandbox drops a variant that fails its judge. Two epochs of that set is 28 optimizer steps before any drop. The 1.7B supervised step measured about 12× the 0.6B step (1085 s against 89 s for 100 steps), so the supervised part is short. The 0.6B GRPO round took about two and a half hours. Budget most of a day for the 1.7B GRPO. `WHICH=0.6b` is one GRPO round.

Promote when a holdout game passes `smoke_ok`, both rectangles pass smoke, and `assemble_ok` and `run_ok` are at least 4/5.

```sh
make iso
make build/host/asmc build/host/llm_host
python3 scripts/flywheel.py --out training/out/sft-r10.jsonl \
    --max-mutations 16 --loop-copies 1 --seed 1 --run-timeout 180
( cd training && uv sync )
uv run --project training python training/train_sft.py \
    --base Qwen/Qwen3-1.7B \
    --data training/out/sft-r10.jsonl \
    --out training/out/qwen3-1.7b-r10-sft \
    --epochs 2 --lr 2e-5 --max-len 2048 --min-opt-steps 0
uv run --project training python training/grpo.py \
    --base training/out/qwen3-1.7b-r10-sft \
    --ref training/out/qwen3-1.7b-r10-sft \
    --data training/out/sft-r10.jsonl \
    --out training/out/qwen3-1.7b-r10 \
    --dump training/out/grpo-samples-r10.jsonl \
    --steps 32 \
    --group 8 \
    --prompts 2 \
    --temperature 1.0 \
    --lr 1e-6 \
    --kl 0.05 \
    --game-tokens 1024 \
    --rect-steps 8 \
    --rect-tokens 192 \
    --resample 3 \
    --seed 1 \
    --min-assemble 0.5 \
    --ckpt training/out/qwen3-1.7b-r10-ckpt \
    --ckpt-every 4
uv run --project training python training/export_q8.py \
    --hf training/out/qwen3-1.7b-r10 \
    --out training/out/qwen3-1.7b-r10-q8.gguf --vocab hf
python3 tools/pack_model.py \
    training/out/qwen3-1.7b-r10-q8.gguf training/out/qwen3-1.7b-r10.bin
python3 scripts/eval_holdout.py \
    --model-bin training/out/qwen3-1.7b-r10.bin \
    --out training/out/holdout-r10.json \
    --tokens 160 --game-tokens 3072 \
    --task-timeout 300 --send-timeout 30 \
    --corpus training/out/sft-r10.jsonl
```

If the 1.7B step cannot allocate, rerun the same commands with `--base training/out/qwen3-0.6b-r4`, `--max-len 4096`, and the `qwen3-0.6b-r10` output names. `WHICH=0.6b scripts/gpu_train.sh` is that path. If GRPO exits 2 or 3, pack the SFT directory and score it into `training/out/holdout-r10-sft.json`. Resume passes `--resume` of the checkpoint directory and skips the gate. `scripts/gpu_train.sh` selects round 10 once `training/out/qwen3-0.6b-r9-sft/` exists. `TAG=r9` still runs round 9.

Measured from that run. The wider model allocated. Supervised training took 278 s on 107 records. GRPO exited 3. The gate assembled 1 of 16 (0.06). All 16 listings were distinct, none was a training copy, and the mean reward was 0.383. There are no GRPO weights.

The SFT holdout is assemble 2/5, run 2/5, smoke 2/5, patch 2/2, cap hits 2/7. Both rectangles pass smoke. `pong-a` and `pong-b` hit the 3072-token cap. `flappy-a` failed at line 40 with the operand size unknown before `[`. The gate samples were generic register names (`dx`), missing sizes, bad numbers, the unknown labels `quit` and `field`, `r13` used where a value was expected, two memory operands, and `fb_width` as a non-call operand. One sample assembled. Four of the 16 hit the 1024-token cap.

## Round 11

Stay on the 0.6B checkpoint. Round 9 is the run where GRPO updated and the loop samples smoked. Round 10 showed that a wider model, trained on about 100 rows, writes generic x86 and fails the assemble gate. The lever this round is the number of dialect-correct games, so the base is the round-4 checkpoint that already speaks the dialect. The same JSONL can move to the wider model in a later round if this gate passes and the holdout is still short.

`training/bulk.py` emits 844 programs: 200 still blocks, 40 pairs, 180 rallies, 48 rallies with a mid-court block, 36 rallies with a second dot, 80 falling squares, 120 edge bounces, 80 walking blocks, and 60 pixel wraps. Storage labels lead the listing. Memory operands say `qword`. ABI names are only `call` targets. Colors and keys stay off the holdout. Repair rows cover a 16-bit register, a missing size, a bad number, an unknown label, a register used as a value, two memory operands, and `fb_width` used as a non-call operand. `mov r13, 9` stays out.

With the existing seeds and one mutation budget of 16, the assembler keeps 1030 records, 916 of them programs. Two epochs is 258 optimizer steps. The sandbox drops a program that fails its judge. Corner listings from each family passed that judge, including a rally, a collision, a second dot, and a fall.

The published 0.6B supervised rate is 89 s for 100 steps, so these 258 steps are a few minutes. Building the JSONL is the new cost: a rally pays a 300-frame run plus the live judge, about ten seconds each, and there are a few hundred of them. Budget about an hour and a half for the filter. GRPO matches round 9 (32 steps, group 8, two prompts, temperature 1.0, rectangles at 192 tokens, then loops at 1024). That part is about two and a half hours.

Promote when a holdout game passes `smoke_ok`, both rectangles pass smoke, and `assemble_ok` and `run_ok` are at least 4/5.

```sh
make iso
make build/host/asmc build/host/llm_host
python3 scripts/flywheel.py --out training/out/sft-r11.jsonl \
    --max-mutations 16 --loop-copies 1 --seed 1 --run-timeout 180
( cd training && uv sync )
uv run --project training python training/train_sft.py \
    --base training/out/qwen3-0.6b-r4 \
    --data training/out/sft-r11.jsonl \
    --out training/out/qwen3-0.6b-r11-sft \
    --epochs 2 --lr 2e-5 --max-len 4096 --min-opt-steps 0
uv run --project training python training/grpo.py \
    --base training/out/qwen3-0.6b-r11-sft \
    --ref training/out/qwen3-0.6b-r11-sft \
    --data training/out/sft-r11.jsonl \
    --out training/out/qwen3-0.6b-r11 \
    --dump training/out/grpo-samples-r11.jsonl \
    --steps 32 \
    --group 8 \
    --prompts 2 \
    --temperature 1.0 \
    --lr 1e-6 \
    --kl 0.05 \
    --game-tokens 1024 \
    --rect-steps 8 \
    --rect-tokens 192 \
    --resample 3 \
    --seed 1 \
    --min-assemble 0.5 \
    --ckpt training/out/qwen3-0.6b-r11-ckpt \
    --ckpt-every 4
uv run --project training python training/export_q8.py \
    --hf training/out/qwen3-0.6b-r11 \
    --out training/out/qwen3-0.6b-r11-q8.gguf --vocab hf
python3 tools/pack_model.py \
    training/out/qwen3-0.6b-r11-q8.gguf training/out/qwen3-0.6b-r11.bin
python3 scripts/eval_holdout.py \
    --model-bin training/out/qwen3-0.6b-r11.bin \
    --out training/out/holdout-r11.json \
    --tokens 160 --game-tokens 3072 \
    --task-timeout 300 --send-timeout 30 \
    --corpus training/out/sft-r11.jsonl
```

If GRPO exits 2 or 3, pack `training/out/qwen3-0.6b-r11-sft` and score it into `training/out/holdout-r11-sft.json`. Resume passes `--resume training/out/qwen3-0.6b-r11-ckpt` and skips the gate. `scripts/gpu_train.sh` selects round 11 once a round-10 SFT directory and `training/out/qwen3-0.6b-r4/` both exist. `TAG=r10` still runs round 10.

Measured from that run. Every stage exited 0. It is not promoted. The sandbox kept 1025 records (912 programs, 844 generated) and dropped 3. Supervised training was 257 steps in 3.4 minutes, and the loss fell from 0.61 to 0.0008. GRPO took about 4.9 hours. 7 of 32 steps updated. The other 25 stayed flat. Rectangle reward sat at 4.0 and loop reward sat between 2.0 and 4.0, with nearly every sample assembling.

Holdout, both the SFT checkpoint and the GRPO checkpoint: assemble 3/5, run 3/5, smoke 2/5, patch 2/2, cap hits 0/7. Both rectangles pass smoke. `pong-a` stopped on an undefined label, `not_cross`. `pong-b` assembled a 17-line still frame and did not move. `flappy-a` used a bad character constant. Both repairs were fixed on the first patch. The training reward never saw those failures, because the samples were copies of games the supervised fit had memorized.

## Round 12

Stay on the 0.6B checkpoint and start again from `training/out/qwen3-0.6b-r4`. Round 11 moved assemble from 2/5 to 3/5, then GRPO could not move the holdout any further because every sample already sat on the reward ceiling. The wider model, on a small set, wrote generic x86. The failure this round is an overfit 0.6B and a reward with no spread, so the same width is the one that can show whether the new reward works. One epoch at learning rate 1e-5, not two epochs at 2e-5. The supervised fit prints a held-back loss at the end.

One fifth of the generated games is `split=val` and is left out of the optimizer. Those prompts are what GRPO samples, and each one asks for a picture that changes between frames. Seeds, mutations, and repairs stay in the supervised fit. The assembler keeps 1044 records: 866 supervised, 178 held back. One epoch is 109 optimizer steps.

An undefined label or a character constant that is not one byte lowers the score of a listing that did not assemble. A frame loop whose picture does not change scores 1.25. A loop whose picture does change scores 2.5 to 3.0. Smoke still scores 4, and only when the judge passes. Rectangle steps are 4, then 28 loop steps, so a flat rectangle reward does not take a quarter of the run. The other GRPO settings match round 11.

The filter is about an hour and a half, the same shape as round 11. Supervised training is a few minutes at the round-11 rate of 3.4 minutes for 257 steps. GRPO is about six hours: round 11 was 4.9 hours, and each loop sample now compares two frames.

A finished stage is left in place. An existing JSONL, supervised directory, GRPO directory, packed image, or holdout report is not rebuilt.

Promote when a holdout game passes `smoke_ok`, both rectangles pass smoke, and `assemble_ok` and `run_ok` are at least 4/5.

```sh
make iso
make build/host/asmc build/host/llm_host
python3 scripts/flywheel.py --out training/out/sft-r12.jsonl \
    --max-mutations 16 --loop-copies 1 --seed 1 --run-timeout 180
( cd training && uv sync )
uv run --project training python training/train_sft.py \
    --base training/out/qwen3-0.6b-r4 \
    --data training/out/sft-r12.jsonl \
    --out training/out/qwen3-0.6b-r12-sft \
    --epochs 1 --lr 1e-5 --max-len 4096 --min-opt-steps 0
uv run --project training python training/grpo.py \
    --base training/out/qwen3-0.6b-r12-sft \
    --ref training/out/qwen3-0.6b-r12-sft \
    --data training/out/sft-r12.jsonl \
    --out training/out/qwen3-0.6b-r12 \
    --dump training/out/grpo-samples-r12.jsonl \
    --steps 32 \
    --group 8 \
    --prompts 2 \
    --temperature 1.0 \
    --lr 1e-6 \
    --kl 0.05 \
    --game-tokens 1024 \
    --rect-steps 4 \
    --rect-tokens 192 \
    --resample 3 \
    --seed 1 \
    --min-assemble 0.5 \
    --ckpt training/out/qwen3-0.6b-r12-ckpt \
    --ckpt-every 4
uv run --project training python training/export_q8.py \
    --hf training/out/qwen3-0.6b-r12 \
    --out training/out/qwen3-0.6b-r12-q8.gguf --vocab hf
python3 tools/pack_model.py \
    training/out/qwen3-0.6b-r12-q8.gguf training/out/qwen3-0.6b-r12.bin
python3 scripts/eval_holdout.py \
    --model-bin training/out/qwen3-0.6b-r12.bin \
    --out training/out/holdout-r12.json \
    --tokens 160 --game-tokens 3072 \
    --task-timeout 300 --send-timeout 30 \
    --corpus training/out/sft-r12.jsonl
```

If GRPO exits 2 or 3, pack `training/out/qwen3-0.6b-r12-sft` and score it into `training/out/holdout-r12-sft.json`. Resume passes `--resume training/out/qwen3-0.6b-r12-ckpt` and skips the gate. `scripts/gpu_train.sh` selects round 12 once `training/out/qwen3-0.6b-r11-sft/` and `training/out/qwen3-0.6b-r4/` both exist. `TAG=r11` still runs round 11.

## Round 13

Round 12 may still be running. This round does not wait on it, and `scripts/gpu_train.sh` does not select round 13 on its own. `TAG=r13` starts from the same round-4 0.6B checkpoint, one epoch at 1e-5. The holdout prompts stay out of the corpus.

Two of the five round-11 games failed assemble on one local fault: `pong-a` on the undefined label `not_cross`, `flappy-a` on a bad character constant. `pong-b` assembled and ran, and the picture did not change. Rectangles already passed. Greedy best-of-k does not move a failure that every sample repeats. Sampling does, and one repair pass is the lever aimed at a single named line. Round 11 fixed both held-out repairs on the first patch, so a checkpoint that can do that can turn one of those assemble failures into a listing that assembles and runs. It does not by itself make the rally or the hopper pass smoke. The motion filter is what can replace the still frame, and only when another candidate stays on screen and the picture changes. Smoke moves only when that candidate also passes the judge. That is the expected effect. It is not a new holdout score.

Score an existing packed image with the new eval. Point `--model-bin` at `training/out/qwen3-0.6b-r11.bin` and, separately, at `training/out/qwen3-0.6b-r11-sft.bin`.

```sh
python3 scripts/eval_holdout.py \
    --model-bin training/out/qwen3-0.6b-r11.bin \
    --corpus training/out/sft-r11.jsonl \
    --tokens 160 --game-tokens 3072 \
    --task-timeout 300 --send-timeout 30 \
    --candidates 4 --repair-pass --motion --temp-milli 800 \
    --out training/out/holdout-r11-select.json
python3 scripts/eval_holdout.py \
    --model-bin training/out/qwen3-0.6b-r11-sft.bin \
    --corpus training/out/sft-r11.jsonl \
    --tokens 160 --game-tokens 3072 \
    --task-timeout 300 --send-timeout 30 \
    --candidates 4 --repair-pass --motion --temp-milli 800 \
    --out training/out/holdout-r11-sft-select.json
```

`--candidates 1` with no `--repair-pass` and no `--motion` is the previous eval. With `--candidates` above 1 and `--temp-milli 0`, the eval samples at 800 so the draws are not four copies of the greedy listing. The repair pass spends 64 tokens on one replacement line. `--motion` boots a guest per pong and flappy candidate and rejects a picture that does not change.

The same selector is the flywheel's sample stage: `--sample-k` and `--sample-repair`. The sandbox gate compares framebuffer dumps for every loop. A loop that leaves the screen before a second frame, or stays and redraws the same pixels, is dropped. A dump that cannot be compared is kept. Rectangles and halt-on-touch programs are not held to the loop rule. `--no-motion` turns the gate off. `--no-qemu` skips it, which is what the assembler-only count uses.

The assembler keeps 1094 records: 880 generated games, including 36 loops whose branch target `not_cross` is defined and whose mark steps every frame, 908 supervised rows, and 186 held back. Repairs for a still `halt_guest`, for `not_cross` / `no_cross` / `not_hit`, and for multi-byte quotes are in that set. One epoch is 114 optimizer steps.

A row that does not fit in the context is dropped instead of trained as a prefix that never reaches `vsync`. A GRPO listing that matches a supervised program is capped at 1, so a group of memorized games cannot sit at 4 while a listing written for the prompt scores higher. When the picture did not change at all, the rally judge is skipped. Those are the training-script changes. Sequence packing was left out: a block attention mask cannot be checked here, and a wrong mask would train garbage.

The filter is about two hours. The motion gate adds a short second look at each loop on top of the round-11 hour and a half. Supervised training is a few minutes. GRPO is about six hours.

```sh
TAG=r13 scripts/gpu_train.sh
```

Or the same stages by hand:

```sh
make iso
make build/host/asmc build/host/llm_host
python3 scripts/flywheel.py --out training/out/sft-r13.jsonl \
    --max-mutations 16 --loop-copies 1 --seed 1 --run-timeout 180
( cd training && uv sync )
uv run --project training python training/train_sft.py \
    --base training/out/qwen3-0.6b-r4 \
    --data training/out/sft-r13.jsonl \
    --out training/out/qwen3-0.6b-r13-sft \
    --epochs 1 --lr 1e-5 --max-len 4096 --min-opt-steps 0
uv run --project training python training/grpo.py \
    --base training/out/qwen3-0.6b-r13-sft \
    --ref training/out/qwen3-0.6b-r13-sft \
    --data training/out/sft-r13.jsonl \
    --out training/out/qwen3-0.6b-r13 \
    --dump training/out/grpo-samples-r13.jsonl \
    --steps 32 --group 8 --prompts 2 \
    --temperature 1.0 --lr 1e-6 --kl 0.05 \
    --game-tokens 1024 --rect-steps 4 --rect-tokens 192 \
    --resample 3 --seed 1 --min-assemble 0.5 \
    --ckpt training/out/qwen3-0.6b-r13-ckpt --ckpt-every 4
uv run --project training python training/export_q8.py \
    --hf training/out/qwen3-0.6b-r13 \
    --out training/out/qwen3-0.6b-r13-q8.gguf --vocab hf
python3 tools/pack_model.py \
    training/out/qwen3-0.6b-r13-q8.gguf training/out/qwen3-0.6b-r13.bin
python3 scripts/eval_holdout.py \
    --model-bin training/out/qwen3-0.6b-r13.bin \
    --out training/out/holdout-r13.json \
    --tokens 160 --game-tokens 3072 \
    --task-timeout 300 --send-timeout 30 \
    --corpus training/out/sft-r13.jsonl
```

A finished stage is left in place. `TAG=r12` still runs round 12.

