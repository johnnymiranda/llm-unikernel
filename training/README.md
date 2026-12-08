# training

Fine-tune for the assembly dialect. The plan is [`docs/TRAINING.md`](../docs/TRAINING.md).

`uv` is the toolchain. From this directory, `uv sync`. The default torch wheel may be CPU-only. Install the CUDA build that matches the driver `nvidia-smi` shows before a real run. Anything the run writes goes in `out/`, which is gitignored, along with `*.gguf` and the rest of the weight formats.

```sh
python3 ../scripts/flywheel.py          # seeds, mutations, samples, repair pairs
uv run python train_sft.py --smoke --data out/sft.jsonl --out out/smoke-hf
uv run python train_sft.py --base Qwen/Qwen3-0.6B --data out/sft.jsonl --out out/qwen3-0.6b
```

The second command is the full fine-tune and it will not start without CUDA. `../scripts/gpu_train.sh` is the whole path from the corpus through the holdout eval. Which round it runs depends on which checkpoints are already in `out/`. The round-4, round-5, and round-6 command sequences are in `docs/TRAINING.md`. `train_agent.py` is the LoRA ablation on tool transcripts. `grpo.py` is the shaped-reward step after SFT.

Held-out prompts live in `holdout.py`. They are not training text. The flywheel and `scripts/eval_holdout.py` both print the overlap check.
