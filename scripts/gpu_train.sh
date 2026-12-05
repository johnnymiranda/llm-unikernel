#!/bin/sh
# Full fine-tune of Qwen3-0.6B and the holdout eval.
#
# Needs one NVIDIA GPU. docs/TRAINING.md sizes it at 32 GB. Also needs
# nvidia-smi, uv, and a CUDA build of torch that matches the driver
# (the wheel `uv sync` installs may be CPU-only). Weights, the JSONL, and
# the GGUF stay under training/out and are not committed.
#
#   scripts/gpu_train.sh
#
# BASE can be a local Hugging Face directory instead of the hub id.
set -eu
cd "$(dirname "$0")/.."

OUT=${OUT:-training/out}
BASE=${BASE:-Qwen/Qwen3-0.6B}

make iso
make build/host/asmc build/host/llm_host
python3 scripts/flywheel.py

( cd training && uv sync )
if ! uv run --project training python -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)'; then
    echo "torch cannot see CUDA. Install the CUDA wheel that matches nvidia-smi, then rerun." >&2
    exit 1
fi

uv run --project training python training/train_sft.py \
    --base "$BASE" --data "$OUT/sft.jsonl" --out "$OUT/qwen3-0.6b"
uv run --project training python training/export_q8.py \
    --hf "$OUT/qwen3-0.6b" --out "$OUT/qwen3-0.6b-q8.gguf" --vocab hf
python3 tools/pack_model.py "$OUT/qwen3-0.6b-q8.gguf" "$OUT/qwen3-0.6b.bin"
python3 scripts/eval_holdout.py --model-bin "$OUT/qwen3-0.6b.bin" --out "$OUT/holdout.json"
echo "holdout report: $OUT/holdout.json"
