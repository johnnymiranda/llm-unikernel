#!/bin/sh
# Fine-tune Qwen3-0.6B and score the holdout.
#
# Needs one NVIDIA GPU. docs/TRAINING.md sizes it at 32 GB. Also needs
# nvidia-smi, uv, and a CUDA build of torch that matches the driver
# (the wheel `uv sync` installs may be CPU-only). Weights, the JSONL, and
# the GGUF stay under training/out and are not committed.
#
# Round 1, no checkpoint yet:
#
#   scripts/gpu_train.sh
#
# Round 2, once training/out/qwen3-0.6b.bin and training/out/qwen3-0.6b/
# are already there: the same command samples from that packed checkpoint,
# continues SFT from its Hugging Face directory, and writes
# training/out/qwen3-0.6b-r2.bin plus training/out/holdout-r2.json.
# It does not overwrite the round-1 bin. TAG=r1 forces a fresh round 1.
# BASE overrides the starting weights. Stay on 0.6B unless round 2's
# smoke_ok is still near zero; the step up is Qwen3-1.7B, not a 7B.
set -eu
cd "$(dirname "$0")/.."

OUT=${OUT:-training/out}
PREV_HF=$OUT/qwen3-0.6b
PREV_BIN=$OUT/qwen3-0.6b.bin

if [ -z "${TAG:-}" ] && [ -f "$PREV_BIN" ] && [ -d "$PREV_HF" ]; then
    TAG=r2
fi
TAG=${TAG:-r1}

if [ "$TAG" = r1 ]; then
    DATA=$OUT/sft.jsonl
    HF_OUT=$PREV_HF
    GGUF_OUT=$OUT/qwen3-0.6b-q8.gguf
    BIN_OUT=$PREV_BIN
    REPORT=$OUT/holdout.json
    TRAIN_BASE=${BASE:-Qwen/Qwen3-0.6B}
    EPOCHS=${EPOCHS:-1}
    MAX_LEN=${MAX_LEN:-2048}
    EVAL_TOKENS=${EVAL_TOKENS:-160}
else
    if [ ! -f "$PREV_BIN" ] || [ ! -d "$PREV_HF" ]; then
        echo "round $TAG needs $PREV_BIN and $PREV_HF from round 1" >&2
        exit 1
    fi
    DATA=$OUT/sft-$TAG.jsonl
    HF_OUT=$OUT/qwen3-0.6b-$TAG
    GGUF_OUT=$OUT/qwen3-0.6b-$TAG-q8.gguf
    BIN_OUT=$OUT/qwen3-0.6b-$TAG.bin
    REPORT=$OUT/holdout-$TAG.json
    TRAIN_BASE=${BASE:-$PREV_HF}
    EPOCHS=${EPOCHS:-2}
    # 2048 clips the tail of guest/pong.s, which is where vsync and the
    # score live. 4096 keeps that listing intact. The kernel context stays
    # 2048; this is the training window only.
    MAX_LEN=${MAX_LEN:-4096}
    EVAL_TOKENS=${EVAL_TOKENS:-1024}
fi

make iso
make build/host/asmc build/host/llm_host

if [ "$TAG" = r1 ]; then
    python3 scripts/flywheel.py --out "$DATA"
else
    python3 scripts/flywheel.py --out "$DATA" \
        --model-bin "$PREV_BIN" \
        --sample-tokens "${SAMPLE_TOKENS:-1024}" \
        --sample-prompts "${SAMPLE_PROMPTS:-8}"
fi

( cd training && uv sync )
if ! uv run --project training python -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)'; then
    echo "torch cannot see CUDA. Install the CUDA wheel that matches nvidia-smi, then rerun." >&2
    exit 1
fi

uv run --project training python training/train_sft.py \
    --base "$TRAIN_BASE" --data "$DATA" --out "$HF_OUT" \
    --epochs "$EPOCHS" --max-len "$MAX_LEN"
uv run --project training python training/export_q8.py \
    --hf "$HF_OUT" --out "$GGUF_OUT" --vocab hf
python3 tools/pack_model.py "$GGUF_OUT" "$BIN_OUT"
python3 scripts/eval_holdout.py --model-bin "$BIN_OUT" --out "$REPORT" --tokens "$EVAL_TOKENS"
echo "round $TAG holdout report: $REPORT"
