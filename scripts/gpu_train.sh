#!/bin/sh
# Fine-tune Qwen3 and score the holdout.
#
# Needs one NVIDIA GPU. docs/TRAINING.md sizes it at about 32 GB. Also needs
# nvidia-smi, uv, and a CUDA build of torch that matches the driver
# (the wheel `uv sync` installs may be CPU-only). Weights, the JSONL, and
# the GGUF stay under training/out and are not committed.
#
# Round 1, no checkpoint yet:
#
#   scripts/gpu_train.sh
#
# Round 2, once training/out/qwen3-0.6b.bin and training/out/qwen3-0.6b/
# are already there and round 2 is not: the same command re-scores that
# checkpoint at the 3072-token game budget, samples from it, continues
# SFT, then runs the same JSONL as a full fine-tune of Qwen3-1.7B.
# Outputs are training/out/qwen3-0.6b-r2.* and training/out/qwen3-1.7b-r2.*.
# The round-1 bin is not overwritten.
#
# Round 3, once training/out/qwen3-0.6b-r2.bin and
# training/out/qwen3-0.6b-r2/ are already there: the same command samples
# from that checkpoint and continues SFT for two epochs. It does not
# train 1.7B. Outputs are training/out/qwen3-0.6b-r3.*.
#
# TAG=r1 forces a fresh round 1. TAG=r2 forces round 2 even when round 2
# weights are present. BASE overrides the 0.6B starting weights.
# BASE_17 overrides the 1.7B starting weights. WHICH=0.6b or WHICH=1.7b
# runs one of the two. Round 3 defaults to WHICH=0.6b.
set -eu
cd "$(dirname "$0")/.."

OUT=${OUT:-training/out}
PREV_HF=$OUT/qwen3-0.6b
PREV_BIN=$OUT/qwen3-0.6b.bin
R2_HF=$OUT/qwen3-0.6b-r2
R2_BIN=$OUT/qwen3-0.6b-r2.bin
GAME_TOKENS=${GAME_TOKENS:-3072}

if [ -z "${TAG:-}" ] && [ -f "$R2_BIN" ] && [ -d "$R2_HF" ]; then
    TAG=r3
elif [ -z "${TAG:-}" ] && [ -f "$PREV_BIN" ] && [ -d "$PREV_HF" ]; then
    TAG=r2
fi
TAG=${TAG:-r1}
if [ "$TAG" = r3 ]; then
    WHICH=${WHICH:-0.6b}
else
    WHICH=${WHICH:-both}
fi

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
    MIN_OPT=${MIN_OPT:-0}
    SAMPLE_BIN=
elif [ "$TAG" = r3 ]; then
    if [ ! -f "$R2_BIN" ] || [ ! -d "$R2_HF" ]; then
        echo "round 3 needs $R2_BIN and $R2_HF" >&2
        exit 1
    fi
    DATA=$OUT/sft-r3.jsonl
    HF_OUT=$OUT/qwen3-0.6b-r3
    GGUF_OUT=$OUT/qwen3-0.6b-r3-q8.gguf
    BIN_OUT=$OUT/qwen3-0.6b-r3.bin
    REPORT=$OUT/holdout-r3.json
    TRAIN_BASE=${BASE:-$R2_HF}
    SAMPLE_BIN=$R2_BIN
    EPOCHS=${EPOCHS:-2}
    # Two epochs, not 100 optimizer steps. Round 2 ran 7.4 epochs to a
    # loss near 0.03 and the holdout games did not move.
    MAX_LEN=${MAX_LEN:-4096}
    EVAL_TOKENS=${EVAL_TOKENS:-160}
    MIN_OPT=${MIN_OPT:-0}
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
    SAMPLE_BIN=$PREV_BIN
    EPOCHS=${EPOCHS:-2}
    # 4096 keeps guest/pong.s, chat prefix included, inside the loss.
    # llm_host and a 4 GiB guest both have a 4096 context, so a 3072-token
    # generation of that listing still has room.
    MAX_LEN=${MAX_LEN:-4096}
    EVAL_TOKENS=${EVAL_TOKENS:-160}
    MIN_OPT=${MIN_OPT:-100}
fi

make iso
make build/host/asmc build/host/llm_host

# Re-score the round-1 checkpoint at the game budget before round 2.
# Round 3 already has that score and does not repeat it.
if [ "$TAG" = r2 ]; then
    python3 scripts/eval_holdout.py --model-bin "$PREV_BIN" \
        --out "$OUT/holdout-r1-${GAME_TOKENS}.json" \
        --tokens "$EVAL_TOKENS" --game-tokens "$GAME_TOKENS" \
        --corpus "$OUT/sft.jsonl"
fi

if [ "$TAG" = r1 ]; then
    python3 scripts/flywheel.py --out "$DATA"
else
    python3 scripts/flywheel.py --out "$DATA" \
        --model-bin "$SAMPLE_BIN" \
        --sample-tokens "${SAMPLE_TOKENS:-3072}" \
        --sample-prompts "${SAMPLE_PROMPTS:-8}"
fi

( cd training && uv sync )
if ! uv run --project training python -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)'; then
    echo "torch cannot see CUDA. Install the CUDA wheel that matches nvidia-smi, then rerun." >&2
    exit 1
fi

train_eval() {
    base="$1"
    hf="$2"
    gguf="$3"
    bin="$4"
    report="$5"
    uv run --project training python training/train_sft.py \
        --base "$base" --data "$DATA" --out "$hf" \
        --epochs "$EPOCHS" --max-len "$MAX_LEN" --min-opt-steps "$MIN_OPT"
    uv run --project training python training/export_q8.py \
        --hf "$hf" --out "$gguf" --vocab hf
    python3 tools/pack_model.py "$gguf" "$bin"
    python3 scripts/eval_holdout.py --model-bin "$bin" --out "$report" \
        --tokens "$EVAL_TOKENS" --game-tokens "$GAME_TOKENS" --corpus "$DATA"
    echo "holdout report: $report"
}

if [ "$WHICH" = both ] || [ "$WHICH" = 0.6b ]; then
    train_eval "$TRAIN_BASE" "$HF_OUT" "$GGUF_OUT" "$BIN_OUT" "$REPORT"
fi
if [ "$TAG" != r1 ] && { [ "$WHICH" = both ] || [ "$WHICH" = 1.7b ]; }; then
    train_eval "${BASE_17:-Qwen/Qwen3-1.7B}" \
        "$OUT/qwen3-1.7b-$TAG" \
        "$OUT/qwen3-1.7b-$TAG-q8.gguf" \
        "$OUT/qwen3-1.7b-$TAG.bin" \
        "$OUT/holdout-1.7b-$TAG.json"
fi
