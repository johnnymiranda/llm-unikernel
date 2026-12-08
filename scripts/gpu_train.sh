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
# training/out/qwen3-0.6b-r2/ are already there and round 3 is not: the
# same command samples from that checkpoint and continues SFT for two
# epochs. It does not train 1.7B. Outputs are training/out/qwen3-0.6b-r3.*.
#
# Round 4, once training/out/qwen3-0.6b-r3.bin and
# training/out/qwen3-0.6b-r3/ are already there: one SFT epoch from that
# checkpoint, then GRPO. A GRPO batch that scores 0 is written to
# training/out/grpo-samples.jsonl and the script stops. It does not
# train 1.7B. Outputs are training/out/qwen3-0.6b-r4-grpo and
# training/out/holdout-r4.json.
#
# Round 5, once training/out/qwen3-0.6b-r4/ (the round-4 SFT checkpoint)
# is already there: GRPO from that directory. The round-4 GRPO directory
# is not the base. Pong, rally, and volley are left out of the set.
# Steps 1-8 sample rectangles at 128 tokens. Steps 9-32 sample the short
# loops at 512 tokens. The holdout stays at 3072 tokens. It does not
# train 1.7B. Outputs are training/out/qwen3-0.6b-r5.bin and
# training/out/holdout-r5.json.
#
# Round 6, once training/out/qwen3-0.6b-r5/ is already there: GRPO again
# from the round-4 SFT checkpoint, not from the round-5 policy. A stopped
# listing that does not draw scores 0.25. Assemble pays after a draw, then
# smoke progress, then a back-edge. A rolling checkpoint is written every
# 4 steps to training/out/qwen3-0.6b-r6-ckpt, and a sidecar there resumes
# the run. It does not train 1.7B. Outputs are training/out/qwen3-0.6b-r6.bin
# and training/out/holdout-r6.json.
#
# Round 7, once training/out/qwen3-0.6b-r6/ is already there: SFT from the
# round-4 checkpoint on a closed-loop-heavy set, then GRPO from that SFT
# directory. A cap scores 0. GRPO does not update unless loop samples
# assemble at least half the time. It does not train 1.7B. Outputs are
# training/out/qwen3-0.6b-r7.bin and training/out/holdout-r7.json.
#
# Round 8, once training/out/qwen3-0.6b-r7-sft/ is already there: no new
# SFT. GRPO continues from that directory on the same JSONL. A stopped
# listing that does not assemble scores at most 0.5, scaled by how many
# of the names it uses are defined. It does not train 1.7B. Outputs are
# training/out/qwen3-0.6b-r8.bin and training/out/holdout-r8.json.
# The round-7 SFT checkpoint is re-scored first into
# training/out/holdout-r8-sft.json.
#
# Round 9, once that SFT directory and the round-4 checkpoint are both
# present: SFT again from round 4, for 2 epochs, on one row per variant.
# Rectangle steps use 192 tokens. A zero-reward step is counted and the
# run continues. It does not train 1.7B. Outputs are
# training/out/qwen3-0.6b-r9.bin and training/out/holdout-r9.json.
#
# Round 10, once training/out/qwen3-0.6b-r9-sft/ and the round-4
# checkpoint are both present: SFT the wider game set, then GRPO.
# WHICH defaults to 1.7b. The reference is moved off the device before
# each policy step, and that SFT uses context 2048. WHICH=0.6b is the
# same corpus from the round-4 checkpoint at context 4096. Outputs are
# training/out/qwen3-1.7b-r10.bin and training/out/holdout-r10.json,
# or the 0.6b names when WHICH=0.6b.
#
# Round 11, once a round-10 SFT directory and the round-4 checkpoint
# are both present: SFT the generated game set from the round-4
# checkpoint, then GRPO. It trains the 0.6B checkpoint only, at
# context 4096. Outputs are training/out/qwen3-0.6b-r11.bin and
# training/out/holdout-r11.json.
#
# Round 12, once training/out/qwen3-0.6b-r11-sft/ and the round-4
# checkpoint are both present: one epoch at a lower learning rate
# from the round-4 checkpoint. Held-back games are the GRPO prompts.
# A loop that does not change the picture scores below one that does.
# A finished stage is left in place. It trains the 0.6B checkpoint
# only. Outputs are training/out/qwen3-0.6b-r12.bin and
# training/out/holdout-r12.json.
#
# Round 13 is TAG=r13 only. It is not selected on its own, so a round
# 12 run that is still in progress is left alone. Same 0.6B start as
# round 12, one epoch at 1e-5. The filter drops a loop whose picture
# does not change. A copied training listing cannot take the top
# reward. Outputs are training/out/qwen3-0.6b-r13.bin and
# training/out/holdout-r13.json.
#
# TAG=r1 forces a fresh round 1. TAG=r2 forces round 2. TAG=r3 forces
# round 3 even when round-3 weights are present. TAG=r4 forces round 4
# even when the round-4 SFT directory is present. TAG=r5 forces round 5
# even when the round-5 directory is present. TAG=r6 forces round 6
# even when the round-6 directory is present. TAG=r7 forces round 7
# even when the round-7 SFT directory is present. TAG=r8 forces round 8.
# TAG=r9 forces round 9. TAG=r10 forces round 10. TAG=r11 forces round
# 11. TAG=r12 forces round 12. TAG=r13 forces round 13. BASE overrides the 0.6B starting weights
# on rounds 1-4. BASE_17 overrides the 1.7B starting weights. WHICH=0.6b
# or WHICH=1.7b runs one of the two. Rounds 3 through 9 and rounds 11
# through 13 default to WHICH=0.6b. Round 10 defaults to WHICH=1.7b.
# Round 2 is the other 1.7B path.
set -eu
cd "$(dirname "$0")/.."

OUT=${OUT:-training/out}
PREV_HF=$OUT/qwen3-0.6b
PREV_BIN=$OUT/qwen3-0.6b.bin
R2_HF=$OUT/qwen3-0.6b-r2
R2_BIN=$OUT/qwen3-0.6b-r2.bin
R3_HF=$OUT/qwen3-0.6b-r3
R3_BIN=$OUT/qwen3-0.6b-r3.bin
R4_HF=$OUT/qwen3-0.6b-r4
R5_HF=$OUT/qwen3-0.6b-r5
R6_HF=$OUT/qwen3-0.6b-r6
R7_SFT=$OUT/qwen3-0.6b-r7-sft
R9_SFT=$OUT/qwen3-0.6b-r9-sft
R10_SFT=$OUT/qwen3-1.7b-r10-sft
R10_SFT_06=$OUT/qwen3-0.6b-r10-sft
R11_SFT=$OUT/qwen3-0.6b-r11-sft
GAME_TOKENS=${GAME_TOKENS:-3072}

if [ -z "${TAG:-}" ] && [ -d "$R4_HF" ] && [ -d "$R11_SFT" ]; then
    TAG=r12
elif [ -z "${TAG:-}" ] && [ -d "$R4_HF" ] && { [ -d "$R10_SFT" ] || [ -d "$R10_SFT_06" ]; }; then
    TAG=r11
elif [ -z "${TAG:-}" ] && [ -d "$R9_SFT" ] && [ -d "$R4_HF" ]; then
    TAG=r10
elif [ -z "${TAG:-}" ] && [ -d "$R7_SFT" ] && [ -d "$R4_HF" ]; then
    TAG=r9
elif [ -z "${TAG:-}" ] && [ -d "$R7_SFT" ]; then
    TAG=r8
elif [ -z "${TAG:-}" ] && [ -d "$R6_HF" ] && [ -d "$R4_HF" ]; then
    TAG=r7
elif [ -z "${TAG:-}" ] && [ -d "$R5_HF" ] && [ -d "$R4_HF" ]; then
    TAG=r6
elif [ -z "${TAG:-}" ] && [ -d "$R4_HF" ]; then
    TAG=r5
elif [ -z "${TAG:-}" ] && [ -f "$R3_BIN" ] && [ -d "$R3_HF" ]; then
    TAG=r4
elif [ -z "${TAG:-}" ] && [ -f "$R2_BIN" ] && [ -d "$R2_HF" ]; then
    TAG=r3
elif [ -z "${TAG:-}" ] && [ -f "$PREV_BIN" ] && [ -d "$PREV_HF" ]; then
    TAG=r2
fi
TAG=${TAG:-r1}
if [ "$TAG" = r3 ] || [ "$TAG" = r4 ] || [ "$TAG" = r5 ] || [ "$TAG" = r6 ] || [ "$TAG" = r7 ] || [ "$TAG" = r8 ] || [ "$TAG" = r9 ] || [ "$TAG" = r11 ] || [ "$TAG" = r12 ] || [ "$TAG" = r13 ]; then
    WHICH=${WHICH:-0.6b}
else
    WHICH=${WHICH:-both}
fi
if [ "$TAG" = r5 ] || [ "$TAG" = r6 ] || [ "$TAG" = r7 ] || [ "$TAG" = r8 ] || [ "$TAG" = r9 ] || [ "$TAG" = r11 ] || [ "$TAG" = r12 ] || [ "$TAG" = r13 ]; then
    if [ "$WHICH" != 0.6b ]; then
        echo "round $TAG trains the 0.6B checkpoint only" >&2
        exit 1
    fi
fi
if [ "$TAG" = r10 ]; then
    WHICH=${WHICH:-1.7b}
    if [ "$WHICH" != 0.6b ] && [ "$WHICH" != 1.7b ]; then
        echo "round 10 takes WHICH=1.7b or WHICH=0.6b" >&2
        exit 1
    fi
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
elif [ "$TAG" = r13 ]; then
    if [ ! -d "$R4_HF" ]; then
        echo "round 13 needs $R4_HF, the round-4 SFT checkpoint" >&2
        exit 1
    fi
    DATA=$OUT/sft-r13.jsonl
    TRAIN_BASE=$R4_HF
    SFT_OUT=$OUT/qwen3-0.6b-r13-sft
    SFT_GGUF=$OUT/qwen3-0.6b-r13-sft-q8.gguf
    SFT_BIN=$OUT/qwen3-0.6b-r13-sft.bin
    GRPO_OUT=$OUT/qwen3-0.6b-r13
    GGUF_OUT=$OUT/qwen3-0.6b-r13-q8.gguf
    BIN_OUT=$OUT/qwen3-0.6b-r13.bin
    REPORT=$OUT/holdout-r13.json
    CKPT=$OUT/qwen3-0.6b-r13-ckpt
    SFT_LEN=4096
elif [ "$TAG" = r12 ]; then
    if [ ! -d "$R4_HF" ]; then
        echo "round 12 needs $R4_HF, the round-4 SFT checkpoint" >&2
        exit 1
    fi
    DATA=$OUT/sft-r12.jsonl
    TRAIN_BASE=$R4_HF
    SFT_OUT=$OUT/qwen3-0.6b-r12-sft
    SFT_GGUF=$OUT/qwen3-0.6b-r12-sft-q8.gguf
    SFT_BIN=$OUT/qwen3-0.6b-r12-sft.bin
    GRPO_OUT=$OUT/qwen3-0.6b-r12
    GGUF_OUT=$OUT/qwen3-0.6b-r12-q8.gguf
    BIN_OUT=$OUT/qwen3-0.6b-r12.bin
    REPORT=$OUT/holdout-r12.json
    CKPT=$OUT/qwen3-0.6b-r12-ckpt
    SFT_LEN=4096
elif [ "$TAG" = r11 ]; then
    if [ ! -d "$R4_HF" ]; then
        echo "round 11 needs $R4_HF, the round-4 SFT checkpoint" >&2
        exit 1
    fi
    DATA=$OUT/sft-r11.jsonl
    TRAIN_BASE=$R4_HF
    SFT_OUT=$OUT/qwen3-0.6b-r11-sft
    SFT_GGUF=$OUT/qwen3-0.6b-r11-sft-q8.gguf
    SFT_BIN=$OUT/qwen3-0.6b-r11-sft.bin
    GRPO_OUT=$OUT/qwen3-0.6b-r11
    GGUF_OUT=$OUT/qwen3-0.6b-r11-q8.gguf
    BIN_OUT=$OUT/qwen3-0.6b-r11.bin
    REPORT=$OUT/holdout-r11.json
    CKPT=$OUT/qwen3-0.6b-r11-ckpt
    SFT_LEN=4096
elif [ "$TAG" = r10 ]; then
    if [ ! -d "$R4_HF" ]; then
        echo "round 10 needs $R4_HF, the round-4 SFT checkpoint" >&2
        exit 1
    fi
    DATA=$OUT/sft-r10.jsonl
    if [ "$WHICH" = 1.7b ]; then
        TRAIN_BASE=${BASE_17:-Qwen/Qwen3-1.7B}
        SFT_OUT=$OUT/qwen3-1.7b-r10-sft
        SFT_GGUF=$OUT/qwen3-1.7b-r10-sft-q8.gguf
        SFT_BIN=$OUT/qwen3-1.7b-r10-sft.bin
        GRPO_OUT=$OUT/qwen3-1.7b-r10
        GGUF_OUT=$OUT/qwen3-1.7b-r10-q8.gguf
        BIN_OUT=$OUT/qwen3-1.7b-r10.bin
        REPORT=$OUT/holdout-r10.json
        CKPT=$OUT/qwen3-1.7b-r10-ckpt
        SFT_LEN=2048
    else
        TRAIN_BASE=$R4_HF
        SFT_OUT=$OUT/qwen3-0.6b-r10-sft
        SFT_GGUF=$OUT/qwen3-0.6b-r10-sft-q8.gguf
        SFT_BIN=$OUT/qwen3-0.6b-r10-sft.bin
        GRPO_OUT=$OUT/qwen3-0.6b-r10
        GGUF_OUT=$OUT/qwen3-0.6b-r10-q8.gguf
        BIN_OUT=$OUT/qwen3-0.6b-r10.bin
        REPORT=$OUT/holdout-r10-0.6b.json
        CKPT=$OUT/qwen3-0.6b-r10-ckpt
        SFT_LEN=4096
    fi
elif [ "$TAG" = r9 ]; then
    if [ ! -d "$R4_HF" ]; then
        echo "round 9 needs $R4_HF, the round-4 SFT checkpoint" >&2
        exit 1
    fi
    DATA=$OUT/sft-r9.jsonl
    SFT_OUT=$OUT/qwen3-0.6b-r9-sft
    SFT_GGUF=$OUT/qwen3-0.6b-r9-sft-q8.gguf
    SFT_BIN=$OUT/qwen3-0.6b-r9-sft.bin
    GRPO_OUT=$OUT/qwen3-0.6b-r9
    GGUF_OUT=$OUT/qwen3-0.6b-r9-q8.gguf
    BIN_OUT=$OUT/qwen3-0.6b-r9.bin
    REPORT=$OUT/holdout-r9.json
    TRAIN_BASE=$R4_HF
    CKPT=$OUT/qwen3-0.6b-r9-ckpt
elif [ "$TAG" = r8 ]; then
    if [ ! -d "$R7_SFT" ]; then
        echo "round 8 needs $R7_SFT, the round-7 SFT checkpoint" >&2
        exit 1
    fi
    DATA=$OUT/sft-r7.jsonl
    SFT_OUT=$R7_SFT
    SFT_GGUF=$OUT/qwen3-0.6b-r7-sft-q8.gguf
    SFT_BIN=$OUT/qwen3-0.6b-r7-sft.bin
    GRPO_OUT=$OUT/qwen3-0.6b-r8
    GGUF_OUT=$OUT/qwen3-0.6b-r8-q8.gguf
    BIN_OUT=$OUT/qwen3-0.6b-r8.bin
    REPORT=$OUT/holdout-r8.json
    CKPT=$OUT/qwen3-0.6b-r8-ckpt
elif [ "$TAG" = r7 ]; then
    if [ ! -d "$R4_HF" ]; then
        echo "round 7 needs $R4_HF, the round-4 SFT checkpoint" >&2
        exit 1
    fi
    DATA=$OUT/sft-r7.jsonl
    SFT_OUT=$OUT/qwen3-0.6b-r7-sft
    GRPO_OUT=$OUT/qwen3-0.6b-r7
    GGUF_OUT=$OUT/qwen3-0.6b-r7-q8.gguf
    BIN_OUT=$OUT/qwen3-0.6b-r7.bin
    SFT_GGUF=$OUT/qwen3-0.6b-r7-sft-q8.gguf
    SFT_BIN=$OUT/qwen3-0.6b-r7-sft.bin
    REPORT=$OUT/holdout-r7.json
    TRAIN_BASE=$R4_HF
    CKPT=$OUT/qwen3-0.6b-r7-ckpt
elif [ "$TAG" = r6 ]; then
    if [ ! -d "$R4_HF" ]; then
        echo "round 6 needs $R4_HF, the round-4 SFT checkpoint" >&2
        exit 1
    fi
    DATA=$OUT/sft-r6.jsonl
    GRPO_OUT=$OUT/qwen3-0.6b-r6
    GGUF_OUT=$OUT/qwen3-0.6b-r6-q8.gguf
    BIN_OUT=$OUT/qwen3-0.6b-r6.bin
    REPORT=$OUT/holdout-r6.json
    TRAIN_BASE=$R4_HF
    CKPT=$OUT/qwen3-0.6b-r6-ckpt
elif [ "$TAG" = r5 ]; then
    if [ ! -d "$R4_HF" ]; then
        echo "round 5 needs $R4_HF, the round-4 SFT checkpoint" >&2
        exit 1
    fi
    DATA=$OUT/sft-r5.jsonl
    GRPO_OUT=$OUT/qwen3-0.6b-r5
    GGUF_OUT=$OUT/qwen3-0.6b-r5-q8.gguf
    BIN_OUT=$OUT/qwen3-0.6b-r5.bin
    REPORT=$OUT/holdout-r5.json
    TRAIN_BASE=$R4_HF
elif [ "$TAG" = r4 ]; then
    if [ ! -f "$R3_BIN" ] || [ ! -d "$R3_HF" ]; then
        echo "round 4 needs $R3_BIN and $R3_HF" >&2
        exit 1
    fi
    DATA=$OUT/sft-r4.jsonl
    HF_OUT=$OUT/qwen3-0.6b-r4
    GRPO_OUT=$OUT/qwen3-0.6b-r4-grpo
    GGUF_OUT=$OUT/qwen3-0.6b-r4-q8.gguf
    BIN_OUT=$OUT/qwen3-0.6b-r4.bin
    REPORT=$OUT/holdout-r4.json
    TRAIN_BASE=${BASE:-$R3_HF}
    SAMPLE_BIN=$R3_BIN
    EPOCHS=${EPOCHS:-1}
    MAX_LEN=${MAX_LEN:-4096}
    EVAL_TOKENS=${EVAL_TOKENS:-160}
    MIN_OPT=${MIN_OPT:-0}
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
elif [ "$TAG" = r13 ] || [ "$TAG" = r12 ]; then
    if [ -s "$DATA" ]; then
        echo "keeping $DATA"
    else
        python3 scripts/flywheel.py --out "$DATA" \
            --max-mutations 16 \
            --loop-copies 1 \
            --seed 1 \
            --run-timeout 180
    fi
elif [ "$TAG" = r11 ]; then
    python3 scripts/flywheel.py --out "$DATA" \
        --max-mutations 16 \
        --loop-copies 1 \
        --seed 1 \
        --run-timeout 180
elif [ "$TAG" = r10 ]; then
    python3 scripts/flywheel.py --out "$DATA" \
        --max-mutations 16 \
        --loop-copies 1 \
        --seed 1 \
        --run-timeout 180
elif [ "$TAG" = r9 ]; then
    python3 scripts/flywheel.py --out "$DATA" \
        --max-mutations 16 \
        --loop-copies 1 \
        --seed 1 \
        --run-timeout 180
elif [ "$TAG" = r8 ]; then
    if [ ! -f "$DATA" ]; then
        python3 scripts/flywheel.py --out "$DATA" \
            --max-mutations 16 \
            --loop-copies 8 \
            --seed 1 \
            --run-timeout 180
    fi
elif [ "$TAG" = r7 ]; then
    python3 scripts/flywheel.py --out "$DATA" \
        --max-mutations 16 \
        --loop-copies 8 \
        --seed 1 \
        --run-timeout 180
elif [ "$TAG" = r5 ] || [ "$TAG" = r6 ]; then
    python3 scripts/flywheel.py --out "$DATA" \
        --max-mutations 6 \
        --seed 1 \
        --run-timeout 180
else
    python3 scripts/flywheel.py --out "$DATA" \
        --model-bin "$SAMPLE_BIN" \
        --sample-tokens "${SAMPLE_TOKENS:-3072}" \
        --sample-prompts "${SAMPLE_PROMPTS:-8}" \
        --run-timeout "${RUN_TIMEOUT:-180}"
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

if [ "$TAG" = r12 ] || [ "$TAG" = r13 ]; then
    if [ -f "$SFT_OUT/config.json" ]; then
        echo "keeping $SFT_OUT"
    else
        uv run --project training python training/train_sft.py \
            --base "$TRAIN_BASE" \
            --data "$DATA" \
            --out "$SFT_OUT" \
            --epochs 1 \
            --lr 1e-5 \
            --max-len "$SFT_LEN" \
            --min-opt-steps 0
    fi
    if [ -f "$GRPO_OUT/config.json" ]; then
        echo "keeping $GRPO_OUT"
        grpo_status=0
    else
        resume=
        if [ -f "$CKPT/grpo_step.json" ]; then
            resume="--resume $CKPT"
        fi
        set +e
        # shellcheck disable=SC2086
        uv run --project training python training/grpo.py \
            --base "$SFT_OUT" \
            --ref "$SFT_OUT" \
            --data "$DATA" \
            --out "$GRPO_OUT" \
            --dump "$OUT/grpo-samples-$TAG.jsonl" \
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
            --ckpt "$CKPT" \
            --ckpt-every 4 \
            $resume
        grpo_status=$?
        set -e
    fi
    if [ "$grpo_status" -eq 3 ] || [ "$grpo_status" -eq 2 ]; then
        echo "no grpo weights. scoring $SFT_OUT" >&2
        if [ ! -f "$SFT_BIN" ]; then
            uv run --project training python training/export_q8.py \
                --hf "$SFT_OUT" --out "$SFT_GGUF" --vocab hf
            python3 tools/pack_model.py "$SFT_GGUF" "$SFT_BIN"
        fi
        if [ ! -f "$OUT/holdout-$TAG-sft.json" ]; then
            python3 scripts/eval_holdout.py --model-bin "$SFT_BIN" \
                --out "$OUT/holdout-$TAG-sft.json" \
                --tokens 160 --game-tokens 3072 \
                --task-timeout 300 --send-timeout 30 \
                --corpus "$DATA"
        fi
        exit "$grpo_status"
    fi
    if [ "$grpo_status" -ne 0 ]; then
        exit "$grpo_status"
    fi
    if [ ! -f "$BIN_OUT" ]; then
        uv run --project training python training/export_q8.py \
            --hf "$GRPO_OUT" --out "$GGUF_OUT" --vocab hf
        python3 tools/pack_model.py "$GGUF_OUT" "$BIN_OUT"
    else
        echo "keeping $BIN_OUT"
    fi
    if [ ! -f "$REPORT" ]; then
        python3 scripts/eval_holdout.py --model-bin "$BIN_OUT" --out "$REPORT" \
            --tokens 160 --game-tokens 3072 \
            --task-timeout 300 --send-timeout 30 \
            --corpus "$DATA"
    else
        echo "keeping $REPORT"
    fi
    echo "holdout report: $REPORT"
elif [ "$TAG" = r11 ]; then
    if [ ! -f "$CKPT/grpo_step.json" ]; then
        uv run --project training python training/train_sft.py \
            --base "$TRAIN_BASE" \
            --data "$DATA" \
            --out "$SFT_OUT" \
            --epochs 2 \
            --lr 2e-5 \
            --max-len "$SFT_LEN" \
            --min-opt-steps 0
    else
        echo "resuming GRPO; leaving $SFT_OUT"
    fi
    resume=
    if [ -f "$CKPT/grpo_step.json" ]; then
        resume="--resume $CKPT"
    fi
    set +e
    # shellcheck disable=SC2086
    uv run --project training python training/grpo.py \
        --base "$SFT_OUT" \
        --ref "$SFT_OUT" \
        --data "$DATA" \
        --out "$GRPO_OUT" \
        --dump "$OUT/grpo-samples-r11.jsonl" \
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
        --ckpt "$CKPT" \
        --ckpt-every 4 \
        $resume
    grpo_status=$?
    set -e
    if [ "$grpo_status" -eq 3 ] || [ "$grpo_status" -eq 2 ]; then
        echo "no grpo weights. scoring $SFT_OUT" >&2
        uv run --project training python training/export_q8.py \
            --hf "$SFT_OUT" --out "$SFT_GGUF" --vocab hf
        python3 tools/pack_model.py "$SFT_GGUF" "$SFT_BIN"
        python3 scripts/eval_holdout.py --model-bin "$SFT_BIN" \
            --out "$OUT/holdout-r11-sft.json" \
            --tokens 160 --game-tokens 3072 \
            --task-timeout 300 --send-timeout 30 \
            --corpus "$DATA"
        exit "$grpo_status"
    fi
    if [ "$grpo_status" -ne 0 ]; then
        exit "$grpo_status"
    fi
    uv run --project training python training/export_q8.py \
        --hf "$GRPO_OUT" --out "$GGUF_OUT" --vocab hf
    python3 tools/pack_model.py "$GGUF_OUT" "$BIN_OUT"
    python3 scripts/eval_holdout.py --model-bin "$BIN_OUT" --out "$REPORT" \
        --tokens 160 --game-tokens 3072 \
        --task-timeout 300 --send-timeout 30 \
        --corpus "$DATA"
    echo "holdout report: $REPORT"
elif [ "$TAG" = r10 ]; then
    if [ ! -f "$CKPT/grpo_step.json" ]; then
        uv run --project training python training/train_sft.py \
            --base "$TRAIN_BASE" \
            --data "$DATA" \
            --out "$SFT_OUT" \
            --epochs 2 \
            --lr 2e-5 \
            --max-len "$SFT_LEN" \
            --min-opt-steps 0
    else
        echo "resuming GRPO; leaving $SFT_OUT"
    fi
    resume=
    if [ -f "$CKPT/grpo_step.json" ]; then
        resume="--resume $CKPT"
    fi
    set +e
    # shellcheck disable=SC2086
    uv run --project training python training/grpo.py \
        --base "$SFT_OUT" \
        --ref "$SFT_OUT" \
        --data "$DATA" \
        --out "$GRPO_OUT" \
        --dump "$OUT/grpo-samples-r10.jsonl" \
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
        --ckpt "$CKPT" \
        --ckpt-every 4 \
        $resume
    grpo_status=$?
    set -e
    if [ "$grpo_status" -eq 3 ] || [ "$grpo_status" -eq 2 ]; then
        echo "no grpo weights. scoring $SFT_OUT" >&2
        uv run --project training python training/export_q8.py \
            --hf "$SFT_OUT" --out "$SFT_GGUF" --vocab hf
        python3 tools/pack_model.py "$SFT_GGUF" "$SFT_BIN"
        python3 scripts/eval_holdout.py --model-bin "$SFT_BIN" \
            --out "$OUT/holdout-r10-sft.json" \
            --tokens 160 --game-tokens 3072 \
            --task-timeout 300 --send-timeout 30 \
            --corpus "$DATA"
        exit "$grpo_status"
    fi
    if [ "$grpo_status" -ne 0 ]; then
        exit "$grpo_status"
    fi
    uv run --project training python training/export_q8.py \
        --hf "$GRPO_OUT" --out "$GGUF_OUT" --vocab hf
    python3 tools/pack_model.py "$GGUF_OUT" "$BIN_OUT"
    python3 scripts/eval_holdout.py --model-bin "$BIN_OUT" --out "$REPORT" \
        --tokens 160 --game-tokens 3072 \
        --task-timeout 300 --send-timeout 30 \
        --corpus "$DATA"
    echo "holdout report: $REPORT"
elif [ "$TAG" = r9 ]; then
    if [ ! -f "$CKPT/grpo_step.json" ]; then
        uv run --project training python training/train_sft.py \
            --base "$TRAIN_BASE" \
            --data "$DATA" \
            --out "$SFT_OUT" \
            --epochs 2 \
            --lr 2e-5 \
            --max-len 4096 \
            --min-opt-steps 0
    else
        echo "resuming GRPO; leaving $SFT_OUT"
    fi
    resume=
    if [ -f "$CKPT/grpo_step.json" ]; then
        resume="--resume $CKPT"
    fi
    set +e
    # shellcheck disable=SC2086
    uv run --project training python training/grpo.py \
        --base "$SFT_OUT" \
        --ref "$SFT_OUT" \
        --data "$DATA" \
        --out "$GRPO_OUT" \
        --dump "$OUT/grpo-samples-r9.jsonl" \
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
        --ckpt "$CKPT" \
        --ckpt-every 4 \
        $resume
    grpo_status=$?
    set -e
    if [ "$grpo_status" -eq 3 ] || [ "$grpo_status" -eq 2 ]; then
        echo "no grpo weights. scoring $SFT_OUT" >&2
        uv run --project training python training/export_q8.py \
            --hf "$SFT_OUT" --out "$SFT_GGUF" --vocab hf
        python3 tools/pack_model.py "$SFT_GGUF" "$SFT_BIN"
        python3 scripts/eval_holdout.py --model-bin "$SFT_BIN" \
            --out "$OUT/holdout-r9-sft.json" \
            --tokens 160 --game-tokens 3072 \
            --task-timeout 300 --send-timeout 30 \
            --corpus "$DATA"
        exit "$grpo_status"
    fi
    if [ "$grpo_status" -ne 0 ]; then
        exit "$grpo_status"
    fi
    uv run --project training python training/export_q8.py \
        --hf "$GRPO_OUT" --out "$GGUF_OUT" --vocab hf
    python3 tools/pack_model.py "$GGUF_OUT" "$BIN_OUT"
    python3 scripts/eval_holdout.py --model-bin "$BIN_OUT" --out "$REPORT" \
        --tokens 160 --game-tokens 3072 \
        --task-timeout 300 --send-timeout 30 \
        --corpus "$DATA"
    echo "holdout report: $REPORT"
elif [ "$TAG" = r8 ]; then
    if [ ! -f "$CKPT/grpo_step.json" ]; then
        if [ ! -f "$SFT_BIN" ]; then
            uv run --project training python training/export_q8.py \
                --hf "$SFT_OUT" --out "$SFT_GGUF" --vocab hf
            python3 tools/pack_model.py "$SFT_GGUF" "$SFT_BIN"
        fi
        python3 scripts/eval_holdout.py --model-bin "$SFT_BIN" \
            --out "$OUT/holdout-r8-sft.json" \
            --tokens 160 --game-tokens 3072 \
            --task-timeout 300 --send-timeout 30 \
            --corpus "$DATA"
    fi
    resume=
    if [ -f "$CKPT/grpo_step.json" ]; then
        resume="--resume $CKPT"
    fi
    set +e
    # shellcheck disable=SC2086
    uv run --project training python training/grpo.py \
        --base "$SFT_OUT" \
        --ref "$SFT_OUT" \
        --data "$DATA" \
        --out "$GRPO_OUT" \
        --dump "$OUT/grpo-samples-r8.jsonl" \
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
        --ckpt "$CKPT" \
        --ckpt-every 4 \
        $resume
    grpo_status=$?
    set -e
    if [ "$grpo_status" -eq 3 ]; then
        echo "assemble gate failed. SFT re-score is $OUT/holdout-r8-sft.json" >&2
        exit 3
    fi
    if [ "$grpo_status" -eq 2 ]; then
        echo "grpo batch scored 0. samples: $OUT/grpo-samples-r8.jsonl" >&2
        exit 2
    fi
    if [ "$grpo_status" -ne 0 ]; then
        exit "$grpo_status"
    fi
    uv run --project training python training/export_q8.py \
        --hf "$GRPO_OUT" --out "$GGUF_OUT" --vocab hf
    python3 tools/pack_model.py "$GGUF_OUT" "$BIN_OUT"
    python3 scripts/eval_holdout.py --model-bin "$BIN_OUT" --out "$REPORT" \
        --tokens 160 --game-tokens 3072 \
        --task-timeout 300 --send-timeout 30 \
        --corpus "$DATA"
    echo "holdout report: $REPORT"
elif [ "$TAG" = r7 ]; then
    if [ ! -f "$CKPT/grpo_step.json" ]; then
        uv run --project training python training/train_sft.py \
            --base "$TRAIN_BASE" \
            --data "$DATA" \
            --out "$SFT_OUT" \
            --epochs 4 \
            --lr 2e-5 \
            --max-len 4096 \
            --min-opt-steps 0
    else
        echo "resuming GRPO; leaving $SFT_OUT"
    fi
    resume=
    if [ -f "$CKPT/grpo_step.json" ]; then
        resume="--resume $CKPT"
    fi
    set +e
    # shellcheck disable=SC2086
    uv run --project training python training/grpo.py \
        --base "$SFT_OUT" \
        --ref "$SFT_OUT" \
        --data "$DATA" \
        --out "$GRPO_OUT" \
        --dump "$OUT/grpo-samples-r7.jsonl" \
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
        --ckpt "$CKPT" \
        --ckpt-every 4 \
        $resume
    grpo_status=$?
    set -e
    if [ "$grpo_status" -eq 3 ]; then
        echo "assemble gate failed. SFT weights stay in $SFT_OUT" >&2
        uv run --project training python training/export_q8.py \
            --hf "$SFT_OUT" --out "$SFT_GGUF" --vocab hf
        python3 tools/pack_model.py "$SFT_GGUF" "$SFT_BIN"
        python3 scripts/eval_holdout.py --model-bin "$SFT_BIN" \
            --out "$OUT/holdout-r7-sft.json" \
            --tokens 160 --game-tokens 3072 \
            --task-timeout 300 --send-timeout 30 \
            --corpus "$DATA"
        exit 3
    fi
    if [ "$grpo_status" -eq 2 ]; then
        echo "grpo batch scored 0. samples: $OUT/grpo-samples-r7.jsonl" >&2
        exit 2
    fi
    if [ "$grpo_status" -ne 0 ]; then
        exit "$grpo_status"
    fi
    uv run --project training python training/export_q8.py \
        --hf "$GRPO_OUT" --out "$GGUF_OUT" --vocab hf
    python3 tools/pack_model.py "$GGUF_OUT" "$BIN_OUT"
    python3 scripts/eval_holdout.py --model-bin "$BIN_OUT" --out "$REPORT" \
        --tokens 160 --game-tokens 3072 \
        --task-timeout 300 --send-timeout 30 \
        --corpus "$DATA"
    echo "holdout report: $REPORT"
elif [ "$TAG" = r6 ]; then
    resume=
    if [ -f "$CKPT/grpo_step.json" ]; then
        resume="--resume $CKPT"
    fi
    set +e
    # shellcheck disable=SC2086
    uv run --project training python training/grpo.py \
        --base "$TRAIN_BASE" \
        --ref "$TRAIN_BASE" \
        --data "$DATA" \
        --out "$GRPO_OUT" \
        --dump "$OUT/grpo-samples-r6.jsonl" \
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
        --ckpt "$CKPT" \
        --ckpt-every 4 \
        $resume
    grpo_status=$?
    set -e
    if [ "$grpo_status" -eq 2 ]; then
        echo "grpo batch scored 0. samples: $OUT/grpo-samples-r6.jsonl" >&2
        exit 2
    fi
    if [ "$grpo_status" -ne 0 ]; then
        exit "$grpo_status"
    fi
    uv run --project training python training/export_q8.py \
        --hf "$GRPO_OUT" --out "$GGUF_OUT" --vocab hf
    python3 tools/pack_model.py "$GGUF_OUT" "$BIN_OUT"
    python3 scripts/eval_holdout.py --model-bin "$BIN_OUT" --out "$REPORT" \
        --tokens 160 --game-tokens 3072 \
        --task-timeout 300 --send-timeout 30 \
        --corpus "$DATA"
    echo "holdout report: $REPORT"
elif [ "$TAG" = r5 ]; then
    set +e
    uv run --project training python training/grpo.py \
        --base "$TRAIN_BASE" \
        --ref "$TRAIN_BASE" \
        --data "$DATA" \
        --out "$GRPO_OUT" \
        --dump "$OUT/grpo-samples-r5.jsonl" \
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
    grpo_status=$?
    set -e
    if [ "$grpo_status" -eq 2 ]; then
        echo "grpo batch scored 0. samples: $OUT/grpo-samples-r5.jsonl" >&2
        exit 2
    fi
    if [ "$grpo_status" -ne 0 ]; then
        exit "$grpo_status"
    fi
    uv run --project training python training/export_q8.py \
        --hf "$GRPO_OUT" --out "$GGUF_OUT" --vocab hf
    python3 tools/pack_model.py "$GGUF_OUT" "$BIN_OUT"
    python3 scripts/eval_holdout.py --model-bin "$BIN_OUT" --out "$REPORT" \
        --tokens 160 --game-tokens 3072 \
        --task-timeout 300 --send-timeout 30 \
        --corpus "$DATA"
    echo "holdout report: $REPORT"
elif [ "$TAG" = r4 ]; then
    uv run --project training python training/train_sft.py \
        --base "$TRAIN_BASE" --data "$DATA" --out "$HF_OUT" \
        --epochs "$EPOCHS" --max-len "$MAX_LEN" --min-opt-steps "$MIN_OPT"
    set +e
    uv run --project training python training/grpo.py \
        --base "$HF_OUT" --ref "$HF_OUT" --data "$DATA" --out "$GRPO_OUT" \
        --dump "$OUT/grpo-samples.jsonl" --game-tokens "$GAME_TOKENS"
    grpo_status=$?
    set -e
    if [ "$grpo_status" -eq 2 ]; then
        echo "grpo batch scored 0. samples: $OUT/grpo-samples.jsonl" >&2
        exit 2
    fi
    if [ "$grpo_status" -ne 0 ]; then
        exit "$grpo_status"
    fi
    uv run --project training python training/export_q8.py \
        --hf "$GRPO_OUT" --out "$GGUF_OUT" --vocab hf
    python3 tools/pack_model.py "$GGUF_OUT" "$BIN_OUT"
    python3 scripts/eval_holdout.py --model-bin "$BIN_OUT" --out "$REPORT" \
        --tokens "$EVAL_TOKENS" --game-tokens "$GAME_TOKENS" --corpus "$DATA"
    echo "holdout report: $REPORT"
elif [ "$WHICH" = both ] || [ "$WHICH" = 0.6b ]; then
    train_eval "$TRAIN_BASE" "$HF_OUT" "$GGUF_OUT" "$BIN_OUT" "$REPORT"
fi
if [ "$TAG" = r2 ] && { [ "$WHICH" = both ] || [ "$WHICH" = 1.7b ]; }; then
    train_eval "${BASE_17:-Qwen/Qwen3-1.7B}" \
        "$OUT/qwen3-1.7b-$TAG" \
        "$OUT/qwen3-1.7b-$TAG-q8.gguf" \
        "$OUT/qwen3-1.7b-$TAG.bin" \
        "$OUT/holdout-1.7b-$TAG.json"
fi
