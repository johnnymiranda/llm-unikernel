#!/bin/sh
# One turn of the model improving its own weights, from data the kernel made.
#
#   1. reference transcripts: every listing in training/tool_tasks.py through
#      the kernel's define_tool and call_tool (scripts/agent_data.py build)
#   2. the model practises training-family tasks in agent mode; the kernel
#      logs each verified success (agent-sample) and they are harvested
#   3. LoRA fine-tune on both (training/train_agent.py), merge
#   4. Hugging Face weights -> Q8_0 GGUF (llama.cpp's converter) -> packed
#      image -> ISO
#   5. eval on the held-out families, before and after
#
# Needs: BASE_HF (Qwen3 weights, Hugging Face layout), BASE_BIN (its packed
# image), PY (a Python with torch, transformers, peft, gguf), LLAMA_CPP (a
# llama.cpp checkout for convert_hf_to_gguf.py). OUT defaults to training/out.
set -eu
cd "$(dirname "$0")/.."
: "${BASE_HF:?}" "${BASE_BIN:?}" "${PY:?}" "${LLAMA_CPP:?}"
OUT=${OUT:-training/out}
N=${N:-400}
LIMIT=${LIMIT:-200}
mkdir -p "$OUT"

make iso >/dev/null
python3 scripts/agent_data.py build --n "$N" --out "$OUT/agent_sft.jsonl"

make iso-model MODEL_GGUF= MODEL_BIN="$BASE_BIN" MODEL_ISO="$OUT/before.iso" >/dev/null
python3 scripts/agent_data.py eval --iso "$OUT/before.iso" | tee "$OUT/eval-before.txt"
python3 scripts/agent_data.py practice --iso "$OUT/before.iso" --log "$OUT/practice.log"
python3 scripts/agent_data.py harvest "$OUT/practice.log" --out "$OUT/agent_harvest.jsonl"

"$PY" training/train_agent.py --data "$OUT/agent_sft.jsonl,$OUT/agent_harvest.jsonl" \
    --base "$BASE_HF" --out "$OUT/merged" --limit "$LIMIT"
"$PY" "$LLAMA_CPP/convert_hf_to_gguf.py" "$OUT/merged" --outtype q8_0 --outfile "$OUT/tuned.gguf"
python3 tools/pack_model.py "$OUT/tuned.gguf" "$OUT/tuned.bin"
make iso-model MODEL_GGUF= MODEL_BIN="$OUT/tuned.bin" MODEL_ISO="$OUT/after.iso" >/dev/null
python3 scripts/agent_data.py eval --iso "$OUT/after.iso" | tee "$OUT/eval-after.txt"
echo "before: $(tail -1 "$OUT/eval-before.txt")"
echo "after:  $(tail -1 "$OUT/eval-after.txt")"
