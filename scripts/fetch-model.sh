#!/bin/sh
# Download the base model. The kernel does not load it yet, and the file is gitignored.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)

if [ -f "$ROOT/.env" ]; then
    # .env is local shell, not committed.
    set -a
    # shellcheck disable=SC1091
    . "$ROOT/.env"
    set +a
fi

URL=${LLM_UNIKERNEL_MODEL_URL:-https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf}
DEST=${LLM_UNIKERNEL_MODEL_PATH:-$ROOT/models/Qwen3-0.6B-Q8_0.gguf}

mkdir -p "$(dirname "$DEST")"
echo "downloading $URL"
echo "destination $DEST"
curl -fL --retry 3 -C - -o "$DEST" "$URL"

if [ -n "${LLM_UNIKERNEL_MODEL_SHA256:-}" ]; then
    echo "$LLM_UNIKERNEL_MODEL_SHA256  $DEST" | sha256sum -c -
else
    sha256sum "$DEST"
fi
