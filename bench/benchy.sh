#!/bin/bash
# llama-benchy (github.com/eugr/llama-benchy) against the running server, the
# benchmark DGX Spark forum posts usually quote. Runs inside the qwen4-spark
# image (nothing installed on the host) with the real Qwen4 tokenizer.
#   ./bench/benchy.sh                          # pp2048/tg128 at depth 0, 4k, 16k, 32k
#   ./bench/benchy.sh --concurrency 1 2 4 8    # extra args are appended
#   ./bench/benchy.sh --depth 0 --tg 512       # later flags override the defaults
#   OUT=results.md ./bench/benchy.sh           # also save the table (relative to bench/results/)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
IMAGE="${IMAGE:-qwen4-spark:latest}"
BASE_URL="${BASE_URL:-http://localhost:8000/v1}"
MODEL="${MODEL:-RadixArk/Qwen4-35B-A3B-NVFP4}"   # HF id: used to load the tokenizer
SERVED_NAME="${SERVED_NAME:-spark}"              # name sent to the API
BENCHY_VERSION="${BENCHY_VERSION:-0.4.0}"
CACHE="${QWEN4_CACHE:-$HOME/.cache/qwen4-spark}"
mkdir -p "$CACHE/llama-benchy" "$CACHE/pip" "$HERE/results"

save=(); [[ -n "${OUT:-}" ]] && save=(--save-result "/results/$OUT")

docker run --rm --network host --entrypoint bash \
  -e HF_HUB_OFFLINE=1 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -v "$CACHE/llama-benchy:/root/.cache/llama-benchy" \
  -v "$CACHE/pip:/root/.cache/pip" \
  -v "$HERE:/bench:ro" -v "$HERE/results:/results" \
  "$IMAGE" -c '
    pip install -q --root-user-action=ignore --disable-pip-version-check "llama-benchy==$0" >/dev/null 2>&1 \
      || { echo "pip install llama-benchy failed (needs internet once)"; exit 1; }
    exec python3 /bench/benchy_qwen4.py "$@"' "$BENCHY_VERSION" \
  --base-url "$BASE_URL" --model "$MODEL" --served-model-name "$SERVED_NAME" \
  --pp 2048 --tg 128 --depth 0 4096 16384 32768 --latency-mode generation \
  "${save[@]}" "$@"
