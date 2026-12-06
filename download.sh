#!/bin/bash
# Download models into ~/.cache/huggingface using the hf CLI inside the image
# (nothing is installed on the host). run.sh serves with HF_HUB_OFFLINE=1, so
# fetch everything you plan to serve first.
#   ./download.sh                                   # target + DFlash2 drafter
#   ./download.sh RadixArk/Qwen4-35B-A3B-NVFP4      # specific repos
# HF_TOKEN is used if set in your shell (only the variable name is passed to
# docker; it is never written to disk by this script).
set -euo pipefail
IMAGE="${IMAGE:-qwen4-spark:latest}"
repos=("$@")
[[ ${#repos[@]} -eq 0 ]] && repos=(RadixArk/Qwen4-35B-A3B-NVFP4 RadixArk/Qwen4-35B-A3B-Dflash2)
docker image inspect "$IMAGE" >/dev/null 2>&1 || docker build -t "$IMAGE" "$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$HOME/.cache/huggingface"
tok=(); [[ -n "${HF_TOKEN:-}" ]] && tok=(-e HF_TOKEN)
for r in "${repos[@]}"; do
  echo "== $r"
  # Plain HTTP downloads with parallel workers were much faster than Xet here.
  docker run --rm --entrypoint hf "${tok[@]}" -e HF_HUB_DISABLE_XET=1 \
    --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$HOME/.cache/huggingface:/hf" -e HF_HOME=/hf \
    "$IMAGE" download "$r" --max-workers 8 >/dev/null
done
echo "done"
