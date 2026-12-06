#!/bin/bash
# Build (if needed) and run the Qwen4 vLLM server on this DGX Spark.
#   ./run.sh                 # foreground, logs to logs/qwen4-*.log
#   ./run.sh --build         # force an image rebuild first
#   ./run.sh -d              # detached
#   MOE_BACKEND=b12x NUM_SPEC_TOKENS=2 ./run.sh            # tweak (see entrypoint.sh)
#   ./run.sh -- --max-num-seqs 16                 # extra vllm args
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
IMAGE="${IMAGE:-qwen4-spark:latest}"
NAME="${NAME:-qwen4}"
PORT="${PORT:-8000}"
CACHE="${QWEN4_CACHE:-$HOME/.cache/qwen4-spark}"

build=0; detach=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --build) build=1; shift ;;
    -d|--detach) detach=1; shift ;;
    --) shift; break ;;
    *) break ;;
  esac
done

if [[ $build == 1 ]] || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build -t "$IMAGE" "$HERE"
fi

# Persistent compile caches (torch.compile, Triton, FlashInfer/CuTe JIT) so
# restarts skip recompilation. Kept outside the repo and the HF cache.
mkdir -p "$CACHE"/{vllm,triton,flashinfer,cutlass_dsl}

docker rm -f "$NAME" >/dev/null 2>&1 || true

env_args=()
for v in MODEL SERVED_NAME MAX_MODEL_LEN GPU_MEM_UTIL MAX_NUM_SEQS MAX_BATCHED_TOKENS \
         KV_CACHE_DTYPE INDEXER_KV_DTYPE SSM_CACHE_DTYPE MOE_BACKEND LINEAR_BACKEND NUM_SPEC_TOKENS SPEC_CONFIG DRAFT_LM_HEAD_QUANT TARGET_LM_HEAD_QUANT \
         SPEC_METHOD DFLASH_MODEL DFLASH_TOKENS DFLASH_KV_DTYPE DFLASH_EXTRA DFLASH_DRAFT_VOCAB QUANT_CONFIG HC_UP_QUANT HC_UP_FUSED HC_DOWN_QUANT \
         VLLM_MARLIN_USE_ATOMIC_ADD \
         PERF_MODE VLLM_EXTRA_ARGS HF_TOKEN; do
  [[ -n "${!v:-}" ]] && env_args+=(-e "$v")
done
# DOCKER_ENV="A=1 B=2": extra environment variables for the container.
for kv in ${DOCKER_ENV:-}; do env_args+=(-e "$kv"); done

run=(docker run --name "$NAME" --gpus all --privileged --ipc=host --shm-size 16g
  --ulimit memlock=-1 --ulimit stack=67108864
  -p "$PORT:8000"
  -e HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
  "${env_args[@]}"
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface"
  -v "$CACHE/vllm:/root/.cache/vllm"
  -v "$CACHE/triton:/root/.triton"
  -v "$CACHE/flashinfer:/root/.cache/flashinfer"
  -v "$CACHE/cutlass_dsl:/root/.cache/cutlass_dsl"
)

if [[ $detach == 1 ]]; then
  "${run[@]}" -d "$IMAGE" "$@"
  echo "started '$NAME'; follow with: docker logs -f $NAME"
else
  mkdir -p "$HERE/logs"
  log="$HERE/logs/qwen4-$(date +%F-%H%M%S).log"
  echo "logging to $log"
  "${run[@]}" --rm "$IMAGE" "$@" 2>&1 | tee "$log"
fi
