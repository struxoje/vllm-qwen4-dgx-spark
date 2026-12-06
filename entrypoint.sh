#!/bin/bash
# Qwen4 vLLM server for one DGX Spark. Every default can be overridden with an
# environment variable; extra CLI args are appended to `vllm serve` (a repeated
# flag wins, as argparse keeps the last value).
# Any command that does not start with "-" is executed directly (e.g. `bash`).
set -euo pipefail

if [[ $# -gt 0 && "$1" != -* ]]; then exec "$@"; fi

MODEL="${MODEL:-RadixArk/Qwen4-35B-A3B-NVFP4}"
SERVED_NAME="${SERVED_NAME:-spark}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-auto}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.80}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-8192}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-nvfp4}"
INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-fp8}"
# GDN recurrent state: auto = the checkpoint's float32; bfloat16 halves its traffic.
SSM_CACHE_DTYPE="${SSM_CACHE_DTYPE:-auto}"
MOE_BACKEND="${MOE_BACKEND:-auto}"
LINEAR_BACKEND="${LINEAR_BACKEND:-auto}"
# 3 MTP draft tokens per the model's reference config. The NVFP4 draft lm_head
# took 3-token decode from 44 to 59 tok/s on GB10; the target still verifies
# with its own BF16 head, so only the acceptance length can change.
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-3}"
DRAFT_LM_HEAD_QUANT="${DRAFT_LM_HEAD_QUANT:-nvfp4}"   # nvfp4 | fp8 | none
# Quantize the target lm_head too (changes logits slightly; the drafter then
# shares this head instead of making its own copy).
TARGET_LM_HEAD_QUANT="${TARGET_LM_HEAD_QUANT:-none}"   # fp8 | nvfp4 | none
export QWEN4_TARGET_LM_HEAD_QUANT="$TARGET_LM_HEAD_QUANT"
[[ "$TARGET_LM_HEAD_QUANT" != "none" ]] && DRAFT_LM_HEAD_QUANT=none
PERF_MODE="${PERF_MODE:-interactivity}"

args=(
  serve "$MODEL"
  --host 0.0.0.0 --port "$PORT"
  --served-model-name "$SERVED_NAME"
  --trust-remote-code
  --tensor-parallel-size 1
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_BATCHED_TOKENS"
  --enable-prefix-caching
  --enable-chunked-prefill
  --async-scheduling
  --performance-mode "$PERF_MODE"
  --kv-cache-dtype "$KV_CACHE_DTYPE"
  --attention-config.indexer_kv_dtype "$INDEXER_KV_DTYPE"
  --mamba-ssm-cache-dtype "$SSM_CACHE_DTYPE"
  --moe-backend "$MOE_BACKEND"
  --linear-backend "$LINEAR_BACKEND"
  --disable-flashinfer-autotune
  --enable-auto-tool-choice
  --tool-call-parser qwen4
  --reasoning-parser qwen4
)
# SPEC_METHOD=dflash uses the RadixArk DFlash2 block drafter instead of the
# checkpoint's MTP head (needs patch_vllm_qwen4_dflash_taps.py).
SPEC_METHOD="${SPEC_METHOD:-mtp}"
DFLASH_MODEL="${DFLASH_MODEL:-RadixArk/Qwen4-35B-A3B-Dflash2}"
DFLASH_TOKENS="${DFLASH_TOKENS:-7}"   # block_size 8 = anchor + 7 drafts
DFLASH_KV_DTYPE="${DFLASH_KV_DTYPE:-bfloat16}"  # draft KV; FP4 KV breaks the draft
# Draft from a trimmed NVFP4 head over the N most common tokens (0 = full head).
export QWEN4_DFLASH_DRAFT_VOCAB="${DFLASH_DRAFT_VOCAB:-0}"
# Hyper-connection up projections: HC_UP_QUANT=1 lets QUANT_CONFIG quantize them;
# HC_UP_FUSED=1 uses the fused BF16 up+gate+mix kernel on SM 12.x (not with HC_UP_QUANT).
export QWEN4_HC_UP_QUANT="${HC_UP_QUANT:-0}"
export QWEN4_HC_UP_FUSED="${HC_UP_FUSED:-0}"
# HC_DOWN_QUANT=1 lets QUANT_CONFIG quantize the HC down+inject projections.
export QWEN4_HC_DOWN_QUANT="${HC_DOWN_QUANT:-0}"

# SPEC_CONFIG (full JSON) overrides everything below.
if [[ -n "${SPEC_CONFIG:-}" ]]; then
  args+=(--speculative-config "$SPEC_CONFIG")
elif [[ "$SPEC_METHOD" == "dflash" ]]; then
  # (vLLM rejects draft_lm_head_quantization for dflash; TARGET_LM_HEAD_QUANT
  # still applies, and the drafter shares the target head.)
  spec="\"method\":\"dflash\",\"model\":\"${DFLASH_MODEL}\",\"num_speculative_tokens\":${DFLASH_TOKENS},\"kv_cache_dtype\":\"${DFLASH_KV_DTYPE}\""
  # DFLASH_EXTRA: extra JSON members, e.g. '"rejection_sample_method":"block"'
  [[ -n "${DFLASH_EXTRA:-}" ]] && spec+=",${DFLASH_EXTRA}"
  args+=(--speculative-config "{${spec}}")
elif [[ "$NUM_SPEC_TOKENS" != "0" ]]; then
  spec="\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPEC_TOKENS},\"index_share_for_mtp_iteration\":true"
  [[ "$DRAFT_LM_HEAD_QUANT" != "none" ]] && spec+=",\"draft_lm_head_quantization\":\"${DRAFT_LM_HEAD_QUANT}\""
  args+=(--speculative-config "{${spec}}")
fi
# QUANT_CONFIG: online per-layer quantization of the checkpoint's BF16 layers
# (JSON for --quantization-config; passed as one argument, so regexes are safe).
[[ -n "${QUANT_CONFIG:-}" ]] && args+=(--quantization-config "$QUANT_CONFIG")
# shellcheck disable=SC2206
[[ -n "${VLLM_EXTRA_ARGS:-}" ]] && args+=(${VLLM_EXTRA_ARGS})

echo "+ vllm ${args[*]} $*" >&2
exec vllm "${args[@]}" "$@"
