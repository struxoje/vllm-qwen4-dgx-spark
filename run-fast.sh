#!/bin/bash
# Fastest single-request config measured on one DGX Spark (~104 tok/s on
# 3x1000-token prompts, temp 0.6; was 73 before the 2026-12-06 sweep):
#  - DFlash2 drafter, 3 draft tokens, probabilistic drafting + block rejection
#  - drafter MLP/fc quantized online to NVFP4 (patch_vllm_spec_draft_quant_config.py)
#  - target lm_head NVFP4, shared with the drafter
#  - target's BF16 layers quantized online: GDN in/out proj + shared experts
#    -> NVFP4 weight-only (Marlin), full attention qkv/o -> FP8 per-channel
#  - routed experts on Marlin (W4A16) instead of FlashInfer W4A4
# Any variable can still be overridden, e.g. MODEL=... ./run-fast.sh -d
# Arguments pass through to run.sh (-d detached, --build, -- <extra vllm args>).
export SPEC_METHOD="${SPEC_METHOD:-dflash}"
export DFLASH_TOKENS="${DFLASH_TOKENS:-3}"
export DFLASH_EXTRA="${DFLASH_EXTRA-\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\",\"quantization_config\":{\"targets\":{\"re:.*\\\\.mlp\\\\.(gate_up_proj|down_proj)\$\":\"nvfp4_weight_only\",\"re:.*\\\\.fc\$\":\"nvfp4_weight_only\"}}}"
export TARGET_LM_HEAD_QUANT="${TARGET_LM_HEAD_QUANT:-nvfp4}"
export QUANT_CONFIG="${QUANT_CONFIG-{\"targets\":{\"re:.*\\\\.linear_attn\\\\.(in_proj_qkvz|out_proj)\$\":\"nvfp4_weight_only\",\"re:.*\\\\.mlp\\\\.shared_expert\\\\.(gate_up_proj|down_proj)\$\":\"nvfp4_weight_only\",\"re:.*\\\\.self_attn\\\\.(qkv_proj|o_proj)\$\":\"fp8_per_channel\"}}}"
export MOE_BACKEND="${MOE_BACKEND:-marlin}"
export VLLM_MARLIN_USE_ATOMIC_ADD="${VLLM_MARLIN_USE_ATOMIC_ADD:-1}"
exec "$(dirname "$0")/run.sh" "$@"
