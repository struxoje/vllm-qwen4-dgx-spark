#!/bin/bash
# Fastest single-request config measured on one DGX Spark (~127 tok/s on
# 3x1000-token prompts, temp 0.6; 104.7 before the second sweep, 73 before the first):
#  - DFlash2 drafter, 3 draft tokens, probabilistic drafting + block rejection,
#    drafting from a trimmed 49,152-token NVFP4 head (patch_vllm_dflash_draft_vocab_trim.py)
#  - drafter MLP/fc/attention/conv kernel projections/candidate selector quantized
#    online to NVFP4 (patch_vllm_spec_draft_quant_config.py)
#  - target lm_head NVFP4 (verification only; the drafter uses its trimmed head)
#  - target's BF16 layers quantized online to NVFP4 weight-only (Marlin): GDN in/out
#    proj, shared experts, full-attention qkv/o and the hyper-connection up and
#    down+inject projections (HC_UP_QUANT=1 / HC_DOWN_QUANT=1,
#    patch_vllm_qwen4_hc_up_quant.py / patch_vllm_qwen4_hc_down_quant.py)
#  - routed experts on Marlin (W4A16) instead of FlashInfer W4A4
#  - GDN recurrent state in BF16 instead of the checkpoint's FP32 (SSM_CACHE_DTYPE)
# Any variable can still be overridden, e.g. MODEL=... ./run-fast.sh -d
# Arguments pass through to run.sh (-d detached, --build, -- <extra vllm args>).
# Defaults apply only when a variable is unset; single quotes keep the JSON literal.
def() { [[ -n "${!1+x}" ]] || export "$1=$2"; }
def SPEC_METHOD dflash
def DFLASH_TOKENS 3
def DFLASH_DRAFT_VOCAB 49152
def DFLASH_EXTRA '"draft_sample_method":"probabilistic","rejection_sample_method":"block","quantization_config":{"targets":{"re:.*\\.mlp\\.(gate_up_proj|down_proj)$":"nvfp4_weight_only","re:.*\\.fc$":"nvfp4_weight_only","re:.*\\.self_attn\\.(qkv_proj|o_proj)$":"nvfp4_weight_only","re:.*\\.kernel_projection$":"nvfp4_weight_only","re:.*candidate_selector\\.hidden_projection$":"nvfp4_weight_only"}}'
def TARGET_LM_HEAD_QUANT nvfp4
def QUANT_CONFIG '{"targets":{"re:.*\\.linear_attn\\.(in_proj_qkvz|out_proj)$":"nvfp4_weight_only","re:.*\\.mlp\\.shared_expert\\.(gate_up_proj|down_proj)$":"nvfp4_weight_only","re:.*hyper_connection\\.input_mix_weight_up$":"nvfp4_weight_only","re:.*hyper_connection\\.input_mix_weight_down_block_inject$":"nvfp4_weight_only","re:.*\\.self_attn\\.(qkv_proj|o_proj)$":"nvfp4_weight_only"}}'
def HC_UP_QUANT 1
def HC_DOWN_QUANT 1
def MOE_BACKEND marlin
def VLLM_MARLIN_USE_ATOMIC_ADD 1
def SSM_CACHE_DTYPE bfloat16
export SPEC_METHOD DFLASH_TOKENS DFLASH_DRAFT_VOCAB DFLASH_EXTRA HC_UP_QUANT HC_DOWN_QUANT TARGET_LM_HEAD_QUANT QUANT_CONFIG MOE_BACKEND VLLM_MARLIN_USE_ATOMIC_ADD SSM_CACHE_DTYPE
exec "$(dirname "$0")/run.sh" "$@"
