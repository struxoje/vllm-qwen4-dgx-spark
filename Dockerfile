# Qwen4 serving image for one DGX Spark (GB10, SM 12.1).
# Thin layer on the upstream vLLM Qwen4 build, which already ships the Qwen4
# model code, ModelOpt MIXED_PRECISION (NVFP4 experts + FP8 PLE), b12x kernels
# and FlashInfer sm121a caches. Everything runs inside the container; nothing is
# installed on the host.
ARG BASE_IMAGE=vllm/vllm-openai:qwen4@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
FROM ${BASE_IMAGE}

# GB10 is SM 12.1: build any JIT kernels for it only.
ENV TORCH_CUDA_ARCH_LIST="12.1a" \
    FLASHINFER_CUDA_ARCH_LIST="12.1a" \
    CUTE_DSL_ARCH="sm_121a" \
    VLLM_USE_RUST_FRONTEND=1 \
    SAFETENSORS_FAST_GPU=1 \
    VLLM_WORKER_MULTIPROC_METHOD=spawn

# The QSA NVFP4 KV-cache decode kernels ship for SM 12.0 only; rebuild them for
# SM 12.1 so `--kv-cache-dtype nvfp4` works on the Spark (prebuilt, no runtime JIT).
COPY patches/patch_cake_qsa_sm121.py /opt/qwen4/
RUN cd /tmp && python3 /opt/qwen4/patch_cake_qsa_sm121.py && rm -rf /root/.cache/flashinfer

# Unquantized MoE layers (the BF16 MTP draft) fall back to auto when the
# NVFP4 experts use `--moe-backend b12x`.
COPY patches/patch_vllm_b12x_unquantized_moe_fallback.py /opt/qwen4/
RUN python3 /opt/qwen4/patch_vllm_b12x_unquantized_moe_fallback.py

# Opt-in online FP8/NVFP4 quantization of the target lm_head
# (TARGET_LM_HEAD_QUANT in entrypoint.sh).
COPY patches/patch_vllm_target_lm_head_quant.py /opt/qwen4/
RUN python3 /opt/qwen4/patch_vllm_target_lm_head_quant.py

# DFlash2 drafter support: expose the HC-mixed attention inputs of the
# drafter's target layers (SPEC_METHOD=dflash in entrypoint.sh).
COPY patches/patch_vllm_qwen4_dflash_taps.py /opt/qwen4/
RUN python3 /opt/qwen4/patch_vllm_qwen4_dflash_taps.py

# Online quantization_config for the drafter inside --speculative-config
# (vLLM only offers --quantization-config for the target).
COPY patches/patch_vllm_spec_draft_quant_config.py /opt/qwen4/
RUN cd /tmp && python3 /opt/qwen4/patch_vllm_spec_draft_quant_config.py

# DFlash2 drafter with a trimmed-vocabulary NVFP4 head (DFLASH_DRAFT_VOCAB).
COPY patches/patch_vllm_dflash_draft_vocab_trim.py /opt/qwen4/
RUN cd /tmp && python3 /opt/qwen4/patch_vllm_dflash_draft_vocab_trim.py

# Tuned low-latency GEMM plans for the 35B-A3B's small BF16 decode GEMMs on GB10.
COPY patches/patch_vllm_qwen4_gb10_skinny_gemm_plans.py /opt/qwen4/
RUN cd /tmp && python3 /opt/qwen4/patch_vllm_qwen4_gb10_skinny_gemm_plans.py

# Online quantization for the hyper-connection up projections (QWEN4_HC_UP_QUANT=1).
COPY patches/patch_vllm_qwen4_hc_up_quant.py /opt/qwen4/
RUN cd /tmp && python3 /opt/qwen4/patch_vllm_qwen4_hc_up_quant.py

# Fused hyper-connection up+gate+mix kernel on SM 12.x (QWEN4_HC_UP_FUSED=1).
COPY patches/patch_vllm_qwen4_hc_up_fused_sm12x.py /opt/qwen4/
RUN cd /tmp && python3 /opt/qwen4/patch_vllm_qwen4_hc_up_fused_sm12x.py

# Online quantization for the hyper-connection down+inject projections (QWEN4_HC_DOWN_QUANT=1).
COPY patches/patch_vllm_qwen4_hc_down_quant.py /opt/qwen4/
RUN cd /tmp && python3 /opt/qwen4/patch_vllm_qwen4_hc_down_quant.py

COPY entrypoint.sh /opt/qwen4/entrypoint.sh
RUN chmod +x /opt/qwen4/entrypoint.sh
ENTRYPOINT ["/opt/qwen4/entrypoint.sh"]
