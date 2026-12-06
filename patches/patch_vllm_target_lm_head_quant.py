"""Opt-in online quantization of the *target* model's lm_head.

Qwen4 checkpoints keep lm_head in BF16 (248320 x 2048 = ~1 GB), which is read
on every verify step and dominates bandwidth on a DGX Spark.  vLLM already
builds quantized lm_head copies for MTP drafters (`draft_lm_head_quantization`);
this patch reuses the same helper for the target when the environment variable
QWEN4_TARGET_LM_HEAD_QUANT is "fp8" (per-row weight + per-token activation
scales) or "nvfp4" (weight-only W4A16).  The drafter then shares the quantized
head.  Unlike the draft-only option this changes the sampled logits slightly.
"""
from pathlib import Path

import vllm.v1.worker.gpu.model_runner as mod

path = Path(mod.__file__)
src = path.read_text()
anchor = "            log_layer_backends(self.model, self.vllm_config.model_config)\n"
hook = anchor + """            _qwen4_quantize_target_lm_head(self.model)
"""
helper = '''

def _qwen4_quantize_target_lm_head(model):
    import os as _os
    quant = _os.environ.get("QWEN4_TARGET_LM_HEAD_QUANT", "").strip().lower()
    if quant in ("", "none", "0"):
        return
    if quant not in ("fp8", "nvfp4"):
        raise ValueError(f"QWEN4_TARGET_LM_HEAD_QUANT={quant!r}: use fp8, nvfp4 or none")
    from vllm.model_executor.layers.quantization.online.lm_head import (
        quantized_lm_head_copy,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    owners = []
    if hasattr(model, "get_language_model"):
        owners.append(model.get_language_model())
    owners.append(model)
    for owner in owners:
        head = getattr(owner, "lm_head", None)
        if isinstance(head, ParallelLMHead):
            owner.lm_head = quantized_lm_head_copy(head, quant)
            logger.info("Target lm_head quantized online to %s.", quant)
            return
    raise RuntimeError("QWEN4_TARGET_LM_HEAD_QUANT set but no ParallelLMHead found")
'''
if "_qwen4_quantize_target_lm_head" not in src:
    assert src.count(anchor) == 1, "load_model anchor not found"
    src = src.replace(anchor, hook) + helper
    path.write_text(src)
print("patched", path)
