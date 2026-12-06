"""Let `--moe-backend b12x` coexist with unquantized MoE layers.

B12X is quantization-only (NVFP4/MXFP4 experts).  vLLM already lets other
quantization-only backends ('humming', 'marlin', ...) fall through to automatic
selection for unquantized layers, e.g. the BF16 MTP draft of the NVFP4
Qwen4 checkpoint, but 'b12x' is missing from that list, so the draft fails with
"moe_backend='b12x' is not supported for unquantized MoE".
"""
from pathlib import Path

import vllm.model_executor.layers.fused_moe.oracle.unquantized as mod

path = Path(mod.__file__)
src = path.read_text()
old = 'if runner_backend not in ["auto", "humming", "marlin", "rdna3", "rdna3_int4_int8"]:'
new = 'if runner_backend not in ["auto", "b12x", "humming", "marlin", "rdna3", "rdna3_int4_int8"]:'
if new not in src:
    assert src.count(old) == 1, "unquantized MoE fallback anchor not found"
    path.write_text(src.replace(old, new))
print("patched", path)
