#!/usr/bin/env python3
"""Use the fused hyper-connection up+gate+mix kernel on SM 12.x (QWEN4_HC_UP_FUSED=1).

Qwen4's hyper-connection "up" step (a 256 -> 8192 BF16 GEMM, sigmoid gate and
the gated mix over the 4 HC streams) has a fused small-M CuTe kernel,
ops/cute_dsl/hc_up_gate_mix_small_m.py. It only uses SM 8.0 features (warp
MMA, cp.async; PDL on 9.0+), but hyperconnection.py only enables it for
SM 9.0 and SM 10.x. On GB10 (SM 12.1) each of the 80 calls per decode step
therefore runs a generic GEMM plus a separate gate/mix kernel. This patch
also allows SM 12.x for decode-sized batches (M <= 16), as on SM 9.0.

Needs a BF16 up weight: do not combine with QWEN4_HC_UP_QUANT=1.
Idempotent; refuses to touch files it does not recognise.
"""
from pathlib import Path

import vllm.models.qwen4_exp.nvidia.hyperconnection as mod

MARK = "# [qwen4-spark: hc up fused sm12x]"
path = Path(mod.__file__)
src = path.read_text()

EDITS = [
    (
        "        if self._use_hc_up_gate_mix_small_m and (\n"
        "            current_platform.is_device_capability_family(100)\n"
        "            or current_platform.is_device_capability(90)\n"
        "        ):\n",
        "        if self._use_hc_up_gate_mix_small_m and (\n"
        "            current_platform.is_device_capability_family(100)\n"
        "            or current_platform.is_device_capability(90)\n"
        f"            or _qwen4_hc_up_fused_sm12x()  {MARK}\n"
        "        ):\n",
        "warmup gate",
    ),
    (
        "        gate = self.input_mix_weight_up(lowrank)  # [M, D]\n",
        "        if (  " + MARK + "\n"
        "            not lora\n"
        "            and self._use_hc_up_gate_mix_small_m\n"
        "            and num_tokens <= 16\n"
        "            and _qwen4_hc_up_fused_sm12x()\n"
        "        ):\n"
        "            from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m\n"
        "\n"
        "            return hc_up_gate_mix_small_m(lowrank, xn, w_up)\n"
        "        gate = self.input_mix_weight_up(lowrank)  # [M, D]\n",
        "dispatch",
    ),
]
HELPER = f'''


def _qwen4_hc_up_fused_sm12x() -> bool:  {MARK}
    import os as _os
    return (
        _os.environ.get("QWEN4_HC_UP_FUSED", "0") == "1"
        and current_platform.is_device_capability_family(120)
    )
'''

if MARK in src:
    print(f"already patched: {path}")
else:
    for old, new, what in EDITS:
        if src.count(old) != 1:
            raise SystemExit(f"patch_vllm_qwen4_hc_up_fused_sm12x: anchor not found: {what}")
        src = src.replace(old, new)
    src += HELPER
    compile(src, str(path), "exec")
    path.write_text(src)
    print(f"patched: {path}")
