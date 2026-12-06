#!/usr/bin/env python3
"""Let --quantization-config reach Qwen4's hyper-connection down projections.

Each Qwen4 decoder layer has two hyper-connection (HC) modules. Their merged
down+inject projection (`*_hyper_connection.input_mix_weight_down_block_inject`,
260 useful rows x 8192, padded) is BF16 and is built with `quant_config=None`.
The 80 of them read ~357 MB per decode step through a fused BF16 CuTe
down+SiLU kernel.

With QWEN4_HC_DOWN_QUANT=1 the projection is built with the model's quant
config, so a --quantization-config target such as
  "re:.*hyper_connection\\.input_mix_weight_down_block_inject$": "nvfp4_weight_only"
applies. The fused BF16 kernel is then skipped and the module's own (quantized)
linear kernel runs, followed by the existing SiLU kernel. The output rows are
padded to a multiple of 64 instead of 16, which Marlin requires; pad rows
are zero and their outputs are dropped, as before.

Idempotent; refuses to touch files it does not recognise.
"""
from pathlib import Path

import vllm.models.qwen4_exp.nvidia.hyperconnection as mod

MARK = "# [qwen4-spark: hc down quant]"
path = Path(mod.__file__)
src = path.read_text()

EDITS = [
    (
        "        self.pad_size = (-(self.hc_lowrank + self.hc_count)) % 16 if use_combine else 0\n",
        "        self.pad_size = (  " + MARK + "\n"
        "            (-(self.hc_lowrank + self.hc_count)) % (64 if _qwen4_hc_down_quant() else 16)\n"
        "            if use_combine\n"
        "            else 0\n"
        "        )\n",
        "pad size",
    ),
    (
        "                padding_size=self.pad_size,\n"
        "                bias=False,\n"
        "                params_dtype=config.params_dtype,\n"
        "                quant_config=None,\n",
        "                padding_size=self.pad_size,\n"
        "                bias=False,\n"
        "                params_dtype=config.params_dtype,\n"
        f"                quant_config=_qwen4_hc_down_quant_config(),  {MARK}\n",
        "down+inject quant_config",
    ),
    (
        "            self._use_hc_down_silu = (\n"
        "                weight.shape[1] % 8 == 0\n",
        "            self._use_hc_down_silu = (\n"
        f"                not _qwen4_hc_down_quant()  {MARK}\n"
        "                and weight.shape[1] % 8 == 0\n",
        "fused BF16 kernel gate",
    ),
]
HELPER = f'''


def _qwen4_hc_down_quant() -> bool:  {MARK}
    import os as _os
    return _os.environ.get("QWEN4_HC_DOWN_QUANT", "0") == "1"


def _qwen4_hc_down_quant_config():  {MARK}
    if not _qwen4_hc_down_quant():
        return None
    from vllm.config import get_current_vllm_config
    return get_current_vllm_config().quant_config
'''

if MARK in src:
    print(f"already patched: {path}")
else:
    for old, new, what in EDITS:
        if src.count(old) != 1:
            raise SystemExit(f"patch_vllm_qwen4_hc_down_quant: anchor not found: {what}")
        src = src.replace(old, new)
    src += HELPER
    compile(src, str(path), "exec")
    path.write_text(src)
    print(f"patched: {path}")
