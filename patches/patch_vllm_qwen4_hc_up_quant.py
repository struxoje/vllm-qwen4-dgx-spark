#!/usr/bin/env python3
"""Let --quantization-config reach Qwen4's hyper-connection up projections.

Each Qwen4 decoder layer has two hyper-connection (HC) modules whose low-rank
mixing weights are BF16: per decode step the 80 up projections
(`*_hyper_connection.input_mix_weight_up`, 8192 x 256) read ~335 MB. The module
builds them with `quant_config=None`, so online quantization never sees them.

With QWEN4_HC_UP_QUANT=1 the up projections are built with the model's quant
config instead, so a --quantization-config target such as
  "re:.*hyper_connection\\.input_mix_weight_up$": "nvfp4_weight_only"
applies. On SM 12.x the up projection already runs through the layer's own
linear dispatch (the fused CuTe up+gate kernels are SM 9.0/10.x only), so a
quantized method is used directly. The down projections keep their fused
BF16 SiLU kernel.

Idempotent; refuses to touch files it does not recognise.
"""
from pathlib import Path

import vllm.models.qwen4_exp.nvidia.hyperconnection as mod

MARK = "# [qwen4-spark: hc up quant]"
path = Path(mod.__file__)
src = path.read_text()
old = (
    "        self.input_mix_weight_up = ReplicatedLinear(\n"
    "            self.hc_lowrank,\n"
    "            self.hyper_hidden_size,\n"
    "            bias=False,\n"
    "            params_dtype=config.params_dtype,\n"
    "            quant_config=None,\n"
)
new = (
    "        self.input_mix_weight_up = ReplicatedLinear(\n"
    "            self.hc_lowrank,\n"
    "            self.hyper_hidden_size,\n"
    "            bias=False,\n"
    "            params_dtype=config.params_dtype,\n"
    f"            quant_config=_qwen4_hc_up_quant_config(),  {MARK}\n"
)
helper = f'''


def _qwen4_hc_up_quant_config():  {MARK}
    import os as _os
    if _os.environ.get("QWEN4_HC_UP_QUANT", "0") != "1":
        return None
    from vllm.config import get_current_vllm_config
    return get_current_vllm_config().quant_config
'''
if MARK in src:
    print(f"already patched: {path}")
else:
    if src.count(old) != 1:
        raise SystemExit("patch_vllm_qwen4_hc_up_quant: anchor not found")
    src = src.replace(old, new) + helper
    compile(src, str(path), "exec")
    path.write_text(src)
    print(f"patched: {path}")
