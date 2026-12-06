#!/usr/bin/env python3
"""Let --speculative-config carry an online `quantization_config` for the drafter.

vLLM's --quantization-config quantizes chosen layers of the *target* at load
time; SpeculativeConfig has no equivalent, so a BF16 drafter (RadixArk's
DFlash2: ~420 MB of MLP/fc weights read every step) always runs in BF16. This
adds `quantization_config` to SpeculativeConfig and passes it, with
quantization="online" unless the spec names a method, to the draft ModelConfig:

  --speculative-config '{"method":"dflash", ...,
     "quantization_config":{"targets":{"re:.*\\.mlp\\.(gate_up_proj|down_proj)$":
                                       "nvfp4_weight_only"}}}'

Idempotent; refuses to touch files it does not recognise.
"""
from pathlib import Path

import vllm

SITE = Path(vllm.__file__).parent
SPEC = SITE / "config/speculative.py"
SPECULATOR = SITE / "v1/worker/gpu/spec_decode/speculator_config.py"
MARK = "# [qwen4-spark: draft quantization_config]"


def sub(text: str, old: str, new: str, what: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"patch_vllm_spec_draft_quant_config: anchor not unique/found: {what}")
    return text.replace(old, new)


def patch(path: Path, edits) -> None:
    text = path.read_text()
    if MARK in text:
        print(f"already patched: {path}")
        return
    for old, new, what in edits:
        text = sub(text, old, new, what)
    compile(text, str(path), "exec")
    path.write_text(text)
    print(f"patched: {path}")


patch(SPEC, [
    (
        "    moe_backend: MoEBackend | None = None\n"
        '    """MoE backend to use for the draft model.',
        f"    quantization_config: dict[str, Any] | None = None  {MARK}\n"
        '    """Online quantization config (like --quantization-config) for the\n'
        '    draft model\'s layers."""\n'
        "    moe_backend: MoEBackend | None = None\n"
        '    """MoE backend to use for the draft model.',
        "SpeculativeConfig field",
    ),
    (
        '            "quantization",\n            "moe_backend",',
        '            "quantization",\n            "quantization_config",\n            "moe_backend",',
        "compile-hash ignore list",
    ),
])

patch(SPECULATOR, [
    (
        "        draft_hf_overrides = cls.draft_hf_overrides(spec)\n"
        "        spec.draft_model_config = ModelConfig(",
        "        draft_hf_overrides = cls.draft_hf_overrides(spec)\n"
        f"        draft_quant, draft_quant_cfg = spec.quantization, None  {MARK}\n"
        '        if getattr(spec, "quantization_config", None):\n'
        "            from vllm.config.quantization import resolve_quantization_config\n"
        '            draft_quant = spec.quantization or "online"\n'
        "            draft_quant_cfg = resolve_quantization_config(\n"
        "                draft_quant, spec.quantization_config\n"
        "            )\n"
        "        spec.draft_model_config = ModelConfig(",
        "resolve draft quantization_config",
    ),
    (
        "            quantization=spec.quantization,\n"
        "            enforce_eager=target.enforce_eager,",
        "            quantization=draft_quant,\n"
        "            quantization_config=draft_quant_cfg,\n"
        "            enforce_eager=target.enforce_eager,",
        "pass draft quantization_config",
    ),
])
