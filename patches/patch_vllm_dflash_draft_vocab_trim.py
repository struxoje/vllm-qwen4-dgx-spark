#!/usr/bin/env python3
"""Trimmed-vocabulary head for the DFlash2 drafter (QWEN4_DFLASH_DRAFT_VOCAB=N).

DFlash2 drafts by taking the top-k (selector_top_k=16) tokens of the shared
target lm_head and letting its candidate selector choose among them. That head
covers all 248,320 rows, so every decode step reads it twice: once to verify
(target) and once to draft. On a DGX Spark the second read is ~1.2 ms per step.

With N set, the drafter instead uses an NVFP4 head over the first N-33 regular
token ids (byte-level BPE ids are ordered roughly by merge frequency) plus the
33 special/added tokens (248044-248076), and maps the chosen candidates back to
full-vocabulary ids. Tokens outside the subset are never drafted; the target
still verifies every token, so outputs remain exactly target-distributed.

Requires patch_vllm_target_lm_head_quant.py (its hook site in model_runner.py).
Idempotent; refuses to touch files it does not recognise.
"""
from pathlib import Path

import vllm

SITE = Path(vllm.__file__).parent
RUNNER = SITE / "v1/worker/gpu/model_runner.py"
DFLASH2 = SITE / "model_executor/models/qwen3_dflash2.py"
MARK = "# [qwen4-spark: draft vocab trim]"


def sub(text: str, old: str, new: str, what: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"patch_vllm_dflash_draft_vocab_trim: anchor not unique/found: {what}")
    return text.replace(old, new)


def patch(path: Path, edits, append: str = "") -> None:
    text = path.read_text()
    if MARK in text:
        print(f"already patched: {path}")
        return
    for old, new, what in edits:
        text = sub(text, old, new, what)
    text += append
    compile(text, str(path), "exec")
    path.write_text(text)
    print(f"patched: {path}")


RUNNER_HELPERS = f'''

{MARK}
_QWEN4_SPECIAL_START, _QWEN4_SPECIAL_END = 248044, 248077


def _qwen4_prepare_draft_head(model):
    """Build the trimmed NVFP4 drafter head while the target head is still BF16."""
    import os as _os
    n = int(_os.environ.get("QWEN4_DFLASH_DRAFT_VOCAB", "0") or 0)
    if n <= 0:
        return
    import torch
    from vllm.model_executor.layers.quantization.online.lm_head import _LM_HEAD_METHODS
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.utils.torch_utils import set_default_torch_dtype

    owner = model.get_language_model() if hasattr(model, "get_language_model") else model
    head = getattr(owner, "lm_head", None) or getattr(model, "lm_head", None)
    if not isinstance(head, ParallelLMHead) or head.weight.dtype not in (
        torch.bfloat16, torch.float16
    ):
        raise RuntimeError("QWEN4_DFLASH_DRAFT_VOCAB needs an unquantized BF16 target lm_head")
    full = head.org_vocab_size
    n_special = max(0, min(full, _QWEN4_SPECIAL_END) - _QWEN4_SPECIAL_START)
    if n >= full or n % 128 or n <= n_special:
        raise ValueError(f"QWEN4_DFLASH_DRAFT_VOCAB={{n}}: use a multiple of 128 below {{full}}")
    dev = head.weight.device
    ids = torch.cat([
        torch.arange(0, n - n_special, device=dev),
        torch.arange(_QWEN4_SPECIAL_START, _QWEN4_SPECIAL_START + n_special, device=dev),
    ]).long()
    dtype = head.weight.dtype
    with set_default_torch_dtype(dtype):
        trimmed = ParallelLMHead(
            n, head.embedding_dim, params_dtype=dtype, org_num_embeddings=n,
            padding_size=128, prefix=head.prefix + ".draft_trimmed", disable_tp=True,
            quant_method=_LM_HEAD_METHODS["nvfp4"](),
        )
    trimmed.weight = torch.nn.Parameter(head.weight.data[ids].contiguous(), requires_grad=False)
    trimmed.quant_method.process_weights_after_loading(trimmed)
    for p in trimmed.parameters(recurse=False):
        if hasattr(p, "weight_loader"):
            del p.weight_loader
    # A tuple, not a submodule: keep it out of the target's module tree.
    model.__dict__["_qwen4_draft_head"] = (trimmed, ids)
    logger.info("DFlash draft head: NVFP4, %d of %d vocab rows.", n, full)


def _qwen4_attach_draft_head(target_model, speculator):
    entry = target_model.__dict__.get("_qwen4_draft_head")
    draft = getattr(speculator, "model", None)
    if entry is None or draft is None or not hasattr(draft, "compute_candidates"):
        return
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    trimmed, ids = entry
    old = draft.candidate_logits_processor
    draft.__dict__["_qwen4_draft_head"] = (trimmed, ids)
    draft.candidate_logits_processor = LogitsProcessor(
        trimmed.org_vocab_size, scale=old.scale, soft_cap=old.soft_cap
    )
'''

patch(RUNNER, [
    (
        "            _qwen4_quantize_target_lm_head(self.model)\n",
        f"            _qwen4_prepare_draft_head(self.model)  {MARK}\n"
        "            _qwen4_quantize_target_lm_head(self.model)\n",
        "target head hook (needs patch_vllm_target_lm_head_quant.py)",
    ),
    (
        "                    self.speculator.load_model(self.model)\n",
        "                    self.speculator.load_model(self.model)\n"
        f"                    _qwen4_attach_draft_head(self.model, self.speculator)  {MARK}\n",
        "speculator load",
    ),
], RUNNER_HELPERS)

patch(DFLASH2, [
    (
        "        return self.candidate_logits_processor.get_top_k_tokens(\n"
        "            self.lm_head, hidden_states, self.model.candidate_selector.top_k\n"
        "        )\n",
        f"        trim = self.__dict__.get(\"_qwen4_draft_head\")  {MARK}\n"
        "        if trim is not None:\n"
        "            ids, unary = self.candidate_logits_processor.get_top_k_tokens(\n"
        "                trim[0], hidden_states, self.model.candidate_selector.top_k\n"
        "            )\n"
        "            return trim[1][ids], unary\n"
        "        return self.candidate_logits_processor.get_top_k_tokens(\n"
        "            self.lm_head, hidden_states, self.model.candidate_selector.top_k\n"
        "        )\n",
        "compute_candidates",
    ),
])
