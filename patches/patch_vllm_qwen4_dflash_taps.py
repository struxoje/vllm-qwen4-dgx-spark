"""DFlash2 speculative decoding for Qwen4 (RadixArk/Qwen4-35B-A3B-Dflash2).

vLLM's DFlash2 drafter reads auxiliary hidden states from target layers
(`dflash_config.target_layer_ids`, here [19, 23, 27, 31, 35]; vLLM asks for
the *input* of layer id+1).  Qwen4 carries hc_count=4 hyper-connection streams
instead of one residual, and its model code exposes no taps, so vLLM rejects
the combination.  Following the measurement in
github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark (the next
layer's mixed attention read-out accepted 3.26 tokens/round vs 2.58 for the
stream mean), each tap is the HC-mixed `block_input` that layer id+1's
attention reads.  Tapped layers return it as a 4th output; the model returns
(hidden_states, [taps]) like other EAGLE-3/DFlash targets.
"""
from pathlib import Path

import vllm.models.qwen4_exp.nvidia.model as mod

path = Path(mod.__file__)
src = path.read_text()
MARK = "# qwen4-dflash-taps"


def sub(old: str, new: str) -> None:
    global src
    assert src.count(old) == 1, f"anchor not unique/found: {old[:70]!r}"
    src = src.replace(old, new)


if MARK not in src:
    sub("class Qwen4ExpDecoderLayer(nn.Module):\n",
        "class Qwen4ExpDecoderLayer(nn.Module):\n"
        f"    _return_tap = False  {MARK}\n\n")
    sub('''        if self.layer_type == "linear_attention":
            attn_out = self.linear_attn(hidden_states=block_input)''',
        f'''        tap = block_input if self._return_tap else None  {MARK}
        if self.layer_type == "linear_attention":
            attn_out = self.linear_attn(hidden_states=block_input)''')
    sub("        return hidden_states, mlp_out, injection\n",
        f"""        if tap is not None:  {MARK}
            return hidden_states, mlp_out, injection, tap
        return hidden_states, mlp_out, injection
""")
    sub("""        full_num_tokens = positions.shape[-1]
        block_output = None
""", f"""        full_num_tokens = positions.shape[-1]
        aux_hidden_states: list[torch.Tensor] = []  {MARK}
        block_output = None
""")
    sub("""            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
            )
""", f"""            layer_out = layer(  {MARK}
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
            )
            if len(layer_out) == 4:
                if self.use_hc_sequence_parallel:
                    raise NotImplementedError("DFlash taps with HC sequence parallel")
                hidden_states, block_output, injection, tap = layer_out
                aux_hidden_states.append(tap)
            else:
                hidden_states, block_output, injection = layer_out
""")
    sub("""            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        return sample_hidden_states
""", f"""            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        if aux_hidden_states:  {MARK}
            return sample_hidden_states, aux_hidden_states
        return sample_hidden_states
""")
    src += f'''


from vllm.logger import init_logger as _qwen4_init_logger  {MARK}

_qwen4_logger = _qwen4_init_logger(__name__)


def _qwen4_decoder(model):
    inner = getattr(model, "language_model", None)
    return inner.model if inner is not None else model.model


def _qwen4_set_aux_hidden_state_layers(self, layers):
    wanted = set(int(i) for i in layers)
    found = set()
    for layer in _qwen4_decoder(self).layers:
        idx = getattr(layer, "layer_idx", None)
        if idx is None:
            continue
        layer._return_tap = idx in wanted
        if layer._return_tap:
            found.add(idx)
    missing = wanted - found
    if missing:
        raise ValueError(f"Qwen4 DFlash taps: layers {{sorted(missing)}} not on this rank")
    _qwen4_logger.info("Qwen4 DFlash taps (HC-mixed attention input) on layers %s", sorted(found))


def _qwen4_default_aux_layers(self):
    n = len(_qwen4_decoder(self).layers)
    return (2, n // 2, n - 3)


for _cls in (Qwen4ExpForConditionalGeneration, Qwen4ExpForCausalLM):
    _cls.set_aux_hidden_state_layers = _qwen4_set_aux_hidden_state_layers
    _cls.get_eagle3_default_aux_hidden_state_layers = _qwen4_default_aux_layers
    _cls.get_eagle3_aux_hidden_state_layers = _qwen4_default_aux_layers
    _cls.supports_eagle3 = True
'''
    path.write_text(src)
print("patched", path)


# Qwen4's config guard allows only MTP and n-gram proposers.  Target-side
# verification is drafter-agnostic (MTP already verifies multi-token blocks
# through the GDN, PLE and QSA layers), so admit dflash too.
import vllm.model_executor.models.config as cfg_mod

cpath = Path(cfg_mod.__file__)
csrc = cpath.read_text()
old = """        if spec_config is not None and spec_config.method not in {
            "mtp",
            "ngram",
            "ngram_gpu",
        }:"""
new = """        if spec_config is not None and spec_config.method not in {
            "mtp",
            "ngram",
            "ngram_gpu",
            "dflash",  # qwen4-dflash-taps
        }:"""
if "qwen4-dflash-taps" not in csrc:
    assert csrc.count(old) == 1, "Qwen4Exp spec-method guard not found"
    cpath.write_text(csrc.replace(old, new))
print("patched", cpath)
