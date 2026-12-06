#!/usr/bin/env python3
"""Run llama-benchy with the real Qwen4 tokenizer.

Qwen4's tokenizer is custom code (tokenization_qwen4.py, tiktoken-based) and
llama-benchy loads tokenizers with trust_remote_code=False, so it silently
falls back to GPT-2 and every pp/depth size is measured in the wrong tokens.
This wrapper re-enables remote code for the tokenizer only, checks that the
fallback did not happen, and then runs the normal llama-benchy CLI.
Arguments are passed straight through to llama-benchy.
"""
import sys

from transformers import AutoTokenizer

import llama_benchy.corpus as corpus
from llama_benchy.__main__ import main


def _load_tokenizer(self, name):
    return AutoTokenizer.from_pretrained(name, use_fast=True, trust_remote_code=True)


_orig_get = corpus.TokenizedCorpus._get_tokenizer


def _get_tokenizer(self, model_name, tokenizer_name=None):
    name = tokenizer_name or model_name
    if name != "gpt2":
        try:  # the transformers path first: the lightweight loader can't do tiktoken
            tok = _load_tokenizer(self, name)
            print(f"Tokenizer: {type(tok).__name__} from {name}", flush=True)
            return tok
        except Exception as e:  # noqa: BLE001
            sys.exit(f"benchy_qwen4: could not load tokenizer {name!r}: {e}")
    return _orig_get(self, model_name, tokenizer_name)


corpus.TokenizedCorpus._get_transformers_tokenizer = _load_tokenizer
corpus.TokenizedCorpus._get_tokenizer = _get_tokenizer

if __name__ == "__main__":
    sys.exit(main())
