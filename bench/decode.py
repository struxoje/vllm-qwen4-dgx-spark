#!/usr/bin/env python3
"""Single-request decode benchmark used for every number in the README.

Three prompts x up to 1000 output tokens, temperature 0.6, thinking off, one
request at a time against an OpenAI-compatible server. Prints aggregate
output tok/s. Usage: python3 bench/decode.py [base_url] [model]
"""
import json
import sys
import time
import urllib.request

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")
MODEL = sys.argv[2] if len(sys.argv) > 2 else "spark"
PROMPTS = [
    "Write a detailed 700-word essay about the history of the bicycle.",
    "Write a Python implementation of a red-black tree with insert and delete, with comments.",
    "Explain step by step how TCP congestion control works, in about 600 words.",
]


def post(body):
    req = urllib.request.Request(f"{URL}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=900))
    return d, time.time() - t


post({"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})  # warm-up
tokens = elapsed = 0.0
for p in PROMPTS:
    d, t = post({"model": MODEL, "messages": [{"role": "user", "content": p}], "max_tokens": 1000,
                 "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 1,
                 "chat_template_kwargs": {"enable_thinking": False}})
    n = d["usage"]["completion_tokens"]
    print(f"{n:5d} tok  {n / t:6.1f} tok/s  {p[:50]}")
    tokens += n
    elapsed += t
print(f"{tokens / elapsed:.1f} tok/s overall")
