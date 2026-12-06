#!/usr/bin/env python3
"""Functional smoke test: reasoning parser, tool calling, and a long decode.
Usage: python3 bench/smoke.py [base_url] [model]
"""
import json
import sys
import time
import urllib.request

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")
MODEL = sys.argv[2] if len(sys.argv) > 2 else "spark"


def post(body):
    req = urllib.request.Request(f"{URL}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=600))
    return d, time.time() - t


d, t = post({"model": MODEL, "messages": [{"role": "user", "content": "What is 17*23? Answer briefly."}],
             "max_tokens": 2000, "temperature": 1.0, "top_p": 0.95, "top_k": 20})
m = d["choices"][0]["message"]
print("REASONING:", (m.get("reasoning") or m.get("reasoning_content") or "")[:200].replace("\n", " "))
print("CONTENT:  ", m["content"])

tools = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
d, t = post({"model": MODEL, "messages": [{"role": "user", "content": "What's the weather in Paris?"}],
             "tools": tools, "max_tokens": 2000})
print("TOOLS:    ", json.dumps(d["choices"][0]["message"].get("tool_calls")), d["choices"][0]["finish_reason"])

d, t = post({"model": MODEL, "messages": [{"role": "user", "content":
             "Write a detailed 800-word essay about the history of the bicycle."}],
             "max_tokens": 1500, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
             "chat_template_kwargs": {"enable_thinking": False}})
n = d["usage"]["completion_tokens"]
print(f"DECODE:    {n} tok in {t:.1f}s = {n / t:.1f} tok/s")
