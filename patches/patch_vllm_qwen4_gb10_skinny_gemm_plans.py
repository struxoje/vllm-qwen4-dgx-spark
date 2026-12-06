#!/usr/bin/env python3
"""Low-latency skinny-GEMM plans for Qwen4-35B-A3B (hidden 2048) on GB10.

vLLM's Qwen4 code routes small BF16 decode GEMMs through a CuTe "skinny GEMM"
when the layer's (N, K) shape has a tuned plan for the GPU
(models/qwen4_exp/nvidia/low_latency_gemm.py). The shipped SM 12.1 table only
has hidden-2560 shapes, so on the 35B-A3B every one of these falls back to a
generic cuBLAS/CUTLASS kernel. This adds plans for the 35B-A3B's shapes,
measured on a DGX Spark (cold weights, CUDA-graph replay) and kept only where
they beat F.linear:

  (1, 2048)     shared_expert_gate        x40/step   M=4:  1.7 ->  0.9 us
  (64, 2048)    GDN in_proj_ba            x30/step   M=4: 13.3 ->  2.1 us
  (256, 2048)   MoE router                x40/step   M=4:  7.7 ->  5.1 us
  (640, 2048)   QSA indexer index_qk_proj x10/step   M=4: 14.4 -> 10.9 us
  (8192, 256)   hyper-connection up       x80/step   M=4: 20.7 -> 17.5 us
  (10240, 2048) PLE kv_proj               x1/step    M=4:  186 ->  166 us

Set QWEN4_GB10_PLANS=0 to disable at runtime (A/B testing).
M=4 is a decode step verifying 1 token + 3 drafts; M=1 is plain decode.
Idempotent; refuses to touch files it does not recognise.
"""
from pathlib import Path

import vllm.models.qwen4_exp.nvidia.low_latency_gemm as mod

MARK = "# [qwen4-spark: gb10 35B-A3B plans]"
C = "SkinnyGemmConfig"
PLANS = {
    (1, 2048): {4: (4, 256, 1, 1, 4, 2048), 1: (1, 128, 1, 2, 4, 2048)},
    (64, 2048): {4: (4, 128, 1, 4, 4, None), 1: (1, 64, 1, 1, 2, 2048)},
    (256, 2048): {4: (4, 64, 1, 2, 2, 2048), 1: (1, 64, 1, 2, 2, 2048)},
    (640, 2048): {4: (4, 64, 1, 2, 2, 2048), 1: (1, 64, 1, 4, 2, 2048)},
    (8192, 256): {4: (4, 64, 1, 2, 2, 256), 1: (1, 128, 1, 1, 2, None)},
    (10240, 2048): {4: (4, 256, 1, 4, 8, None), 1: (1, 256, 1, 2, 2, None)},
}


def cfg(t):
    rows, bs, opb, ku, vw, sk = t
    return f"{C}({rows}, {bs}, {opb}, k_unroll={ku}, vector_width={vw}, static_k={sk})"


path = Path(mod.__file__)
src = path.read_text()
if MARK in src:
    print(f"already patched: {path}")
else:
    anchor = "QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY: dict["
    if src.count(anchor) != 1 or "QWEN4_EXP_SM121_GEMM_PLANS: dict[" not in src:
        raise SystemExit("patch_vllm_qwen4_gb10_skinny_gemm_plans: anchor not found")
    lines = [f"\n{MARK}", "import os as _qwen4_os", "if _qwen4_os.environ.get(\"QWEN4_GB10_PLANS\", \"1\") != \"0\":"]
    for (n, k), plan in PLANS.items():
        body = ", ".join(f"{m}: {cfg(t)}" for m, t in plan.items())
        lines.append(f"    QWEN4_EXP_SM121_GEMM_PLANS.setdefault(({n}, {k}), {{}}).update({{{body}}})")
    src = src.replace(anchor, "\n".join(lines) + "\n\n\n" + anchor)
    compile(src, str(path), "exec")
    path.write_text(src)
    print(f"patched: {path}")
