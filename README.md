# Qwen4-35B-A3B on one NVIDIA DGX Spark — vLLM, ~104 tok/s single-stream

A thin Docker layer on top of the vLLM project's official Qwen4 image that runs
[`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
on a single DGX Spark (GB10, SM 12.1), with:

- **DFlash2 speculative decoding** ([`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)) — not supported for Qwen4 by stock vLLM, enabled by a patch here
- **NVFP4 KV cache** on SM 12.1 (stock image only ships the kernels for SM 12.0)
- **Online quantization** of every layer the checkpoint leaves in BF16 (lm_head, GDN projections, shared experts, attention, and the drafter's MLPs)
- OpenAI-compatible server with the Qwen4 reasoning and tool-call parsers, served as `spark`

Everything runs inside the container. Nothing is installed on the host.

| Config (single request, decode) | tok/s |
|---|---|
| Stock image, no speculation | 34 |
| Stock image, MTP 3 tokens (reference config) | 43.5 |
| **`./run-fast.sh` (this repo)** | **~104** |

---

## Contents

- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Files](#files)
- [Build](#build)
- [Run](#run)
- [Configuration reference](#configuration-reference)
- [What `run-fast.sh` does and why](#what-run-fastsh-does-and-why)
- [Patch notes](#patch-notes)
- [Benchmarks](#benchmarks)
- [Quality](#quality)
- [Things that did not help](#things-that-did-not-help)
- [Troubleshooting](#troubleshooting)
- [Credits](#credits)

---

## Requirements

- One NVIDIA DGX Spark (GB10, 128 GB unified memory), or another SM 12.1 system
- Docker with the NVIDIA container toolkit (`docker run --gpus all` works)
- ~45 GB disk for the target checkpoint + ~0.8 GB for the drafter, plus ~25 GB for the base image
- A Hugging Face token is optional (anonymous downloads work, but are rate-limited)

## Quick start

```bash
git clone https://github.com/struxoje/vllm-qwen4-dgx-spark.git
cd vllm-qwen4-dgx-spark

docker build -t qwen4-spark:latest .     # ~10 min; mostly the base-image pull
./download.sh                            # target + DFlash2 drafter into ~/.cache/huggingface
./run-fast.sh                            # foreground; Ctrl-C stops it
```

Startup takes a few minutes (weight load, online quantization, CUDA graph
capture). The server is ready when `curl localhost:8000/v1/models` answers.

```bash
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "spark",
  "messages": [{"role": "user", "content": "Write a haiku about GPUs."}],
  "max_tokens": 200
}'

python3 bench/smoke.py      # reasoning + tool call + decode speed
python3 bench/decode.py     # the benchmark behind the numbers below
./bench/benchy.sh           # llama-benchy, the format DGX Spark forum posts use
```

Add `"chat_template_kwargs": {"enable_thinking": false}` to a request to skip
the reasoning phase.

## Files

| File | Purpose |
|---|---|
| `Dockerfile` | `FROM vllm/vllm-openai:qwen4` (pinned digest) + the five patches + entrypoint |
| `entrypoint.sh` | Builds the `vllm serve` command line from environment variables |
| `run.sh` | Host-side launcher: builds the image if missing, starts the `qwen4` container |
| `run-fast.sh` | `run.sh` with the fastest measured settings as defaults |
| `download.sh` | Downloads models with the `hf` CLI from inside the image |
| `patches/` | Build-time source patches for vLLM and FlashInfer (see [Patch notes](#patch-notes)) |
| `bench/decode.py` | Single-request decode benchmark |
| `bench/smoke.py` | Reasoning-parser, tool-call and decode smoke test |
| `bench/benchy.sh` | Runs [llama-benchy](https://github.com/eugr/llama-benchy) inside the image against the server |
| `bench/benchy_qwen4.py` | llama-benchy wrapper that loads the real Qwen4 tokenizer (see below) |

## Build

```bash
docker build -t qwen4-spark:latest .
```

`run.sh` and `download.sh` also build the image automatically if it doesn't
exist; `./run.sh --build` forces a rebuild.

**Where the vLLM code comes from.** The base image
`vllm/vllm-openai:qwen4@sha256:63a160da…` is the vLLM project's own Qwen4
build: vLLM `0.1.dev26393+gf247de72b`, installed as a wheel at
`/usr/local/lib/python3.14/dist-packages/vllm`, with FlashInfer 0.7.6,
CUDA 13.2 and Python 3.14. vLLM is **not** rebuilt from source. Each patch is
a small Python script that rewrites specific lines of the installed Python
files during `docker build`. The one compile step rebuilds four FlashInfer
CUDA libraries for SM 12.1 (no GPU is needed for that).

The digest is pinned on purpose. Each patch looks for exact source text and
**fails the build** if the text isn't there, instead of half-applying. To try
a newer base, pass `--build-arg BASE_IMAGE=vllm/vllm-openai:<tag>` and fix any
patch that reports a missing anchor.

The image sets `TORCH_CUDA_ARCH_LIST`, `FLASHINFER_CUDA_ARCH_LIST` and
`CUTE_DSL_ARCH` to SM 12.1a, so any JIT kernels target only the Spark. It also
turns on vLLM's Rust frontend (`VLLM_USE_RUST_FRONTEND=1`) and GPU-side
safetensors loading.

## Run

```bash
./run-fast.sh                    # fastest config, foreground, log tee'd to logs/
./run-fast.sh -d                 # detached; follow with: docker logs -f qwen4
./run.sh                         # plain config: MTP 3 tokens (the model's reference spec)
./run.sh -- --max-num-seqs 16    # anything after -- is appended to `vllm serve`
docker rm -f qwen4               # stop a detached server
```

`run.sh` details:

- The container is named `qwen4` (override with `NAME=`) and an existing
  container with that name is replaced. Port 8000 (`PORT=`).
- `~/.cache/huggingface` is mounted for models. `HF_HUB_OFFLINE=1` is set, so
  run `./download.sh` first; `HF_HUB_OFFLINE=0 ./run.sh` lets vLLM download.
- Compile caches (torch.compile, Triton, FlashInfer, CuTe DSL) persist in
  `~/.cache/qwen4-spark` (`QWEN4_CACHE=`), so restarts skip recompilation.
- Only variables you actually set are forwarded into the container, by name
  (`docker run -e VAR`). `HF_TOKEN` is forwarded the same way and is never
  written to a file or the command line.

Every setting below is an environment variable, for example:

```bash
MAX_NUM_SEQS=16 GPU_MEM_UTIL=0.85 ./run-fast.sh -d
MODEL=/root/.cache/huggingface/my-local-ckpt ./run.sh
```

## Configuration reference

Defaults are those of `entrypoint.sh` / `run.sh`; the **run-fast** column shows
what `run-fast.sh` changes.

| Variable | Default | run-fast | Meaning |
|---|---|---|---|
| `MODEL` | `RadixArk/Qwen4-35B-A3B-NVFP4` | | HF repo id or path inside the container |
| `SERVED_NAME` | `spark` | | Model name clients use |
| `MAX_MODEL_LEN` | `auto` | | Context length (`auto` = as much as fits) |
| `GPU_MEM_UTIL` | `0.80` | | Fraction of unified memory vLLM may take |
| `MAX_NUM_SEQS` | `8` | | Max concurrent sequences |
| `MAX_BATCHED_TOKENS` | `8192` | | Prefill chunk size |
| `KV_CACHE_DTYPE` | `nvfp4` | | Target KV cache (`nvfp4`, `fp8`, `bfloat16`) |
| `INDEXER_KV_DTYPE` | `fp8` | | QSA sparse-attention indexer cache |
| `MOE_BACKEND` | `auto` | `marlin` | Routed experts (`auto` = FlashInfer W4A4; `marlin` = W4A16; `b12x`) |
| `VLLM_MARLIN_USE_ATOMIC_ADD` | unset | `1` | Marlin reduction mode (faster at batch 1) |
| `LINEAR_BACKEND` | `auto` | | Linear-layer kernel selection |
| `QUANT_CONFIG` | unset | see below | JSON for `--quantization-config` (online target quant) |
| `TARGET_LM_HEAD_QUANT` | `none` | `nvfp4` | Quantize the target lm_head online (`fp8`, `nvfp4`, `none`) |
| `SPEC_METHOD` | `mtp` | `dflash` | Speculative decoding: built-in MTP head or DFlash2 drafter |
| `NUM_SPEC_TOKENS` | `3` | | MTP draft tokens; `0` disables speculation |
| `DRAFT_LM_HEAD_QUANT` | `nvfp4` | | MTP only: quantized copy of the head for the drafter (forced to `none` when `TARGET_LM_HEAD_QUANT` is set, because the drafter then shares the target's quantized head) |
| `DFLASH_MODEL` | `RadixArk/Qwen4-35B-A3B-Dflash2` | | DFlash2 drafter checkpoint |
| `DFLASH_TOKENS` | `7` | `3` | DFlash draft tokens (see the QSA note in [Troubleshooting](#troubleshooting)) |
| `DFLASH_KV_DTYPE` | `bfloat16` | | Drafter KV cache (FP4 KV breaks the drafter) |
| `DFLASH_EXTRA` | unset | see below | Extra JSON members appended to the DFlash speculative config |
| `SPEC_CONFIG` | unset | | Full `--speculative-config` JSON; overrides all spec settings above |
| `PERF_MODE` | `interactivity` | | vLLM `--performance-mode` |
| `VLLM_EXTRA_ARGS` | unset | | Extra `vllm serve` args (word-split, so no spaces inside values) |
| `HF_TOKEN` | unset | | Forwarded by name if set in your shell |

Fixed flags: `--enable-prefix-caching --enable-chunked-prefill
--async-scheduling --disable-flashinfer-autotune --enable-auto-tool-choice
--tool-call-parser qwen4 --reasoning-parser qwen4 --trust-remote-code`.

To see the exact command a container runs, look for the `+ vllm serve …` line
at the top of its log.

## What `run-fast.sh` does and why

On a Spark, single-stream decode is **memory-bandwidth bound** (273 GB/s
shared by CPU and GPU), so speed comes down to how many bytes each generated
token reads. The RadixArk checkpoint is "mixed": routed experts are NVFP4,
the PLE n-gram table is FP8, but about 4 GB of weights that run on *every*
token are still BF16. `run-fast.sh` removes nearly all of that BF16 traffic
and makes each target forward pass yield more tokens.

1. **Online target quantization** (`QUANT_CONFIG`, vLLM's own `--quantization-config`):
   ```json
   {"targets": {
     "re:.*\\.linear_attn\\.(in_proj_qkvz|out_proj)$":            "nvfp4_weight_only",
     "re:.*\\.mlp\\.shared_expert\\.(gate_up_proj|down_proj)$":   "nvfp4_weight_only",
     "re:.*\\.self_attn\\.(qkv_proj|o_proj)$":                    "fp8_per_channel"}}
   ```
   The 30 Gated-DeltaNet layers' projections and the 40 shared experts become
   W4A16 Marlin kernels; the 10 full-attention layers become FP8 CUTLASS.
   **Biggest single win: 72.5 → 93.9 tok/s.** It also frees ~1.8 GiB.
2. **NVFP4 target lm_head** (`TARGET_LM_HEAD_QUANT=nvfp4`, [patch 3](#3-patch_vllm_target_lm_head_quantpy)).
   The 248k × 2048 head is 1 GB in BF16 and is read on every verify step.
3. **DFlash2 drafter** (`SPEC_METHOD=dflash`, [patch 4](#4-patch_vllm_qwen4_dflash_tapspy)).
   A 5-layer block-diffusion drafter that proposes all draft tokens in one
   forward pass, conditioned on hidden states from five target layers. It is
   more accurate and cheaper than the built-in MTP head.
4. **3 draft tokens with probabilistic drafting + block rejection**
   (`DFLASH_TOKENS=3`, `DFLASH_EXTRA`: `"draft_sample_method":"probabilistic","rejection_sample_method":"block"`).
   Block rejection accepts more of the draft under sampling (temperature > 0),
   which is how chat traffic runs.
5. **Quantized drafter** (`"quantization_config"` inside `DFLASH_EXTRA`, [patch 5](#5-patch_vllm_spec_draft_quant_configpy)):
   the drafter's MLP and `fc` layers (~420 MB BF16) become NVFP4 weight-only.
6. **Marlin experts** (`MOE_BACKEND=marlin`, `VLLM_MARLIN_USE_ATOMIC_ADD=1`):
   W4A16 routed experts beat FlashInfer's W4A4 path at batch 1.

The NVFP4 KV cache ([patch 1](#1-patch_cake_qsa_sm121py)) doesn't change decode
speed much, but roughly doubles KV capacity versus BF16 (~5.8 M tokens of KV at
`GPU_MEM_UTIL=0.80`).

**Accuracy note.** Online quantization of the target (items 1 and 2) changes
its logits slightly, so greedy outputs differ in wording from the BF16-layer
model. In testing, answers stayed coherent and correct, and tool calling and
the reasoning parser worked. Drafter-side changes (3–5) never change *what*
the target accepts, only how many tokens it accepts per step. If you need
outputs as close to the checkpoint as possible, use `./run.sh` (MTP, BF16 layers).

## Patch notes

All patches run during `docker build`, in Dockerfile order. Each one checks
that its anchor text occurs exactly once and stops the build otherwise. The
four vLLM patches leave a marker comment, so they can safely run twice.

### 1. `patch_cake_qsa_sm121.py`

**Package:** FlashInfer `flashinfer/experimental/cake_qsa_nvfp4/`.
**Enables:** `--kv-cache-dtype nvfp4` on SM 12.1.

Qwen4's QSA sparse attention reads an NVFP4 KV cache through FlashInfer's
experimental "Cake" kernels. That package is capability-exact: its table maps
only `(12, 0) → "sm_120a"`, and the bundled SM 12.0 cubins don't load on SM
12.1, so stock vLLM can't use NVFP4 KV on a Spark. SM 12.1 has the same
`mma.sync` ISA as SM 12.0, so the patch:

1. adds `(12, 1): "sm_120a"` to `ARCH_BY_CAPABILITY` in `cake_jit.py`, which
   reuses the SM 12.0 records and tuning tables;
2. rewrites the `sm_120a` gencode in `build.json` to
   `-gencode=arch=compute_121a,code=sm_121a`;
3. deletes the four prebuilt `sm_120a` libraries, recompiles them for
   `sm_121a` with nvcc, and installs the results as the prebuilt (AOT) libraries.

Nothing is JIT-compiled at runtime. The forum post
["Qwen4-35B-A3B on DGX Spark with NVFP4 KV cache, 1M context and MTP — sm121a workaround for vLLM"](https://forums.developer.nvidia.com/t/howto-qwen4-35b-a3b-on-dgx-spark-with-nvfp4-kv-cache-1m-context-and-mtp-sm121a-workaround-for-vllm/391203)
describes the same idea; this does it once at image build.

### 2. `patch_vllm_b12x_unquantized_moe_fallback.py`

**File:** `vllm/model_executor/layers/fused_moe/oracle/unquantized.py`.
**Enables:** `MOE_BACKEND=b12x` together with MTP.

B12X is a quantized-only MoE backend. With `--moe-backend b12x`, the
checkpoint's MTP head (an *unquantized* BF16 MoE) failed with
`moe_backend='b12x' is not supported for unquantized MoE`. vLLM already lets
other quantized-only backends (`humming`, `marlin`, `rdna3…`) fall through to
automatic selection for unquantized layers; this adds `"b12x"` to that list.
One-line change. (B12X turned out no faster than the default here; the patch
just keeps the option from crashing.)

### 3. `patch_vllm_target_lm_head_quant.py`

**File:** `vllm/v1/worker/gpu/model_runner.py`.
**Enables:** `TARGET_LM_HEAD_QUANT` (`fp8` | `nvfp4`), passed to the
container as `QWEN4_TARGET_LM_HEAD_QUANT`.

vLLM can build a quantized copy of the lm_head for MTP/EAGLE drafters
(`draft_lm_head_quantization`, helper `quantized_lm_head_copy`), but has no
switch for the *target's* head. This adds a call after model load (right
after `log_layer_backends(...)`) to `_qwen4_quantize_target_lm_head(model)`,
which:

- does nothing unless the env var is `fp8` or `nvfp4`;
- finds the `ParallelLMHead` on `model.get_language_model()` (or the model
  itself) and replaces it with `quantized_lm_head_copy(head, quant)`. `nvfp4`
  is W4A16 Marlin; `fp8` uses per-row weight and per-token activation scales;
- logs `Target lm_head quantized online to <quant>.`

Speculative drafters that share the target head (MTP, DFlash) pick up the
quantized head automatically, which is why `entrypoint.sh` drops
`DRAFT_LM_HEAD_QUANT` when this is on. NVFP4 measured faster than FP8.

### 4. `patch_vllm_qwen4_dflash_taps.py`

**Files:** `vllm/models/qwen4_exp/nvidia/model.py`,
`vllm/model_executor/models/config.py`.
**Enables:** `SPEC_METHOD=dflash` with `RadixArk/Qwen4-35B-A3B-Dflash2`.

DFlash/EAGLE-3 drafters condition on hidden states taken from several target
layers. The drafter's `dflash_config.target_layer_ids` are `[19, 23, 27, 31, 35]`,
and vLLM asks the target for the *input* of layers id+1 (20, 24, 28, 32, 36).
Stock vLLM can't do this for Qwen4, for two reasons:

- **Qwen4 has no tap interface.** Instead of one residual stream it carries
  `hc_count=4` *hyper-connection* streams, so "the hidden state entering a
  layer" isn't a single tensor. The patch takes, as the tap, the HC-mixed
  `block_input` that the layer's attention actually reads. That choice came
  from measurements in
  [drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark):
  3.26 accepted tokens per round, versus 2.58 for the mean of the four streams.
  It is also what
  [prestonlogan/Qwen4-35B-Single-DGX-Spark](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark) uses.
- **Qwen4's config guard rejects every spec method except `mtp`, `ngram` and `ngram_gpu`.**

Changes in `model.py`:

- `Qwen4ExpDecoderLayer` gains `_return_tap = False`. When it is set, the
  layer keeps `block_input` before attention and returns it as a fourth output.
- The decoder loop collects those taps into `aux_hidden_states`. When any
  exist, the model returns `(hidden_states, aux_hidden_states)`, the contract
  vLLM's EAGLE-3/DFlash runner expects. HC sequence parallelism raises
  `NotImplementedError`; it isn't used on a single GPU.
- Appended helpers, attached to `Qwen4ExpForConditionalGeneration` and
  `Qwen4ExpForCausalLM`: `set_aux_hidden_state_layers` (flags layers by
  `layer_idx`, errors if one is missing, logs
  `Qwen4 DFlash taps (HC-mixed attention input) on layers [...]`), default
  aux layers, and `supports_eagle3 = True`.

Change in `config.py`: adds `"dflash"` to the Qwen4Exp speculative-method
allow-list. Target verification is drafter-agnostic; it already verifies
multi-token blocks through the GDN, PLE and QSA layers for MTP.

With MTP (the default) no layer is flagged, so the model behaves exactly like
stock.

### 5. `patch_vllm_spec_draft_quant_config.py`

**Files:** `vllm/config/speculative.py`,
`vllm/v1/worker/gpu/spec_decode/speculator_config.py`.
**Enables:** `"quantization_config": {...}` inside `--speculative-config`.

`--quantization-config` quantizes chosen layers of the *target* at load time,
but `SpeculativeConfig` has no equivalent, so a BF16 drafter always runs in
BF16. The patch:

- adds a `quantization_config: dict | None` field to `SpeculativeConfig`, and
  adds it to the list of fields excluded from the compile-cache hash, next to
  `quantization`;
- in `DraftModelSpeculatorConfig`, when the field is set, resolves it with
  vLLM's own `resolve_quantization_config()` and builds the draft
  `ModelConfig` with `quantization="online"` (or the spec's `quantization`, if
  given) and that `quantization_config`.

When the field isn't set, behaviour is identical to stock. `run-fast.sh` uses
it to quantize the DFlash2 drafter's `mlp.gate_up_proj`, `mlp.down_proj` and
`fc` to `nvfp4_weight_only`. The startup log then lists those layers under
`MarlinNvFp4LinearKernel`.

## Benchmarks

DGX Spark, single request, `bench/decode.py` (3 prompts × up to 1000 output
tokens, temperature 0.6, thinking off), mean of 2 runs, December 2026. "acc"
is vLLM's mean acceptance length (tokens per target step, including the bonus
token).

**Speculative decoding and lm_head:**

| Config | tok/s |
|---|---|
| No speculation | 34 |
| MTP 3, stock (BF16 draft head) | 43.5 |
| MTP 3 + NVFP4 draft head | 59 |
| MTP 3 + NVFP4 target head | 64.8 |
| DFlash2 k=4 + NVFP4 target head | 72.5–73.7 (acc ~2.6–3.4) |
| DFlash2 k=3 + NVFP4 target head | 72.5 |
| DFlash2 k=5 / k=7 (needs `--block-size 2304`) | 69.6 / 68.6 |

**Optimization sweep (each row adds to the one above unless noted):**

| Step | Config | tok/s |
|---|---|---|
| S0 | DFlash2 k=4 + NVFP4 target head | 72.5 |
| S1 | + online target quant (`QUANT_CONFIG`) | 93.9 |
| S2 | + Marlin MoE + atomic add | 96.7 |
| S3 | S2, k=3 + probabilistic/block | 95.1 |
| S3b | S2, k=4 + probabilistic/block | 92.3 |
| S4 | S2 + NVFP4 drafter | 99.2 |
| **S4b** | **S3 + NVFP4 drafter = `run-fast.sh`** | **104.5** |

`bench/smoke.py`'s 800-word essay (temperature 0.7) went from 57–58 tok/s at S0
to 83–85 tok/s with `run-fast.sh`.

### llama-benchy

[llama-benchy](https://github.com/eugr/llama-benchy) (by eugr) reports results
in llama.cpp `llama-bench` format and is what most DGX Spark forum posts quote.
`bench/benchy.sh` runs it inside the `qwen4-spark` image against the running
server, so nothing is installed on the host:

```bash
./bench/benchy.sh                                   # pp2048/tg128 at depth 0, 4k, 16k, 32k
./bench/benchy.sh --depth 0 --concurrency 1 2 4 8   # concurrency sweep
OUT=mine.md ./bench/benchy.sh                       # also save the table to bench/results/mine.md
```

The first run needs internet once, to `pip install llama-benchy==0.4.0` and
download the prompt text. Both are cached in `~/.cache/qwen4-spark/`. Extra
arguments go straight to llama-benchy, and a repeated flag (e.g. `--depth`)
overrides the default. `BASE_URL`, `MODEL` (HF id, used for the tokenizer)
and `SERVED_NAME` can be overridden.

**Why the wrapper:** Qwen4's tokenizer is custom code (`tokenization_qwen4.py`,
tiktoken-based), and llama-benchy always loads tokenizers with
`trust_remote_code=False`. Run plainly (`uvx llama-benchy …`), it prints
`Falling back to 'gpt2' tokenizer as approximation` and measures every prompt
and depth size in GPT-2 tokens, which are about 19% off on its prompt text.
`bench/benchy_qwen4.py` loads the tokenizer with remote code enabled, prints
`Tokenizer: Qwen4Tokenizer from …`, and exits instead of falling back. Keep
that in mind when comparing against Qwen4 numbers posted elsewhere.

Results, `./run-fast.sh`, llama-benchy 0.4.0, `--latency-mode generation`, 3 runs:

| test | t/s | peak t/s | ttfr (ms) |
|---|---|---|---|
| pp2048 | 6098 ± 48 | | 380 |
| tg128 | 109.6 ± 7.9 | 111.3 | |
| pp2048 @ d4096 | 6350 ± 53 | | 1012 |
| tg128 @ d4096 | 111.9 ± 11.4 | 116.0 | |
| pp2048 @ d16384 | 6080 ± 16 | | 3076 |
| tg128 @ d16384 | 104.0 ± 1.9 | 108.3 | |
| pp2048 @ d32768 | 5967 ± 8 | | 5879 |
| tg128 @ d32768 | 105.4 ± 7.7 | 109.7 | |

| concurrency | tg128 t/s total | t/s per request | pp2048 ttfr (ms) |
|---|---|---|---|
| 1 | 107.5 | 107.5 | 364 |
| 2 | 175.5 | 89.8 | 687 |
| 4 | 241.1 | 65.1 | 1280 |
| 8 | 223.6 (peak 405) | 41.0 | 2185 |

Generation (tg) varies ±5–10 t/s from run to run, because speculative
decoding accepts a different number of tokens depending on the text. An
earlier c8 run measured 290 t/s total.

## Quality

`run-fast.sh` was compared against a **reference** server running the
checkpoint as shipped: `DRAFT_LM_HEAD_QUANT=none ./run.sh`, which keeps the BF16
layers and runs MTP with 3 draft tokens and the original head. Both ran on the
same Spark, on the same day, with the same tools and seeds.

**[tool-eval-bench](https://pypi.org/project/tool-eval-bench/) 3.2.0** (109
agent and tool-calling scenarios; `--seed 42 --temperature 0 --hardmode`):

| | run-fast | reference |
|---|---|---|
| score | 91 / 100 | 92 / 100 |

The two runs differ in a handful of scenarios in both directions (e.g. TC-11 and
TC-14 are partial on run-fast and pass on the reference). For scale, the
published FP8 and NVFP4 recipes elsewhere score 93.

**Quality gate**: `bench/gate_quality.py` from
[prestonlogan/Qwen4-35B-Single-DGX-Spark](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark),
run unmodified (`--repeats 10`):

| test | run-fast | reference |
|---|---|---|
| 60-step chained arithmetic (10 sampled) | 10/10 | 9/10 |
| math (greedy) | 5/5 | 5/5 |
| code (greedy, unit tests) | 3/4 | 4/4 |
| tool calls | 6/6 | 6/6 |
| needle at 4k / 32k / 100k tokens | 3/3 | 3/3 |
| 300-item list (10 sampled) | 8/10 | 7/10 |
| repetition loops | 1/38 | 0/38 |

The gate's strict comparison flags the one greedy code miss and the single loop,
because it allows no noise margin for those. Both are single samples, so they
were re-tested with **repeated sampling** using the same prompts, graders and
loop detector (temperature 1.0, 4 code tasks × 10 seeds with thinking on,
plus 30 list runs):

| test | run-fast | reference |
|---|---|---|
| code, 40 sampled solutions | **37/40** | 34/40 |
| ↳ `rle_codec` (the greedy miss) | 7/10 | 5/10 |
| 300-item list | 22/30 | 22/30 |
| repetition loops | 2/70 | 2/70 |

The reference loops at the same rate, and `rle_codec` is a coin-flip task for
both setups. The model often appends its own self-test, which feeds digits to
an encoder that only accepts letters and crashes. Conclusion: **no measurable
quality loss from `run-fast.sh`**, at 2.4× the reference's decode speed.

Reproduce: start the server, then
`pip install tool-eval-bench==3.2.0 && tool-eval-bench --base-url http://localhost:8000 --model spark --backend vllm --seed 42 --temperature 0 --hardmode`
(inside a container, as `bench/benchy.sh` does), and run the gate from
Preston's repo with `--model spark`.

> **Note on `--needle`:** tool-eval-bench's needle test sizes its haystack to the
> server's `max_model_len` (up to 1M tokens here). While it runs, every other
> request slows to a few tok/s. Give it `--needle-lengths` or a smaller
> `MAX_MODEL_LEN` if you need the server for anything else at the same time.

## Things that did not help

Measured on this setup, so you don't have to:

- **B12X MoE backend** (`MOE_BACKEND=b12x`): same speed as the default FlashInfer experts.
- **N-gram (PLE) table on GPU** instead of CPU offload: no gain.
- **FP8 instead of NVFP4 lm_head:** slower (52 vs 59 tok/s for the MTP draft head).
- **More draft tokens:** MTP 4 is no faster than 3, and DFlash k=5/7 are slower than k=3/4.
- **`local-inference-lab/Qwen4-35B-A3B-NVFP4`** (MXFP8 dense layers): slower than RadixArk here (29.7 vs 34 tok/s without speculation). The FlashInfer MXFP8 linear kernel is slow at batch 1 on SM 12.1.
- **Official `Qwen/Qwen4-35B-A3B-FP8`:** GDN projections and lm_head stay BF16 and the experts are FP8, so it reads more bytes per token.
- **eugr's `vllm-node-b12x` image:** its pinned vLLM fork has no Qwen4 architecture.

## Troubleshooting

- **`QSA ring capacity N must divide the attention block size 2240`** —
  QSA keeps a ring of `round_up(4 + draft_tokens, 4)` slots, which must divide
  the KV block size. k=3 and k=4 work as is; k=5–8 need
  `./run.sh -- --block-size 2304`, and are slower anyway.
- **`draft_lm_head_quantization is not supported with speculative method 'dflash'`** —
  use `TARGET_LM_HEAD_QUANT` instead; the drafter shares the target head.
- **`Qwen4Exp speculative decoding supports only its native MTP…`** —
  the image wasn't built from this repo's Dockerfile (patch 4 missing).
- **Model not found / offline errors** — `run.sh` sets `HF_HUB_OFFLINE=1`.
  Run `./download.sh` (pass repo ids for other models) or set `HF_HUB_OFFLINE=0`.
- **`Permission denied` warnings from `download.sh`** — cache folders created
  earlier by a root container. They're harmless; to remove them, fix ownership
  of `~/.cache/huggingface`.
- **Out of memory at startup** — lower `GPU_MEM_UTIL` (memory is shared with
  the host and the CPU-offloaded n-gram table) or set `MAX_MODEL_LEN`.
- **A patch fails during `docker build`** — the base image changed and an
  anchor no longer matches. Use the pinned digest, or adapt the patch.

## Credits

- The vLLM project, for the Qwen4 image, and RadixArk for the NVFP4 checkpoint and the DFlash2 drafter.
- [prestonlogan/Qwen4-35B-Single-DGX-Spark](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark): the online-quantization targets, Marlin MoE, block-rejection and drafter-quantization ideas. The patches here are an independent implementation.
- [drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark): the measurements that identified the right DFlash2 tap for hyper-connections.
- The NVIDIA developer forum threads on Qwen4 for DGX Spark ([388002](https://forums.developer.nvidia.com/t/qwen4/388002), [391203](https://forums.developer.nvidia.com/t/howto-qwen4-35b-a3b-on-dgx-spark-with-nvfp4-kv-cache-1m-context-and-mtp-sm121a-workaround-for-vllm/391203)).

This repository contains only scripts and patches. The models and the base
image are under their own licenses.
