# Qwen4-35B-A3B on one NVIDIA DGX Spark — vLLM, ~125 tok/s single-stream

A thin Docker layer on top of the vLLM project's official Qwen4 image that runs
[`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
on a single DGX Spark (GB10, SM 12.1), with:

- **DFlash2 speculative decoding** ([`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)) — not supported for Qwen4 by stock vLLM, enabled by a patch here
- **NVFP4 KV cache** on SM 12.1 (stock image only ships the kernels for SM 12.0)
- **Online quantization** of nearly every layer the checkpoint leaves in BF16 (lm_head, GDN projections, shared experts, attention, hyper-connection up and down projections, and the drafter's MLPs and attention)
- **A trimmed-vocabulary drafter head**, so drafting no longer reads the full 248k-token lm_head every step
- **BF16 recurrent state** for the Gated-DeltaNet layers (the checkpoint asks for FP32)
- OpenAI-compatible server with the Qwen4 reasoning and tool-call parsers, served as `spark`

Everything runs inside the container. Nothing is installed on the host.

| Config (single request, decode) | tok/s |
|---|---|
| Stock image, no speculation | 34 |
| Stock image, MTP 3 tokens (reference config) | 43.5 |
| **`./run-fast.sh` (this repo)** | **~122–127** |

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
| `Dockerfile` | `FROM vllm/vllm-openai:qwen4` (pinned digest) + the ten patches + entrypoint |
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
| `SSM_CACHE_DTYPE` | `auto` | `bfloat16` | GDN recurrent state (`--mamba-ssm-cache-dtype`; `auto` = the checkpoint's `float32`) |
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
| `DFLASH_DRAFT_VOCAB` | `0` | `49152` | Rows of the drafter's trimmed NVFP4 head (multiple of 128; `0` = full head). [Patch 6](#6-patch_vllm_dflash_draft_vocab_trimpy) |
| `HC_UP_QUANT` | `0` | `1` | Let `QUANT_CONFIG` quantize the hyper-connection up projections. [Patch 8](#8-patch_vllm_qwen4_hc_up_quantpy) |
| `HC_DOWN_QUANT` | `0` | `1` | Let `QUANT_CONFIG` quantize the hyper-connection down+inject projections. [Patch 10](#10-patch_vllm_qwen4_hc_down_quantpy) |
| `HC_UP_FUSED` | `0` | | Use the fused BF16 HC up+gate+mix kernel on SM 12.x; not with `HC_UP_QUANT`. [Patch 9](#9-patch_vllm_qwen4_hc_up_fused_sm12xpy) |
| `SPEC_CONFIG` | unset | | Full `--speculative-config` JSON; overrides all spec settings above |
| `PERF_MODE` | `interactivity` | | vLLM `--performance-mode` |
| `VLLM_EXTRA_ARGS` | unset | | Extra `vllm serve` args (word-split, so no spaces inside values) |
| `DOCKER_ENV` | unset | | Extra container environment, `"A=1 B=2"` (word-split), e.g. `QWEN4_GB10_PLANS=0` |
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

1. **Online target quantization** (`QUANT_CONFIG`, vLLM's own `--quantization-config`,
   plus `HC_UP_QUANT=1` and `HC_DOWN_QUANT=1`):
   ```json
   {"targets": {
     "re:.*\\.linear_attn\\.(in_proj_qkvz|out_proj)$":            "nvfp4_weight_only",
     "re:.*\\.mlp\\.shared_expert\\.(gate_up_proj|down_proj)$":   "nvfp4_weight_only",
     "re:.*hyper_connection\\.input_mix_weight_up$":              "nvfp4_weight_only",
     "re:.*hyper_connection\\.input_mix_weight_down_block_inject$": "nvfp4_weight_only",
     "re:.*\\.self_attn\\.(qkv_proj|o_proj)$":                    "nvfp4_weight_only"}}
   ```
   The 30 Gated-DeltaNet layers' projections, the 40 shared experts, the 10
   full-attention layers and the 80 hyper-connection up and 80 down+inject
   projections become W4A16 Marlin kernels. **Biggest single win: 72.5 → 93.9
   tok/s** for the GDN/shared-expert part; the hyper-connection and attention
   entries added about 18 tok/s more in the second sweep (see
   [Benchmarks](#benchmarks)). The hyper-connection entries only take effect
   with `HC_UP_QUANT=1` / `HC_DOWN_QUANT=1`
   ([patch 8](#8-patch_vllm_qwen4_hc_up_quantpy), [patch 10](#10-patch_vllm_qwen4_hc_down_quantpy)).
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
   the drafter's MLP, `fc`, attention `qkv_proj`/`o_proj`, grouped-conv
   `kernel_projection`s and candidate-selector `hidden_projection` become
   NVFP4 weight-only.
6. **Trimmed drafter head** (`DFLASH_DRAFT_VOCAB=49152`, [patch 6](#6-patch_vllm_dflash_draft_vocab_trimpy)):
   the drafter picks its candidates from a 49,152-row NVFP4 head instead of
   the full 248,320-row target head, saving ~1 ms per decode step.
7. **Marlin experts** (`MOE_BACKEND=marlin`, `VLLM_MARLIN_USE_ATOMIC_ADD=1`):
   W4A16 routed experts beat FlashInfer's W4A4 path at batch 1.
8. **BF16 recurrent state** (`SSM_CACHE_DTYPE=bfloat16`, vLLM's
   `--mamba-ssm-cache-dtype`): the 30 Gated-DeltaNet layers keep a
   recurrent state that is read and written every step; the checkpoint asks
   for FP32. BF16 halves that traffic. It changes the target's numerics
   slightly, so it was checked with the full quality suite, including
   100k-token needle retrieval (see [Quality](#quality)).

The NVFP4 KV cache ([patch 1](#1-patch_cake_qsa_sm121py)) doesn't change decode
speed much, but roughly doubles KV capacity versus BF16 (~5.8 M tokens of KV at
`GPU_MEM_UTIL=0.80`).

**Accuracy note.** Online quantization of the target (items 1 and 2) changes
its logits slightly, so greedy outputs differ in wording from the BF16-layer
model. In testing, answers stayed coherent and correct, and tool calling and
the reasoning parser worked. Drafter-side changes (3–6) never change *what*
the target accepts, only how many tokens it accepts per step. If you need
outputs as close to the checkpoint as possible, use `./run.sh` (MTP, BF16 layers).

## Patch notes

All patches run during `docker build`, in Dockerfile order. Each one checks
that its anchor text occurs exactly once and stops the build otherwise. The
vLLM patches leave a marker comment, so they can safely run twice.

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
`DRAFT_LM_HEAD_QUANT` when this is on. (With patch 6 active, the DFlash2
drafter uses its own trimmed head instead.) NVFP4 measured faster than FP8.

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
it to quantize the DFlash2 drafter's `mlp.gate_up_proj`, `mlp.down_proj`, `fc`
`self_attn.{qkv_proj,o_proj}`, the grouped-conv `kernel_projection`s and
`candidate_selector.hidden_projection` to `nvfp4_weight_only`. The startup log then lists those layers under
`MarlinNvFp4LinearKernel`.

### 6. `patch_vllm_dflash_draft_vocab_trim.py`

**Files:** `vllm/v1/worker/gpu/model_runner.py`,
`vllm/model_executor/models/qwen3_dflash2.py`.
**Enables:** `DFLASH_DRAFT_VOCAB=N`, passed to the container as
`QWEN4_DFLASH_DRAFT_VOCAB`. Needs patch 3 (it uses the same hook).

**Why.** DFlash2 drafts by taking the top 16 tokens of the shared target
lm_head and letting its candidate selector pick among them. That head has
248,320 rows, so every decode step read it twice: once to verify and once to
draft. A profile showed the drafting read alone at ~1.25 ms per step (~5% of
the step).

**What it does.**

- Right after the target loads, while its head is still BF16, it copies N rows
  into a separate NVFP4 head: the first N − 33 regular token ids (BPE ids are
  roughly ordered by merge frequency, so these are the most common tokens)
  plus the 33 special/added tokens (248044–248076). It logs
  `DFlash draft head: NVFP4, N of 248320 vocab rows.` Only then is the target
  head quantized (patch 3), so neither copy is quantized twice.
- After the drafter loads, it attaches that head and the row → token-id map
  to the drafter. `compute_candidates` then runs the trimmed head and maps
  the chosen ids back to full-vocabulary ids before the candidate selector
  sees them.

Tokens outside the subset are never drafted. The target still verifies every
token, so outputs keep the target's distribution; only acceptance can change.
With `DFLASH_DRAFT_VOCAB` unset or `0`, nothing changes.

**Gain:** 103.6 → 109.1 tok/s at 65,536 rows (98,304 rows gave 105.3). On the
later config, 49,152 rows gave 123.1 against 117.6 for 65,536 in the same
session, and 32,768 rows 119.5, so `run-fast.sh` uses 49,152.

### 7. `patch_vllm_qwen4_gb10_skinny_gemm_plans.py`

**File:** `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`.
**Enables:** tuned low-latency GEMMs for the 35B-A3B's small BF16 layers on
GB10. On by default; `QWEN4_GB10_PLANS=0` turns it off at runtime.

**Why.** vLLM's Qwen4 code sends small BF16 decode GEMMs to a CuTe "skinny
GEMM" when the layer's `(N, K)` shape has a tuned plan for the GPU. The
shipped SM 12.1 table only has hidden-2560 shapes, so on the 35B-A3B (hidden
2048) the router, shared-expert gate, GDN `in_proj_ba`, QSA indexer
projection and PLE `kv_proj` all fell back to cuBLAS.

**What it does.** Adds plans for those shapes at M = 4 (one token plus three
drafts) and M = 1. Each was picked by timing a grid of configs on a Spark
against `F.linear`, keeping only the ones that won. The startup log lists the
layers under `Qwen4ExpLowLatencyLinearMethod`.

**Gain:** none measurable end to end (103.6 tok/s with it, 104.7 without,
inside the ±3 tok/s run-to-run noise). It is kept because a profile confirms
the router and gates now run the CuTe kernel and it costs nothing.

### 8. `patch_vllm_qwen4_hc_up_quant.py`

**File:** `vllm/models/qwen4_exp/nvidia/hyperconnection.py`.
**Enables:** `HC_UP_QUANT=1` (container: `QWEN4_HC_UP_QUANT`).

**Why.** Each decoder layer has two hyper-connection modules whose low-rank
mixing weights are BF16. The 80 up projections (8192 × 256 each) read about
335 MB per decode step. The model builds them with `quant_config=None`, so
`--quantization-config` never reaches them.

**What it does.** With the switch on, the up projections are built with the
model's quant config, so a `QUANT_CONFIG` target such as
`"re:.*hyper_connection\\.input_mix_weight_up$": "nvfp4_weight_only"` applies.
On SM 12.x these projections already run through their own linear layer
(the fused kernels that read the weight directly are SM 9.0/10.x only), so
the quantized kernel is simply used instead. The down projections are
handled separately by patch 10. Off by default; with it off the model is unchanged.

**Gain:** 105.9 → 113.3 tok/s (NVFP4). FP8 per-channel was slower: 107.7
versus 112.0 for NVFP4 in a separate A/B on the same base.

### 9. `patch_vllm_qwen4_hc_up_fused_sm12x.py`

**File:** `vllm/models/qwen4_exp/nvidia/hyperconnection.py`.
**Enables:** `HC_UP_FUSED=1` (container: `QWEN4_HC_UP_FUSED`). Optional; not
used by `run-fast.sh`.

**Why.** vLLM has a fused CuTe kernel for the hyper-connection up step
(GEMM, sigmoid gate and mix over the 4 streams in one kernel). It only needs
SM 8.0 features, but vLLM only enables it on SM 9.0 and 10.x, so on a Spark
the step runs as a cuBLAS GEMM plus a separate gate/mix kernel, 80 times per
step.

**What it does.** Allows SM 12.x to use the fused kernel for decode-sized
batches (M ≤ 16), as SM 9.0 does, including its warmup. It needs the BF16
weight, so it can't be combined with `HC_UP_QUANT`.

**Gain:** works, but quantizing the weights (patch 8) is faster: 109.9 tok/s
with the fused kernel versus 113.3 with NVFP4 up projections, on the same
base. (The fused run also moved the indexer projection and PLE `kv_proj` to
FP8, which showed no effect on their own.) Kept as an option for setups that want to keep these weights in BF16.

### 10. `patch_vllm_qwen4_hc_down_quant.py`

**File:** `vllm/models/qwen4_exp/nvidia/hyperconnection.py`.
**Enables:** `HC_DOWN_QUANT=1` (container: `QWEN4_HC_DOWN_QUANT`).

**Why.** After patch 8, the largest BF16 read left per decode step was the
hyper-connection *down* side: each of the 80 HC modules has a merged
down+inject projection (256 low-rank + 4 injection rows, × 8192), about
357 MB per step in total. Like the up projection it is built with
`quant_config=None`, and it runs through a fused BF16 down+SiLU CuTe kernel.

**What it does.** With the switch on:

- the merged `input_mix_weight_down_block_inject` projection is built with
  the model's quant config, so a `QUANT_CONFIG` target such as
  `"re:.*hyper_connection\\.input_mix_weight_down_block_inject$": "nvfp4_weight_only"`
  applies;
- its output rows are padded to a multiple of 64 instead of 16 (260 → 320),
  because Marlin needs that. The pad rows are zero and their outputs are
  dropped, as before;
- the fused BF16 kernel is skipped. The projection runs on its own quantized
  kernel, followed by the existing SiLU kernel.

Even with the padding, NVFP4 reads about a third of the BF16 bytes. The final
mixer's small down projection (not a merged one) stays BF16. Off by default;
with it off the model is unchanged.

**Gain:** 113.3 → 122.6 tok/s (NVFP4, mean of 3 runs each in the same
session). FP8 per-channel gave 115.2.

## Benchmarks

DGX Spark, single request, `bench/decode.py` (3 prompts × up to 1000 output
tokens, temperature 0.6, thinking off), December 2026. First sweep: mean of
2 runs; second sweep: mean of 2–3 runs. "acc"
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
| **S4b** | **S3 + NVFP4 drafter = previous `run-fast.sh`** | **104.5** |

**Second sweep** (each row adds to the one above; run-to-run noise is about
±3 tok/s, so these used 3 runs where it mattered):

| Step | Config | tok/s |
|---|---|---|
| T0 | S4b, re-measured | 104.7 |
| T1 | + GB10 skinny-GEMM plans ([patch 7](#7-patch_vllm_qwen4_gb10_skinny_gemm_planspy)) | 103.6 |
| T2 | + 65,536-row drafter head ([patch 6](#6-patch_vllm_dflash_draft_vocab_trimpy)) | 109.1 |
| T3 | + NVFP4 drafter attention | 105.9–110.0 |
| T4 | + NVFP4 hyper-connection up projections ([patch 8](#8-patch_vllm_qwen4_hc_up_quantpy)) | 113.3 |
| T5 | + NVFP4 target attention (was FP8) | 117.6 |
| T6 | + NVFP4 hyper-connection down+inject projections ([patch 10](#10-patch_vllm_qwen4_hc_down_quantpy)) | 122.6 |

T3 measured 110.0 in one session and 105.9 in another; it is kept because
T4 and T5 were measured on top of it. T6 was measured against a T5 control
in the same session (113.3 → 122.6; that session ran a little slower
overall). Re-checked after making T6 the default: 121.4 and 121.5 tok/s.

**Third sweep** (each row against the U0 control in the same session, 3 runs
each):

| Step | Config | tok/s |
|---|---|---|
| U0 | T6 (control) | 117.6 |
| U1 | U0, 4 draft tokens | 118.4 (noise; not kept) |
| U2 | U0, 32,768-row drafter head | 119.5 (not kept) |
| U3 | U0, 49,152-row drafter head | 123.1 |
| U4 | U0, BF16 GDN recurrent state | 123.0 |
| U5 | U0, NVFP4 drafter conv/selector projections | 123.3 |
| U6 | U3 + U5 | 121.3 |
| **U7** | **U6 + U4 = `run-fast.sh`** | **127.3** |

Re-checked after making U7 the default, in a later session: 121.8 and 121.8
tok/s. Whole sessions shift by a few tok/s (thermals, page cache), which is
why every step above is compared against a control from the same session.

`bench/smoke.py`'s 800-word essay (temperature 0.7) went from 57–58 tok/s at S0
to 83–85 tok/s at S4b.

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

Results, `./run-fast.sh` (U7), llama-benchy 0.4.0, `--latency-mode generation`, 3 runs:

| test | t/s | peak t/s | ttfr (ms) |
|---|---|---|---|
| pp2048 | 5548 ± 557 | | 412 |
| tg128 | 130.6 ± 11.6 | 131.6 | |
| pp2048 @ d4096 | 6205 ± 39 | | 1029 |
| tg128 @ d4096 | 122.8 ± 2.0 | 124.3 | |
| pp2048 @ d16384 | 5950 ± 5 | | 3137 |
| tg128 @ d16384 | 139.9 ± 13.7 | 140.7 | |
| pp2048 @ d32768 | 5915 ± 8 | | 5926 |
| tg128 @ d32768 | 137.2 ± 9.2 | 138.3 | |

| concurrency | tg128 t/s total | t/s per request | pp2048 ttfr (ms) |
|---|---|---|---|
| 1 | 130.4 | 130.4 | 383 |
| 2 | 175.0 | 95.1 | 689 |
| 4 | 291.6 | 77.9 | 1331 |
| 8 | 281.4 (peak 460) | 50.3 | 2447 |

The previous `run-fast.sh` (S4b) measured tg128 104–112 t/s at the same depths
and 107.5 / 175.5 / 241.1 / 223.6 t/s total at concurrency 1 / 2 / 4 / 8.
Prefill is unchanged within noise. llama-benchy's tg128 barely moved between
T5 and T6 (about 128 t/s for both); `bench/decode.py` shows the difference
better because its outputs run to 1000 tokens. tg128 also reads higher than
`bench/decode.py` overall, because its prompts are short.

Generation (tg) varies ±5–10 t/s from run to run, because speculative
decoding accepts a different number of tokens depending on the text. An
earlier c8 run measured 290 t/s total.

## Quality

`run-fast.sh` was compared against a **reference** server running the
checkpoint as shipped: `DRAFT_LM_HEAD_QUANT=none ./run.sh`, which keeps the BF16
layers and runs MTP with 3 draft tokens and the original head. Both ran on the
same Spark, on the same day, with the same tools and seeds.

Columns: **U7** is the current `run-fast.sh`; **T6** and **T5** are earlier
second-sweep configs, checked with the repeated-sampling test only; **S4b** is
the first-sweep `run-fast.sh` (104.5 tok/s). Every config that changes the
target's numerics (U7's BF16 recurrent state, T5/T6's NVFP4 layers) was
checked before becoming the default.

**[tool-eval-bench](https://pypi.org/project/tool-eval-bench/) 3.2.0** (109
agent and tool-calling scenarios; `--seed 42 --temperature 0 --hardmode`):

| | run-fast (U7) | run-fast (S4b) | reference |
|---|---|---|---|
| score | 91 / 100 | 91 / 100 | 92 / 100 |

The two runs differ in a handful of scenarios in both directions (e.g. TC-11 and
TC-14 are partial on run-fast and pass on the reference). For scale, the
published FP8 and NVFP4 recipes elsewhere score 93.

**Quality gate**: `bench/gate_quality.py` from
[prestonlogan/Qwen4-35B-Single-DGX-Spark](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark),
run unmodified (`--repeats 10`):

| test | run-fast (U7) | run-fast (S4b) | reference |
|---|---|---|---|
| 60-step chained arithmetic (10 sampled) | 10/10 | 10/10 | 9/10 |
| math (greedy) | 5/5 | 5/5 | 5/5 |
| code (greedy, unit tests) | 4/4 | 3/4 | 4/4 |
| tool calls | 6/6 | 6/6 | 6/6 |
| needle at 4k / 32k / 100k tokens | 3/3 | 3/3 | 3/3 |
| 300-item list (10 sampled) | 9/10 | 8/10 | 7/10 |
| repetition loops | 0/38 | 1/38 | 0/38 |

U7 passes every gate check. The needle tests matter most for its BF16
recurrent state, since rounding error in a recurrent state can build up over
long inputs: retrieval still works at 100k tokens.

For S4b, the gate's strict comparison flagged the one greedy code miss and the
single loop, because it allows no noise margin for those. Both are single
samples, so they were re-tested with **repeated sampling** using the same prompts, graders and
loop detector (temperature 1.0, 4 code tasks × 10 seeds with thinking on,
plus 30 or 60 list runs):

| test | run-fast (U7, current) | run-fast (T6) | run-fast (T5) | run-fast (S4b) | reference |
|---|---|---|---|---|---|
| code, 40 sampled solutions | 37/40 | 38/40 | 38/40 | 37/40 | 34/40 |
| ↳ `rle_codec` (the greedy miss) | 8/10 | 9/10 | 8/10 | 7/10 | 5/10 |
| 300-item list | 43/60 (mean score 0.471) | 19/30 (0.455); re-run: 49/60 (0.535) | 20/30 (0.504) | 22/30 (0.412) | 22/30 (0.476) |
| repetition loops | 2/100 | 0/130 | 0/70 | 2/70 | 2/70 |

The reference loops at the same rate, and `rle_codec` is a coin-flip task for
both setups. The model often appends its own self-test, which feeds digits to
an encoder that only accepts letters and crashes. U7's list pass rate (72%)
and loop rate match the reference's (73%, 2 loops); T6 scored higher on its
re-run, but the gap between U7 and T6 (43/60 vs 49/60) is within sampling
noise for 60 runs, and U7 passed the gate's list test 9/10. Conclusion: **no
measurable quality loss from `run-fast.sh`**, at about 2.8–2.9× the
reference's decode speed.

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
- **Other drafter head sizes:** 98,304 rows was slower than 65,536 (105.3 vs 109.1 tok/s); on the current config 32,768 rows (119.5) lost to 49,152 (123.1).
- **4 DFlash draft tokens on the current config:** 118.4 vs 117.6 tok/s for 3, within noise.
- **FP8 instead of NVFP4 hyper-connection projections:** up 107.7 vs 112.0 tok/s; down+inject 115.2 vs 122.6.
- **The fused BF16 HC up kernel** (`HC_UP_FUSED=1`, patch 9): slower than NVFP4 up projections (109.9 vs 113.3).
- **FP8 QSA indexer projection (fused into qkv) and FP8 PLE `kv_proj`:** no gain on top of `run-fast.sh` (115.3 vs 117.6, within noise).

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
