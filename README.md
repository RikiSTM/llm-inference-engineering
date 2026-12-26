# llm-inference-engineering

Hands-on engineering lab bridging from-scratch Transformer fundamentals (`modern-minigpt-pytorch`) to modern local LLM architecture inspection, quantization, serving, and async API telemetry.

## Lab Roadmap (Patched v3)

| Day | Topic & Technical Scope | Artifact | Status |
| :--- | :--- | :--- | :--- |
| **D2** | **Decoder Anatomy Automation:** Script fetching `config.json` from `Qwen/Qwen3-0.6B` to map GQA/MQA, RoPE, and RMSNorm against `modern-minigpt-pytorch` (Phase 3) into a Markdown report. | `src/inspect_config.py` → `notes/anatomy.md` | In progress |
| **D3** | **Quantization Lab (Pure Python / MLX):** Benchmark `Qwen/Qwen3-0.6B` via `mlx-lm` managed by `uv` (no external C++ binaries) across 16-bit (baseline), 8-bit, and 4-bit (MLX format) for unified memory, throughput (`tok/s`), and quality drop (`Perplexity`). | `src/quantize_lab.py` + report | In progress |
| **D4** | **Serving Lab (Local Runtime Comparison on M1):** Compare local runtimes on MacBook Pro M1 16 GB (e.g., `Ollama` / `mlx-lm` server vs `vllm-metal`), documenting API patterns, latency, memory usage | `src/serve_compare.py` + report | Planned |
| **D5** | **API Plumbing & Modern Telemetry:** Async client (`httpx` + `asyncio`) with `logprobs` extraction, structured output (`Pydantic`), retry + rate-limit handling, **TTFT** logging, and thinking vs output token separation. | `src/llm_client.py` | Planned |
| **D6** | **Showdown v1:** Zero-shot Banking77 classification via the async client, comparing TF-IDF (classical ML) vs fine-tuned DistilBERT (Phase 2) vs zero-shot LLM (Phase 4). | `showdown_v1.md` | Planned |

## Project Structure

```text
llm-core-lab/
├── models/                 # Local MLX quantized weights (gitignored)
│   ├── qwen3-0.6b-8bit/    # Need to download by terminal
│   └── qwen3-0.6b-4bit/    # Need to download by terminal
├── notes/
│   └── anatomy.md          
├── src/
│   ├── inspect_config.py   # D2 decoder config inspector
│   ├── quantize_lab.py     # D3 MLX quantization benchmark 
│   ├── serve_compare.py    # D4 local serving benchmark on M1 
│   ├── bench_concurrery.py # D4 local serving benchmark on M1 
│   └── llm_client.py       # D5 async client & telemetry 
├── showdown_v1.md          # D6 Banking77 model showdown 
├── .gitignore              # Excludes .venv/ and local model weights
├── pyproject.toml          # Project metadata and dependencies
├── uv.lock                 # Locked dependency graph
└── README.md
```

## Hardware & Environment

- **Package & environment manager:** `uv` (pure Python workflow inside local `.venv/`)
- **Primary environment:** MacBook Pro M1 (16 GB unified memory, Metal / MPS / MLX)
- **Optional future offload (outside D3–D4 primary scope):** Desktop PC with NVIDIA GeForce RTX 3060 (12 GB VRAM) — reserved for optional CUDA high-concurrency testing
- **Baseline references:**
  - `modern-minigpt-pytorch` — Character-level GPT built from scratch (Phase 3 comparison baseline)
  - `banking77-intent-router` — TF-IDF and fine-tuned DistilBERT baselines (Phase 2 / D6 showdown)

## Quick Start

```bash
# Install dependencies (including mlx-lm) into the local .venv
uv sync

# Run D2 config inspector as a standalone script
uv run src/inspect_config.py

# Once modules start importing each other, run via module mode
uv run python -m src.inspect_config

# D3: Convert Qwen/Qwen3-0.6B to local MLX 8-bit and 4-bit formats
uv run mlx_lm.convert --hf-path Qwen/Qwen3-0.6B --mlx-path models/qwen3-0.6b-8bit -q --q-bits 8
uv run mlx_lm.convert --hf-path Qwen/Qwen3-0.6B --mlx-path models/qwen3-0.6b-4bit -q --q-bits 4
```

> **Notes:**
> - **D2** fetches only the lightweight `config.json` metadata file from Hugging Face (`Qwen/Qwen3-0.6B`) and does not download model weights.
> - **D3** downloads `Qwen/Qwen3-0.6B` once into `~/.cache/huggingface/hub/` and saves converted MLX weights locally under `models/` (ensure `models/` is listed in `.gitignore`). If your installed `mlx-lm` version rejects `mlx_lm.convert`, run `uv run mlx_lm convert ...` instead.

## Findings Log

# MLX Group-Wise Quantization Notes (`Qwen/Qwen3-0.6B`)

## Key Concepts
- **Quantization block (`group_size=64`)**: Groups 64 consecutive weights inside a weight tensor to share 1 `scale` and 1 `bias` (prevents outliers from distorting the rest of the tensor).
- **Dequantization formula (on-the-fly)**: `w ≈ (q * scale) + bias`
- **Overhead math**: `(16-bit scale + 16-bit bias) / 64 weights = +0.5 bit/weight`
- **Unquantized layers**: Normalization layers (`norm` / `RMSNorm`) keep 16-bit precision without `.scales` or `.biases`.

## Experiment Results (Local Disk & Bits/Weight)
| Variant | Config | Reported Bits/Weight | Folder Size | Notes |
| :--- | :--- | ---: | ---: | :--- |
| `qwen3-0.6b-8bit` | `bits=8, group_size=64` | `8.501` | `615M` | `+0.500` metadata + `~0.001` 16-bit norms |
| `qwen3-0.6b-4bit` | `bits=4, group_size=64` | `4.501` | `331M` | ~46.2% smaller than 8-bit |

# D4 Serving Lab — Qwen3-0.6B on `mlx_lm.server` (MacBook Pro M1 16GB)

Runner: `src/serve_compare.py` (port `8080`, `/v1/chat/completions`, warm start)

| Scenario | TTFT | Total Throughput | Peak RAM | Test Notes |
|---|---:|---:|---:|---|
| `1U Baseline` | 0.069s | 102 tok/s | - | Single-user reference |
| `4P Concurrency` | - | - | - | Measure continuous batching effect |
| `Repeated Prefix (Cache OFF)` | - | - | - | Full prompt recomputation |
| `Repeated Prefix (Cache ON)` | - | - | - | Measure TTFT drop from RAM cache |



## Concurrency & Caching Benchmark (`mlx_lm.server`)

Measured via `src/bench_concurrency.py` on a MacBook Pro M1 (16 GB). All requests returned HTTP `200`. Latency values are per-request averages (with min–max across concurrent requests).

### 1. Concurrency Baseline (Short Prompt)

| Concurrency | Prompt Layout | Avg Latency | Range | Note |
| --- | --- | --- | --- | --- |
| 1 | `ID + Short prompt` | 1.19s | 1.19s | Single-request baseline |
| 4 | `ID + Short prompt` | 1.75s | 1.74–1.78s | 1.47x latency for 4x load (concurrent batching active) |
| 4 | `Short prompt + ID` | 1.58s | 1.58–1.60s | Small drop vs. `ID + Short prompt` |

### 2. Long `SHARED_PREFIX` (`* 100`, `CONCURRENCY = 4`)

| Prompt Layout | Request IDs | Run Type | Avg Latency | Range | Observed Behavior |
| --- | --- | --- | --- | --- | --- |
| `Prefix + ID` | `#0–#3` | Cold | 5.15s | 5.15–5.16s | Cache miss |
| `Prefix + ID` | `#0–#3` | Repeat | 2.38s | 2.38–2.39s | Hit (2.16x faster, identical prompts repeated) |
| `ID + Prefix` | `#0–#3` | Cold | 5.64s | 5.63–5.65s | Cache miss |
| `ID + Prefix` | `#0–#3` | Repeat (4 runs) | 2.27–2.33s | 2.27–2.34s (+ one 3.16s spike) | Hit (identical prompts repeated; 1 outlier run) |
| `ID + Prefix` | `#4–#7` | Fresh IDs | 5.37s | 5.36–5.38s | Cache miss |
| `Prefix + ID` | `#8–#11` | Fresh IDs | 4.92s | 4.91–4.92s | Cache miss (possible eviction after `#4–#7`) |
| `Prefix + ID` | `#12–#15` | Fresh IDs | 5.15s | 5.14–5.16s | Cache miss (matches initial cold latency) |
| `Prefix + ID` | `#12–#15` | Repeat | 3.18s | 3.17–3.19s | Hit, `cached_tokens`: 812 / 813 |

### Key Findings

- **Batching works at `CONCURRENCY = 4`:** Scaling from 1 to 4 concurrent short requests increased latency by only **1.47x** (1.19s to 1.75s) rather than ~4x, and all 4 requests completed together.
- **Exact prompt repeat hits cache:** Repeating the exact `#0–#3` prompts cut latency by more than 2x for both layouts (`Prefix + ID`: 5.15s to 2.38s; `ID + Prefix`: 5.64s to 2.27–2.33s steady).
- **Cross-ID shared prefix reuse is NOT yet proven under `CONCURRENCY = 4`:** Brand-new IDs with the shared prefix in front (`#8–#11` at 4.92s and `#12–#15` at 5.15s) stayed near cold-start latency instead of dropping to ~2.3s.
- **Next check (pending):** Run `CONCURRENCY = 1` sequentially with two fresh IDs (`#16`, then `#17`) using `Prefix + ID` to isolate whether this comes from concurrency batching or server caching behavior.
- **MLX Version :** Version: 0.33.0

## Prompt Caching Benchmark (`mlx_lm.server`)

Tested with `CONCURRENCY = 4`, `prompt_tokens = 813`, `completion_tokens = 100`.

### Environment
- Hardware: MacBook Pro M1, 16 GB RAM
- Model: Qwen3-0.6B
- Server: `mlx_lm.server` (`mlx` and `mlx-lm` versions: run `uv pip show mlx mlx-lm`)

### Results
| Batch | Run Type | Mean Latency | Range | `cached_tokens` | Notes |
| --- | --- | --- | --- | --- | --- |
| `#12–#15` | Repeat | 3.18s | 3.17–3.19s | 812 / 813 | Exact-match hit |
| `#16–#19` | Cold (new IDs) | 5.84s | 5.84–5.86s | 6 / 813 | Prefix miss after token 6 |
| `#16–#19` | Warm (repeat) | 2.36s | 2.36–2.37s | 812 / 813 | Exact-match hit, 2.48x speedup |
| `#20–#23` | Cold (seed, prefix first) | 6.39s | 6.39–6.40s | 3 / 814 | First run after moving ID to the end |
| `#24–#27` | Shared prefix (new IDs) | 2.42s | 2.42–2.43s | 808 / 814 | 99.3% hit, 2.64x speedup vs `#20–#23` |

### Key Findings
- **Exact-match vs shared prefix:** Repeating the same ID hits `812 / 813` cached tokens (`2.36s`), while new IDs with `SHARED_PREFIX` first hit `808 / 814` (`2.42s`, `2.64x` faster than the `6.39s` cold seed).
- **Root cause fixed:** Moving `Request #{request_id}` from the start to the end of the prompt resolved the 6-token miss (`#16–#19` cold); only the trailing 6 tokens (varying ID and closing template tokens) are reprocessed on new requests.
- **Note:** Prompt length shifted from `813` to `814` tokens after reordering; all `cached_tokens` values come from `mlx_lm.server`'s OpenAI-style `usage` payload.


- **Streaming TTFT Concurrency (`src/bench_concurrency.py`)** — 4 concurrent requests via `httpx` async SSE streaming (`mlx_lm.server`):
  - Status: 4/4 `200 OK`
  - TTFT: `0.385s–0.394s` — first SSE JSON chunk received
  - Latency: `2.491s–2.501s` — decode phase ~`2.106s`
  - Note: `usage` metrics disabled in this baseline streaming pass
