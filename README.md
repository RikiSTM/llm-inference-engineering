# llm-core-lab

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
│   ├── qwen3-0.6b-8bit/    # D3 8-bit quantized model
│   └── qwen3-0.6b-4bit/    # D3 4-bit quantized model (planned)
├── notes/
│   └── anatomy.md          # D2 architecture comparison report
├── src/
│   ├── inspect_config.py   # D2 decoder config inspector
│   ├── quantize_lab.py     # D3 MLX quantization benchmark (planned)
│   ├── serve_compare.py    # D4 local serving benchmark on M1 (planned)
│   └── llm_client.py       # D5 async client & telemetry (planned)
├── showdown_v1.md          # D6 Banking77 model showdown (planned)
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

### D2 — `Qwen/Qwen3-0.6B` Anatomy
- **Attention:** `num_attention_heads = 16`, `num_key_value_heads = 8` → **GQA** (2 Query heads share each KV head pair).
- **RoPE:** Pending inspection and comparison against `modern-minigpt-pytorch`.
- **RMSNorm:** Pending inspection and comparison against LayerNorm in `modern-minigpt-pytorch`.

### D3 — Quantization Lab (MLX)
- **Setup:** Pure Python `uv` + `mlx-lm` pipeline targeting `Qwen/Qwen3-0.6B` (16-bit baseline vs 8-bit vs 4-bit MLX format).
- **Results:** Benchmark table (disk/memory footprint, `tok/s`, and `Perplexity`) will be logged after conversion and evaluation runs finish.

### D4 — Serving Lab (Mac M1 16 GB)
- **Scope:** Local comparison executed on MacBook Pro M1 16 GB (`Qwen3-0.6B`).
- **Known limitation:** `vLLM`'s primary advantages (`PagedAttention` and continuous batching at high concurrency) are optimized for NVIDIA CUDA GPUs; `vllm-metal` results on Apple Silicon are documented as local-runtime observations rather than production CUDA throughput.

### D5–D6
Results and benchmark tables will be added as each lab milestone is completed.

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

