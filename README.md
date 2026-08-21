# ATLAS — Local LLM Inference Engine

**ATLAS** is a CPU-first local LLM inference framework built to understand and implement the internal inference pipeline of a modern decoder-only Large Language Model from scratch in PyTorch.

It implements a complete **Qwen3-4B-compatible Transformer architecture** and loads the official pretrained Qwen3-4B weights for local, transparent, and inspectable inference without relying on black-box inference engines.

---

## Motivation

Modern LLM development often treats transformer models as opaque APIs or monolithic abstractions. ATLAS was built with a clear educational and engineering objective:

1. **Demystify LLM Inference Internals**: Implement every mathematical layer directly in PyTorch—from BPE tokenization and Rotary Position Embeddings (RoPE) to Grouped Query Attention (GQA), SwiGLU feed-forward networks, KV-cache tensor memory management, and stochastic sampling.
2. **Bridge Architecture to Real Weights**: Connect a custom-built neural network to real-world pretrained weights (Qwen3-4B, ~4.02 billion parameters) via safetensors parameter mapping and shape validation.
3. **Optimize for Commodity Hardware**: Deliver practical CPU-first execution targeting standard laptops and workstations with ~16 GB of RAM, without requiring CUDA or cloud accelerators.

---

## Features

- **Qwen3-4B-Compatible Architecture**: Pure PyTorch implementation of the 36-layer decoder-only transformer.
- **Tokenization**: `AtlasTokenizer` integrating the official Qwen3 BPE vocabulary (151,936 tokens) with ChatML templating.
- **Token Embeddings & Tied LM Head**: Shared embedding weight matrix (`tie_word_embeddings = True`) across input embeddings and output projection.
- **RMSNorm with Float32 Precision**: Root Mean Square layer normalization with numerical stability guarantees.
- **Rotary Position Embeddings (RoPE)**: Relative position encoding applied to query and key projections with base $\theta = 1,000,000$.
- **Per-Head Q/K Normalization**: RMSNorm applied individually to query and key heads prior to attention score computation.
- **Grouped Query Attention (GQA)**: 32 Query heads mapped to 8 Key/Value heads ($4:1$ ratio), reducing memory bandwidth and KV-cache footprint by 75%.
- **SwiGLU Feed-Forward Network**: SiLU-gated MLP with gate, up, and down projection matrices.
- **Pretrained Weight Loader**: Direct safetensors shard ingestion, parameter name mapping, and strict shape validation.
- **Key-Value (KV) Cache**: Dedicated multi-layer tensor memory store enabling incremental autoregressive decoding.
- **Generation & Sampling Engine**: Autoregressive decoding loop supporting Greedy decoding, Temperature scaling, Top-K, and Top-P (nucleus) sampling.
- **Redis-Backed Semantic Cache**: Application-level semantic caching using `all-MiniLM-L6-v2` sentence embeddings and cosine similarity to bypass model forward passes for repeated/paraphrased queries.
- **Interactive Streamlit UI**: Full-featured chat interface (`apps/streamlit_app.py`) with live generation telemetry, parameter controls, memory monitoring, and semantic cache inspection.
- **Automated Test Suite**: Comprehensive unit tests covering tensor contracts, architectural invariants, and inference workflows.

---

## Architecture Diagram

The diagram below illustrates the end-to-end flow of ATLAS, highlighting the structural separation between the **Semantic Cache** (application level) and the **KV Cache** (inference level):

```mermaid
flowchart TD
    User(["User Prompt / Message"]) --> App["Streamlit Interface / Application"]
    
    subgraph Application_Level ["Application Level: Semantic Caching"]
        App --> SemCheck{"Semantic Cache Enabled?"}
        SemCheck -->|Yes| SemEmbed["Generate Sentence Embedding via MiniLM"]
        SemEmbed --> RedisLookup["Redis Cosine Similarity Lookup"]
        RedisLookup --> SimCheck{"Similarity >= 0.90?"}
        SimCheck -->|Cache HIT| RetCached["Return Cached Response Immediately"]
        RetCached --> App
    end
    
    SimCheck -->|Cache MISS| Tokenize
    SemCheck -->|No| Tokenize
    
    subgraph Model_Level ["Model Level: Atlas Transformer Inference"]
        Tokenize["AtlasTokenizer: Text -> Token IDs"]
        Tokenize --> Embed["TokenEmbedding Lookup: [B, S] -> [B, S, H]"]
        Embed --> Blocks["36 x Transformer Decoder Blocks"]
        
        subgraph Decoder_Block ["Each Decoder Block (x36)"]
            AttnNorm["Input RMSNorm"] --> QKVProj["Q, K, V Projections"]
            QKVProj --> QKNorm["Per-Head Q/K RMSNorm"]
            QKNorm --> RoPE["Apply RoPE Rotation"]
            RoPE --> KVCacheStore[("KV Cache: Store / Append K, V")]
            KVCacheStore --> GQA["Grouped Query Attention: 32 Q Heads, 8 KV Heads"]
            GQA --> OutProj["Attention Output Projection"]
            OutProj --> Res1["Add Residual Connection 1"]
            Res1 --> MLPNorm["Post-Attention RMSNorm"]
            MLPNorm --> SwiGLU["SwiGLU MLP: Gate, Up, Down Projections"]
            SwiGLU --> Res2["Add Residual Connection 2"]
        end
        
        Blocks --> FinalNorm["Final RMSNorm Layer"]
        FinalNorm --> LMHead["Tied LM Head: Linear Projection"]
        LMHead --> Logits["Logits Tensor: [B, S, Vocab_Size]"]
        Logits --> Sampler["Sampler: Temperature / Top-K / Top-P / Greedy"]
        Sampler --> NextToken["Sampled Next Token ID"]
        NextToken --> AutoReg{"EOS or Max Tokens?"}
        AutoReg -->|No: Decode Step| Blocks
        AutoReg -->|Yes: Complete| Detokenize["Detokenize IDs -> Text Response"]
    end
    
    Detokenize --> StoreCache["Store Query + Response in Redis with TTL"]
    StoreCache --> App
    App --> Output(["Render Response to User"])
```

---

## Architectural Specifications: Qwen3-4B Reference

ATLAS strictly conforms to the official Qwen3-4B architectural configuration:

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| **Vocabulary Size ($V$)** | `151,936` | Extended multilingual BPE vocabulary |
| **Hidden Dimension ($H$)** | `2,560` | Model activation dimension |
| **Decoder Layers ($L$)** | `36` | Stacked decoder blocks |
| **Query Heads ($NH$)** | `32` | Attention query heads |
| **Key/Value Heads ($KH$)** | `8` | Grouped KV heads (4 query heads per KV head) |
| **Head Dimension ($HD$)** | `128` | Explicit per-head dimension ($32 \times 128 = 4096$) |
| **Intermediate Size ($H_{ff}$)** | `9,728` | SwiGLU hidden projection dimension |
| **Embedding Weight Tying** | `True` | `lm_head.weight` is tied to `embedding.weight` |
| **Working Precision** | `torch.bfloat16` | Native model parameter and activation dtype |
| **RoPE Base Frequency ($\theta$)** | `1,000,000.0` | High-frequency base for extended context |
| **RMSNorm Epsilon** | `1e-6` | Normalization variance stabilizer |

---

## Subsystem Details

### 1. Checkpoint Ingestion & Parameter Mapping
Pretrained weights are distributed in `.safetensors` format across multiple shards. ATLAS translates the external parameter naming convention into its own modular hierarchy:

```
Checkpoint (safetensors)
         │
         ▼
Parameter Name Translation (e.g. model.layers.0.self_attn.q_proj -> layers.0.attn.q_proj)
         │
         ▼
Shape & Rank Validation (via TensorSpec)
         │
         ▼
Direct Copy into Atlas nn.Parameter Tensors
         │
         ▼
Ready for Local Inference
```

### 2. Key-Value (KV) Cache Mechanism
During autoregressive generation, evaluating the entire prompt repeatedly leads to redundant computation. ATLAS implements **incremental KV-cache-based decoding**:
- **Prefill Phase**: The full prompt sequence ($S$ tokens) is processed simultaneously. Key and Value tensors are computed and stored across all 36 layers with shape `[B, 8, S, 128]`.
- **Decode Phase**: Only the newly generated token ($S=1$) is passed into the model per step. It attends to all previously cached Key/Value vectors and appends its own state to the cache.
- **Memory Scaling**: The KV cache grows linearly with sequence length ($[B, 8, \text{seq\_len}, 128]$ per layer). For a sequence length of 30 tokens, the total KV cache footprint across all 36 layers is approximately **4.32 MB**.

### 3. Redis-Backed Semantic Cache
The semantic cache operates at the application level to avoid running model inference when semantically identical prompts are submitted:
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense representations, ~80 MB RAM).
- **Matching Metric**: Cosine similarity against stored query vectors in Redis (`atlas:semantic_cache:*`).
- **Threshold**: Configurable (default `0.90`).
- **TTL**: Configurable expiration (default `3600` seconds / 1 hour).
- **Resilience**: If Redis is not running, the cache degrades gracefully into a pass-through (cache MISS) without disrupting model inference.

---

## Hardware & Baseline Performance

All measurements below were recorded on a standard **16 GB RAM** personal computer running on **CPU** (no GPU or hardware accelerator):

| Metric | Measured Baseline |
| :--- | :--- |
| **Target Hardware** | CPU (x86_64 / ARM64), 16 GB System RAM |
| **Parameter Count** | ~4.02 Billion (`bfloat16`) |
| **Model Weight Allocation** | ~8.04 GB raw parameter tensors |
| **Process RAM Footprint** | ~8.89 GB total resident memory |
| **Cold Model Load Time** | ~17.48 seconds (safetensors disk-to-RAM loading) |
| **Prefill Throughput** | ~5.45 – 7.58 tokens/sec (prompt-length dependent) |
| **Generation Decode Speed** | ~1.65 tokens/sec (memory-bandwidth bound) |
| **KV Cache Size (30 tokens)** | ~4.32 MB across all 36 layers |

> *Note: Inference performance is primarily bounded by CPU memory bandwidth and will vary based on hardware specifications, prompt length, and operating system scheduling.*

---

## Project Structure

```
LLM Model/
├── atlas/                         # Core ATLAS Python package
│   ├── core/                      # Foundational primitives: tensor specs, exceptions, types
│   │   ├── exceptions.py          # Domain exceptions (AtlasError, TensorShapeError, etc.)
│   │   ├── tensor_spec.py         # Authoritative tensor contracts & shape validation
│   │   └── types.py               # Shared type aliases
│   ├── config/                    # Configuration management system
│   │   ├── architecture_config.py # Frozen dataclass for model architecture parameters
│   │   ├── model_config.py        # ModelConfig class and built-in presets
│   │   ├── registry.py            # Configuration serialization & registry
│   │   └── base.py                # Base configuration dataclass
│   ├── model/                     # PyTorch Neural Network & Inference Modules
│   │   ├── attention.py           # GroupedQueryAttention (GQA) & Q/K RMSNorm
│   │   ├── decoder_block.py       # Transformer DecoderBlock with dual residual streams
│   │   ├── embeddings.py          # TokenEmbedding layer
│   │   ├── generation.py          # Autoregressive generation loop & sampling logic
│   │   ├── input_prep.py          # InputBatch and tensor preparation
│   │   ├── kv_cache.py            # Key-Value activation cache
│   │   ├── mlp.py                 # SwiGLU feed-forward network
│   │   ├── rms_norm.py            # Root Mean Square Layer Normalization
│   │   ├── rope.py                # Rotary Position Embeddings
│   │   ├── tokenizer.py           # HuggingFace Qwen3 tokenizer wrapper
│   │   ├── transformer.py         # Full AtlasTransformer model
│   │   └── weight_loader.py       # Checkpoint loader & parameter mapping
│   ├── cache/                     # Application-level semantic cache
│   │   ├── config.py              # SemanticCacheConfig
│   │   ├── embedding.py           # MiniLM sentence embedding engine
│   │   └── semantic_cache.py      # Redis backend & cosine similarity search
│   ├── common/                    # Backward-compatibility legacy shims (deprecated)
│   ├── runtime/                   # Runtime optimization stubs
│   ├── training/                  # Training pipeline stubs
│   ├── moe/                       # Mixture of Experts stubs
│   └── quant/                     # Quantization stubs
├── apps/                          # Application Entry Points
│   ├── streamlit_app.py           # Interactive Streamlit Chat Interface
│   └── serve_ui.py                # Local HTTP inference server
├── configs/                       # Configuration YAML files
│   └── examples/                  # Reference YAML configurations (qwen3_4b.yaml, etc.)
├── docs/                          # Comprehensive Architectural Documentation
│   ├── README.md                  # Documentation index and guide
│   ├── architecture.md            # High-level architecture specification
│   ├── tensor_conventions.md      # Frozen tensor layout standards
│   ├── semantic_cache.md          # Semantic caching deep dive
│   └── atlas_architecture_walkthrough.md # 30-part architectural walkthrough
├── scripts/                       # Benchmarks and verification utilities
│   ├── benchmark_generation.py    # Autoregressive decoding benchmark
│   ├── benchmark_qwen3_4b.py      # Full Qwen3-4B deployment benchmark
│   └── benchmark_semantic_cache.py# Semantic cache hit/miss benchmark
├── tests/                         # Automated test suite
│   ├── unit/                      # Unit tests for core, model, and cache
│   └── integration/               # Integration tests
├── checkpoints/                   # Checkpoint storage directory (.gitkeep)
├── pyproject.toml                 # Build configuration and dependency declarations
├── LICENSE                        # MIT License
├── .gitignore                     # Git exclusion rules
└── README.md                      # Project documentation (this file)
```

---

## Installation & Setup

### 1. Prerequisites
- **Python**: Version `3.12` or `3.13`
- **RAM**: 16 GB recommended for full Qwen3-4B weights
- **Optional**: Docker / Redis (for semantic cache acceleration)

### 2. Clone & Install
```bash
# Clone the repository
git clone <your-repository-url>
cd "LLM Model"

# Create and activate a virtual environment
python -m venv .venv
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On Linux/macOS:
source .venv/bin/activate

# Install ATLAS in editable mode with development dependencies
pip install -e ".[dev]"
```

### 3. Optional: Start Redis (for Semantic Cache)
```bash
# Run lightweight Redis in Docker:
docker run -d --name atlas-redis -p 6379:6379 redis:alpine
```
*(If Redis is not started, ATLAS will run normally with semantic caching disabled.)*

---

## Usage Guide

### 1. Launch the Streamlit Chat Interface
```bash
streamlit run apps/streamlit_app.py
```
This opens the interactive browser interface where you can:
- Chat with Qwen3-4B locally on CPU.
- Toggle between the full **Qwen3-4B** model and a lightweight **debug model** (`atlas-debug`).
- Adjust **Temperature**, **Top-K**, **Top-P**, and **Max New Tokens**.
- Inspect live metrics (tokens generated, generation speed in tok/s, KV-cache length, and semantic cache status).

### 2. Python API Example
```python
import torch
from atlas.config import ModelConfig
from atlas.model.tokenizer import AtlasTokenizer
from atlas.model.transformer import AtlasTransformer
from atlas.model.generation import generate
from atlas.model.weight_loader import load_qwen3_weights

# 1. Initialize configuration and model
cfg = ModelConfig.from_preset("qwen3-4b")
torch.set_default_dtype(torch.bfloat16)
model = AtlasTransformer.from_config(cfg)
torch.set_default_dtype(torch.float32)
model.eval()

# 2. Load official pretrained weights
load_qwen3_weights(model, "Qwen/Qwen3-4B", strict=True, target_dtype=torch.bfloat16)

# 3. Tokenize input prompt
tokenizer = AtlasTokenizer.from_pretrained_with_config(cfg)
prompt = "<|im_start|>user\nWhat is artificial intelligence?<|im_end|>\n<|im_start|>assistant\n"
input_ids = torch.tensor([tokenizer.encode(prompt).token_ids], dtype=torch.long)

# 4. Generate response autoregressively
with torch.no_grad():
    output_ids = generate(
        model=model,
        input_ids=input_ids,
        max_new_tokens=50,
        temperature=0.7,
        top_k=20,
        top_p=0.9,
        use_cache=True,
    )

# 5. Decode output
response = tokenizer.decode(output_ids[0, input_ids.shape[1]:].tolist(), skip_special_tokens=True)
print(response)
```

### 3. Running Benchmarks
```bash
# Benchmark real Qwen3-4B CPU inference performance:
python scripts/benchmark_qwen3_4b.py

# Benchmark semantic cache hit/miss latency:
python scripts/benchmark_semantic_cache.py
```

---

## Testing

ATLAS includes an extensive unit test suite covering all modules:

```bash
# Run all unit tests:
python -m pytest tests/ -q
```

All unit tests execute offline without requiring internet access or live Redis instances (semantic cache tests use an isolated in-memory `fakeredis` backend).

---

## Known Limitations

- **CPU Inference Speed**: Generating responses with a 4.02B parameter model on CPU is memory-bandwidth bound (~1.65 tokens/sec).
- **RAM Requirement**: The full unquantized 4B model in `bfloat16` requires ~8.89 GB of contiguous memory.
- **Quantization**: INT4/INT8 quantization is planned for future phases to reduce memory requirements.
- **Redis Dependency**: Semantic caching requires a running Redis instance; if unavailable, inference runs normally with semantic cache bypassed.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
