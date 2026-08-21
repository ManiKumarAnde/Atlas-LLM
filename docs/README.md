# ATLAS Documentation Index

Welcome to the technical documentation for **ATLAS (Local LLM Inference Engine)**. This directory contains detailed architecture documents, tensor layout standards, subsystem specifications, and end-to-end mechanical walkthroughs.

---

## Documentation Directory

| Document | Description | Key Topics |
| :--- | :--- | :--- |
| [**Architecture Specification**](architecture.md) | High-level framework design and component dependency graph. | Decoder-only pipeline, phase roadmap, `ModelConfig` hierarchy, model presets. |
| [**Tensor Conventions**](tensor_conventions.md) | Canonical tensor shapes, dtypes, and validation rules. | `TensorSpec`, dimension symbols (`[B, S, H]`, `[B, KH, S, HD]`), `head_dim` rules. |
| [**Semantic Cache Specification**](semantic_cache.md) | Design and operation of the application-level semantic cache. | Redis backend, `all-MiniLM-L6-v2` embeddings, cosine similarity threshold, TTL, telemetry. |
| [**Architecture Walkthrough**](atlas_architecture_walkthrough.md) | 30-part comprehensive deep dive into the internal mechanics. | Qwen3-4B parameter mapping, GQA 4:1 grouping, RoPE rotation, SwiGLU, tied embeddings, KV cache. |

---

## Key Concepts Quick Reference

### 1. KV Cache vs. Semantic Cache
- **KV Cache (`atlas.model.kv_cache.KVCache`)**: Operates **inside** the Transformer forward pass during autoregressive decoding. It caches Key/Value projection tensors (`[B, KH, S, HD]`) to eliminate recomputation of historical tokens during generation.
- **Semantic Cache (`atlas.cache.semantic_cache.SemanticCache`)**: Operates **outside** the Transformer at the application level. It maps input query strings to 384-dimensional dense vectors using `sentence-transformers` and performs cosine similarity lookup in Redis to avoid invoking the LLM entirely for semantically similar prompts.

### 2. Qwen3-4B Architectural Parameters
- **Vocabulary Size**: 151,936
- **Hidden Size ($H$)**: 2,560
- **Decoder Layers**: 36
- **Query Heads ($NH$)**: 32
- **KV Heads ($KH$)**: 8 (Grouped Query Attention, 4 query heads per KV head)
- **Head Dimension ($HD$)**: 128 (Explicit override; total query projection dimension = 4,096)
- **Intermediate MLP Size**: 9,728 (SwiGLU)
- **Weight Tying**: True (`lm_head.weight` is tied to `embedding.weight`)
- **Default Precision**: `torch.bfloat16`
- **RoPE Theta**: 1,000,000.0

---

## Canonical Imports

All code within ATLAS imports shared primitives directly from `atlas.core`:

```python
from atlas.core.tensor_spec import TensorSpec, validate_tensor_shape
from atlas.core.exceptions import AtlasError, TensorShapeError, ConfigValidationError
from atlas.config.model_config import ModelConfig
from atlas.model.transformer import AtlasTransformer
from atlas.model.tokenizer import AtlasTokenizer
from atlas.model.generation import generate
from atlas.cache.semantic_cache import SemanticCache
```
