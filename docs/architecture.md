# Atlas Architecture

## Overview

Atlas is a modular PyTorch decoder-only Transformer implementation.

The **Phase 1 reference model is Qwen3-4B**. Atlas will load compatible
pretrained Qwen3-4B weights for practical inference. The project is
**CPU-first**, designed for a 16 GB RAM machine with no CUDA dependency.

---

## Phase Map

```
Phase 0  ──►  Phase 1  ──►  Phase 2  ──►  Phase 3  ──►  Phase 4  ──►  Phase 5
Foundation   Qwen3-4B     Weight        CPU Inference   Optional      Quantiz-
             Decoder      Loading       Optimizations    MoE           ation
    │
    └── All later phases depend on Phase 0 conventions.
         Tensor layouts, exception hierarchy, and config system
         are frozen here and must not change.
```

> **Phase 3 note**: Phase 3 focuses on practical CPU inference optimizations
> (thread tuning, operator fusion, layout optimizations). It does NOT include
> aggressive weight streaming, LRU eviction, or memory-mapped layer loading.
> Those are post-Phase 5 ideas.

---

## Complete Inference Pipeline

This is the canonical forward pass for an Atlas Qwen3-4B decoder.
Every stage shows the tensor name and its shape in Atlas convention.

```
User Prompt (string)
        │
        ▼
  ┌─────────────┐
  │  Tokenizer  │   (Phase 1+)
  └─────────────┘
        │
        ▼  input_ids: [B, S]   (torch.long)
        │  position_ids: [B, S]
        │  attention_mask: [B, S]
        │
        ▼
  ┌─────────────────────────────┐
  │   Embedding Lookup          │   token_embedding_table: [vocab_size, H]
  │   (token → dense vector)    │
  └─────────────────────────────┘
        │
        ▼  embeddings: [B, S, H]   (model dtype)
        │
        ▼
  ┌──────────────────────────────────────────────────────────┐
  │   Transformer Block × num_layers  (Qwen3-4B: ×36)       │
  │                                                          │
  │   Input: hidden_states [B, S, H]                         │
  │                                                          │
  │   ┌────────────────────────────────────────────────┐     │
  │   │  RMSNorm → hidden_states [B, S, H]             │     │
  │   │                                                │     │
  │   │  ┌──────────────────────────────────────────┐  │     │
  │   │  │  Attention Sub-layer (GQA)               │  │     │
  │   │  │                                          │  │     │
  │   │  │  Q projection: q [B, S, NH, HD]          │  │     │
  │   │  │  K projection: k [B, S, KH, HD]          │  │     │
  │   │  │  V projection: v [B, S, KH, HD]          │  │     │
  │   │  │                                          │  │     │
  │   │  │  (Qwen3-4B: NH=32, KH=8, HD=128)         │  │     │
  │   │  │                                          │  │     │
  │   │  │  RoPE applied to Q, K                    │  │     │
  │   │  │                                          │  │     │
  │   │  │  KV Cache write:                         │  │     │
  │   │  │    kv_cache_k [B, KH, cached_S, HD]      │  │     │
  │   │  │    kv_cache_v [B, KH, cached_S, HD]      │  │     │
  │   │  │                                          │  │     │
  │   │  │  Scaled dot-product attention (GQA)      │  │     │
  │   │  │  Output projection (o_proj)              │  │     │
  │   │  └──────────────────────────────────────────┘  │     │
  │   │       │                                        │     │
  │   │       ▼  attn_output: [B, S, H]               │     │
  │   │                                                │     │
  │   │  Residual add → hidden_states [B, S, H]        │     │
  │   │                                                │     │
  │   │  RMSNorm → hidden_states [B, S, H]             │     │
  │   │                                                │     │
  │   │  ┌──────────────────────────────────────────┐  │     │
  │   │  │  MLP Sub-layer (SwiGLU / SiLU gate)      │  │     │
  │   │  │  gate_proj: [B, S, H] → [B, S, Hff]     │  │     │
  │   │  │  up_proj:   [B, S, H] → [B, S, Hff]     │  │     │
  │   │  │  down_proj: [B, S, Hff] → [B, S, H]     │  │     │
  │   │  │  (Qwen3-4B: Hff = 9728)                 │  │     │
  │   │  └──────────────────────────────────────────┘  │     │
  │   │       │                                        │     │
  │   │       ▼  [B, S, H]                            │     │
  │   │                                                │     │
  │   │  Residual add → hidden_states [B, S, H]        │     │
  │   └────────────────────────────────────────────────┘     │
  │                                                          │
  │   Output: hidden_states [B, S, H]                        │
  └──────────────────────────────────────────────────────────┘
        │
        ▼  hidden_states: [B, S, H]
        │
        ▼
  ┌─────────────────────────────┐
  │   Final RMSNorm             │
  └─────────────────────────────┘
        │
        ▼  hidden_states: [B, S, H]
        │
        ▼
  ┌─────────────────────────────┐
  │   LM Head                   │   weight: [vocab_size, H]
  │   (linear projection)       │   (tie_embeddings=True for Qwen3-4B — shares input embedding weight)
  └─────────────────────────────┘
        │
        ▼  logits: [B, S, V]   (always torch.float32)
        │
        ▼
  ┌─────────────────────────────┐
  │   Sampler                   │   (Phase 3+)
  │   temperature, top-k, top-p │   operates on logits[:, -1, :]  → [B, V]
  └─────────────────────────────┘
        │
        ▼  next_token_id: [B, 1]  (torch.long)
        │
        └──► Append to sequence → repeat until EOS or max_seq_len
```

### Tensor Shape Summary

| Stage | Tensor | Shape |
|-------|--------|-------|
| Tokenizer output | `input_ids` | `[B, S]` |
| Tokenizer output | `position_ids` | `[B, S]` |
| Tokenizer output | `attention_mask` | `[B, S]` |
| Embedding lookup | `embeddings` | `[B, S, H]` |
| Between layers | `hidden_states` | `[B, S, H]` |
| After o_proj | `attn_output` | `[B, S, H]` |
| KV cache | `kv_cache_k`, `kv_cache_v` | `[B, KH, S, HD]` |
| LM head output | `logits` | `[B, S, V]` |

`B`=batch, `S`=sequence, `H`=hidden, `V`=vocab, `NH`=query heads,
`KH`=KV heads, `HD`=head_dim.

**Qwen3-4B values**: `H=2560`, `V=151936`, `NH=32`, `KH=8`, `HD=128`

---

## Component Dependency Graph

```
atlas.core.exceptions      (Phase 0 — leaf, no deps)
atlas.core.tensor_spec     (Phase 0 — depends on core.exceptions)
atlas.core.types           (Phase 0 — leaf, planned expansions in Phase 1+)

atlas.config.base            (Phase 0 — depends on core.exceptions)
atlas.config.architecture_config  (Phase 0 — depends on config.base)
atlas.config.model_config    (Phase 0 — depends on architecture_config)
atlas.config.registry        (Phase 0 — depends on all configs)

atlas.model.*                (Phase 1 — depends on core + config)
atlas.training.*             (Phase 2 — depends on model + config)
atlas.runtime.*              (Phase 3 — depends on model + config)
atlas.moe.*                  (Phase 4 — depends on model + config)
atlas.quant.*                (Phase 5 — depends on model + config)
```

**Rule**: dependencies only flow downward. No config module may import
from `atlas.model`. No `atlas.core` module may import from `atlas.config`.

---

## Configuration Hierarchy

```
BaseConfig  (frozen dataclass, serialisation, versioning)
│
├── ArchitectureConfig  ("what the model IS")
│   └── ModelConfig         (dense transformer hyperparameters)
│
├── TrainingConfig      ("how the model is TRAINED")    [Phase 2]
├── RuntimeConfig       ("how the model RUNS")          [Phase 3]
├── MoEConfig           (sparse expert routing)         [Phase 4]
└── QuantConfig         (quantization scheme)           [Phase 5]
```

**Key separation**: `ModelConfig` describes the neural network structure.
Runtime settings (device, thread count, precision overrides) belong
exclusively in `RuntimeConfig` (Phase 3).

### Config Versioning

Every config file includes a `version` integer field (default: `1`).

```yaml
version: 1
config_type: model
hidden_size: 768
...
```

---

## Tensor Conventions

See [tensor_conventions.md](tensor_conventions.md) for the complete frozen
tensor layout reference including dtype rules and design rationale.

---

## Model Presets

`ModelConfig.from_preset(name)` provides reference configurations:

| Preset | Layers | Hidden | Q-Heads | KV-Heads | head_dim | ~Params | Purpose |
|--------|--------|--------|---------|----------|----------|---------|---------|
| `debug` | 2 | 128 | 4 | 4 | 32 | < 1 M | Unit tests, CI |
| `tiny` | 4 | 256 | 4 | 4 | 64 | ~4 M | Quick experiments |
| `small` | 6 | 512 | 8 | 8 | 64 | ~25 M | Integration tests |
| `base` | 12 | 768 | 12 | 12 | 64 | ~85 M | Full training ref |
| `qwen3-4b` | 36 | 2560 | 32 | 8 | **128** | ~4B | Phase 1 inference |

`debug`/`tiny`/`small`/`base` use `dtype="float32"` (CPU-safe default).
`qwen3-4b` uses `dtype="bfloat16"` (matching the pretrained checkpoint).

### Qwen3-4B head_dim note

Qwen3-4B's `head_dim=128` is **not** derivable from `hidden_size // num_heads`
(`2560 // 32 = 80`). The `ModelConfig` supports an explicit `head_dim_override`
field for this case:

```python
cfg = ModelConfig.from_preset("qwen3-4b")
assert cfg.head_dim == 128          # correct: uses head_dim_override
assert 2560 // 32 == 80             # wrong if we used the formula
```
