# Atlas Tensor Conventions

**Phase 0 — Frozen. Must not change.**

This document is the authoritative reference for all tensor layouts used in the
Atlas framework. Every module in every phase must conform to these conventions.

---

## Dimension Symbols

| Symbol | Meaning |
|--------|---------|
| `B` | Batch size |
| `S` | Sequence length |
| `H` | Hidden size (model dimension) |
| `V` | Vocabulary size |
| `NH` | Number of query attention heads |
| `KH` | Number of KV heads (`KH == NH` for MHA, `KH < NH` for GQA) |
| `HD` | Head dimension (explicitly configured; may differ from `H // NH`) |

---

## Canonical Tensor Layouts

| Tensor | Shape | dtype | Semantic Description |
|--------|-------|-------|----------------------|
| `input_ids` | `[B, S]` | `torch.long` | Integer token IDs in `[0, vocab_size)` |
| `attention_mask` | `[B, S]` | `torch.long / bool` | 1 = attend, 0 = ignore |
| `position_ids` | `[B, S]` | `torch.long` | Explicit positions for RoPE; enables non-contiguous position schemes |
| `embeddings` | `[B, S, H]` | model dtype | Post-embedding lookup; input to first transformer block |
| `hidden_states` | `[B, S, H]` | model dtype | Residual stream passed between transformer blocks |
| `attn_output` | `[B, S, H]` | model dtype | After attention output projection (`o_proj`) |
| `logits` | `[B, S, V]` | `torch.float32` | Pre-softmax vocabulary scores — always `float32` |
| `kv_cache_k` | `[B, KH, S, HD]` | model dtype | Key cache (per layer); supports GQA |
| `kv_cache_v` | `[B, KH, S, HD]` | model dtype | Value cache (per layer); identical layout to `kv_cache_k` |

---

## Internal Attention Tensors (during computation)

Inside the attention sub-layer, Q/K/V projections are in the following shape
before being fed to the attention kernel:

| Tensor | Shape | Notes |
|--------|-------|-------|
| `q` | `[B, S, NH, HD]` | Query projection output |
| `k` | `[B, S, KH, HD]` | Key projection output |
| `v` | `[B, S, KH, HD]` | Value projection output |

Internal reshaping/transposition for the attention kernel is allowed.
The canonical **external** representation is what matters for inter-module
contracts.

**Qwen3-4B example**: `NH=32`, `KH=8`, `HD=128`, `H=2560`

---

## head_dim Note

`HD` (head dimension) is **explicitly configured** in `ModelConfig.head_dim_override`
and may not equal `H // NH`.

For Qwen3-4B:
- `H = 2560`, `NH = 32`
- `H // NH = 80` (incorrect formula result)
- `head_dim_override = 128` (actual Qwen3-4B head dimension)

Always use `ModelConfig.head_dim` (the property), not `hidden_size // num_heads`.

---

## Richer TensorSpec Design (Phase 0 Architecture Decision)

Each tensor in Atlas is described by a `_TensorInfo` record with four fields:

```python
@dataclass(frozen=True)
class _TensorInfo:
    name: str              # unique string identifier
    shape_description: str # human-readable shape (e.g. "[B, S, H]")
    ndim: int              # expected rank — the only runtime-enforced constraint
    dtype_hint: str        # recommended dtype as a string
    description: str       # semantic role of this tensor in the forward pass
```

This richer representation enables future tooling:

- Shape-checking decorators can read `ndim` directly
- Documentation generators can use `description`
- Debugging utilities can display `shape_description` and `dtype_hint`

---

## Access via Code

```python
from atlas.core.tensor_spec import TensorSpec, validate_tensor_shape

# Read metadata
print(TensorSpec.HIDDEN_STATES.shape_description)  # "[B, S, H]"
print(TensorSpec.HIDDEN_STATES.description)         # "Residual stream ..."

# Runtime validation (rank check)
validate_tensor_shape(hidden_states, "hidden_states")

# Strict mode — also catches zero-sized dimensions
validate_tensor_shape(hidden_states, "hidden_states", strict=True)

# Print all canonical tensors
TensorSpec.describe_all()
```

---

## Rules

1. **Never change these layouts.** Later phases may add new tensors but must not
   alter the rank or dimension order of any tensor listed here.

2. **Batch dimension is always first.** No tensor uses a `[S, B, ...]` layout.

3. **Sequence dimension is always second** (for 2D and 3D tensors).

4. **Logits are always `float32`**, regardless of the model's working dtype.
   This prevents softmax numerical instability on low-precision activations.

5. **KV cache is `[B, KH, S, HD]`**, not `[B, S, KH, HD]`. The KH-before-S
   layout matches `F.scaled_dot_product_attention` expected input and
   avoids a contiguous-memory transpose in the hot path.

6. **`position_ids` is explicit.** Do not infer positions from `arange(S)` inside
   attention modules. Passing explicit `position_ids` makes chunked prefill,
   sliding window, and other non-contiguous position schemes straightforward.

7. **`embeddings` and `hidden_states` use model dtype** (default `float32`).
   For Qwen3-4B inference, model dtype is `bfloat16`.

8. **`head_dim` is a configured value**, not always `hidden_size // num_heads`.
   Always use `ModelConfig.head_dim` property — it respects `head_dim_override`.
