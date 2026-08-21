"""
atlas.core.tensor_spec — Frozen tensor layout conventions for Atlas.

CRITICAL: These conventions are established in Phase 0 and must NEVER change.
Any modification here breaks the contract between all modules in the framework.

Conventions
-----------
Every tensor in Atlas follows a strict layout. Shapes are written in terms
of these named dimensions:

  B  — batch size
  S  — sequence length
  H  — hidden size (model dimension)
  V  — vocabulary size
  NH — number of attention heads
  KH — number of KV heads (GQA; equals NH for MHA)
  HD — head dimension  (H // NH)

Each canonical tensor is described by a ``_TensorInfo`` record containing:
  - name:               unique string identifier
  - shape_description:  human-readable shape using the symbols above
  - ndim:               expected number of dimensions (rank)
  - dtype_hint:         recommended PyTorch dtype as a string
  - description:        semantic description of the tensor's role

The ``TensorSpec`` class holds one ``_TensorInfo`` per canonical tensor.
``validate_tensor_shape`` enforces the rank constraint at runtime.

Target design (Phase 0 architecture decision)
---------------------------------------------
The TensorInfo record is intentionally richer than a plain shape tuple.
Future tooling (shape-checking decorators, serialisation, debugging) can
derive everything it needs from a single canonical source rather than
scattering shape knowledge across modules.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from atlas.core.exceptions import TensorShapeError


# ---------------------------------------------------------------------------
# TensorInfo — single source of truth for one canonical tensor
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _TensorInfo:
    """Metadata record for a single canonical Atlas tensor.

    Attributes
    ----------
    name:
        Unique string identifier (e.g. ``"hidden_states"``).
        Used as the key in ``validate_tensor_shape``.
    shape_description:
        Human-readable shape using dimension symbols
        (e.g. ``"[B, S, H]"``).
    ndim:
        Expected number of dimensions (rank). This is the only constraint
        enforced at runtime by ``validate_tensor_shape``.
    dtype_hint:
        Recommended PyTorch dtype as a string. Informational only — the
        framework does not enforce dtype at the spec level.
    description:
        Semantic description of what this tensor represents and where it
        appears in the forward pass.
    """

    name: str
    shape_description: str
    ndim: int
    dtype_hint: str
    description: str = ""

    def __str__(self) -> str:
        return (
            f"{self.name}: {self.shape_description}"
            f"  dtype={self.dtype_hint}"
            + (f"  # {self.description}" if self.description else "")
        )


# ---------------------------------------------------------------------------
# TensorSpec — frozen namespace of all canonical tensor descriptions
# ---------------------------------------------------------------------------

class TensorSpec:
    """Frozen tensor layout conventions for the Atlas framework.

    All public attributes are ``_TensorInfo`` instances that document
    the canonical shape, dtype, and semantic role of every tensor used
    in the framework.

    Do not instantiate this class. Access attributes directly:

        >>> TensorSpec.HIDDEN_STATES.shape_description
        '[B, S, H]'
        >>> TensorSpec.HIDDEN_STATES.description
        'Residual stream passed between transformer blocks.'
    """

    INPUT_IDS = _TensorInfo(
        name="input_ids",
        shape_description="[B, S]",
        ndim=2,
        dtype_hint="torch.long",
        description=(
            "Integer token IDs produced by the tokenizer. "
            "Values must be in [0, vocab_size)."
        ),
    )

    ATTENTION_MASK = _TensorInfo(
        name="attention_mask",
        shape_description="[B, S]",
        ndim=2,
        dtype_hint="torch.long or torch.bool",
        description=(
            "Binary mask indicating which positions to attend to. "
            "1 = attend, 0 = ignore. Shape matches input_ids."
        ),
    )

    POSITION_IDS = _TensorInfo(
        name="position_ids",
        shape_description="[B, S]",
        ndim=2,
        dtype_hint="torch.long",
        description=(
            "Explicit token positions for Rotary Positional Embeddings (RoPE). "
            "Passing explicit positions enables non-contiguous position schemes "
            "such as chunked prefill and sliding window."
        ),
    )

    EMBEDDINGS = _TensorInfo(
        name="embeddings",
        shape_description="[B, S, H]",
        ndim=3,
        dtype_hint="model dtype (default: float32)",
        description=(
            "Dense vector representation after the embedding lookup table. "
            "H = hidden_size. This is the input to the first transformer block."
        ),
    )

    HIDDEN_STATES = _TensorInfo(
        name="hidden_states",
        shape_description="[B, S, H]",
        ndim=3,
        dtype_hint="model dtype (default: float32)",
        description=(
            "Residual stream passed between transformer blocks. "
            "Updated by each layer's attention and MLP sub-layers."
        ),
    )

    ATTN_OUTPUT = _TensorInfo(
        name="attn_output",
        shape_description="[B, S, H]",
        ndim=3,
        dtype_hint="model dtype (default: float32)",
        description=(
            "Output of the attention output projection (o_proj). "
            "Added to the residual stream before the MLP sub-layer."
        ),
    )

    LOGITS = _TensorInfo(
        name="logits",
        shape_description="[B, S, V]",
        ndim=3,
        dtype_hint="torch.float32",
        description=(
            "Pre-softmax vocabulary scores produced by the LM head. "
            "V = vocab_size. Always float32 regardless of model dtype "
            "to prevent numerical instability during sampling."
        ),
    )

    KV_CACHE_K = _TensorInfo(
        name="kv_cache_k",
        shape_description="[B, KH, S, HD]",
        ndim=4,
        dtype_hint="model dtype (default: float32)",
        description=(
            "Key cache for a single transformer layer. "
            "KH = num_kv_heads, HD = head_dim. "
            "KH == NH for Multi-Head Attention; KH < NH for GQA. "
            "KH-before-S layout matches F.scaled_dot_product_attention."
        ),
    )

    KV_CACHE_V = _TensorInfo(
        name="kv_cache_v",
        shape_description="[B, KH, S, HD]",
        ndim=4,
        dtype_hint="model dtype (default: float32)",
        description=(
            "Value cache for a single transformer layer. "
            "Identical layout to kv_cache_k."
        ),
    )

    def __init_subclass__(cls, **kwargs: object) -> None:  # pragma: no cover
        raise TypeError("TensorSpec must not be subclassed.")

    @classmethod
    def describe_all(cls) -> None:
        """Print all canonical tensor descriptions to stdout."""
        print("=" * 60)
        print("Atlas Canonical Tensor Layouts (Phase 0 — frozen)")
        print("=" * 60)
        for info in _ALL_SPECS:
            print(f"  {info}")
        print("=" * 60)


# ---------------------------------------------------------------------------
# Module-level registry — built after class definition
# ---------------------------------------------------------------------------

_ALL_SPECS: list[_TensorInfo] = [
    TensorSpec.INPUT_IDS,
    TensorSpec.ATTENTION_MASK,
    TensorSpec.POSITION_IDS,
    TensorSpec.EMBEDDINGS,
    TensorSpec.HIDDEN_STATES,
    TensorSpec.ATTN_OUTPUT,
    TensorSpec.LOGITS,
    TensorSpec.KV_CACHE_K,
    TensorSpec.KV_CACHE_V,
]

# Keyed by tensor name for O(1) lookup in validate_tensor_shape.
_SPEC_BY_NAME: dict[str, _TensorInfo] = {s.name: s for s in _ALL_SPECS}


# ---------------------------------------------------------------------------
# Public validation utility
# ---------------------------------------------------------------------------

def validate_tensor_shape(
    tensor: torch.Tensor,
    name: str,
    *,
    strict: bool = False,
) -> None:
    """Validate that *tensor* conforms to the Atlas convention for *name*.

    By default, only the number of dimensions (rank) is checked because
    exact sizes depend on runtime configuration. Pass ``strict=True`` to
    also enforce that no dimension is zero.

    Parameters
    ----------
    tensor:
        The tensor to validate.
    name:
        The canonical tensor name (e.g. ``"hidden_states"``).
    strict:
        If ``True``, also assert no dimension is zero-sized.

    Raises
    ------
    ValueError:
        If *name* is not a recognised canonical tensor name.
    TensorShapeError:
        If *tensor* does not match the expected rank (or has a zero
        dimension when ``strict=True``).
    """
    if name not in _SPEC_BY_NAME:
        known = ", ".join(f"'{n}'" for n in _SPEC_BY_NAME)
        raise ValueError(
            f"Unknown tensor name '{name}'. Known names: {known}."
        )

    spec = _SPEC_BY_NAME[name]
    actual = tuple(tensor.shape)

    if tensor.ndim != spec.ndim:
        raise TensorShapeError(name, spec.shape_description, actual)

    if strict and any(d == 0 for d in actual):
        raise TensorShapeError(
            name,
            f"{spec.shape_description} (no zero dims)",
            actual,
        )
