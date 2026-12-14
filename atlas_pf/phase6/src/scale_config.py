"""
ATLAS-PF Phase 6: Scalable Model Configuration System.

Provides principled scaling rules for all three MLP architectures
across Small, Medium, Large, and XL model sizes.

Scaling Rules (documented):
  Dense FFN:   ffn_hidden_size = hidden_size * 4
  Reduced-Width: R = round(ffn_dense * 0.375)  => 62.5% MLP reduction
  Factorized r: r = ffn_dense // 32             => 84.4% MLP reduction

These rules maintain the same *relative* compression philosophy as
the Phase 2-3 experiments across all model scales.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from atlas_pf.model.config import ModelConfig
except ImportError:
    from model.config import ModelConfig


# -----------------------------------------------------------------------
# Scaling rule constants
# -----------------------------------------------------------------------
# Reduced-Width compression ratio: R = FFN_dense * REDUCED_RATIO
# Phase 5 verified: R=384 / FFN=1024 = 0.375 => exactly 62.5% MLP reduction
REDUCED_RATIO: float = 0.375

# Factorized rank multiplier: r = FFN_dense // FACTORIZED_DIVISOR
# Phase 5 verified: r=32 / FFN=1024 = 1/32 => exactly 84.4% MLP reduction
FACTORIZED_DIVISOR: int = 32


@dataclass(frozen=True)
class ScaleSpec:
    """Immutable specification for one model scale point."""
    name: str               # e.g. "Small", "Medium", "Large", "XL"
    hidden_size: int
    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int           # always hidden_size // num_attention_heads
    ffn_dense: int          # Dense FFN hidden = 4 * hidden_size
    r_reduced: int          # Reduced-Width latent dim
    r_factorized: int       # Factorized rank


# -----------------------------------------------------------------------
# All scale specifications
# -----------------------------------------------------------------------
SCALE_SPECS: Dict[str, ScaleSpec] = {
    "Small": ScaleSpec(
        name="Small",
        hidden_size=256,
        num_layers=4,
        num_attention_heads=8,
        num_kv_heads=4,
        head_dim=32,
        ffn_dense=1024,
        r_reduced=384,          # 1024 * 0.375 = 384
        r_factorized=32,        # 1024 // 32 = 32
    ),
    "Medium": ScaleSpec(
        name="Medium",
        hidden_size=512,
        num_layers=8,
        num_attention_heads=8,
        num_kv_heads=4,
        head_dim=64,
        ffn_dense=2048,
        r_reduced=768,          # 2048 * 0.375 = 768
        r_factorized=64,        # 2048 // 32 = 64
    ),
    "Large": ScaleSpec(
        name="Large",
        hidden_size=768,
        num_layers=12,
        num_attention_heads=12,
        num_kv_heads=4,
        head_dim=64,
        ffn_dense=3072,
        r_reduced=1152,         # 3072 * 0.375 = 1152
        r_factorized=96,        # 3072 // 32 = 96
    ),
    "XL": ScaleSpec(
        name="XL",
        hidden_size=1024,
        num_layers=16,
        num_attention_heads=16,
        num_kv_heads=8,
        head_dim=64,
        ffn_dense=4096,
        r_reduced=1536,         # 4096 * 0.375 = 1536
        r_factorized=128,       # 4096 // 32 = 128
    ),
}

SCALE_ORDER: List[str] = ["Small", "Medium", "Large", "XL"]


def get_scale_spec(scale_name: str) -> ScaleSpec:
    """Return ScaleSpec for a given scale name."""
    if scale_name not in SCALE_SPECS:
        raise ValueError(
            f"Unknown scale '{scale_name}'. Valid: {list(SCALE_SPECS.keys())}"
        )
    return SCALE_SPECS[scale_name]


def build_model_config(
    scale_name: str,
    mlp_type: str,
    vocab_size: int = 2000,
    max_sequence_length: int = 256,
    dropout: float = 0.0,
) -> ModelConfig:
    """
    Build a ModelConfig for a given scale and MLP type.

    Args:
        scale_name: One of 'Small', 'Medium', 'Large', 'XL'
        mlp_type: One of 'dense_swiglu', 'lowrank_gated', 'factorized_gated'
        vocab_size: Vocabulary size (default: 2000, matches Phase 5)
        max_sequence_length: Maximum token sequence length
        dropout: Dropout rate

    Returns:
        Fully-validated ModelConfig ready for TransformerLM instantiation
    """
    spec = get_scale_spec(scale_name)

    if mlp_type == "dense_swiglu":
        ffn = spec.ffn_dense
        fact_rank = None
    elif mlp_type == "lowrank_gated":
        ffn = spec.r_reduced
        fact_rank = None
    elif mlp_type == "factorized_gated":
        ffn = spec.ffn_dense
        fact_rank = spec.r_factorized
    else:
        raise ValueError(
            f"Unknown mlp_type '{mlp_type}'. "
            "Valid: 'dense_swiglu', 'lowrank_gated', 'factorized_gated'"
        )

    return ModelConfig(
        vocab_size=vocab_size,
        hidden_size=spec.hidden_size,
        num_layers=spec.num_layers,
        num_attention_heads=spec.num_attention_heads,
        num_kv_heads=spec.num_kv_heads,
        head_dim=spec.head_dim,
        ffn_hidden_size=ffn,
        max_sequence_length=max_sequence_length,
        norm_eps=1e-5,
        dropout=dropout,
        tie_word_embeddings=False,
        mlp_type=mlp_type,
        factorization_rank=fact_rank,
    )


def build_scale_triple(
    scale_name: str,
    vocab_size: int = 2000,
    max_sequence_length: int = 256,
) -> Tuple[ModelConfig, ModelConfig, ModelConfig]:
    """
    Return (Dense, Reduced, Factorized) ModelConfig triple for a scale.
    """
    dense = build_model_config(scale_name, "dense_swiglu", vocab_size, max_sequence_length)
    reduced = build_model_config(scale_name, "lowrank_gated", vocab_size, max_sequence_length)
    factorized = build_model_config(scale_name, "factorized_gated", vocab_size, max_sequence_length)
    return dense, reduced, factorized


def validate_scale_spec(spec: ScaleSpec) -> None:
    """
    Assert all mathematical consistency constraints for a ScaleSpec.
    Raises AssertionError on failure.
    """
    assert spec.hidden_size == spec.num_attention_heads * spec.head_dim, (
        f"[{spec.name}] hidden_size ({spec.hidden_size}) != "
        f"num_attention_heads ({spec.num_attention_heads}) * head_dim ({spec.head_dim})"
    )
    assert spec.num_attention_heads % spec.num_kv_heads == 0, (
        f"[{spec.name}] num_attention_heads ({spec.num_attention_heads}) not "
        f"divisible by num_kv_heads ({spec.num_kv_heads})"
    )
    assert spec.ffn_dense == spec.hidden_size * 4, (
        f"[{spec.name}] ffn_dense ({spec.ffn_dense}) != hidden_size*4 "
        f"({spec.hidden_size * 4})"
    )
    assert spec.r_reduced == round(spec.ffn_dense * REDUCED_RATIO), (
        f"[{spec.name}] r_reduced ({spec.r_reduced}) != "
        f"round(ffn_dense * {REDUCED_RATIO}) = {round(spec.ffn_dense * REDUCED_RATIO)}"
    )
    assert spec.r_factorized == spec.ffn_dense // FACTORIZED_DIVISOR, (
        f"[{spec.name}] r_factorized ({spec.r_factorized}) != "
        f"ffn_dense // {FACTORIZED_DIVISOR} = {spec.ffn_dense // FACTORIZED_DIVISOR}"
    )


def validate_all_specs() -> None:
    """Validate all scale specs. Raises AssertionError if any fails."""
    for spec in SCALE_SPECS.values():
        validate_scale_spec(spec)


# Validate at import time — catches any editing mistakes immediately
validate_all_specs()


if __name__ == "__main__":
    print("ATLAS-PF Phase 6 Scale Configurations")
    print("=" * 70)
    for name in SCALE_ORDER:
        spec = SCALE_SPECS[name]
        print(f"\n[{name}]")
        print(f"  hidden={spec.hidden_size} | layers={spec.num_layers} | "
              f"Q={spec.num_attention_heads} KV={spec.num_kv_heads} | "
              f"head_dim={spec.head_dim}")
        print(f"  FFN_dense={spec.ffn_dense} | R_reduced={spec.r_reduced} | "
              f"r_factorized={spec.r_factorized}")
    print("\nAll scale specs validated OK.")
