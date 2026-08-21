"""
atlas.config.model_config — ModelConfig for Atlas transformer models.

``ModelConfig`` describes the *neural network architecture* of an Atlas
dense transformer. It inherits from ``ArchitectureConfig``, which in turn
inherits from ``BaseConfig``.

Separation of concerns
-----------------------
``ModelConfig`` contains ONLY fields that define the model's structure:
layer count, hidden dimension, head counts, vocabulary size, etc.

It does NOT contain:
  - device selection         → RuntimeConfig (Phase 3)
  - thread count             → RuntimeConfig (Phase 3)
  - memory budget            → RuntimeConfig (Phase 3)
  - precision overrides      → RuntimeConfig (Phase 3)
  - batch size / learning rate → TrainingConfig (Phase 2)

This separation means the same ``ModelConfig`` can be used unmodified
whether the model is being trained, evaluated, or run for inference on
different hardware.

dtype default: float32
-----------------------
The default dtype is ``"float32"`` because Atlas is CPU-first.
``float32`` provides maximum numerical stability, easier debugging,
and universal hardware support. Precision can be overridden at runtime
via ``RuntimeConfig`` in Phase 3 without modifying the architecture config.

num_kv_heads and GQA
---------------------
``num_kv_heads`` is included now even though GQA is implemented in Phase 1.
The convention must be established before the implementation to ensure the
public API never needs to change. Default value equals ``num_heads`` (pure
Multi-Head Attention). Set smaller for Grouped Query Attention.

Presets
-------
Presets are designed for correctness and experimentation, not for
reproducing billion-parameter checkpoints. The four presets cover the
entire development workflow:

  ``"debug"``  — 2 layers, 128-dim. Fits in < 1 MB. For unit tests.
  ``"tiny"``   — 4 layers, 256-dim. ~4 M params. For quick experiments.
  ``"small"``  — 6 layers, 512-dim. ~25 M params. For integration tests.
  ``"base"``   — 12 layers, 768-dim. ~85 M params. GPT-2-scale reference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Literal

import torch

from atlas.core.exceptions import ConfigValidationError
from atlas.config.architecture_config import ArchitectureConfig

# Valid string representations of torch floating-point dtypes.
# Will move to atlas.core.types in Phase 1.
DtypeLiteral = Literal["bfloat16", "float16", "float32"]

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16":  torch.float16,
    "float32":  torch.float32,
}

# ---------------------------------------------------------------------------
# Preset definitions
# ---------------------------------------------------------------------------

_PRESETS: dict[str, dict] = {
    # 2-layer, 128-dim. Fits in < 1 MB of RAM.
    # Use for unit tests and fast CI checks.
    "debug": dict(
        vocab_size=1_024,
        hidden_size=128,
        num_layers=2,
        num_heads=4,
        num_kv_heads=4,
        intermediate_size=512,
        max_seq_len=256,
        rope_theta=10_000.0,
        rms_norm_eps=1e-6,
        tie_embeddings=True,
        dtype="float32",
        model_type="atlas-debug",
    ),
    # 4-layer, 256-dim. ~4 M params.
    # Use for quick forward-pass experiments without long waits.
    "tiny": dict(
        vocab_size=8_192,
        hidden_size=256,
        num_layers=4,
        num_heads=4,
        num_kv_heads=4,
        intermediate_size=1_024,
        max_seq_len=512,
        rope_theta=10_000.0,
        rms_norm_eps=1e-6,
        tie_embeddings=True,
        dtype="float32",
        model_type="atlas-tiny",
    ),
    # 6-layer, 512-dim. ~25 M params.
    # Use for integration tests and training pipeline validation.
    "small": dict(
        vocab_size=16_384,
        hidden_size=512,
        num_layers=6,
        num_heads=8,
        num_kv_heads=8,
        intermediate_size=2_048,
        max_seq_len=1_024,
        rope_theta=10_000.0,
        rms_norm_eps=1e-6,
        tie_embeddings=False,
        dtype="float32",
        model_type="atlas-small",
    ),
    # 12-layer, 768-dim. ~85 M params. GPT-2-scale.
    # Use as the primary reference architecture for full training runs.
    "base": dict(
        vocab_size=32_000,
        hidden_size=768,
        num_layers=12,
        num_heads=12,
        num_kv_heads=12,
        intermediate_size=3_072,
        max_seq_len=2_048,
        rope_theta=10_000.0,
        rms_norm_eps=1e-5,
        tie_embeddings=False,
        dtype="float32",
        model_type="atlas-base",
    ),
    # Qwen3-4B reference configuration.
    # Source: official Qwen3-4B model config.json (verified 2026-08-20).
    # head_dim is explicitly 128 (NOT hidden_size // num_heads = 80).
    # tie_embeddings=True matches tie_word_embeddings: true in the checkpoint.
    # This is the Phase 1 target architecture for Atlas inference.
    "qwen3-4b": dict(
        vocab_size=151_936,
        hidden_size=2_560,
        num_layers=36,
        num_heads=32,
        num_kv_heads=8,
        head_dim_override=128,  # explicit: 2560 // 32 = 80, but Qwen3 uses 128
        intermediate_size=9_728,
        max_seq_len=32_768,
        rope_theta=1_000_000.0,
        rms_norm_eps=1e-6,
        tie_embeddings=True,   # matches tie_word_embeddings: true in config.json
        dtype="bfloat16",
        model_type="qwen3-4b",
    ),
}


@dataclass(frozen=True)
class ModelConfig(ArchitectureConfig):
    """Configuration for a dense transformer model.

    Describes the neural network architecture only. Runtime and training
    settings belong in ``RuntimeConfig`` and ``TrainingConfig`` respectively.

    Parameters
    ----------
    vocab_size:
        Number of tokens in the vocabulary.
    hidden_size:
        Dimension of the residual stream (model dimension, ``H``).
    num_layers:
        Number of transformer decoder layers.
    num_heads:
        Number of query attention heads (``NH``).
    num_kv_heads:
        Number of key/value heads. Equal to ``num_heads`` for standard
        Multi-Head Attention. Set smaller for Grouped Query Attention (GQA).
        Must evenly divide ``num_heads``.
    intermediate_size:
        Hidden dimension of the MLP feed-forward network.
    max_seq_len:
        Maximum sequence length the model supports.
    rope_theta:
        Base frequency for Rotary Positional Embeddings (RoPE).
    rms_norm_eps:
        Epsilon for RMSNorm numerical stability.
    tie_embeddings:
        If ``True``, the LM head weight is tied to the input embedding
        weight (reduces parameter count; common in smaller models).
    dtype:
        Floating-point dtype for model weights and activations.
        One of ``"bfloat16"``, ``"float16"``, ``"float32"``.
        Default is ``"float32"`` for CPU-first maximum compatibility.
    model_type:
        Arbitrary string identifier for this model variant.
        Used for checkpoint tagging and logging.
    """

    CONFIG_TYPE: ClassVar[str] = "model"

    vocab_size: int = 32_000
    hidden_size: int = 768
    num_layers: int = 12
    num_heads: int = 12
    num_kv_heads: int = 12          # equals num_heads → pure MHA by default
    intermediate_size: int = 3_072
    max_seq_len: int = 2_048
    rope_theta: float = 10_000.0
    rms_norm_eps: float = 1e-5
    tie_embeddings: bool = False
    dtype: DtypeLiteral = "float32"  # CPU-first default; override in RuntimeConfig
    model_type: str = "atlas"
    # Optional explicit head dimension. When None, computed as hidden_size // num_heads.
    # Set explicitly when the architecture uses a head_dim that is NOT derivable from
    # the hidden_size / num_heads ratio (e.g. Qwen3-4B: hidden_size=2560, num_heads=32,
    # head_dim=128 — but 2560 // 32 = 80).
    head_dim_override: int | None = None

    # ------------------------------------------------------------------
    # Computed properties — never serialised, always derived
    # ------------------------------------------------------------------

    @property
    def head_dim(self) -> int:
        """Dimension per attention head.

        Returns ``head_dim_override`` when it is set explicitly (e.g. Qwen3-4B
        uses head_dim=128 while hidden_size // num_heads = 80). Falls back to
        ``hidden_size // num_heads`` for all standard configurations.
        """
        if self.head_dim_override is not None:
            return self.head_dim_override
        return self.hidden_size // self.num_heads

    @property
    def gqa_groups(self) -> int:
        """Number of query groups per KV head: ``num_heads // num_kv_heads``.

        Returns 1 for standard MHA (no grouping).
        """
        return self.num_heads // self.num_kv_heads

    @property
    def torch_dtype(self) -> torch.dtype:
        """Convert the string ``dtype`` field to a ``torch.dtype``."""
        return _DTYPE_MAP[self.dtype]

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate(self) -> None:
        # vocab_size
        if self.vocab_size < 1:
            raise ConfigValidationError("vocab_size", "Must be >= 1.")

        # hidden_size divisible by num_heads
        if self.hidden_size % self.num_heads != 0:
            raise ConfigValidationError(
                "hidden_size",
                f"Must be divisible by num_heads ({self.num_heads}). "
                f"Got {self.hidden_size}.",
            )

        # num_heads divisible by num_kv_heads (GQA constraint)
        if self.num_heads % self.num_kv_heads != 0:
            raise ConfigValidationError(
                "num_kv_heads",
                f"num_heads ({self.num_heads}) must be divisible by "
                f"num_kv_heads ({self.num_kv_heads}).",
            )

        # num_kv_heads <= num_heads
        if self.num_kv_heads > self.num_heads:
            raise ConfigValidationError(
                "num_kv_heads",
                f"Must be <= num_heads ({self.num_heads}). "
                f"Got {self.num_kv_heads}.",
            )

        # positive integers
        for name, value in [
            ("num_layers",        self.num_layers),
            ("num_heads",         self.num_heads),
            ("num_kv_heads",      self.num_kv_heads),
            ("intermediate_size", self.intermediate_size),
            ("max_seq_len",       self.max_seq_len),
        ]:
            if value < 1:
                raise ConfigValidationError(name, "Must be >= 1.")

        # dtype
        if self.dtype not in _DTYPE_MAP:
            raise ConfigValidationError(
                "dtype",
                f"Must be one of {list(_DTYPE_MAP.keys())}. Got '{self.dtype}'.",
            )

        # rms_norm_eps
        if self.rms_norm_eps <= 0:
            raise ConfigValidationError("rms_norm_eps", "Must be > 0.")

        # rope_theta
        if self.rope_theta <= 0:
            raise ConfigValidationError("rope_theta", "Must be > 0.")

        # head_dim_override
        if self.head_dim_override is not None and self.head_dim_override < 1:
            raise ConfigValidationError(
                "head_dim_override",
                f"Must be >= 1 when set. Got {self.head_dim_override}.",
            )

    # ------------------------------------------------------------------
    # Preset factory
    # ------------------------------------------------------------------

    @classmethod
    def from_preset(cls, name: str) -> "ModelConfig":
        """Construct a ``ModelConfig`` from a named preset.

        Presets are designed for experimentation and correctness verification,
        not for reproducing production-scale checkpoints.

        Available presets
        -----------------
        ``"debug"``
            2 layers, 128-dim, 4 heads. Fits in < 1 MB.
            Use for unit tests and rapid iteration.

        ``"tiny"``
            4 layers, 256-dim, 4 heads. ~4 M params.
            Use for quick forward-pass experiments.

        ``"small"``
            6 layers, 512-dim, 8 heads. ~25 M params.
            Use for integration tests and pipeline validation.

        ``"base"``
            12 layers, 768-dim, 12 heads. ~85 M params. GPT-2-scale.
            Use as the primary reference for full training runs.

        ``"qwen3-4b"``
            36 layers, 2560-dim, 32 Q-heads / 8 KV-heads, head_dim=128.
            Qwen3-4B reference architecture. Phase 1 inference target.
            Uses bfloat16 and rope_theta=1_000_000. Load compatible
            pretrained Qwen3-4B weights for practical inference.

        Parameters
        ----------
        name:
            Preset name. Case-sensitive.

        Raises
        ------
        ValueError:
            If *name* is not a known preset.
        """
        if name not in _PRESETS:
            known = ", ".join(f'"{n}"' for n in _PRESETS)
            raise ValueError(
                f"Unknown preset '{name}'. Known presets: {known}."
            )
        return cls(**_PRESETS[name])
