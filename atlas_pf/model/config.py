"""
Configuration dataclass for ATLAS-PF baseline Transformer.
"""

from dataclasses import asdict, dataclass, field
import os
from typing import Any, Dict, Optional
import yaml


@dataclass
class ModelConfig:
    """
    Configuration parameters for ATLAS-PF Transformer models.

    Baseline parameters:
      - vocab_size: 10,000
      - hidden_size: 256
      - num_layers: 4
      - num_attention_heads: 8
      - num_kv_heads: 4
      - head_dim: 32 (hidden_size // num_attention_heads)
      - ffn_hidden_size: 1024
      - max_sequence_length: 256
      - norm_eps: 1e-5
    """

    vocab_size: int = 10000
    hidden_size: int = 256
    num_layers: int = 4
    num_attention_heads: int = 8
    num_kv_heads: int = 4
    head_dim: int = 32
    ffn_hidden_size: int = 1024
    max_sequence_length: int = 256
    norm_eps: float = 1e-5
    dropout: float = 0.0
    tie_word_embeddings: bool = False
    initializer_range: float = 0.02
    mlp_type: str = "dense_swiglu"  # "dense_swiglu", "lowrank_gated", or "factorized_gated"
    factorization_rank: Optional[int] = None  # rank r for factorized_gated MLP

    def __post_init__(self) -> None:
        """Validate configuration values."""
        if self.mlp_type not in ("dense_swiglu", "lowrank_gated", "factorized_gated"):
            raise ValueError(
                f"mlp_type must be one of 'dense_swiglu', 'lowrank_gated', 'factorized_gated', got '{self.mlp_type}'"
            )
        if self.mlp_type == "factorized_gated":
            if self.factorization_rank is None or self.factorization_rank <= 0:
                raise ValueError(
                    f"factorization_rank must be a positive integer when mlp_type is 'factorized_gated', got {self.factorization_rank}"
                )
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {self.hidden_size}")
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}")
        if self.num_attention_heads <= 0:
            raise ValueError(
                f"num_attention_heads must be positive, got {self.num_attention_heads}"
            )
        if self.num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads must be positive, got {self.num_kv_heads}")
        if self.ffn_hidden_size <= 0:
            raise ValueError(
                f"ffn_hidden_size must be positive, got {self.ffn_hidden_size}"
            )
        if self.max_sequence_length <= 0:
            raise ValueError(
                f"max_sequence_length must be positive, got {self.max_sequence_length}"
            )

        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )

        if self.num_attention_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_kv_heads ({self.num_kv_heads})"
            )

        computed_head_dim = self.hidden_size // self.num_attention_heads
        if self.head_dim != computed_head_dim:
            self.head_dim = computed_head_dim

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelConfig":
        """Create configuration from dictionary."""
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        return cls(**filtered)

    @classmethod
    def from_yaml(cls, path: str) -> "ModelConfig":
        """Load configuration from a YAML file."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Configuration file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data or {})

    def save_yaml(self, path: str) -> None:
        """Save configuration to a YAML file."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)
