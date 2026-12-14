"""
ATLAS-PF Phase 7: Model Adapter & Modular MLP Replacement for Billion-Parameter LLMs.

Supports:
1. Reduced-Width Gated MLP (R ≈ 0.375 * FFN_dense => 62.5% MLP reduction)
2. Factorized Low-Rank Gated MLP (rank r ≈ FFN_dense / 32 => 88.3% MLP reduction)
3. Non-destructive replacement preserving Attention, Embeddings, Norms, and LM Head.
"""

import copy
from typing import Any, Dict, Literal, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import LlamaMLP


# ---------------------------------------------------------------------------
# Factorized Linear Layer: in_features -> rank -> out_features
# ---------------------------------------------------------------------------
class FactorizedLinear(nn.Module):
    """
    Factorized Linear mapping W ≈ B @ A
    A: Linear(in_features, rank, bias=False)
    B: Linear(rank, out_features, bias=False)
    """
    def __init__(self, in_features: int, out_features: int, rank: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank

        self.A = nn.Linear(in_features, rank, bias=bias)
        self.B = nn.Linear(rank, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.B(self.A(x))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Reduced-Width Gated MLP Replacement
# ---------------------------------------------------------------------------
class ReducedWidthLlamaMLP(nn.Module):
    """
    ATLAS-PF Reduced-Width Gated MLP.
    Replaces 4x expansion with reduced latent dimension R (e.g. R = 2112 vs 5632).
    """
    def __init__(self, hidden_size: int = 2048, intermediate_size: int = 2112):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    def count_parameters(self) -> Dict[str, int]:
        gate_p = sum(p.numel() for p in self.gate_proj.parameters())
        up_p = sum(p.numel() for p in self.up_proj.parameters())
        down_p = sum(p.numel() for p in self.down_proj.parameters())
        return {
            "gate_proj": gate_p,
            "up_proj": up_p,
            "down_proj": down_p,
            "total": gate_p + up_p + down_p
        }


# ---------------------------------------------------------------------------
# Factorized Low-Rank Gated MLP Replacement
# ---------------------------------------------------------------------------
class FactorizedLlamaMLP(nn.Module):
    """
    ATLAS-PF Factorized Low-Rank Gated MLP.
    Factorizes gate, up, and down projections through rank r (e.g. r = 176).
    """
    def __init__(self, hidden_size: int = 2048, intermediate_size: int = 5632, rank: int = 176):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.rank = rank

        self.gate_proj = FactorizedLinear(hidden_size, intermediate_size, rank=rank, bias=False)
        self.up_proj = FactorizedLinear(hidden_size, intermediate_size, rank=rank, bias=False)
        self.down_proj = FactorizedLinear(intermediate_size, hidden_size, rank=rank, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    def count_parameters(self) -> Dict[str, int]:
        gate_p = self.gate_proj.count_parameters()
        up_p = self.up_proj.count_parameters()
        down_p = self.down_proj.count_parameters()
        return {
            "gate_proj": gate_p,
            "up_proj": up_p,
            "down_proj": down_p,
            "total": gate_p + up_p + down_p
        }


# ---------------------------------------------------------------------------
# Model Transformer & Adapter
# ---------------------------------------------------------------------------
def compute_compression_dimensions(
    hidden_size: int,
    dense_intermediate_size: int,
    reduced_ratio: float = 0.375,
    factorized_divisor: int = 32
) -> Tuple[int, int]:
    """
    Compute mathematically consistent dimensions:
    - Reduced R = round(dense_intermediate * 0.375)
    - Factorized rank r = dense_intermediate // 32
    """
    R_reduced = round(dense_intermediate_size * reduced_ratio)
    r_factorized = dense_intermediate_size // factorized_divisor
    return R_reduced, r_factorized


def replace_mlp_in_model(
    model: nn.Module,
    compression_type: Literal["dense", "reduced", "factorized"],
    reduced_r: Optional[int] = None,
    factorized_rank: Optional[int] = None,
) -> nn.Module:
    """
    Replaces the MLP in each layer of the pretrained model while leaving
    all Attention, Embedding, RMSNorm, and LM Head parameters untouched.
    """
    if compression_type == "dense":
        return model

    config = model.config
    hidden_size = config.hidden_size
    dense_intermediate = config.intermediate_size

    calc_r, calc_rank = compute_compression_dimensions(hidden_size, dense_intermediate)
    R = reduced_r or calc_r
    rank = factorized_rank or calc_rank

    for i, layer in enumerate(model.model.layers):
        if compression_type == "reduced":
            new_mlp = ReducedWidthLlamaMLP(hidden_size=hidden_size, intermediate_size=R)
        elif compression_type == "factorized":
            new_mlp = FactorizedLlamaMLP(hidden_size=hidden_size, intermediate_size=dense_intermediate, rank=rank)
        else:
            raise ValueError(f"Unknown compression_type: {compression_type}")

        # Move to same device and dtype as layer
        orig_dtype = next(layer.mlp.parameters()).dtype
        orig_device = next(layer.mlp.parameters()).device
        new_mlp.to(dtype=orig_dtype, device=orig_device)

        layer.mlp = new_mlp

    return model
