"""
ATLAS-PF Phase 8: MLP Adapters and Architecture Replacement Modules for Qwen2.5-7B.

Provides drop-in replacements for Qwen2MLP:
1. QwenReducedWidthMLP (R = 7104)
2. QwenFactorizedMLP (r in {1506, 904, 482})

Invariants:
- Preserves input/output shape [batch, seq_len, hidden_size]
- Preserves dtype, device, and autograd mechanics
- Exact SwiGLU forward: down_proj(silu(gate_proj(x)) * up_proj(x))
"""

import math
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class QwenReducedWidthMLP(nn.Module):
    """
    Reduced-Width Gated MLP for Qwen2.5-7B.
    
    Dimensions:
        hidden_size (d) = 3584
        intermediate_size (R) = 7104 (round(0.375 * 18944))
    
    Parameters per layer:
        3 * 3584 * 7104 = 76,382,208 (62.50% reduction vs dense 203,685,888)
    """

    def __init__(
        self,
        hidden_size: int = 3584,
        intermediate_size: int = 7104,
        bias: bool = False,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)
        self.act_fn = F.silu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, hidden_size]
        gate = self.act_fn(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)


class LowRankLinear(nn.Module):
    """
    Factorized linear projection: W ≈ B * A where A in R^{r x in_features}, B in R^{out_features x r}.
    Forward: x -> x @ A^T -> (x @ A^T) @ B^T
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        bias: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank

        # A: down-projection into rank r (in_features -> rank)
        self.A = nn.Linear(in_features, rank, bias=False)
        # B: up-projection from rank r (rank -> out_features)
        self.B = nn.Linear(rank, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.B(self.A(x))


class QwenFactorizedMLP(nn.Module):
    """
    Factorized Low-Rank Gated MLP for Qwen2.5-7B.
    
    Factorizes gate_proj (d -> I), up_proj (d -> I), and down_proj (I -> d) through rank r.
    
    Parameters per layer:
        3 * r * (d + I) = 3 * r * (3584 + 18944) = 67,584 * r
    
    Standard ranks:
        r = 1506 (50.03% MLP reduction) -> 101,781,504 params
        r = 904  (70.00% MLP reduction) ->  61,095,936 params
        r = 482  (84.01% MLP reduction) ->  32,575,488 params
    """

    def __init__(
        self,
        hidden_size: int = 3584,
        intermediate_size: int = 18944,
        rank: int = 1506,
        bias: bool = False,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.rank = rank

        self.gate_proj = LowRankLinear(hidden_size, intermediate_size, rank=rank, bias=bias)
        self.up_proj = LowRankLinear(hidden_size, intermediate_size, rank=rank, bias=bias)
        self.down_proj = LowRankLinear(intermediate_size, hidden_size, rank=rank, bias=bias)
        self.act_fn = F.silu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.act_fn(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)


def get_qwen_layer_mlp(model: nn.Module, layer_idx: int) -> nn.Module:
    """Returns the MLP module for a specific Transformer layer in Qwen2.5."""
    if hasattr(model, "model"):
        return model.model.layers[layer_idx].mlp
    elif hasattr(model, "layers"):
        return model.layers[layer_idx].mlp
    else:
        raise AttributeError("Could not locate Transformer layers in model structure.")


def replace_qwen_mlp(model: nn.Module, layer_idx: int, new_mlp: nn.Module) -> nn.Module:
    """
    Safely replaces the MLP in a specific layer of Qwen2.5.
    Returns the original MLP for restoration/reference.
    """
    if hasattr(model, "model"):
        target_layer = model.model.layers[layer_idx]
    elif hasattr(model, "layers"):
        target_layer = model.layers[layer_idx]
    else:
        raise AttributeError("Could not locate Transformer layers in model structure.")

    original_mlp = target_layer.mlp
    target_layer.mlp = new_mlp
    return original_mlp


def restore_qwen_mlp(model: nn.Module, layer_idx: int, original_mlp: nn.Module) -> None:
    """Restores the original MLP in a specific layer of Qwen2.5."""
    if hasattr(model, "model"):
        model.model.layers[layer_idx].mlp = original_mlp
    elif hasattr(model, "layers"):
        model.layers[layer_idx].mlp = original_mlp
    else:
        raise AttributeError("Could not locate Transformer layers in model structure.")
