"""
ATLAS-PF Phase 8: Random Baseline Weight Initializers.

Provides standardized random initialization (Kaiming Normal) for compressed MLP architectures
to serve as empirical zero-information control baselines.
"""

import math
import torch
import torch.nn as nn
from atlas_pf.phase8.models.mlp_adapters import (
    QwenFactorizedMLP,
    QwenReducedWidthMLP,
)


def init_reduced_mlp_random(
    hidden_size: int = 3584,
    reduced_size: int = 7104,
    bias: bool = False,
    dtype: torch.dtype = torch.float16,
    device: str = "cpu",
    seed: int = 42,
) -> QwenReducedWidthMLP:
    """Initializes a QwenReducedWidthMLP with random Kaiming normal weights."""
    generator = torch.Generator(device=device).manual_seed(seed)
    mlp = QwenReducedWidthMLP(
        hidden_size=hidden_size,
        intermediate_size=reduced_size,
        bias=bias,
    ).to(dtype=dtype, device=device)

    # Kaiming normal initialization for Linear layers
    for proj in [mlp.gate_proj, mlp.up_proj]:
        std = math.sqrt(2.0 / hidden_size)
        proj.weight.data.normal_(mean=0.0, std=std, generator=generator)
        if proj.bias is not None:
            proj.bias.data.zero_()

    std_down = math.sqrt(2.0 / reduced_size)
    mlp.down_proj.weight.data.normal_(mean=0.0, std=std_down, generator=generator)
    if mlp.down_proj.bias is not None:
        mlp.down_proj.bias.data.zero_()

    return mlp


def init_factorized_mlp_random(
    hidden_size: int = 3584,
    intermediate_size: int = 18944,
    rank: int = 1506,
    bias: bool = False,
    dtype: torch.dtype = torch.float16,
    device: str = "cpu",
    seed: int = 42,
) -> QwenFactorizedMLP:
    """Initializes a QwenFactorizedMLP with random Kaiming/Gaussian factors."""
    generator = torch.Generator(device=device).manual_seed(seed)
    mlp = QwenFactorizedMLP(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        rank=rank,
        bias=bias,
    ).to(dtype=dtype, device=device)

    for fact_linear in [mlp.gate_proj, mlp.up_proj, mlp.down_proj]:
        in_dim = fact_linear.in_features
        # A: [r, in_dim]
        std_a = math.sqrt(2.0 / in_dim)
        fact_linear.A.weight.data.normal_(mean=0.0, std=std_a, generator=generator)
        # B: [out_dim, r]
        std_b = math.sqrt(2.0 / rank)
        fact_linear.B.weight.data.normal_(mean=0.0, std=std_b, generator=generator)
        if fact_linear.B.bias is not None:
            fact_linear.B.bias.data.zero_()

    return mlp
