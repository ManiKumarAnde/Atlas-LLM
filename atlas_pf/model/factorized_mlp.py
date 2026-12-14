"""
Factorized Low-Rank Gated MLP Module for ATLAS-PF Phase 3.

Implements factorized low-rank projections:
  W ≈ B @ A
where:
  A: in_features -> rank (r)
  B: rank (r) -> out_features
allowing the intermediate feature dimension (e.g. 1024) to be retained
while significantly reducing parameter count.
"""

from typing import Any, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class FactorizedLinear(nn.Module):
    """
    Factorized Linear Projection: in_features -> rank -> out_features.
    Computes y = B(A(x)) without explicitly materializing the full (out_features x in_features) matrix.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        bias: bool = False,
    ):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"Factorization rank must be positive, got {rank}")
        if rank > min(in_features, out_features):
            # Rank can theoretically exceed min, but warn/allow
            pass

        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.use_bias = bias

        # A: in_features -> rank
        self.A = nn.Linear(in_features, rank, bias=bias)
        # B: rank -> out_features
        self.B = nn.Linear(rank, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: x [..., in_features] -> [..., rank] -> [..., out_features]
        """
        return self.B(self.A(x))

    def count_parameters(self) -> int:
        """Return total trainable parameters in A and B."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class FactorizedLowRankGatedMLP(nn.Module):
    """
    Factorized Low-Rank Gated MLP (SwiGLU-style activation with factorized projections).

    Retains the full intermediate expansion dimension (e.g. intermediate_size=1024)
    while factorizing each of the Gate, Up, and Down projections through a latent rank r.

    Architecture:
      x [B, T, hidden_size]
        ├─> gate_proj (hidden_size -> r -> intermediate_size) -> SiLU
        ├─> up_proj   (hidden_size -> r -> intermediate_size)
        └─> elementwise multiply: SiLU(gate) ⊙ up
        └─> down_proj (intermediate_size -> r -> hidden_size) -> output [B, T, hidden_size]
    """

    def __init__(
        self,
        hidden_size: int = 256,
        intermediate_size: int = 1024,
        rank: int = 64,
        bias: bool = False,
    ):
        super().__init__()
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")
        if intermediate_size <= 0:
            raise ValueError(f"intermediate_size must be positive, got {intermediate_size}")
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.rank = rank

        # Gate: 256 -> r -> 1024
        self.gate_proj = FactorizedLinear(
            in_features=hidden_size,
            out_features=intermediate_size,
            rank=rank,
            bias=bias,
        )
        # Up: 256 -> r -> 1024
        self.up_proj = FactorizedLinear(
            in_features=hidden_size,
            out_features=intermediate_size,
            rank=rank,
            bias=bias,
        )
        # Down: 1024 -> r -> 256
        self.down_proj = FactorizedLinear(
            in_features=intermediate_size,
            out_features=hidden_size,
            rank=rank,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for FactorizedLowRankGatedMLP.
        Args:
            x: Input tensor of shape (batch_size, seq_len, hidden_size)
        Returns:
            Output tensor of shape (batch_size, seq_len, hidden_size)
        """
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        hidden = F.silu(gate) * up
        return self.down_proj(hidden)

    def count_parameters(self) -> Dict[str, int]:
        """Returns exact parameter breakdown for this factorized MLP layer."""
        return self.parameter_breakdown()

    def parameter_breakdown(self) -> Dict[str, int]:
        """Return exact parameter counts for gate, up, and down projections."""
        gate_p = self.gate_proj.count_parameters()
        up_p = self.up_proj.count_parameters()
        down_p = self.down_proj.count_parameters()
        return {
            "gate_proj": gate_p,
            "up_proj": up_p,
            "down_proj": down_p,
            "total": gate_p + up_p + down_p,
        }
