"""
Reduced-Width Gated Nonlinear MLP (LowRankGatedMLP) for ATLAS-PF.

Phase 2 Parameter-Efficient Feed-Forward Network Experiment.
"""

from typing import Dict, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import ModelConfig
except (ImportError, ValueError):
    from atlas_pf.model.config import ModelConfig


class LowRankGatedMLP(nn.Module):
    """
    Reduced-Width Gated Nonlinear MLP.

    A parameter-efficient feed-forward network variant using a reduced latent
    dimension R rather than the conventional 4x expansion.

    Mathematical Formulation:
      gate   = W_gate(x)    where W_gate in R^(R x hidden_size)
      up     = W_up(x)      where W_up   in R^(R x hidden_size)
      hidden = SiLU(gate) * up
      output = W_down(hidden) where W_down in R^(hidden_size x R)

    Parameter Budget:
      W_gate : hidden_size x R
      W_up   : hidden_size x R
      W_down : R x hidden_size
      Total per layer: 3 x hidden_size x R

    Examples for hidden_size = 256:
      - R = 256 : 3 x 256 x 256 = 196,608 params (75.0% reduction vs 786,432 baseline)
      - R = 384 : 3 x 256 x 384 = 294,912 params (62.5% reduction vs 786,432 baseline)
      - R = 512 : 3 x 256 x 512 = 393,216 params (50.0% reduction vs 786,432 baseline)
    """

    def __init__(
        self,
        config: Optional[ModelConfig] = None,
        hidden_size: Optional[int] = None,
        latent_dim: Optional[int] = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        if config is not None:
            self.hidden_size = config.hidden_size
            self.latent_dim = (
                latent_dim if latent_dim is not None else config.ffn_hidden_size
            )
            self.dropout_rate = config.dropout
        else:
            if hidden_size is None or latent_dim is None:
                raise ValueError(
                    "Must provide either config or both hidden_size and latent_dim."
                )
            self.hidden_size = hidden_size
            self.latent_dim = latent_dim
            self.dropout_rate = dropout

        # Projections without bias
        self.gate_proj = nn.Linear(self.hidden_size, self.latent_dim, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.latent_dim, bias=False)
        self.down_proj = nn.Linear(self.latent_dim, self.hidden_size, bias=False)

        self.dropout = (
            nn.Dropout(self.dropout_rate)
            if self.dropout_rate > 0.0
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of LowRankGatedMLP.

        Args:
            x: Input tensor of shape (batch_size, seq_len, hidden_size)

        Returns:
            Output tensor of shape (batch_size, seq_len, hidden_size)
        """
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        hidden = gate * up
        output = self.down_proj(hidden)
        output = self.dropout(output)
        return output

    def parameter_breakdown(self) -> Dict[str, int]:
        """Return exact parameter counts for gate, up, and down projections."""
        gate_params = sum(p.numel() for p in self.gate_proj.parameters())
        up_params = sum(p.numel() for p in self.up_proj.parameters())
        down_params = sum(p.numel() for p in self.down_proj.parameters())
        return {
            "gate_proj": gate_params,
            "up_proj": up_params,
            "down_proj": down_params,
            "total": gate_params + up_params + down_params,
        }
