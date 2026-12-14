"""
Dense SwiGLU Feed-Forward Network Baseline for ATLAS-PF.
"""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import ModelConfig
except (ImportError, ValueError):
    from model.config import ModelConfig


class SwiGLU(nn.Module):
    """
    Standard Dense SwiGLU Feed-Forward Network Baseline.

    Computation:
      gate = SiLU(W_gate(x))
      up   = W_up(x)
      hidden = gate * up
      output = W_down(hidden)

    Dimensions for baseline:
      hidden_size = 256
      ffn_hidden_size = 1024
      gate_proj: Linear(256, 1024, bias=False) -> 262,144 parameters
      up_proj:   Linear(256, 1024, bias=False) -> 262,144 parameters
      down_proj: Linear(1024, 256, bias=False) -> 262,144 parameters
      Total per layer: 786,432 parameters
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.ffn_hidden_size = config.ffn_hidden_size

        self.gate_proj = nn.Linear(self.hidden_size, self.ffn_hidden_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.ffn_hidden_size, bias=False)
        self.down_proj = nn.Linear(self.ffn_hidden_size, self.hidden_size, bias=False)

        self.dropout = (
            nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of SwiGLU.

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
        """Return exact parameter counts for gate, up, down projections."""
        gate_params = sum(p.numel() for p in self.gate_proj.parameters())
        up_params = sum(p.numel() for p in self.up_proj.parameters())
        down_params = sum(p.numel() for p in self.down_proj.parameters())
        return {
            "gate_proj": gate_params,
            "up_proj": up_params,
            "down_proj": down_params,
            "total": gate_params + up_params + down_params,
        }
