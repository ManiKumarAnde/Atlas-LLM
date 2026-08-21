"""
atlas.model.mlp — SwiGLU Feed-Forward Network for Atlas.

This module implements the MLP sub-layer used by Qwen3-4B, verified from
the official HuggingFace source (modeling_qwen3.py, retrieved 2026-08-20).

============================================================
QWEN3-4B MLP — VERIFIED ARCHITECTURE
============================================================

Source: modeling_qwen3.py Qwen3MLP class + config.json

  hidden_size       = 2560
  intermediate_size = 9728
  activation        = SiLU (confirmed: hidden_act="silu" in config.json)
  all projections   = bias=False

Projection dimensions:
  gate_proj: H  → Hff  =  2560 → 9728
  up_proj:   H  → Hff  =  2560 → 9728
  down_proj: Hff → H   =  9728 → 2560

Formula (from Qwen3MLP.forward):
  output = down_proj(silu(gate_proj(x)) * up_proj(x))

This is the standard SwiGLU variant where the SiLU gate modulates the
up-projection, and the down-projection maps back to hidden_size.

No residual connection is added here. Residuals belong to DecoderBlock.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from atlas.config.model_config import ModelConfig


class SwiGLUMLP(nn.Module):
    """SwiGLU Feed-Forward Network sub-layer.

    Implements the gated linear unit variant used by Qwen3-4B:
        output = down_proj(silu(gate_proj(x)) * up_proj(x))

    All three projections are bias-free (Qwen3: hidden_act="silu",
    no MLP biases).

    Parameters
    ----------
    config:
        ``ModelConfig`` providing ``hidden_size`` and ``intermediate_size``.

    Attributes
    ----------
    gate_proj:
        Linear [H → Hff], bias=False.
    up_proj:
        Linear [H → Hff], bias=False.
    down_proj:
        Linear [Hff → H], bias=False.

    Notes
    -----
    Do not add residual connections here. The residual is added by the
    surrounding ``DecoderBlock`` (Phase 1 Run 2C).
    """

    def __init__(self, config: "ModelConfig") -> None:
        super().__init__()

        self.hidden_size       = config.hidden_size
        self.intermediate_size = config.intermediate_size

        # All bias=False — matches Qwen3 exactly
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj   = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: "ModelConfig") -> "SwiGLUMLP":
        """Construct from a ``ModelConfig``."""
        return cls(config)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply SwiGLU feed-forward computation.

        Parameters
        ----------
        x:
            Input hidden states. Shape ``[B, S, H]``.

        Returns
        -------
        torch.Tensor:
            Output. Shape ``[B, S, H]``. Same dtype as input.

        Notes
        -----
        Formula: ``down_proj(F.silu(gate_proj(x)) * up_proj(x))``

        The SiLU gate acts on gate_proj(x) while up_proj(x) is the
        linear "up" path. Their element-wise product is the gated
        intermediate activation, which down_proj maps back to hidden_size.
        """
        gate   = F.silu(self.gate_proj(x))  # [B, S, Hff]
        up     = self.up_proj(x)            # [B, S, Hff]
        hidden = gate * up                  # [B, S, Hff]
        return self.down_proj(hidden)       # [B, S, H]

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"SwiGLUMLP("
            f"hidden_size={self.hidden_size}, "
            f"intermediate_size={self.intermediate_size})"
        )
