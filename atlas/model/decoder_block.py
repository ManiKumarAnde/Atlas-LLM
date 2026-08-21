"""
atlas.model.decoder_block — Transformer decoder block for Atlas.

This module implements a single Transformer decoder layer for Atlas, conforming
to the Qwen3-4B pre-normalization and residual architecture:

    X1 = X + Attention(RMSNorm(X), position_ids, attention_mask, kv_cache, layer_idx)
    X2 = X1 + SwiGLUMLP(RMSNorm(X1))

Design
------
``DecoderBlock`` encapsulates four sub-modules:
  - ``attn_norm``: Pre-attention RMSNorm (independent parameters)
  - ``attn``:      GroupedQueryAttention with Q/K norm, RoPE, and KV Cache
  - ``mlp_norm``:  Pre-MLP RMSNorm (independent parameters)
  - ``mlp``:       SwiGLUMLP feed-forward network

Residual connections are maintained exclusively within ``DecoderBlock``.
The sub-modules (``GroupedQueryAttention`` and ``SwiGLUMLP``) do NOT add
residual connections internally.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from atlas.core.tensor_spec import validate_tensor_shape
from atlas.model.attention import GroupedQueryAttention
from atlas.model.mlp import SwiGLUMLP
from atlas.model.rms_norm import RMSNorm

if TYPE_CHECKING:
    from atlas.config.model_config import ModelConfig
    from atlas.model.kv_cache import KVCache


class DecoderBlock(nn.Module):
    """A single Transformer decoder block with pre-normalization, residuals, and KV Cache.

    Parameters
    ----------
    config:
        ``ModelConfig`` describing model hyperparameters.
    """

    def __init__(self, config: "ModelConfig") -> None:
        super().__init__()
        self.hidden_size = config.hidden_size

        # Pre-attention normalization
        self.attn_norm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
        )

        # Self-attention with Q/K normalization, RoPE, and KV Cache
        self.attn = GroupedQueryAttention.from_config(config)

        # Pre-MLP normalization (independent parameters from attn_norm)
        self.mlp_norm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
        )

        # Feed-forward network (SwiGLU)
        self.mlp = SwiGLUMLP.from_config(config)

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: "ModelConfig") -> "DecoderBlock":
        """Construct a ``DecoderBlock`` from a ``ModelConfig``."""
        return cls(config)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        kv_cache: "KVCache" | None = None,
        layer_idx: int | None = None,
    ) -> torch.Tensor:
        """Execute a single decoder layer forward pass.

        Parameters
        ----------
        hidden_states:
            Input tensor. Shape ``[B, S_q, H]``.
        position_ids:
            Token positions for RoPE. Shape ``[B, S_q]``, dtype ``torch.long``.
        attention_mask:
            Optional padding attention mask. Shape ``[B, S]``, 1=attend, 0=pad.
        kv_cache:
            Optional ``KVCache`` instance for incremental decoding.
        layer_idx:
            Zero-indexed layer index, required if ``kv_cache`` is provided.

        Returns
        -------
        torch.Tensor:
            Output hidden states. Shape ``[B, S_q, H]``.
        """
        # 1. Attention sub-layer with pre-normalization and residual
        residual = hidden_states
        normed = self.attn_norm(hidden_states)
        attn_out = self.attn(
            hidden_states=normed,
            position_ids=position_ids,
            attention_mask=attention_mask,
            kv_cache=kv_cache,
            layer_idx=layer_idx,
        )
        hidden_states = residual + attn_out

        # 2. MLP sub-layer with pre-normalization and residual
        residual = hidden_states
        normed = self.mlp_norm(hidden_states)
        mlp_out = self.mlp(normed)
        hidden_states = residual + mlp_out

        validate_tensor_shape(hidden_states, "hidden_states", strict=True)
        return hidden_states

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return f"DecoderBlock(hidden_size={self.hidden_size})"
