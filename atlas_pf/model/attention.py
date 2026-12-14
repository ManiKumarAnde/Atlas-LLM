"""
Causal Self-Attention with Grouped-Query Attention (GQA) for ATLAS-PF.
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import ModelConfig
except (ImportError, ValueError):
    from model.config import ModelConfig


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    Expand Key/Value heads to match Query heads in Grouped-Query Attention.

    Input shape:  (batch_size, num_kv_heads, seq_len, head_dim)
    Output shape: (batch_size, num_kv_heads * n_rep, seq_len, head_dim)
    """
    if n_rep == 1:
        return hidden_states
    batch_size, num_kv_heads, seq_len, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch_size, num_kv_heads, n_rep, seq_len, head_dim
    )
    return hidden_states.reshape(
        batch_size, num_kv_heads * n_rep, seq_len, head_dim
    )


class CausalSelfAttention(nn.Module):
    """
    Decoder-only Causal Self-Attention with Grouped-Query Attention (GQA).

    Supports:
      - Causal masking (token i cannot attend to token j for j > i)
      - Grouped-Query Attention (num_attention_heads query heads, num_kv_heads KV heads)
      - Dropout (configurable)
      - Parameter breakdown inspection
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(
            self.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, self.hidden_size, bias=False
        )

        self.attn_dropout = (
            nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        )
        self.resid_dropout = (
            nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        )

        # Register causal mask buffer
        mask = torch.triu(
            torch.full((config.max_sequence_length, config.max_sequence_length), float("-inf")),
            diagonal=1,
        )
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        return_attn_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass for causal self-attention.

        Args:
            hidden_states: (batch_size, seq_len, hidden_size)
            return_attn_weights: If True, returns attention weight matrix.

        Returns:
            output: (batch_size, seq_len, hidden_size)
            attn_weights: (batch_size, num_heads, seq_len, seq_len) if return_attn_weights else None
        """
        batch_size, seq_len, _ = hidden_states.shape

        # Linear projections
        q = self.q_proj(hidden_states)  # (B, T, num_heads * head_dim)
        k = self.k_proj(hidden_states)  # (B, T, num_kv_heads * head_dim)
        v = self.v_proj(hidden_states)  # (B, T, num_kv_heads * head_dim)

        # Reshape to (B, num_heads, T, head_dim)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Expand KV heads for GQA
        k = repeat_kv(k, self.num_queries_per_kv)  # (B, num_heads, T, head_dim)
        v = repeat_kv(v, self.num_queries_per_kv)  # (B, num_heads, T, head_dim)

        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        # Apply causal mask: upper triangle (j > i) set to -inf
        mask = self.causal_mask[:seq_len, :seq_len]
        scores = scores + mask

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # Context aggregation
        context = torch.matmul(attn_weights, v)  # (B, num_heads, T, head_dim)

        # Reshape back to (B, T, hidden_size)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)

        output = self.o_proj(context)
        output = self.resid_dropout(output)

        if return_attn_weights:
            return output, attn_weights
        return output, None

    def parameter_breakdown(self) -> Dict[str, int]:
        """Return parameter count breakdown for this attention layer."""
        q_params = sum(p.numel() for p in self.q_proj.parameters())
        k_params = sum(p.numel() for p in self.k_proj.parameters())
        v_params = sum(p.numel() for p in self.v_proj.parameters())
        o_params = sum(p.numel() for p in self.o_proj.parameters())
        return {
            "q_proj": q_params,
            "k_proj": k_params,
            "v_proj": v_params,
            "o_proj": o_params,
            "total": q_params + k_params + v_params + o_params,
        }
