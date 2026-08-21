"""
atlas.model.attention — Grouped Query Attention with Q/K normalization & KV Cache.

This module implements the exact attention variant used by Qwen3-4B, verified
from the official HuggingFace source and config.json (retrieved 2026-08-20).

============================================================
QWEN3-4B ATTENTION — VERIFIED ARCHITECTURE
============================================================

Source: modeling_qwen3.py, config.json

Confirmed parameters:
  hidden_size          = 2560
  num_attention_heads  = 32
  num_key_value_heads  = 8
  head_dim             = 128        (explicit; NOT 2560 // 32 = 80)
  attention_bias       = False      (no bias in any projection)
  use_qk_norm          = True       (q_norm and k_norm are ALWAYS present in Qwen3)
  gqa_groups           = 4          (32 // 8)

Projection dimensions:
  q_proj:  H  → NH*HD  =  2560 → 32*128 = 4096
  k_proj:  H  → KH*HD  =  2560 → 8*128  = 1024
  v_proj:  H  → KH*HD  =  2560 → 8*128  = 1024
  o_proj:  NH*HD → H   =  4096 → 2560

Q/K normalization:
  q_norm: RMSNorm(head_dim=128)   — applied per-head on the HD dimension
  k_norm: RMSNorm(head_dim=128)   — applied per-head on the HD dimension
  Applied AFTER projection reshape and BEFORE RoPE.

KV Cache Support:
  When a ``KVCache`` instance and ``layer_idx`` are provided:
    - Q, K, V are projected and normalized only for the newly provided tokens.
    - RoPE is applied to new Q and K using their corresponding position IDs.
    - New K and V are appended to the cache at ``layer_idx``.
    - Attention is computed using current Q [B, NH, S_q, HD] and full cached
      K, V [B, NH, S_kv, HD].
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from atlas.core.tensor_spec import validate_tensor_shape
from atlas.model.rms_norm import RMSNorm
from atlas.model.rope import RotaryEmbedding, apply_rope

if TYPE_CHECKING:
    from atlas.config.model_config import ModelConfig
    from atlas.model.kv_cache import KVCache


class GroupedQueryAttention(nn.Module):
    """Grouped Query Attention with per-head Q/K RMSNorm, RoPE, and KV Cache.

    Parameters
    ----------
    config:
        ``ModelConfig`` providing hidden_size, num_heads, num_kv_heads,
        head_dim, rms_norm_eps, rope_theta, max_seq_len.
    """

    def __init__(self, config: "ModelConfig") -> None:
        super().__init__()

        self.hidden_size   = config.hidden_size
        self.num_heads     = config.num_heads
        self.num_kv_heads  = config.num_kv_heads
        self.head_dim      = config.head_dim
        self.gqa_groups    = config.gqa_groups          # num_heads // num_kv_heads
        self.scale         = self.head_dim ** -0.5      # 1 / sqrt(HD)

        # ----------------------------------------------------------------
        # Projections — all bias=False (Qwen3: attention_bias=False)
        # ----------------------------------------------------------------
        q_out = self.num_heads    * self.head_dim   # NH * HD
        kv_out = self.num_kv_heads * self.head_dim  # KH * HD

        self.q_proj = nn.Linear(self.hidden_size, q_out,  bias=False)
        self.k_proj = nn.Linear(self.hidden_size, kv_out, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, kv_out, bias=False)
        self.o_proj = nn.Linear(q_out, self.hidden_size,  bias=False)

        # ----------------------------------------------------------------
        # Q/K normalization — Qwen3 specific, per-head RMSNorm on HD dim
        # ----------------------------------------------------------------
        self.q_norm = RMSNorm(hidden_size=self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(hidden_size=self.head_dim, eps=config.rms_norm_eps)

        # ----------------------------------------------------------------
        # RoPE
        # ----------------------------------------------------------------
        self.rotary_emb = RotaryEmbedding.from_config(config)

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: "ModelConfig") -> "GroupedQueryAttention":
        """Construct from a ``ModelConfig``."""
        return cls(config)

    # ------------------------------------------------------------------
    # Mask & GQA Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_additive_mask(
        attention_mask: torch.Tensor | None,
        q_len: int,
        kv_len: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Build a [B, 1, S_q, S_kv] additive bias mask combining causal + padding."""
        past_len = kv_len - q_len

        # Causal mask: query at past_len + q can attend to key k if k <= past_len + q
        q_idx = torch.arange(q_len, device=device)[:, None] + past_len
        k_idx = torch.arange(kv_len, device=device)[None, :]
        causal = torch.where(
            k_idx <= q_idx,
            torch.tensor(0.0, dtype=dtype, device=device),
            torch.tensor(float("-inf"), dtype=dtype, device=device),
        )
        causal = causal.unsqueeze(0).unsqueeze(0)  # [1, 1, S_q, S_kv]

        if attention_mask is None:
            return causal

        # Padding mask: positions where attention_mask == 0 become -inf
        B = attention_mask.shape[0]
        if attention_mask.shape[1] == q_len and past_len > 0:
            # Prepend valid tokens for cached history
            ones = torch.ones((B, past_len), dtype=attention_mask.dtype, device=attention_mask.device)
            full_mask = torch.cat([ones, attention_mask], dim=1)
        else:
            full_mask = attention_mask

        pad = (1.0 - full_mask.to(dtype=dtype)) * float("-inf")
        pad = pad.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, S_kv]
        pad = torch.nan_to_num(pad, nan=0.0)

        return causal + pad  # [B, 1, S_q, S_kv]

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        """Expand KV heads to match query heads for GQA: [B, KH, S, HD] -> [B, NH, S, HD]."""
        if self.gqa_groups == 1:
            return x
        B, KH, S, HD = x.shape
        x = x[:, :, None, :, :].expand(B, KH, self.gqa_groups, S, HD)
        return x.reshape(B, KH * self.gqa_groups, S, HD)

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
        """Compute grouped query attention with Q/K norm, RoPE, and optional KV cache.

        Parameters
        ----------
        hidden_states:
            Input tensor. Shape ``[B, S_q, H]``.
        position_ids:
            Token positions for RoPE. Shape ``[B, S_q]``, dtype long.
        attention_mask:
            Optional binary padding mask ``[B, S]``.
        kv_cache:
            Optional ``KVCache`` instance for incremental decoding.
        layer_idx:
            Layer index for this block, required if ``kv_cache`` is provided.

        Returns
        -------
        torch.Tensor:
            Attention output ``[B, S_q, H]``.
        """
        B, S_q, H = hidden_states.shape

        # 1. Projections
        q = self.q_proj(hidden_states).view(B, S_q, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(B, S_q, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(B, S_q, self.num_kv_heads, self.head_dim)

        # 2. Q/K normalization (per-head on head_dim)
        q = self.q_norm(q)  # [B, S_q, NH, HD]
        k = self.k_norm(k)  # [B, S_q, KH, HD]

        # 3. RoPE
        cos, sin = self.rotary_emb(hidden_states, position_ids)  # [B, S_q, HD]
        q, k = apply_rope(q, k, cos, sin)  # q:[B,S_q,NH,HD], k:[B,S_q,KH,HD]

        # 4. Transpose to [B, N, S, HD]
        q = q.transpose(1, 2).contiguous()  # [B, NH, S_q, HD]
        k = k.transpose(1, 2).contiguous()  # [B, KH, S_q, HD]
        v = v.transpose(1, 2).contiguous()  # [B, KH, S_q, HD]

        # 5. KV Cache update
        if kv_cache is not None:
            if layer_idx is None:
                raise ValueError("layer_idx must be specified when using kv_cache.")
            k, v = kv_cache.update(layer_idx, k, v)  # [B, KH, S_kv, HD]

        S_kv = k.shape[2]

        # 6. GQA expansion (KH -> NH)
        k = self._repeat_kv(k)  # [B, NH, S_kv, HD]
        v = self._repeat_kv(v)  # [B, NH, S_kv, HD]

        # 7. Additive attention mask
        attn_bias = self._build_additive_mask(
            attention_mask, q_len=S_q, kv_len=S_kv, dtype=q.dtype, device=q.device
        )

        # 8. SDPA
        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_bias,
            dropout_p=0.0,
            is_causal=False,
            scale=self.scale,
        )  # [B, NH, S_q, HD]

        # 9. Reshape and output projection
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S_q, self.num_heads * self.head_dim)
        attn_out = self.o_proj(attn_out)  # [B, S_q, H]

        validate_tensor_shape(attn_out, "attn_output", strict=True)
        return attn_out

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"GroupedQueryAttention("
            f"H={self.hidden_size}, "
            f"NH={self.num_heads}, "
            f"KH={self.num_kv_heads}, "
            f"HD={self.head_dim}, "
            f"groups={self.gqa_groups})"
        )
