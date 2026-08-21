"""
atlas.model.transformer — Complete Qwen3-4B compatible Decoder-only Transformer.

This module implements the complete Atlas Transformer model:

    input_ids [B, S_q]
         ↓
    TokenEmbedding [vocab_size, hidden_size]
         ↓
    hidden_states [B, S_q, H]
         ↓
    DecoderBlock × num_layers  (with position_ids, attention_mask, kv_cache)
         ↓
    Final RMSNorm(hidden_size)
         ↓
    LM Head Linear(hidden_size, vocab_size, bias=False)
         ↓
    logits [B, S_q, V] (torch.float32)

Design
------
- Supports full-sequence prefill and incremental token generation via ``KVCache``.
- Weight tying: When ``config.tie_embeddings is True``, the LM head shares the
  exact ``nn.Parameter`` object with the embedding table.
- Logits are always promoted to ``torch.float32`` for numerical stability.
- All tensor contracts strictly validated against ``TensorSpec``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from atlas.core.tensor_spec import validate_tensor_shape
from atlas.model.decoder_block import DecoderBlock
from atlas.model.embeddings import TokenEmbedding
from atlas.model.input_prep import InputBatch
from atlas.model.rms_norm import RMSNorm

if TYPE_CHECKING:
    from atlas.config.model_config import ModelConfig
    from atlas.model.kv_cache import KVCache


class AtlasTransformer(nn.Module):
    """Complete Decoder-only Transformer for Atlas.

    Parameters
    ----------
    config:
        ``ModelConfig`` defining the model architecture hyperparameters.

    Attributes
    ----------
    config:
        Stored ``ModelConfig``.
    embedding:
        ``TokenEmbedding`` layer mapping token IDs to hidden states.
    layers:
        ``nn.ModuleList`` containing ``config.num_layers`` instances of ``DecoderBlock``.
    norm:
        Final ``RMSNorm`` layer before the language model head.
    lm_head:
        Linear projection ``nn.Linear(hidden_size, vocab_size, bias=False)``.
    """

    def __init__(self, config: "ModelConfig") -> None:
        super().__init__()
        self.config = config

        # 1. Token Embeddings
        self.embedding = TokenEmbedding.from_config(config)

        # 2. Decoder Layer Stack
        self.layers = nn.ModuleList(
            [DecoderBlock.from_config(config) for _ in range(config.num_layers)]
        )

        # 3. Final Pre-Head Normalization
        self.norm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
        )

        # 4. Language Model Head
        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
        )

        # 5. Weight Tying
        if config.tie_embeddings:
            self.lm_head.weight = self.embedding.weight

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: "ModelConfig") -> "AtlasTransformer":
        """Construct an ``AtlasTransformer`` from a ``ModelConfig``."""
        return cls(config)

    # ------------------------------------------------------------------
    # Parameter helper
    # ------------------------------------------------------------------

    def count_parameters(self, non_embedding: bool = False) -> int:
        """Count total trainable parameters."""
        if non_embedding:
            return sum(
                p.numel()
                for name, p in self.named_parameters()
                if not name.startswith("embedding") and not (self.config.tie_embeddings and name.startswith("lm_head"))
            )
        unique_params = {p.data_ptr(): p for p in self.parameters()}.values()
        return sum(p.numel() for p in unique_params)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        batch: InputBatch | torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        kv_cache: "KVCache" | None = None,
    ) -> torch.Tensor:
        """Execute transformer forward pass with optional KV caching.

        Parameters
        ----------
        batch:
            Either an ``InputBatch`` dataclass instance or raw ``input_ids`` tensor [B, S_q].
        attention_mask:
            Optional attention mask.
        position_ids:
            Optional position IDs. If None and ``kv_cache`` is provided, automatically computed
            as ``past_length + arange(S_q)``.
        kv_cache:
            Optional ``KVCache`` instance for incremental decoding.

        Returns
        -------
        torch.Tensor:
            Output unnormalized logits of shape ``[B, S_q, vocab_size]`` and dtype ``torch.float32``.
        """
        if isinstance(batch, InputBatch):
            input_ids = batch.input_ids
            mask = batch.attention_mask
            pos = batch.position_ids
        else:
            input_ids = batch
            B, S_q = input_ids.shape
            device = input_ids.device
            mask = attention_mask
            if position_ids is not None:
                pos = position_ids
            else:
                past_len = kv_cache.get_seq_length(0) if kv_cache is not None else 0
                pos = torch.arange(S_q, dtype=torch.long, device=device).unsqueeze(0).expand(B, -1) + past_len

        # 1. Embedding lookup [B, S_q] -> [B, S_q, H]
        hidden_states = self.embedding(input_ids)
        validate_tensor_shape(hidden_states, "hidden_states", strict=True)

        # 2. Sequential decoder blocks
        for i, layer in enumerate(self.layers):
            hidden_states = layer(
                hidden_states=hidden_states,
                position_ids=pos,
                attention_mask=mask,
                kv_cache=kv_cache,
                layer_idx=i,
            )

        # 3. Final Layer Norm
        hidden_states = self.norm(hidden_states)
        validate_tensor_shape(hidden_states, "hidden_states", strict=True)

        # 4. LM Head projection [B, S_q, H] -> [B, S_q, V]
        logits = self.lm_head(hidden_states)

        # 5. Always promote logits to float32
        logits = logits.float()
        validate_tensor_shape(logits, "logits", strict=True)

        return logits

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"AtlasTransformer("
            f"model_type={self.config.model_type}, "
            f"layers={len(self.layers)}, "
            f"hidden_size={self.config.hidden_size}, "
            f"vocab_size={self.config.vocab_size}, "
            f"tie_embeddings={self.config.tie_embeddings})"
        )
