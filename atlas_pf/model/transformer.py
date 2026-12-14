"""
Full Baseline Transformer Language Model for ATLAS-PF.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .attention import CausalSelfAttention
    from .config import ModelConfig
    from .efficient_mlp import LowRankGatedMLP
    from .factorized_mlp import FactorizedLowRankGatedMLP
    from .mlp import SwiGLU
except (ImportError, ValueError):
    from model.attention import CausalSelfAttention
    from model.config import ModelConfig
    from model.efficient_mlp import LowRankGatedMLP
    from model.factorized_mlp import FactorizedLowRankGatedMLP
    from model.mlp import SwiGLU


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm).
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for RMSNorm.
        y = x / sqrt(mean(x^2) + eps) * weight
        """
        variance = x.pow(2).mean(-1, keepdim=True)
        x_normed = x * torch.rsqrt(variance + self.eps)
        return x_normed * self.weight


class TransformerBlock(nn.Module):
    """
    Decoder Transformer Block with Pre-Norm and Residual Connections.

    Structure:
      x -> RMSNorm -> CausalSelfAttention (GQA) -> Residual Add
        -> RMSNorm -> SwiGLU MLP               -> Residual Add
    """

    def __init__(self, config: ModelConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx

        self.attn_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.mlp_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        if config.mlp_type == "lowrank_gated":
            self.mlp = LowRankGatedMLP(config)
        elif config.mlp_type == "factorized_gated":
            self.mlp = FactorizedLowRankGatedMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.ffn_hidden_size,
                rank=config.factorization_rank or 64,
                bias=False,
            )
        else:
            self.mlp = SwiGLU(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        return_attn_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass for TransformerBlock.
        """
        # Attention sub-layer with Pre-Norm and Residual
        normed_attn_in = self.attn_norm(hidden_states)
        attn_out, attn_weights = self.attn(
            normed_attn_in, return_attn_weights=return_attn_weights
        )
        hidden_states = hidden_states + attn_out

        # MLP sub-layer with Pre-Norm and Residual
        normed_mlp_in = self.mlp_norm(hidden_states)
        mlp_out = self.mlp(normed_mlp_in)
        hidden_states = hidden_states + mlp_out

        return hidden_states, attn_weights


@dataclass
class TransformerOutput:
    """Output container for TransformerLM."""

    logits: torch.Tensor
    loss: Optional[torch.Tensor] = None
    attentions: Optional[List[torch.Tensor]] = None

    def __iter__(self):
        """Allow tuple unpacking: `logits, loss = output`."""
        yield self.logits
        yield self.loss


class TransformerLM(nn.Module):
    """
    Baseline Decoder-only Transformer Language Model for ATLAS-PF.

    Architecture:
      Token IDs -> Token Embedding + Position Embedding
      -> Transformer Block x num_layers
      -> Final RMSNorm
      -> LM Head
      -> Next-token prediction CrossEntropyLoss
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embed_pos = nn.Embedding(config.max_sequence_length, config.hidden_size)

        self.layers = nn.ModuleList(
            [TransformerBlock(config, layer_idx=i) for i in range(config.num_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """Initialize weights with standard normal distribution."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_attentions: bool = False,
    ) -> TransformerOutput:
        """
        Forward pass for next-token prediction language modeling.

        Args:
            input_ids: (batch_size, seq_len) token IDs
            targets: Optional (batch_size, seq_len) target token IDs
            return_attentions: If True, returns attention weights for all layers

        Returns:
            TransformerOutput with logits, optional loss, and optional attentions
        """
        batch_size, seq_len = input_ids.shape

        if seq_len > self.config.max_sequence_length:
            raise ValueError(
                f"Input sequence length {seq_len} exceeds maximum sequence length "
                f"{self.config.max_sequence_length}"
            )

        positions = torch.arange(0, seq_len, dtype=torch.long, device=input_ids.device)

        # Token + Position Embeddings
        hidden_states = self.embed_tokens(input_ids) + self.embed_pos(positions)

        all_attentions: Optional[List[torch.Tensor]] = [] if return_attentions else None

        # Transformer blocks
        for layer in self.layers:
            hidden_states, attn_weights = layer(
                hidden_states, return_attn_weights=return_attentions
            )
            if return_attentions and attn_weights is not None:
                all_attentions.append(attn_weights)

        # Final normalization
        hidden_states = self.norm(hidden_states)

        # LM Head logits
        logits = self.lm_head(hidden_states)

        # Compute next-token prediction loss if targets provided
        loss: Optional[torch.Tensor] = None
        if targets is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_targets = targets[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_targets.view(-1),
                ignore_index=-100,
            )

        return TransformerOutput(
            logits=logits,
            loss=loss,
            attentions=all_attentions,
        )

    def count_parameters(self) -> Dict[str, Any]:
        """
        Compute an exact, dynamic parameter breakdown of the model.
        """
        token_emb_params = sum(p.numel() for p in self.embed_tokens.parameters())
        pos_emb_params = sum(p.numel() for p in self.embed_pos.parameters())
        total_emb_params = token_emb_params + pos_emb_params

        layer_breakdowns = []
        total_attn_params = 0
        total_mlp_params = 0
        total_layer_norm_params = 0

        for i, layer in enumerate(self.layers):
            attn_breakdown = layer.attn.parameter_breakdown()
            mlp_breakdown = layer.mlp.parameter_breakdown()
            attn_norm_params = sum(p.numel() for p in layer.attn_norm.parameters())
            mlp_norm_params = sum(p.numel() for p in layer.mlp_norm.parameters())
            layer_norm_params = attn_norm_params + mlp_norm_params

            total_attn_params += attn_breakdown["total"]
            total_mlp_params += mlp_breakdown["total"]
            total_layer_norm_params += layer_norm_params

            layer_breakdowns.append(
                {
                    "layer_idx": i,
                    "attention": attn_breakdown,
                    "mlp": mlp_breakdown,
                    "norm": {
                        "attn_norm": attn_norm_params,
                        "mlp_norm": mlp_norm_params,
                        "total": layer_norm_params,
                    },
                    "total": attn_breakdown["total"]
                    + mlp_breakdown["total"]
                    + layer_norm_params,
                }
            )

        final_norm_params = sum(p.numel() for p in self.norm.parameters())
        total_norm_params = total_layer_norm_params + final_norm_params

        if self.config.tie_word_embeddings:
            lm_head_params = 0  # Tied to embed_tokens
        else:
            lm_head_params = sum(p.numel() for p in self.lm_head.parameters())

        total_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)

        mlp_pct_total = (
            (total_mlp_params / total_trainable * 100.0) if total_trainable > 0 else 0.0
        )
        non_emb_params = total_trainable - total_emb_params
        mlp_pct_non_emb = (
            (total_mlp_params / non_emb_params * 100.0) if non_emb_params > 0 else 0.0
        )

        fp32_bytes = total_trainable * 4
        fp16_bytes = total_trainable * 2

        return {
            "token_embedding": token_emb_params,
            "position_embedding": pos_emb_params,
            "total_embedding": total_emb_params,
            "layers": layer_breakdowns,
            "total_attention": total_attn_params,
            "total_mlp": total_mlp_params,
            "total_norm": total_norm_params,
            "final_norm": final_norm_params,
            "lm_head": lm_head_params,
            "total_trainable": total_trainable,
            "non_embedding_parameters": non_emb_params,
            "mlp_percentage_total": mlp_pct_total,
            "mlp_percentage_non_embedding": mlp_pct_non_emb,
            "memory_fp32_mb": fp32_bytes / (1024 * 1024),
            "memory_fp16_mb": fp16_bytes / (1024 * 1024),
        }
