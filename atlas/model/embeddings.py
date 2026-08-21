"""
atlas.model.embeddings — Token embedding lookup for Atlas.

This module implements the input embedding table: the first stage of the
Atlas transformer forward pass that converts integer token IDs into dense
floating-point vectors.

Design
------
``TokenEmbedding`` is a thin ``nn.Module`` wrapper around ``nn.Embedding``.
It reads all dimensions from ``ModelConfig`` and validates the output shape
against the Atlas ``TensorSpec`` convention.

Weight tying
------------
Weight tying (sharing the embedding weight with the LM head) is NOT done
here. Weight tying is a model-assembly concern and is handled by the final
``AtlasTransformer`` module (Phase 1 Run 2B). This module simply exposes
``self.weight`` so the outer model can tie it if needed.

Dtype
-----
The embedding weight adopts PyTorch's default module dtype, which can be
changed by the caller via ``module.to(dtype)``. No dtype is forced inside
this module. For CPU-first float32 inference this is the identity. For
Qwen3-4B bfloat16 inference, the caller applies ``.to(torch.bfloat16)``
after construction.

Qwen3-4B values (verified against official config)
----------------------------------------------------
  vocab_size    = 151_936
  hidden_size   = 2_560
  (no special embedding scaling — standard lookup, no sqrt(H) scaling)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from atlas.core.tensor_spec import validate_tensor_shape

if TYPE_CHECKING:
    from atlas.config.model_config import ModelConfig


class TokenEmbedding(nn.Module):
    """Token embedding lookup table for the Atlas decoder.

    Maps integer token IDs in ``[0, vocab_size)`` to dense hidden-state
    vectors of size ``hidden_size``.

    Parameters
    ----------
    vocab_size:
        Number of tokens in the vocabulary. Must match ``ModelConfig.vocab_size``.
    hidden_size:
        Embedding (and model hidden) dimension. Must match ``ModelConfig.hidden_size``.

    Attributes
    ----------
    weight:
        The embedding matrix ``[vocab_size, hidden_size]``, an ``nn.Parameter``.
        Exposed so the outer model can tie it with the LM head weight.

    Notes
    -----
    Do not construct directly if you have a ``ModelConfig``; use
    ``TokenEmbedding.from_config(config)`` instead.
    """

    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self._embedding = nn.Embedding(vocab_size, hidden_size)

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: "ModelConfig") -> "TokenEmbedding":
        """Construct a ``TokenEmbedding`` from a ``ModelConfig``.

        Parameters
        ----------
        config:
            The ``ModelConfig`` describing the model architecture. Uses
            ``config.vocab_size`` and ``config.hidden_size``.

        Returns
        -------
        TokenEmbedding
        """
        return cls(vocab_size=config.vocab_size, hidden_size=config.hidden_size)

    # ------------------------------------------------------------------
    # Properties — expose the weight for potential tying
    # ------------------------------------------------------------------

    @property
    def weight(self) -> nn.Parameter:
        """The embedding weight matrix ``[vocab_size, hidden_size]``.

        This is an ``nn.Parameter`` (gradient-tracked). The outer model
        can assign ``lm_head.weight = embedding.weight`` to tie weights.
        """
        return self._embedding.weight  # type: ignore[return-value]

    @property
    def vocab_size(self) -> int:
        """Number of tokens in the embedding table."""
        return self._embedding.num_embeddings

    @property
    def hidden_size(self) -> int:
        """Embedding vector dimension."""
        return self._embedding.embedding_dim

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Look up token embeddings for a batch of token ID sequences.

        Parameters
        ----------
        input_ids:
            Integer token IDs. Shape ``[B, S]``, dtype ``torch.long``.
            Values must be in ``[0, vocab_size)``.

        Returns
        -------
        torch.Tensor:
            Dense embedding vectors. Shape ``[B, S, H]``, dtype = module dtype
            (default ``float32``; ``bfloat16`` for Qwen3-4B when the module
            has been moved with ``.to(torch.bfloat16)``).

        Raises
        ------
        TensorShapeError:
            If the output does not conform to the ``[B, S, H]`` Atlas convention.
        """
        embeddings = self._embedding(input_ids)  # [B, S, H]
        validate_tensor_shape(embeddings, "embeddings", strict=True)
        return embeddings

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"TokenEmbedding("
            f"vocab_size={self.vocab_size}, "
            f"hidden_size={self.hidden_size})"
        )
