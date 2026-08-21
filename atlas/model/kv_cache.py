"""
atlas.model.kv_cache — Key-Value Cache for Autoregressive Inference.

This module implements the inference-time Key-Value (KV) cache for Atlas,
enabling O(1) computation per generated token by caching previously computed
Key and Value head activations across Transformer decoder layers.

Tensor Layout & GQA Conventions
--------------------------------
Conforming to ``atlas.core.tensor_spec`` (frozen convention):
  - ``K`` cache shape per layer: ``[B, KH, S_cached, HD]``
  - ``V`` cache shape per layer: ``[B, KH, S_cached, HD]``

Where:
  - ``B``: Batch size
  - ``KH``: Number of Key/Value heads (``num_kv_heads``, e.g. 8 for Qwen3-4B)
  - ``S_cached``: Number of accumulated sequence tokens
  - ``HD``: Head dimension (``head_dim``, e.g. 128 for Qwen3-4B)

CRITICAL GQA RULE:
  The cache stores only the original ``num_kv_heads`` ($KH$), NOT the query
  head count ($NH$). Grouped Query Attention (GQA) head repetition from
  $KH \rightarrow NH$ happens strictly at runtime during attention score
  computation, saving massive memory during inference.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from atlas.core.tensor_spec import validate_tensor_shape

if TYPE_CHECKING:
    from atlas.config.model_config import ModelConfig


class KVCache:
    """Multi-layer Key-Value activation cache for incremental decoding.

    Maintains a list of $(K, V)$ tensor pairs, one per decoder layer.

    Parameters
    ----------
    num_layers:
        Total number of decoder blocks in the model (``config.num_layers``).
    """

    def __init__(self, num_layers: int) -> None:
        self.num_layers = num_layers
        self._key_cache: list[torch.Tensor | None] = [None] * num_layers
        self._value_cache: list[torch.Tensor | None] = [None] * num_layers

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: "ModelConfig") -> "KVCache":
        """Construct an empty ``KVCache`` from a ``ModelConfig``."""
        return cls(num_layers=config.num_layers)

    # ------------------------------------------------------------------
    # Cache Access & Mutation
    # ------------------------------------------------------------------

    def update(
        self,
        layer_idx: int,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append newly computed K/V states to the cache for a given layer.

        Parameters
        ----------
        layer_idx:
            Zero-indexed layer index in ``[0, num_layers)``.
        key_states:
            New key activations. Shape ``[B, KH, S_new, HD]``.
        value_states:
            New value activations. Shape ``[B, KH, S_new, HD]``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]:
            Full concatenated ``(K_all, V_all)`` each of shape ``[B, KH, S_total, HD]``.
        """
        if layer_idx < 0 or layer_idx >= self.num_layers:
            raise IndexError(
                f"Layer index {layer_idx} out of range for KVCache with {self.num_layers} layers."
            )

        if self._key_cache[layer_idx] is None:
            # First insertion for this layer (e.g. prompt prefill)
            self._key_cache[layer_idx] = key_states
            self._value_cache[layer_idx] = value_states
        else:
            # Concatenate along the sequence dimension (dim=2)
            self._key_cache[layer_idx] = torch.cat(
                [self._key_cache[layer_idx], key_states], dim=2
            )
            self._value_cache[layer_idx] = torch.cat(
                [self._value_cache[layer_idx], value_states], dim=2
            )

        k_out = self._key_cache[layer_idx]
        v_out = self._value_cache[layer_idx]
        assert k_out is not None and v_out is not None

        validate_tensor_shape(k_out, "kv_cache_k", strict=True)
        validate_tensor_shape(v_out, "kv_cache_v", strict=True)

        return k_out, v_out

    def get(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Retrieve the cached (K, V) states for a given layer without modifying."""
        if self._key_cache[layer_idx] is None:
            return None
        k = self._key_cache[layer_idx]
        v = self._value_cache[layer_idx]
        assert k is not None and v is not None
        return k, v

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Return the number of cached sequence tokens for the given layer."""
        if self._key_cache[layer_idx] is None:
            return 0
        return self._key_cache[layer_idx].shape[2]  # [B, KH, S, HD]

    def clear(self) -> None:
        """Clear all cached tensors."""
        self._key_cache = [None] * self.num_layers
        self._value_cache = [None] * self.num_layers

    # ------------------------------------------------------------------
    # Properties & Magic Methods
    # ------------------------------------------------------------------

    @property
    def is_empty(self) -> bool:
        """True if no tokens are currently cached in layer 0."""
        return self._key_cache[0] is None

    def __len__(self) -> int:
        """Return the current cached sequence length in layer 0."""
        return self.get_seq_length(0)

    def __repr__(self) -> str:
        return (
            f"KVCache(num_layers={self.num_layers}, "
            f"cached_seq_len={len(self)}, "
            f"is_empty={self.is_empty})"
        )
