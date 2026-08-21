"""
atlas.model.input_prep — Input preparation for the Atlas transformer.

This module converts tokenized text (``EncodedBatch``) into the three tensors
required at the beginning of every forward pass:

    input_ids       [B, S]  torch.long
    attention_mask  [B, S]  torch.long
    position_ids    [B, S]  torch.long

These tensors conform to the Atlas frozen tensor conventions defined in
``atlas.core.tensor_spec``.

Design
------
``InputBatch`` is an immutable dataclass that holds the three tensors as
a single unit. It is the canonical input type for the Atlas decoder forward
pass (Phase 1+).

``prepare_inputs`` is a pure function: given an ``EncodedBatch`` and a
``ModelConfig``, it constructs and validates an ``InputBatch``.

Position IDs
------------
For a fresh (non-cached) prompt:

    position_ids[b, i] = i   for all b in [0, B), i in [0, S)

Padding positions receive position_id = 0 (they will be masked out by
the attention mask anyway). This matches Qwen3's standard practice.

KV-cache extension
------------------
The API is intentionally extensible. A ``past_length`` parameter allows
the caller to shift position IDs for autoregressive decoding:

    position_ids[b, i] = past_length + i

This covers the single-token decode step without requiring a separate API.

Sequence length guard
---------------------
``prepare_inputs`` checks that the sequence length does not exceed
``config.max_seq_len``. If it does, it raises ``SequenceLengthError``
rather than silently passing an invalid tensor to the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from atlas.core.exceptions import AtlasError
from atlas.core.tensor_spec import validate_tensor_shape

if TYPE_CHECKING:
    from atlas.config.model_config import ModelConfig
    from atlas.model.tokenizer import EncodedBatch


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------

class SequenceLengthError(AtlasError):
    """Raised when input exceeds the model's maximum sequence length.

    Parameters
    ----------
    seq_len:
        The actual sequence length in the batch.
    max_seq_len:
        The maximum allowed sequence length from ``ModelConfig``.
    """

    def __init__(self, seq_len: int, max_seq_len: int) -> None:
        self.seq_len = seq_len
        self.max_seq_len = max_seq_len
        super().__init__(
            f"Input sequence length ({seq_len}) exceeds "
            f"ModelConfig.max_seq_len ({max_seq_len}). "
            f"Truncate the input or increase max_seq_len."
        )


# ---------------------------------------------------------------------------
# InputBatch — canonical model input container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InputBatch:
    """Immutable container for the three tensors required by the Atlas decoder.

    All three tensors share the same shape ``[batch, seq]`` and dtype
    ``torch.long``.

    Attributes
    ----------
    input_ids:
        Token IDs. Shape ``[B, S]``, dtype ``torch.long``.
        Values in ``[0, vocab_size)``. Padding positions contain
        ``pad_token_id``.
    attention_mask:
        Binary mask. Shape ``[B, S]``, dtype ``torch.long``.
        ``1`` = real token position, ``0`` = padding position.
    position_ids:
        Absolute positions for RoPE. Shape ``[B, S]``, dtype ``torch.long``.
        For a fresh prompt: ``[0, 1, 2, ..., S-1]`` broadcast across batch.
        Padding positions receive ``0`` (masked out by attention_mask).

    Notes
    -----
    Do not construct ``InputBatch`` directly. Use ``prepare_inputs`` so that
    TensorSpec validation is applied automatically.
    """

    input_ids: torch.Tensor       # [B, S]  torch.long
    attention_mask: torch.Tensor  # [B, S]  torch.long
    position_ids: torch.Tensor    # [B, S]  torch.long

    @property
    def batch_size(self) -> int:
        """Number of sequences in the batch."""
        return self.input_ids.shape[0]

    @property
    def seq_len(self) -> int:
        """Padded sequence length."""
        return self.input_ids.shape[1]

    @property
    def device(self) -> torch.device:
        """Device of the tensors (all three share the same device)."""
        return self.input_ids.device

    def __repr__(self) -> str:
        return (
            f"InputBatch("
            f"batch_size={self.batch_size}, "
            f"seq_len={self.seq_len}, "
            f"device={self.device}"
            f")"
        )


# ---------------------------------------------------------------------------
# Public factory function
# ---------------------------------------------------------------------------

def prepare_inputs(
    encoded: "EncodedBatch",
    config: "ModelConfig",
    *,
    device: str | torch.device = "cpu",
    past_length: int = 0,
) -> InputBatch:
    """Convert an ``EncodedBatch`` into a validated ``InputBatch``.

    This is the single entry point for turning tokenized text into the
    tensors expected by the Atlas decoder forward pass.

    Parameters
    ----------
    encoded:
        A padded ``EncodedBatch`` produced by ``AtlasTokenizer.encode_batch``.
    config:
        The ``ModelConfig`` for this run. Used to check ``max_seq_len``.
    device:
        Target device for the output tensors. Default ``"cpu"``.
    past_length:
        Number of already-processed tokens (for incremental decoding).
        Set to ``0`` for a fresh (non-cached) prompt.
        Position IDs will be ``past_length + [0, 1, ..., S-1]``.

    Returns
    -------
    InputBatch:
        Validated, device-placed tensors ready for the decoder.

    Raises
    ------
    SequenceLengthError:
        If ``encoded.seq_len + past_length > config.max_seq_len``.
    """
    seq_len = encoded.seq_len
    total_len = seq_len + past_length

    if total_len > config.max_seq_len:
        raise SequenceLengthError(total_len, config.max_seq_len)

    device_ = torch.device(device)

    # ------------------------------------------------------------------
    # input_ids  [B, S]  torch.long
    # ------------------------------------------------------------------
    input_ids = torch.tensor(
        encoded.input_ids,
        dtype=torch.long,
        device=device_,
    )  # [B, S]

    # ------------------------------------------------------------------
    # attention_mask  [B, S]  torch.long
    # ------------------------------------------------------------------
    attention_mask = torch.tensor(
        encoded.attention_mask,
        dtype=torch.long,
        device=device_,
    )  # [B, S]

    # ------------------------------------------------------------------
    # position_ids  [B, S]  torch.long
    #
    # For a fresh prompt: [0, 1, ..., S-1] broadcast across the batch.
    # For incremental decode: [past_length, past_length+1, ..., past_length+S-1].
    # Padding positions get position 0 (they are masked out anyway).
    # ------------------------------------------------------------------
    positions = torch.arange(
        past_length,
        past_length + seq_len,
        dtype=torch.long,
        device=device_,
    ).unsqueeze(0).expand(encoded.batch_size, -1)  # [B, S]

    # Mask out padding positions → set their position_id to 0.
    # This matches Qwen3 practice and avoids spurious RoPE values.
    position_ids = positions * attention_mask  # 0 where mask=0

    # ------------------------------------------------------------------
    # Validate tensor shapes against Atlas TensorSpec conventions
    # ------------------------------------------------------------------
    validate_tensor_shape(input_ids, "input_ids", strict=True)
    validate_tensor_shape(attention_mask, "attention_mask", strict=True)
    validate_tensor_shape(position_ids, "position_ids", strict=True)

    return InputBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
    )


# ---------------------------------------------------------------------------
# Convenience one-shot helper
# ---------------------------------------------------------------------------

def prepare_inputs_from_texts(
    texts: list[str],
    tokenizer: object,
    config: "ModelConfig",
    *,
    device: str | torch.device = "cpu",
    max_length: int | None = None,
    past_length: int = 0,
) -> InputBatch:
    """Tokenize *texts* and prepare model inputs in one call.

    This is a convenience wrapper around ``AtlasTokenizer.encode_batch``
    and ``prepare_inputs``. Useful for simple use-cases where you don't
    need access to the intermediate ``EncodedBatch``.

    Parameters
    ----------
    texts:
        Raw input strings.
    tokenizer:
        An ``AtlasTokenizer`` instance.
    config:
        ``ModelConfig`` for sequence length and vocab validation.
    device:
        Target device for output tensors.
    max_length:
        Optional hard cap on sequence length before ``max_seq_len`` check.
    past_length:
        Already-processed tokens (for incremental decode).

    Returns
    -------
    InputBatch
    """
    # Avoid circular import at module level — import locally.
    from atlas.model.tokenizer import AtlasTokenizer  # noqa: PLC0415

    if not isinstance(tokenizer, AtlasTokenizer):
        raise TypeError(
            f"Expected an AtlasTokenizer, got {type(tokenizer).__name__}."
        )

    # Effective max_length: respect both the caller's limit and the config cap
    effective_max: int | None = max_length
    if effective_max is None:
        effective_max = config.max_seq_len

    encoded = tokenizer.encode_batch(
        texts,
        max_length=effective_max,
        truncation=True,
    )

    return prepare_inputs(
        encoded,
        config,
        device=device,
        past_length=past_length,
    )
