"""
atlas.model.rms_norm — Root Mean Square Layer Normalization.

This module implements RMSNorm, the normalization layer used by Qwen3-4B
and most modern LLMs as a drop-in replacement for LayerNorm.

Mathematical definition
-----------------------
Given input x of shape [B, S, H]:

    rms  = sqrt(mean(x², dim=-1, keepdim=True) + eps)
    output = (x / rms) * weight

where ``weight`` [H] is a learnable per-dimension gain parameter, initialised
to ones so the layer is the identity map at construction time.

PyTorch's built-in nn.RMSNorm was added in PyTorch 2.4. This implementation
does NOT use it, ensuring compatibility with earlier versions used in
CPU-first environments.

Qwen3-4B reference (verified from official modeling_qwen3.py)
--------------------------------------------------------------
The Qwen3 implementation (Qwen3RMSNorm) casts the computation to float32
regardless of the input dtype to avoid precision loss during the variance
calculation, then casts the result back to the input dtype before multiplying
by the learnable weight.  Atlas mirrors this behaviour exactly:

    input_dtype = x.dtype
    x_f32 = x.to(float32)
    variance = x_f32.pow(2).mean(dim=-1, keepdim=True)
    x_norm = x_f32 * torch.rsqrt(variance + eps)
    return weight * x_norm.to(input_dtype)

This means:
  - The intermediate computation is always float32 (no precision loss).
  - The output dtype matches the input dtype.
  - The weight multiplication is in input dtype.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from atlas.config.model_config import ModelConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    Normalises each token's hidden vector by its RMS, then scales by a
    learnable per-dimension weight.

    Parameters
    ----------
    hidden_size:
        The last dimension of the input tensor (``H``).
    eps:
        Small constant added to the variance for numerical stability.
        Use ``config.rms_norm_eps`` (Qwen3-4B: 1e-6).

    Attributes
    ----------
    weight:
        Learnable scale parameter ``[H]``, initialised to ones.
        An ``nn.Parameter``.

    Notes
    -----
    The intermediate variance calculation is always performed in float32
    to match Qwen3's behaviour and avoid precision loss at bfloat16.
    The output is cast back to the input dtype before the weight
    multiplication, so the output dtype always matches the input dtype.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: "ModelConfig") -> "RMSNorm":
        """Construct an ``RMSNorm`` from a ``ModelConfig``.

        Parameters
        ----------
        config:
            Uses ``config.hidden_size`` and ``config.rms_norm_eps``.

        Returns
        -------
        RMSNorm
        """
        return cls(hidden_size=config.hidden_size, eps=config.rms_norm_eps)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RMS normalisation followed by the learnable scale.

        Parameters
        ----------
        x:
            Input tensor. Shape ``[B, S, H]``, arbitrary float dtype.

        Returns
        -------
        torch.Tensor:
            Normalised and scaled tensor. Same shape and dtype as ``x``.

        Notes
        -----
        The variance is computed in float32 regardless of the input dtype
        (matching Qwen3RMSNorm). The result is cast back to ``x.dtype``
        before the weight multiplication.
        """
        input_dtype = x.dtype
        # Promote to float32 for the variance calculation (matches Qwen3).
        x_f32 = x.to(torch.float32)
        variance = x_f32.pow(2).mean(dim=-1, keepdim=True)
        x_normed = x_f32 * torch.rsqrt(variance + self.eps)
        # Cast back to input dtype before the weight (learnable scale).
        return self.weight * x_normed.to(input_dtype)

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return f"RMSNorm(hidden_size={self.hidden_size}, eps={self.eps})"
