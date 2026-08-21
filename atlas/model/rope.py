"""
atlas.model.rope — Rotary Positional Embedding (RoPE) for Atlas.

This module implements the exact RoPE variant used by Qwen3-4B, verified
from the official HuggingFace transformers source:
``src/transformers/models/qwen3/modeling_qwen3.py`` (retrieved 2026-08-20).

============================================================
QWEN3-4B ROPE — VERIFIED ASSUMPTIONS
============================================================

1. inv_freq formula
   -----------------
   inv_freq[i] = 1 / (rope_theta ** (2i / head_dim))
     for i in 0, 1, ..., head_dim//2 - 1

   Length of inv_freq: head_dim // 2

   Qwen3-4B:  rope_theta = 1_000_000,  head_dim = 128
     → inv_freq has 64 entries
     → frequencies span [theta^0 = 1, theta^(−127/128) ≈ 7.8e-7]

2. inv_freq is NOT in state_dict
   ------------------------------
   The HF implementation uses ``nn.Buffer(inv_freq, persistent=False)``.
   Non-persistent buffers are registered on the module (so they move with
   .to(device/dtype) calls) but are NOT saved in state_dict.
   This implementation matches that choice.

   Rationale: inv_freq is a deterministic function of config parameters.
   It does not need to be stored in checkpoints.

3. forward() input signature
   --------------------------
   forward(x, position_ids)
     x            : any tensor whose .device and .dtype are used
                    (HF uses the first hidden-state tensor; we use the
                    same convention — pass the embeddings or hidden_states)
     position_ids : [B, S]  torch.long

   Returns (cos, sin) both of shape [B, S, HD], in dtype=x.dtype.

4. freqs computation
   ------------------
   inv_freq_expanded : [B, HD//2, 1]
   position_ids_expanded : [B, 1, S]
   freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
         → [B, S, HD//2]
   emb   = cat(freqs, freqs, dim=-1)  → [B, S, HD]
   cos   = emb.cos(),  sin = emb.sin()

   Note: emb is computed in float32 (forced by .float() casts).
   cos/sin are then cast to x.dtype before return.

5. rotate_half (verified)
   -----------------------
   Splits the last dim exactly in half.
   rotate_half(x)[..., :HD//2] = -x[..., HD//2:]
   rotate_half(x)[..., HD//2:] =  x[..., :HD//2]

   i.e. rotate_half([a, b]) = [-b, a]  (in block notation)

6. apply_rope input shapes
   ------------------------
   The HF Qwen3 attention code transposes Q/K BEFORE calling apply_rotary:
     query_states shape: [B, NH, S, HD]   (head dim is last)
     key_states   shape: [B, KH, S, HD]

   The cos/sin output of the RoPE forward is [B, S, HD].
   apply_rotary_pos_emb unsqueezes at dim=1 → [B, 1, S, HD],
   which broadcasts across the head dim (NH or KH).

   Atlas external convention (from tensor_conventions.md):
     q [B, S, NH, HD]   k [B, S, KH, HD]
   (heads dim is at position 2, not 1)

   Therefore apply_rope in Atlas uses unsqueeze_dim=2 (not 1) to match
   the external convention. The calling attention module will transpose
   to [B, NH, S, HD] internally before SDPA.

7. attention_scaling
   ------------------
   For the default Qwen3-4B rope_type="default", attention_scaling = 1.0.
   The scaling factor multiplies cos/sin. We store it but for "default"
   rope it has no effect (1.0 × cos = cos).

8. Qwen3 also applies q_norm and k_norm (per-head RMSNorm on Q and K)
   AFTER projections but BEFORE RoPE is applied. Those belong to the
   attention module (Run 2B), not here.

============================================================
PUBLIC API
============================================================

  RotaryEmbedding.from_config(config)  → RotaryEmbedding
  rotary.forward(x, position_ids)      → (cos [B,S,HD], sin [B,S,HD])

  apply_rope(q, k, cos, sin)           → (q_rot, k_rot)
    q   [B, S, NH, HD]  (Atlas external convention)
    k   [B, S, KH, HD]
    cos [B, S, HD]
    sin [B, S, HD]

  rotate_half(x)                       → tensor same shape as x
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from atlas.config.model_config import ModelConfig


# ---------------------------------------------------------------------------
# rotate_half — verified against Qwen3 official source
# ---------------------------------------------------------------------------

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half of the last dimension of x.

    Splits the last dimension exactly in half and returns:
        [-x[..., HD//2:], x[..., :HD//2]]  (concatenated along last dim)

    This is the "rotate half" variant of RoPE, where pairs (x_i, x_{i+HD/2})
    are rotated by the corresponding frequency angle.

    Parameters
    ----------
    x:
        Any tensor whose last dimension is ``HD`` (must be even).

    Returns
    -------
    torch.Tensor:
        Same shape as ``x``.
    """
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


# ---------------------------------------------------------------------------
# apply_rope — module-free utility for applying cos/sin to Q and K
# ---------------------------------------------------------------------------

def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Rotary Position Embeddings to query and key tensors.

    This implements the standard RoPE rotation:
        q_rot = q * cos + rotate_half(q) * sin
        k_rot = k * cos + rotate_half(k) * sin

    Parameters
    ----------
    q:
        Query tensor. Shape ``[B, S, NH, HD]`` (Atlas external convention).
    k:
        Key tensor. Shape ``[B, S, KH, HD]`` (Atlas external convention).
    cos:
        Cosine table for the current positions. Shape ``[B, S, HD]``.
        Produced by ``RotaryEmbedding.forward()``.
    sin:
        Sine table for the current positions. Shape ``[B, S, HD]``.
        Produced by ``RotaryEmbedding.forward()``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]:
        ``(q_rot, k_rot)`` with the same shapes as the inputs.

    Notes
    -----
    cos/sin are unsqueezed at dim=2 → ``[B, S, 1, HD]`` to broadcast
    over the head count dimension (NH for q, KH for k).

    This matches the Atlas external Q/K convention ``[B, S, NH, HD]``
    where the head dimension is at position 2.  (The HF Qwen3 code uses
    the transposed ``[B, NH, S, HD]`` layout and unsqueezes at dim=1;
    those are mathematically equivalent — just a different layout choice.)
    """
    # Unsqueeze at dim=2 (heads dim) to broadcast: [B, S, HD] → [B, S, 1, HD]
    cos_ = cos.unsqueeze(2)  # [B, S, 1, HD]
    sin_ = sin.unsqueeze(2)  # [B, S, 1, HD]
    q_rot = (q * cos_) + (rotate_half(q) * sin_)
    k_rot = (k * cos_) + (rotate_half(k) * sin_)
    return q_rot, k_rot


# ---------------------------------------------------------------------------
# RotaryEmbedding
# ---------------------------------------------------------------------------

class RotaryEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE) for Atlas.

    Precomputes the ``inv_freq`` buffer at construction time. The ``cos``
    and ``sin`` tables are computed on-demand in ``forward()``, always in
    float32 (then cast to the requested dtype), matching Qwen3.

    Parameters
    ----------
    head_dim:
        Head dimension ``HD``. ``inv_freq`` has length ``HD // 2``.
        For Qwen3-4B: ``HD = 128``.
    rope_theta:
        Base for the inverse-frequency exponents.
        For Qwen3-4B: ``1_000_000.0``.
    max_seq_len:
        Maximum sequence length the model supports.
        Stored for reference; the implementation is not length-limited
        (position_ids may exceed this if the caller provides them).

    Buffers (non-persistent — NOT saved to state_dict)
    ---------------------------------------------------
    inv_freq:
        Shape ``[HD // 2]``, dtype ``float32``.
        Deterministic function of ``head_dim`` and ``rope_theta``.
        Declared with ``persistent=False`` to match Qwen3 and avoid
        redundant checkpoint storage.

        **Why non-persistent?** ``inv_freq`` can be perfectly reproduced
        from ``head_dim`` and ``rope_theta`` without any training. Saving
        it in state_dict would waste ~512 bytes (for HD=128) per layer
        checkpoint entry with zero benefit.

    Notes
    -----
    Use ``RotaryEmbedding.from_config(config)`` to construct from a
    ``ModelConfig``. Use ``forward()`` to get (cos, sin) tables.
    Use ``apply_rope()`` (module-level function) to rotate Q and K.
    """

    def __init__(
        self,
        head_dim: int,
        rope_theta: float,
        max_seq_len: int,
    ) -> None:
        super().__init__()

        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.max_seq_len = max_seq_len

        # Compute inv_freq in float32 (matches Qwen3 compute_default_rope_parameters).
        # inv_freq[i] = 1 / (rope_theta ** (2i / head_dim))  for i=0..HD//2-1
        inv_freq = 1.0 / (
            rope_theta
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )

        # Non-persistent: moves with .to(device) but is NOT saved in state_dict.
        # Matches Qwen3: nn.Buffer(inv_freq, persistent=False).
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: "ModelConfig") -> "RotaryEmbedding":
        """Construct ``RotaryEmbedding`` from a ``ModelConfig``.

        Parameters
        ----------
        config:
            Uses ``config.head_dim``, ``config.rope_theta``,
            and ``config.max_seq_len``.

        Returns
        -------
        RotaryEmbedding
        """
        return cls(
            head_dim=config.head_dim,
            rope_theta=config.rope_theta,
            max_seq_len=config.max_seq_len,
        )

    # ------------------------------------------------------------------
    # Forward — produce (cos, sin) tables for given position_ids
    # ------------------------------------------------------------------

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute RoPE cosine/sine tables for the given positions.

        Parameters
        ----------
        x:
            A reference tensor used for device placement and output dtype.
            Typically the current ``hidden_states`` or ``embeddings`` tensor.
            Only ``.device`` and ``.dtype`` are used — the values are ignored.
        position_ids:
            Absolute token positions. Shape ``[B, S]``, dtype ``torch.long``.
            Produced by ``prepare_inputs`` in Phase 1 Run 1.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]:
            ``(cos, sin)`` each of shape ``[B, S, HD]``, dtype ``x.dtype``.

        Algorithm (verified against Qwen3)
        -----------------------------------
        1. Expand inv_freq: [HD//2] → [B, HD//2, 1]
        2. Expand position_ids: [B, S] → [B, 1, S]
        3. freqs = (inv_freq_exp @ pos_exp).T  → [B, S, HD//2]
           (matrix multiply: for each batch item, each freq × each position)
        4. emb = cat(freqs, freqs, dim=-1)      → [B, S, HD]
           (duplicating gives the interleaved-equivalent rotation)
        5. cos/sin computed in float32, cast to x.dtype
        """
        # Both casts to .float() force float32 arithmetic (matches Qwen3).
        inv_freq_expanded = (
            self.inv_freq[None, :, None]           # [1, HD//2, 1]
            .float()
            .expand(position_ids.shape[0], -1, 1)  # [B, HD//2, 1]
            .to(x.device)
        )
        position_ids_expanded = position_ids[:, None, :].float()  # [B, 1, S]

        # freqs[b, s, i] = inv_freq[i] * position_ids[b, s]
        # matmul: [B, HD//2, 1] @ [B, 1, S] → [B, HD//2, S] → .T → [B, S, HD//2]
        freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)

        # Duplicate along last dim: [B, S, HD//2] → [B, S, HD]
        emb = torch.cat((freqs, freqs), dim=-1)

        cos = emb.cos().to(dtype=x.dtype)
        sin = emb.sin().to(dtype=x.dtype)

        return cos, sin

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"RotaryEmbedding("
            f"head_dim={self.head_dim}, "
            f"rope_theta={self.rope_theta}, "
            f"max_seq_len={self.max_seq_len})"
        )
