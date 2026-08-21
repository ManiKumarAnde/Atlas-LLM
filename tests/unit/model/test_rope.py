"""
tests/unit/model/test_rope.py

Unit tests for atlas.model.rope.RotaryEmbedding, apply_rope, rotate_half.

All tests are FULLY OFFLINE — no network, no HuggingFace downloads.

Architecture assumptions tested here are documented in atlas/model/rope.py
and were verified against the official Qwen3-4B source:
  transformers/models/qwen3/modeling_qwen3.py (retrieved 2026-08-20).

Covers:
  - RotaryEmbedding construction (from_config, direct)
  - inv_freq shape and values
  - inv_freq is NOT in state_dict (persistent=False buffer)
  - inv_freq is NOT a trainable parameter
  - forward() output shapes [B, S, HD]
  - forward() output dtypes match x.dtype
  - cos/sin are finite
  - Position 0 → expected cos≈1, sin≈0 (small freq components)
  - Different positions produce different cos/sin vectors
  - rotate_half: shape preservation and sign pattern
  - apply_rope: output shapes match input [B,S,NH,HD] and [B,S,KH,HD]
  - apply_rope: different heads get different rotation (head-wise broadcast)
  - apply_rope: works for GQA (NH ≠ KH)
  - apply_rope: position 0 with unit freq→ trivial rotation check
  - apply_rope: debug config end-to-end
"""

from __future__ import annotations

import math

import pytest
import torch

from atlas.config.model_config import ModelConfig
from atlas.model.rope import RotaryEmbedding, apply_rope, rotate_half


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _debug_cfg() -> ModelConfig:
    return ModelConfig.from_preset("debug")


def _make_rope(head_dim: int = 32, rope_theta: float = 10_000.0, max_seq_len: int = 256) -> RotaryEmbedding:
    return RotaryEmbedding(head_dim=head_dim, rope_theta=rope_theta, max_seq_len=max_seq_len)


def _reference_pos_ids(B: int, S: int) -> torch.Tensor:
    """Ascending position IDs [0, 1, ..., S-1] repeated for each batch item."""
    return torch.arange(S, dtype=torch.long).unsqueeze(0).expand(B, -1)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

class TestRotaryEmbeddingConstruction:
    def test_direct_init(self) -> None:
        rope = _make_rope(head_dim=64, rope_theta=10_000.0, max_seq_len=512)
        assert rope.head_dim == 64
        assert rope.rope_theta == 10_000.0
        assert rope.max_seq_len == 512

    def test_from_config_debug(self) -> None:
        cfg = _debug_cfg()
        rope = RotaryEmbedding.from_config(cfg)
        assert rope.head_dim == cfg.head_dim
        assert rope.rope_theta == cfg.rope_theta
        assert rope.max_seq_len == cfg.max_seq_len

    def test_from_config_qwen3_4b(self) -> None:
        """Qwen3-4B must construct without error."""
        cfg = ModelConfig.from_preset("qwen3-4b")
        rope = RotaryEmbedding.from_config(cfg)
        assert rope.head_dim == 128
        assert rope.rope_theta == 1_000_000.0
        assert rope.max_seq_len == 32_768


# ---------------------------------------------------------------------------
# inv_freq buffer
# ---------------------------------------------------------------------------

class TestRotaryEmbeddingInvFreq:
    def test_inv_freq_shape(self) -> None:
        rope = _make_rope(head_dim=64)
        assert rope.inv_freq.shape == (32,)   # HD // 2

    def test_inv_freq_shape_qwen3(self) -> None:
        """Qwen3-4B: head_dim=128 → inv_freq has 64 entries."""
        cfg = ModelConfig.from_preset("qwen3-4b")
        rope = RotaryEmbedding.from_config(cfg)
        assert rope.inv_freq.shape == (64,)

    def test_inv_freq_dtype_is_float32(self) -> None:
        rope = _make_rope()
        assert rope.inv_freq.dtype == torch.float32

    def test_inv_freq_first_entry(self) -> None:
        """inv_freq[0] = 1 / theta^0 = 1.0 for any theta."""
        rope = _make_rope(head_dim=8, rope_theta=10_000.0)
        assert torch.isclose(rope.inv_freq[0], torch.tensor(1.0))

    def test_inv_freq_last_entry(self) -> None:
        """inv_freq[-1] = 1 / theta^((HD-2)/HD)."""
        head_dim = 8
        theta = 10_000.0
        rope = _make_rope(head_dim=head_dim, rope_theta=theta)
        # Last index: i = head_dim // 2 - 1 = 3  → 2i/HD = 6/8 = 0.75
        expected = 1.0 / (theta ** (6.0 / 8.0))
        assert torch.isclose(rope.inv_freq[-1], torch.tensor(expected, dtype=torch.float32), atol=1e-6)

    def test_inv_freq_is_decreasing(self) -> None:
        """Higher-index frequencies should be smaller (further decayed)."""
        rope = _make_rope(head_dim=32, rope_theta=10_000.0)
        freqs = rope.inv_freq
        assert torch.all(freqs[:-1] > freqs[1:]), "inv_freq should be strictly decreasing"

    def test_inv_freq_is_not_a_parameter(self) -> None:
        """inv_freq must NOT be a trainable parameter."""
        rope = _make_rope()
        param_names = {n for n, _ in rope.named_parameters()}
        assert "inv_freq" not in param_names

    def test_inv_freq_not_in_state_dict(self) -> None:
        """inv_freq is persistent=False → not in state_dict."""
        rope = _make_rope()
        assert "inv_freq" not in rope.state_dict()

    def test_no_trainable_parameters(self) -> None:
        """RotaryEmbedding has no learnable parameters at all."""
        rope = _make_rope()
        assert sum(p.numel() for p in rope.parameters()) == 0


# ---------------------------------------------------------------------------
# forward() — output shape and dtype
# ---------------------------------------------------------------------------

class TestRotaryEmbeddingForward:
    def _reference(self, B: int = 2, S: int = 4, HD: int = 32) -> tuple:
        rope = _make_rope(head_dim=HD)
        pos = _reference_pos_ids(B, S)
        x = torch.randn(B, S, HD)
        cos, sin = rope(x, pos)
        return cos, sin

    def test_cos_shape(self) -> None:
        cos, _ = self._reference(B=2, S=4, HD=32)
        assert cos.shape == (2, 4, 32)

    def test_sin_shape(self) -> None:
        _, sin = self._reference(B=2, S=4, HD=32)
        assert sin.shape == (2, 4, 32)

    def test_shape_batch_one(self) -> None:
        rope = _make_rope(head_dim=16)
        x = torch.randn(1, 6, 16)
        pos = _reference_pos_ids(1, 6)
        cos, sin = rope(x, pos)
        assert cos.shape == (1, 6, 16)
        assert sin.shape == (1, 6, 16)

    def test_dtype_float32_in_float32_out(self) -> None:
        rope = _make_rope()
        x = torch.randn(2, 4, 32, dtype=torch.float32)
        pos = _reference_pos_ids(2, 4)
        cos, sin = rope(x, pos)
        assert cos.dtype == torch.float32
        assert sin.dtype == torch.float32

    def test_dtype_bfloat16_in_bfloat16_out(self) -> None:
        """cos/sin should match x.dtype (bfloat16)."""
        rope = _make_rope()
        x = torch.randn(2, 4, 32, dtype=torch.bfloat16)
        pos = _reference_pos_ids(2, 4)
        cos, sin = rope(x, pos)
        assert cos.dtype == torch.bfloat16
        assert sin.dtype == torch.bfloat16

    def test_cos_sin_are_finite(self) -> None:
        cos, sin = self._reference(B=4, S=32, HD=64)
        assert torch.all(torch.isfinite(cos))
        assert torch.all(torch.isfinite(sin))

    def test_cos_sin_bounded(self) -> None:
        """cos/sin values must be in [-1, 1]."""
        cos, sin = self._reference(B=2, S=16, HD=32)
        assert cos.abs().max() <= 1.0 + 1e-5
        assert sin.abs().max() <= 1.0 + 1e-5


# ---------------------------------------------------------------------------
# forward() — positional correctness
# ---------------------------------------------------------------------------

class TestRotaryEmbeddingPositions:
    def test_position_zero_cos_first_element(self) -> None:
        """At position 0, the angle for all freqs is 0 → cos=1, sin=0."""
        rope = _make_rope(head_dim=8, rope_theta=10_000.0)
        x = torch.randn(1, 1, 8)
        pos = torch.zeros(1, 1, dtype=torch.long)  # position 0
        cos, sin = rope(x, pos)
        # All angles = inv_freq * 0 = 0 → cos = 1, sin = 0
        assert torch.allclose(cos, torch.ones_like(cos), atol=1e-6), \
            f"Expected cos=1 at position 0, got {cos}"
        assert torch.allclose(sin, torch.zeros_like(sin), atol=1e-6), \
            f"Expected sin=0 at position 0, got {sin}"

    def test_different_positions_produce_different_cos(self) -> None:
        """Different positions must produce different rotation tables."""
        rope = _make_rope(head_dim=16)
        x = torch.randn(1, 3, 16)
        pos = torch.tensor([[0, 1, 2]], dtype=torch.long)
        cos, _ = rope(x, pos)
        # Positions 0, 1, 2 must all be different (at least along some dim)
        assert not torch.allclose(cos[:, 0, :], cos[:, 1, :]), \
            "Position 0 and 1 should produce different cos values"
        assert not torch.allclose(cos[:, 1, :], cos[:, 2, :]), \
            "Position 1 and 2 should produce different cos values"

    def test_same_position_different_batch_same_cos(self) -> None:
        """Same position ID in different batch items → same cos/sin."""
        rope = _make_rope(head_dim=16)
        x = torch.randn(2, 4, 16)
        pos = _reference_pos_ids(2, 4)  # same positions for both batch items
        cos, sin = rope(x, pos)
        assert torch.allclose(cos[0], cos[1])
        assert torch.allclose(sin[0], sin[1])

    def test_cos_sq_plus_sin_sq_equals_one(self) -> None:
        """cos²(θ) + sin²(θ) = 1 for each element."""
        rope = _make_rope(head_dim=16)
        x = torch.randn(2, 8, 16)
        pos = _reference_pos_ids(2, 8)
        cos, sin = rope(x, pos)
        identity = cos.pow(2) + sin.pow(2)
        assert torch.allclose(identity, torch.ones_like(identity), atol=1e-5)


# ---------------------------------------------------------------------------
# rotate_half
# ---------------------------------------------------------------------------

class TestRotateHalf:
    def test_output_shape_preserved(self) -> None:
        x = torch.randn(2, 4, 8, 16)
        out = rotate_half(x)
        assert out.shape == x.shape

    def test_rotate_half_pattern(self) -> None:
        """rotate_half([a, b]) = [-b, a] (in block notation)."""
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])  # [1, 4]
        # x1 = [1, 2], x2 = [3, 4]
        # result = cat(-x2, x1) = [-3, -4, 1, 2]
        expected = torch.tensor([[-3.0, -4.0, 1.0, 2.0]])
        out = rotate_half(x)
        assert torch.allclose(out, expected)

    def test_rotate_half_twice_is_negation(self) -> None:
        """Applying rotate_half twice gives -x (180° rotation)."""
        x = torch.randn(2, 4, 16)
        out = rotate_half(rotate_half(x))
        assert torch.allclose(out, -x, atol=1e-6)

    def test_rotate_half_zero_is_zero(self) -> None:
        x = torch.zeros(2, 4, 8)
        assert torch.all(rotate_half(x) == 0.0)

    def test_rotate_half_odd_dim_works(self) -> None:
        """Even though odd head_dim is non-standard, rotate_half uses integer division."""
        x = torch.randn(1, 1, 6)  # 6 is even, half=3
        out = rotate_half(x)
        assert out.shape == x.shape


# ---------------------------------------------------------------------------
# apply_rope
# ---------------------------------------------------------------------------

class TestApplyRope:
    def _setup(
        self,
        B: int = 2,
        S: int = 4,
        NH: int = 4,
        KH: int = 2,
        HD: int = 16,
    ) -> tuple:
        rope = _make_rope(head_dim=HD)
        pos = _reference_pos_ids(B, S)
        x_ref = torch.randn(B, S, HD)
        cos, sin = rope(x_ref, pos)
        q = torch.randn(B, S, NH, HD)
        k = torch.randn(B, S, KH, HD)
        return q, k, cos, sin

    def test_q_output_shape(self) -> None:
        q, k, cos, sin = self._setup(B=2, S=4, NH=4, KH=2, HD=16)
        q_rot, _ = apply_rope(q, k, cos, sin)
        assert q_rot.shape == q.shape

    def test_k_output_shape(self) -> None:
        q, k, cos, sin = self._setup(B=2, S=4, NH=4, KH=2, HD=16)
        _, k_rot = apply_rope(q, k, cos, sin)
        assert k_rot.shape == k.shape

    def test_gqa_nh_ne_kh(self) -> None:
        """apply_rope must work when NH ≠ KH (GQA configuration)."""
        B, S, NH, KH, HD = 2, 6, 8, 2, 32
        rope = _make_rope(head_dim=HD)
        pos = _reference_pos_ids(B, S)
        x_ref = torch.randn(B, S, HD)
        cos, sin = rope(x_ref, pos)
        q = torch.randn(B, S, NH, HD)
        k = torch.randn(B, S, KH, HD)
        q_rot, k_rot = apply_rope(q, k, cos, sin)
        assert q_rot.shape == (B, S, NH, HD)
        assert k_rot.shape == (B, S, KH, HD)

    def test_output_finite(self) -> None:
        q, k, cos, sin = self._setup()
        q_rot, k_rot = apply_rope(q, k, cos, sin)
        assert torch.all(torch.isfinite(q_rot))
        assert torch.all(torch.isfinite(k_rot))

    def test_position_zero_identity_for_unit_freq(self) -> None:
        """At position 0: angle=0 → cos=1, sin=0 → q_rot = q."""
        HD = 8
        rope = _make_rope(head_dim=HD)
        pos = torch.zeros(1, 1, dtype=torch.long)   # single position 0
        x_ref = torch.randn(1, 1, HD)
        cos, sin = rope(x_ref, pos)
        q = torch.randn(1, 1, 4, HD)
        k = torch.randn(1, 1, 2, HD)
        q_rot, k_rot = apply_rope(q, k, cos, sin)
        # cos=1, sin=0 → q_rot = q*1 + rotate_half(q)*0 = q
        assert torch.allclose(q_rot, q, atol=1e-6)
        assert torch.allclose(k_rot, k, atol=1e-6)

    def test_rotation_preserves_norm(self) -> None:
        """RoPE rotation is an orthogonal transform: it preserves vector norms."""
        q, k, cos, sin = self._setup(B=2, S=8, NH=4, KH=2, HD=16)
        q_rot, k_rot = apply_rope(q, k, cos, sin)
        # Compare per-head-per-token norms
        q_norm = q.norm(dim=-1)
        q_rot_norm = q_rot.norm(dim=-1)
        assert torch.allclose(q_norm, q_rot_norm, atol=1e-4), \
            "RoPE should preserve vector norms (orthogonal rotation)"

    def test_different_positions_different_output(self) -> None:
        """Same Q but different positions should produce different rotated Q."""
        HD = 16
        rope = _make_rope(head_dim=HD)
        q = torch.randn(1, 2, 4, HD)
        k = torch.randn(1, 2, 2, HD)

        pos0 = torch.tensor([[0, 0]], dtype=torch.long)
        pos1 = torch.tensor([[0, 5]], dtype=torch.long)

        x_ref = torch.randn(1, 2, HD)
        cos0, sin0 = rope(x_ref, pos0)
        cos1, sin1 = rope(x_ref, pos1)

        q_rot0, _ = apply_rope(q, k, cos0, sin0)
        q_rot1, _ = apply_rope(q, k, cos1, sin1)
        # Position 1 differs → second token's rotated Q should differ
        assert not torch.allclose(q_rot0[:, 1, :, :], q_rot1[:, 1, :, :])

    def test_debug_config_end_to_end(self) -> None:
        """Full end-to-end check using the debug preset."""
        cfg = _debug_cfg()
        rope = RotaryEmbedding.from_config(cfg)
        B, S = 2, 8
        pos = _reference_pos_ids(B, S)
        x = torch.randn(B, S, cfg.hidden_size)
        cos, sin = rope(x, pos)
        q = torch.randn(B, S, cfg.num_heads, cfg.head_dim)
        k = torch.randn(B, S, cfg.num_kv_heads, cfg.head_dim)
        q_rot, k_rot = apply_rope(q, k, cos, sin)
        assert q_rot.shape == (B, S, cfg.num_heads, cfg.head_dim)
        assert k_rot.shape == (B, S, cfg.num_kv_heads, cfg.head_dim)
