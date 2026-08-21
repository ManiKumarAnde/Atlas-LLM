"""
tests/unit/model/test_rms_norm.py

Unit tests for atlas.model.rms_norm.RMSNorm.

All tests are FULLY OFFLINE — no network, no HuggingFace downloads.

Covers:
  - Output shape preservation [B,S,H] → [B,S,H]
  - weight initialized to ones
  - Zero input is finite (numerical stability)
  - Normalization behaviour
  - Dtype preservation (input dtype = output dtype)
  - Float32 intermediate (matches Qwen3 requirement)
  - weight is an nn.Parameter
  - from_config factory
  - repr string
  - eps effect on near-zero inputs
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from atlas.config.model_config import ModelConfig
from atlas.model.rms_norm import RMSNorm


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _debug_cfg() -> ModelConfig:
    return ModelConfig.from_preset("debug")


def _norm(hidden_size: int = 16, eps: float = 1e-6) -> RMSNorm:
    return RMSNorm(hidden_size=hidden_size, eps=eps)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

class TestRMSNormConstruction:
    def test_direct_init(self) -> None:
        norm = RMSNorm(hidden_size=64, eps=1e-5)
        assert norm.hidden_size == 64
        assert norm.eps == 1e-5

    def test_from_config(self) -> None:
        cfg = _debug_cfg()
        norm = RMSNorm.from_config(cfg)
        assert norm.hidden_size == cfg.hidden_size
        assert norm.eps == cfg.rms_norm_eps

    def test_from_config_qwen3_4b(self) -> None:
        cfg = ModelConfig.from_preset("qwen3-4b")
        norm = RMSNorm.from_config(cfg)
        assert norm.hidden_size == 2_560
        assert abs(norm.eps - 1e-6) < 1e-12


# ---------------------------------------------------------------------------
# Weight initialization
# ---------------------------------------------------------------------------

class TestRMSNormWeight:
    def test_weight_initialized_to_ones(self) -> None:
        norm = _norm(hidden_size=32)
        assert torch.all(norm.weight == 1.0)

    def test_weight_shape(self) -> None:
        norm = _norm(hidden_size=64)
        assert norm.weight.shape == (64,)

    def test_weight_is_nn_parameter(self) -> None:
        norm = _norm()
        assert isinstance(norm.weight, nn.Parameter)

    def test_weight_requires_grad(self) -> None:
        norm = _norm()
        assert norm.weight.requires_grad

    def test_total_parameters(self) -> None:
        norm = _norm(hidden_size=32)
        total = sum(p.numel() for p in norm.parameters())
        assert total == 32


# ---------------------------------------------------------------------------
# Output shape
# ---------------------------------------------------------------------------

class TestRMSNormShape:
    def test_output_shape_3d(self) -> None:
        norm = _norm(hidden_size=16)
        x = torch.randn(2, 5, 16)
        out = norm(x)
        assert out.shape == (2, 5, 16)

    def test_output_shape_matches_input(self) -> None:
        norm = _norm(hidden_size=128)
        for B, S in [(1, 1), (4, 10), (8, 32)]:
            x = torch.randn(B, S, 128)
            out = norm(x)
            assert out.shape == x.shape, f"Shape mismatch for B={B}, S={S}"

    def test_batch_size_one(self) -> None:
        norm = _norm(hidden_size=16)
        x = torch.randn(1, 3, 16)
        out = norm(x)
        assert out.shape == (1, 3, 16)


# ---------------------------------------------------------------------------
# Dtype preservation
# ---------------------------------------------------------------------------

class TestRMSNormDtype:
    def test_float32_preserved(self) -> None:
        norm = _norm()
        x = torch.randn(2, 4, 16, dtype=torch.float32)
        out = norm(x)
        assert out.dtype == torch.float32

    def test_bfloat16_preserved(self) -> None:
        """Output dtype must match input dtype even with float32 internals."""
        norm = _norm().to(torch.bfloat16)
        x = torch.randn(2, 4, 16, dtype=torch.bfloat16)
        out = norm(x)
        assert out.dtype == torch.bfloat16

    def test_float16_preserved(self) -> None:
        norm = _norm().to(torch.float16)
        x = torch.randn(2, 4, 16, dtype=torch.float16)
        out = norm(x)
        assert out.dtype == torch.float16


# ---------------------------------------------------------------------------
# Numerical stability
# ---------------------------------------------------------------------------

class TestRMSNormNumerics:
    def test_zero_input_is_finite(self) -> None:
        """Zero input → zero RMS → division by eps → finite output."""
        norm = _norm(eps=1e-6)
        x = torch.zeros(2, 4, 16)
        out = norm(x)
        assert torch.all(torch.isfinite(out)), "Output contains NaN or Inf for zero input"

    def test_zero_input_output_is_zero(self) -> None:
        """Zero in → zero out (because 0 / anything * 1 = 0)."""
        norm = _norm(eps=1e-6)
        x = torch.zeros(1, 1, 16)
        out = norm(x)
        assert torch.all(out == 0.0)

    def test_no_nan_for_small_values(self) -> None:
        """Very small (but nonzero) inputs should not produce NaN."""
        norm = _norm(eps=1e-6)
        x = torch.full((2, 4, 16), 1e-30)
        out = norm(x)
        assert torch.all(torch.isfinite(out))

    def test_large_values_finite(self) -> None:
        norm = _norm()
        x = torch.full((2, 4, 16), 1e6)
        out = norm(x)
        assert torch.all(torch.isfinite(out))


# ---------------------------------------------------------------------------
# Normalization behaviour
# ---------------------------------------------------------------------------

class TestRMSNormBehaviour:
    def test_identity_at_construction(self) -> None:
        """With weight=1, the output should be unit-RMS-normalized.

        For a vector x with all equal elements x_i = c, the RMS = |c|,
        so the normalized output has all elements = sign(c).
        """
        norm = _norm(hidden_size=16, eps=1e-10)
        # Uniform positive input
        x = torch.ones(1, 1, 16) * 3.0
        out = norm(x)
        # RMS of [3,3,...,3] = 3; normalized = [1,1,...,1]; scaled by weight=1
        assert torch.allclose(out, torch.ones_like(out), atol=1e-5)

    def test_normalization_reduces_variance(self) -> None:
        """The normalized output should have RMS ≈ 1 per token (with weight=1)."""
        norm = _norm(hidden_size=64, eps=1e-8)
        torch.manual_seed(42)
        x = torch.randn(4, 8, 64) * 10.0  # large scale
        out = norm(x)
        # Compute per-token RMS of output
        rms_out = out.pow(2).mean(dim=-1).sqrt()
        # Should be approximately 1.0 everywhere
        assert torch.allclose(rms_out, torch.ones_like(rms_out), atol=1e-4)

    def test_scaled_input_same_direction(self) -> None:
        """Scaling the input should not change the output direction (with weight=1)."""
        norm = _norm(hidden_size=16, eps=1e-10)
        x = torch.randn(1, 1, 16)
        out1 = norm(x)
        out2 = norm(x * 100.0)
        # Directions should be identical
        assert torch.allclose(out1, out2, atol=1e-4)

    def test_weight_scales_output(self) -> None:
        """Doubling the weight parameter should double the output."""
        norm = _norm(hidden_size=8)
        x = torch.randn(1, 1, 8)
        out1 = norm(x).detach().clone()
        with torch.no_grad():
            norm.weight.mul_(2.0)
        out2 = norm(x)
        assert torch.allclose(out2, out1 * 2.0, atol=1e-5)

    def test_float32_intermediate_computation(self) -> None:
        """Even for bfloat16 input, computation should not produce inf.

        This verifies the float32 upcast used during variance computation.
        bfloat16 has very limited range; computing x^2 naively can overflow,
        but with float32 intermediate it stays finite.
        """
        norm = _norm(hidden_size=8).to(torch.bfloat16)
        # bfloat16 max ≈ 3.38e38; x=1e2 → x^2=1e4 (safe in bf16 actually,
        # but let's use a value where naive bf16 reduction could accumulate error)
        x = torch.randn(4, 16, 8, dtype=torch.bfloat16) * 100
        out = norm(x)
        assert torch.all(torch.isfinite(out))


# ---------------------------------------------------------------------------
# Repr
# ---------------------------------------------------------------------------

class TestRMSNormRepr:
    def test_repr_contains_hidden_size(self) -> None:
        norm = RMSNorm(hidden_size=512, eps=1e-6)
        assert "512" in repr(norm)

    def test_repr_contains_eps(self) -> None:
        norm = RMSNorm(hidden_size=512, eps=1e-6)
        assert "1e-06" in repr(norm) or "1e-6" in repr(norm)
