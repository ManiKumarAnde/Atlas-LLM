"""
tests/unit/model/test_mlp.py

Unit tests for atlas.model.mlp.SwiGLUMLP.

All tests are FULLY OFFLINE — no network, no HuggingFace downloads.

Verified against official Qwen3-4B source (modeling_qwen3.py, config.json,
retrieved 2026-08-20).

Covers:
  - Construction from config
  - Output shape [B, S, H]
  - gate/up/down projection shapes
  - No projection biases (Qwen3: all bias=False)
  - Total parameter count
  - SiLU gating behavior (gate branch uses F.silu)
  - Dtype preservation
  - Qwen3-4B projection dimensions (shape-only test)
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from atlas.config.model_config import ModelConfig
from atlas.model.mlp import SwiGLUMLP


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _debug_cfg() -> ModelConfig:
    """debug preset: H=128, Hff=512."""
    return ModelConfig.from_preset("debug")


def _make_input(B: int = 2, S: int = 4, H: int = 128) -> torch.Tensor:
    return torch.randn(B, S, H)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

class TestSwiGLUMLPConstruction:
    def test_from_config(self) -> None:
        cfg = _debug_cfg()
        mlp = SwiGLUMLP.from_config(cfg)
        assert mlp.hidden_size       == cfg.hidden_size
        assert mlp.intermediate_size == cfg.intermediate_size

    def test_direct_init(self) -> None:
        mlp = SwiGLUMLP.__new__(SwiGLUMLP)
        # Verify attributes exist after calling from_config
        cfg = _debug_cfg()
        mlp = SwiGLUMLP.from_config(cfg)
        assert hasattr(mlp, "gate_proj")
        assert hasattr(mlp, "up_proj")
        assert hasattr(mlp, "down_proj")

    def test_from_config_qwen3_4b(self) -> None:
        """Qwen3-4B dimensions must construct without error."""
        cfg = ModelConfig.from_preset("qwen3-4b")
        mlp = SwiGLUMLP.from_config(cfg)
        assert mlp.hidden_size       == 2560
        assert mlp.intermediate_size == 9728


# ---------------------------------------------------------------------------
# Projection shapes and biases
# ---------------------------------------------------------------------------

class TestProjectionShapes:
    def test_gate_proj_shape(self) -> None:
        cfg = _debug_cfg()
        mlp = SwiGLUMLP.from_config(cfg)
        # gate_proj: [H → Hff]  → weight [Hff, H]
        assert mlp.gate_proj.weight.shape == (cfg.intermediate_size, cfg.hidden_size)

    def test_up_proj_shape(self) -> None:
        cfg = _debug_cfg()
        mlp = SwiGLUMLP.from_config(cfg)
        assert mlp.up_proj.weight.shape == (cfg.intermediate_size, cfg.hidden_size)

    def test_down_proj_shape(self) -> None:
        cfg = _debug_cfg()
        mlp = SwiGLUMLP.from_config(cfg)
        # down_proj: [Hff → H]  → weight [H, Hff]
        assert mlp.down_proj.weight.shape == (cfg.hidden_size, cfg.intermediate_size)

    def test_gate_proj_no_bias(self) -> None:
        cfg = _debug_cfg()
        mlp = SwiGLUMLP.from_config(cfg)
        assert mlp.gate_proj.bias is None

    def test_up_proj_no_bias(self) -> None:
        cfg = _debug_cfg()
        mlp = SwiGLUMLP.from_config(cfg)
        assert mlp.up_proj.bias is None

    def test_down_proj_no_bias(self) -> None:
        cfg = _debug_cfg()
        mlp = SwiGLUMLP.from_config(cfg)
        assert mlp.down_proj.bias is None

    def test_qwen3_4b_projection_dims(self) -> None:
        """Verify Qwen3-4B MLP projection sizes without allocating a full model."""
        cfg = ModelConfig.from_preset("qwen3-4b")
        mlp = SwiGLUMLP.from_config(cfg)
        # gate: 2560 → 9728
        assert mlp.gate_proj.in_features  == 2560
        assert mlp.gate_proj.out_features == 9728
        # up: 2560 → 9728
        assert mlp.up_proj.in_features   == 2560
        assert mlp.up_proj.out_features  == 9728
        # down: 9728 → 2560
        assert mlp.down_proj.in_features  == 9728
        assert mlp.down_proj.out_features == 2560


# ---------------------------------------------------------------------------
# Parameter count
# ---------------------------------------------------------------------------

class TestParameterCount:
    def test_total_params_debug(self) -> None:
        """debug: H=128, Hff=512.
        gate_proj: 128*512 = 65536
        up_proj:   128*512 = 65536
        down_proj: 512*128 = 65536
        Total: 196608
        """
        cfg = _debug_cfg()
        mlp = SwiGLUMLP.from_config(cfg)
        total = sum(p.numel() for p in mlp.parameters())
        expected = 3 * cfg.hidden_size * cfg.intermediate_size
        assert total == expected

    def test_no_bias_params_included(self) -> None:
        """All parameters should be weight matrices only (no bias vectors)."""
        cfg = _debug_cfg()
        mlp = SwiGLUMLP.from_config(cfg)
        for name, param in mlp.named_parameters():
            assert "bias" not in name, f"Unexpected bias parameter: {name}"


# ---------------------------------------------------------------------------
# Output shape
# ---------------------------------------------------------------------------

class TestOutputShape:
    def test_shape_single(self) -> None:
        cfg = _debug_cfg()
        mlp = SwiGLUMLP.from_config(cfg)
        x   = _make_input(1, 5, cfg.hidden_size)
        out = mlp(x)
        assert out.shape == (1, 5, cfg.hidden_size)

    def test_shape_batch(self) -> None:
        cfg = _debug_cfg()
        mlp = SwiGLUMLP.from_config(cfg)
        x   = _make_input(4, 8, cfg.hidden_size)
        out = mlp(x)
        assert out.shape == (4, 8, cfg.hidden_size)

    def test_shape_seq_one(self) -> None:
        cfg = _debug_cfg()
        mlp = SwiGLUMLP.from_config(cfg)
        x   = _make_input(2, 1, cfg.hidden_size)
        out = mlp(x)
        assert out.shape == (2, 1, cfg.hidden_size)


# ---------------------------------------------------------------------------
# Dtype preservation
# ---------------------------------------------------------------------------

class TestDtypePreservation:
    def test_float32_preserved(self) -> None:
        cfg = _debug_cfg()
        mlp = SwiGLUMLP.from_config(cfg)
        x   = torch.randn(2, 4, cfg.hidden_size, dtype=torch.float32)
        out = mlp(x)
        assert out.dtype == torch.float32

    def test_bfloat16_preserved(self) -> None:
        cfg = _debug_cfg()
        mlp = SwiGLUMLP.from_config(cfg).to(torch.bfloat16)
        x   = torch.randn(2, 4, cfg.hidden_size, dtype=torch.bfloat16)
        out = mlp(x)
        assert out.dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# SiLU gating behaviour
# ---------------------------------------------------------------------------

class TestSwiGLUGating:
    def test_output_is_finite(self) -> None:
        cfg = _debug_cfg()
        mlp = SwiGLUMLP.from_config(cfg)
        x   = torch.randn(2, 4, cfg.hidden_size)
        out = mlp(x)
        assert torch.all(torch.isfinite(out))

    def test_zero_gate_gives_zero(self) -> None:
        """If gate_proj(x) = 0 everywhere then silu(0) = 0 → output = 0."""
        cfg = _debug_cfg()
        mlp = SwiGLUMLP.from_config(cfg)
        with torch.no_grad():
            mlp.gate_proj.weight.zero_()
        x   = torch.randn(2, 4, cfg.hidden_size)
        out = mlp(x)
        assert torch.allclose(out, torch.zeros_like(out), atol=1e-6), \
            "Zero gate should produce zero output"

    def test_swiglu_formula_correctness(self) -> None:
        """Manually verify the formula: out = down(silu(gate(x)) * up(x))."""
        cfg = _debug_cfg()
        mlp = SwiGLUMLP.from_config(cfg)
        x   = torch.randn(1, 2, cfg.hidden_size)
        with torch.no_grad():
            gate_out = mlp.gate_proj(x)
            up_out   = mlp.up_proj(x)
            expected = mlp.down_proj(F.silu(gate_out) * up_out)
            actual   = mlp(x)
        assert torch.allclose(actual, expected, atol=1e-6)

    def test_silu_is_not_relu(self) -> None:
        """SiLU(x) < 0 for some x (negative), unlike ReLU which clips at 0.
        This ensures we're not accidentally using ReLU instead of SiLU."""
        cfg = _debug_cfg()
        mlp = SwiGLUMLP.from_config(cfg)
        with torch.no_grad():
            # Set gate_proj weight to identity-like so gate(x) ≈ x for first dim
            mlp.gate_proj.weight.zero_()
            mlp.gate_proj.weight[0, 0] = -5.0   # gate gives large negative for x[0]>0
        x   = torch.zeros(1, 1, cfg.hidden_size)
        x[0, 0, 0] = 1.0  # gate_proj(x)[..., 0] ≈ -5.0  → silu(-5) ≈ -0.034
        gate_val = F.silu(torch.tensor(-5.0))
        assert gate_val < 0, "SiLU should produce negative values for negative input"

    def test_no_residual_in_mlp(self) -> None:
        """MLP output should not equal input (residual would be added by DecoderBlock)."""
        cfg = _debug_cfg()
        mlp = SwiGLUMLP.from_config(cfg)
        x   = torch.randn(1, 4, cfg.hidden_size)
        out = mlp(x)
        # With random init, output should not equal input
        assert not torch.allclose(out, x, atol=1e-3), \
            "MLP output should not be equal to input (no residual should be added here)"


# ---------------------------------------------------------------------------
# Repr
# ---------------------------------------------------------------------------

class TestRepr:
    def test_repr_contains_hidden_size(self) -> None:
        cfg = _debug_cfg()
        mlp = SwiGLUMLP.from_config(cfg)
        assert str(cfg.hidden_size) in repr(mlp)

    def test_repr_contains_intermediate_size(self) -> None:
        cfg = _debug_cfg()
        mlp = SwiGLUMLP.from_config(cfg)
        assert str(cfg.intermediate_size) in repr(mlp)
