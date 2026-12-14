"""
Unit tests for SwiGLU MLP baseline module.
"""

import pytest
import torch
import torch.nn.functional as F

try:
    from model.config import ModelConfig
    from model.mlp import SwiGLU
except ImportError:
    from atlas_pf.model.config import ModelConfig
    from atlas_pf.model.mlp import SwiGLU


@pytest.fixture
def base_config() -> ModelConfig:
    return ModelConfig(
        hidden_size=256,
        ffn_hidden_size=1024,
        dropout=0.0,
    )


def test_swiglu_output_shape(base_config: ModelConfig) -> None:
    """Test output shape of SwiGLU."""
    mlp = SwiGLU(base_config)
    batch_size, seq_len = 3, 12
    x = torch.randn(batch_size, seq_len, base_config.hidden_size)

    out = mlp(x)
    assert out.shape == (batch_size, seq_len, base_config.hidden_size)


def test_swiglu_computation_math(base_config: ModelConfig) -> None:
    """Verify exact mathematical computation of SwiGLU."""
    mlp = SwiGLU(base_config)
    mlp.eval()

    batch_size, seq_len = 2, 4
    x = torch.randn(batch_size, seq_len, base_config.hidden_size)

    with torch.no_grad():
        actual_out = mlp(x)

        # Manual computation
        gate = F.silu(mlp.gate_proj(x))
        up = mlp.up_proj(x)
        expected_out = mlp.down_proj(gate * up)

    assert torch.allclose(actual_out, expected_out, atol=1e-6)


def test_swiglu_parameter_count(base_config: ModelConfig) -> None:
    """Verify exact parameter counts for gate, up, down projections."""
    mlp = SwiGLU(base_config)
    breakdown = mlp.parameter_breakdown()

    expected_gate = 256 * 1024  # 262,144
    expected_up = 256 * 1024    # 262,144
    expected_down = 1024 * 256  # 262,144
    expected_total = expected_gate + expected_up + expected_down  # 786,432

    assert breakdown["gate_proj"] == expected_gate
    assert breakdown["up_proj"] == expected_up
    assert breakdown["down_proj"] == expected_down
    assert breakdown["total"] == expected_total

    # Verify against PyTorch parameter count
    actual_params = sum(p.numel() for p in mlp.parameters())
    assert actual_params == expected_total
