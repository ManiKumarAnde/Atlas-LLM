"""
Unit tests for Factorized Low-Rank Gated MLP (ATLAS-PF Phase 3).
"""

import pytest
import torch
import torch.nn.functional as F

from model.config import ModelConfig
from model.factorized_mlp import FactorizedLinear, FactorizedLowRankGatedMLP
from model.transformer import TransformerBlock, TransformerLM


def test_factorized_linear_shapes() -> None:
    """Test shape transformation through factorized projection A and B."""
    b, t, d_in, d_out, r = 2, 8, 256, 1024, 64
    lin = FactorizedLinear(in_features=d_in, out_features=d_out, rank=r, bias=False)

    x = torch.randn(b, t, d_in)
    out = lin(x)

    assert out.shape == (b, t, d_out)
    assert lin.A.weight.shape == (r, d_in)
    assert lin.B.weight.shape == (d_out, r)


def test_factorized_linear_mathematical_equivalence() -> None:
    """Test numerical equivalence of B(A(x)) with direct factorized product matrix."""
    b, t, d_in, d_out, r = 2, 4, 32, 64, 8
    lin = FactorizedLinear(in_features=d_in, out_features=d_out, rank=r, bias=False)

    x = torch.randn(b, t, d_in)
    out_module = lin(x)

    # Compute explicit effective weight W = B.weight @ A.weight (shape: [d_out, d_in])
    w_effective = lin.B.weight @ lin.A.weight
    out_direct = F.linear(x, w_effective)

    assert torch.allclose(out_module, out_direct, atol=1e-5, rtol=1e-5)


def test_factorized_mlp_output_shape() -> None:
    """Test output shape of FactorizedLowRankGatedMLP."""
    b, t, d_model, d_ffn, r = 2, 16, 256, 1024, 64
    mlp = FactorizedLowRankGatedMLP(hidden_size=d_model, intermediate_size=d_ffn, rank=r)

    x = torch.randn(b, t, d_model)
    out = mlp(x)

    assert out.shape == (b, t, d_model)


def test_factorized_mlp_gating_math() -> None:
    """Test exact SiLU gating computation: output = down(SiLU(gate(x)) * up(x))."""
    b, t, d_model, d_ffn, r = 2, 4, 32, 64, 8
    mlp = FactorizedLowRankGatedMLP(hidden_size=d_model, intermediate_size=d_ffn, rank=r)

    x = torch.randn(b, t, d_model)

    gate_val = mlp.gate_proj(x)
    up_val = mlp.up_proj(x)
    expected_hidden = F.silu(gate_val) * up_val
    expected_out = mlp.down_proj(expected_hidden)

    out = mlp(x)
    assert torch.allclose(out, expected_out, atol=1e-6)


def test_factorized_mlp_gradient_flow() -> None:
    """Verify gradients propagate to all A and B projection weight matrices."""
    mlp = FactorizedLowRankGatedMLP(hidden_size=256, intermediate_size=1024, rank=64)
    x = torch.randn(2, 8, 256, requires_grad=True)

    out = mlp(x)
    loss = out.sum()
    loss.backward()

    assert mlp.gate_proj.A.weight.grad is not None
    assert mlp.gate_proj.B.weight.grad is not None
    assert mlp.up_proj.A.weight.grad is not None
    assert mlp.up_proj.B.weight.grad is not None
    assert mlp.down_proj.A.weight.grad is not None
    assert mlp.down_proj.B.weight.grad is not None
    assert x.grad is not None

    # Check for NaN / zero gradients
    for name, param in mlp.named_parameters():
        assert not torch.isnan(param.grad).any(), f"NaN in grad of {name}"
        assert torch.count_nonzero(param.grad) > 0, f"Zero grad in {name}"


@pytest.mark.parametrize("rank,expected_layer_mlp", [
    (32, 122880),   # 3 * 32 * (256 + 1024) = 122,880
    (64, 245760),   # 3 * 64 * (256 + 1024) = 245,760
    (128, 491520),  # 3 * 128 * (256 + 1024) = 491,520
    (256, 983040),  # 3 * 256 * (256 + 1024) = 983,040
])
def test_factorized_mlp_parameter_counting(rank: int, expected_layer_mlp: int) -> None:
    """Verify exact parameter formula per factorized MLP layer."""
    mlp = FactorizedLowRankGatedMLP(hidden_size=256, intermediate_size=1024, rank=rank)
    p_info = mlp.count_parameters()

    # Per projection: rank * 256 + 1024 * rank = 1280 * rank
    expected_proj = 1280 * rank
    assert p_info["gate_proj"] == expected_proj
    assert p_info["up_proj"] == expected_proj
    assert p_info["down_proj"] == expected_proj
    assert p_info["total"] == expected_layer_mlp


@pytest.mark.parametrize("rank,expected_total_mlp,expected_total_model", [
    (32, 491520, 6465792),     # 4 * 122,880 = 491,520; + 5,974,272 = 6,465,792
    (64, 983040, 6957312),     # 4 * 245,760 = 983,040; + 5,974,272 = 6,957,312
    (128, 1966080, 7940352),   # 4 * 491,520 = 1,966,080; + 5,974,272 = 7,940,352
    (256, 3932160, 9906432),   # 4 * 983,040 = 3,932,160; + 5,974,272 = 9,906,432
])
def test_transformer_integration_factorized_gated(
    rank: int, expected_total_mlp: int, expected_total_model: int
) -> None:
    """Test full TransformerLM instantiation and parameter count with factorized_gated."""
    config = ModelConfig(
        vocab_size=10000,
        hidden_size=256,
        num_layers=4,
        ffn_hidden_size=1024,
        mlp_type="factorized_gated",
        factorization_rank=rank,
    )
    model = TransformerLM(config)
    param_counts = model.count_parameters()

    assert param_counts["total_mlp"] == expected_total_mlp
    assert param_counts["total_trainable"] == expected_total_model

    # Check forward pass
    x = torch.randint(0, 10000, (2, 16))
    out = model(x)
    assert out.logits.shape == (2, 16, 10000)


def test_config_validation_factorized_gated() -> None:
    """Verify validation catches invalid factorization configuration."""
    with pytest.raises(ValueError, match="factorization_rank must be a positive integer"):
        _ = ModelConfig(mlp_type="factorized_gated", factorization_rank=None)

    with pytest.raises(ValueError, match="factorization_rank must be a positive integer"):
        _ = ModelConfig(mlp_type="factorized_gated", factorization_rank=0)


def test_baseline_and_phase2_invariance() -> None:
    """Verify baseline and Phase 2 models remain completely unchanged."""
    base_cfg = ModelConfig()
    assert base_cfg.mlp_type == "dense_swiglu"
    base_model = TransformerLM(base_cfg)
    assert base_model.count_parameters()["total_trainable"] == 9120000
    assert base_model.count_parameters()["total_mlp"] == 3145728

    p2_cfg = ModelConfig(mlp_type="lowrank_gated", ffn_hidden_size=256)
    p2_model = TransformerLM(p2_cfg)
    assert p2_model.count_parameters()["total_trainable"] == 6760704
    assert p2_model.count_parameters()["total_mlp"] == 786432
