"""
Unit tests for LowRankGatedMLP (Reduced-Width Gated Nonlinear MLP).
"""

import pytest
import torch
import torch.nn.functional as F

try:
    from model.config import ModelConfig
    from model.efficient_mlp import LowRankGatedMLP
    from model.transformer import TransformerBlock, TransformerLM
except ImportError:
    from atlas_pf.model.config import ModelConfig
    from atlas_pf.model.efficient_mlp import LowRankGatedMLP
    from atlas_pf.model.transformer import TransformerBlock, TransformerLM


@pytest.mark.parametrize("rank", [256, 384, 512])
def test_efficient_mlp_output_shape(rank: int) -> None:
    """Test output shape of LowRankGatedMLP for different latent ranks R."""
    hidden_size = 256
    mlp = LowRankGatedMLP(hidden_size=hidden_size, latent_dim=rank)
    batch_size, seq_len = 3, 16
    x = torch.randn(batch_size, seq_len, hidden_size)

    out = mlp(x)
    assert out.shape == (batch_size, seq_len, hidden_size)


@pytest.mark.parametrize("rank", [256, 384, 512])
def test_efficient_mlp_projection_shapes(rank: int) -> None:
    """Test internal projection shapes for LowRankGatedMLP."""
    hidden_size = 256
    mlp = LowRankGatedMLP(hidden_size=hidden_size, latent_dim=rank)
    batch_size, seq_len = 2, 8
    x = torch.randn(batch_size, seq_len, hidden_size)

    gate = mlp.gate_proj(x)
    up = mlp.up_proj(x)
    assert gate.shape == (batch_size, seq_len, rank)
    assert up.shape == (batch_size, seq_len, rank)

    hidden = F.silu(gate) * up
    down = mlp.down_proj(hidden)
    assert down.shape == (batch_size, seq_len, hidden_size)


def test_efficient_mlp_gating_math() -> None:
    """Verify exact mathematical computation of LowRankGatedMLP."""
    hidden_size = 256
    latent_dim = 384
    mlp = LowRankGatedMLP(hidden_size=hidden_size, latent_dim=latent_dim)
    mlp.eval()

    batch_size, seq_len = 2, 4
    x = torch.randn(batch_size, seq_len, hidden_size)

    with torch.no_grad():
        actual_out = mlp(x)

        # Manual mathematical calculation
        gate = F.silu(mlp.gate_proj(x))
        up = mlp.up_proj(x)
        expected_out = mlp.down_proj(gate * up)

    assert torch.allclose(actual_out, expected_out, atol=1e-6)


def test_efficient_mlp_gradient_flow() -> None:
    """Verify gradients flow to all 3 projection weight matrices in LowRankGatedMLP."""
    hidden_size = 256
    latent_dim = 256
    mlp = LowRankGatedMLP(hidden_size=hidden_size, latent_dim=latent_dim)
    x = torch.randn(2, 8, hidden_size, requires_grad=True)

    out = mlp(x)
    loss = out.sum()
    loss.backward()

    assert mlp.gate_proj.weight.grad is not None
    assert mlp.gate_proj.weight.grad.abs().sum().item() > 0.0

    assert mlp.up_proj.weight.grad is not None
    assert mlp.up_proj.weight.grad.abs().sum().item() > 0.0

    assert mlp.down_proj.weight.grad is not None
    assert mlp.down_proj.weight.grad.abs().sum().item() > 0.0

    assert x.grad is not None
    assert x.grad.abs().sum().item() > 0.0


@pytest.mark.parametrize(
    "rank,expected_per_layer",
    [
        (256, 3 * 256 * 256),   # 196,608
        (384, 3 * 256 * 384),   # 294,912
        (512, 3 * 256 * 512),   # 393,216
    ],
)
def test_efficient_mlp_parameter_counting(rank: int, expected_per_layer: int) -> None:
    """Verify exact parameter counts for different rank configurations."""
    hidden_size = 256
    mlp = LowRankGatedMLP(hidden_size=hidden_size, latent_dim=rank)
    breakdown = mlp.parameter_breakdown()

    expected_gate = hidden_size * rank
    expected_up = hidden_size * rank
    expected_down = rank * hidden_size

    assert breakdown["gate_proj"] == expected_gate
    assert breakdown["up_proj"] == expected_up
    assert breakdown["down_proj"] == expected_down
    assert breakdown["total"] == expected_per_layer

    actual_params = sum(p.numel() for p in mlp.parameters())
    assert actual_params == expected_per_layer


@pytest.mark.parametrize(
    "rank,expected_mlp_total,expected_model_total",
    [
        (256, 786432, 6760704),
        (384, 1179648, 7153920),
        (512, 1572864, 7547136),
    ],
)
def test_transformer_integration_lowrank_gated(
    rank: int, expected_mlp_total: int, expected_model_total: int
) -> None:
    """Verify TransformerLM with LowRankGatedMLP forward pass and parameter totals."""
    cfg = ModelConfig(
        vocab_size=10000,
        hidden_size=256,
        num_layers=4,
        num_attention_heads=8,
        num_kv_heads=4,
        ffn_hidden_size=rank,
        mlp_type="lowrank_gated",
    )
    model = TransformerLM(cfg)

    # Check block MLP type
    assert isinstance(model.layers[0].mlp, LowRankGatedMLP)

    # Check forward pass
    batch_size, seq_len = 2, 16
    input_ids = torch.randint(0, cfg.vocab_size, (batch_size, seq_len))
    targets = input_ids.clone()
    out = model(input_ids=input_ids, targets=targets)

    assert out.logits.shape == (batch_size, seq_len, cfg.vocab_size)
    assert out.loss is not None

    # Check parameter breakdown
    breakdown = model.count_parameters()
    assert breakdown["total_mlp"] == expected_mlp_total
    assert breakdown["total_trainable"] == expected_model_total


def test_baseline_defaults_preserved() -> None:
    """Verify that default ModelConfig preserves the baseline Dense SwiGLU behavior."""
    cfg = ModelConfig()
    assert cfg.mlp_type == "dense_swiglu"
    assert cfg.ffn_hidden_size == 1024

    model = TransformerLM(cfg)
    breakdown = model.count_parameters()

    assert breakdown["total_mlp"] == 3145728
    assert breakdown["total_trainable"] == 9120000
