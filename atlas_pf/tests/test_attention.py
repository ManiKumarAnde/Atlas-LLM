"""
Unit tests for CausalSelfAttention and Grouped-Query Attention (GQA).
"""

import pytest
import torch

try:
    from model.attention import CausalSelfAttention, repeat_kv
    from model.config import ModelConfig
except ImportError:
    from atlas_pf.model.attention import CausalSelfAttention, repeat_kv
    from atlas_pf.model.config import ModelConfig


@pytest.fixture
def base_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=10000,
        hidden_size=256,
        num_layers=4,
        num_attention_heads=8,
        num_kv_heads=4,
        head_dim=32,
        ffn_hidden_size=1024,
        max_sequence_length=256,
        dropout=0.0,
    )


def test_attention_output_shape(base_config: ModelConfig) -> None:
    """Test output shape of CausalSelfAttention."""
    attn = CausalSelfAttention(base_config)
    batch_size, seq_len = 2, 16
    x = torch.randn(batch_size, seq_len, base_config.hidden_size)

    out, weights = attn(x, return_attn_weights=True)

    assert out.shape == (batch_size, seq_len, base_config.hidden_size)
    assert weights is not None
    assert weights.shape == (batch_size, base_config.num_attention_heads, seq_len, seq_len)


def test_causal_masking_weights(base_config: ModelConfig) -> None:
    """Verify that attention weights for future tokens (j > i) are strictly zero."""
    attn = CausalSelfAttention(base_config)
    batch_size, seq_len = 2, 16
    x = torch.randn(batch_size, seq_len, base_config.hidden_size)

    _, weights = attn(x, return_attn_weights=True)
    assert weights is not None

    # Check upper triangle above diagonal
    for i in range(seq_len):
        for j in range(i + 1, seq_len):
            future_attn = weights[:, :, i, j]
            assert torch.all(future_attn == 0.0), f"Token {i} attended to future token {j}"


def test_causal_isolation_perturbation(base_config: ModelConfig) -> None:
    """
    Verify that modifying token at position j does NOT affect
    the output at position i for any i < j (strict causality).
    """
    attn = CausalSelfAttention(base_config)
    attn.eval()

    batch_size, seq_len = 1, 8
    x1 = torch.randn(batch_size, seq_len, base_config.hidden_size)
    x2 = x1.clone()

    # Modify token at position 5
    target_pos = 5
    x2[:, target_pos, :] += torch.randn(base_config.hidden_size) * 10.0

    with torch.no_grad():
        out1, _ = attn(x1)
        out2, _ = attn(x2)

    # Positions before target_pos (0 .. target_pos - 1) must be identical
    diff_prior = torch.abs(out1[:, :target_pos, :] - out2[:, :target_pos, :]).max().item()
    assert diff_prior < 1e-6, f"Prior tokens were affected by future token modification! Diff: {diff_prior}"

    # Target position itself and subsequent positions SHOULD differ
    diff_at_target = torch.abs(out1[:, target_pos, :] - out2[:, target_pos, :]).max().item()
    assert diff_at_target > 1e-4, "Target position was not affected by input change."


def test_causal_gradient_isolation(base_config: ModelConfig) -> None:
    """
    Verify that d(out[i]) / d(x[j]) == 0 for all j > i.
    """
    attn = CausalSelfAttention(base_config)
    batch_size, seq_len = 1, 6
    x = torch.randn(batch_size, seq_len, base_config.hidden_size, requires_grad=True)

    out, _ = attn(x)

    for i in range(seq_len):
        x.grad = None
        # Backprop from position i
        loss = out[0, i, :].sum()
        loss.backward(retain_graph=True)

        assert x.grad is not None
        # Future token gradients (j > i) must be strictly zero
        for j in range(i + 1, seq_len):
            grad_norm = x.grad[0, j, :].norm().item()
            assert grad_norm == 0.0, f"Gradient leaked from position {i} to future token {j}!"


def test_gqa_repeat_kv() -> None:
    """Test GQA KV head repetition."""
    batch_size, num_kv_heads, seq_len, head_dim = 2, 4, 8, 32
    kv = torch.randn(batch_size, num_kv_heads, seq_len, head_dim)
    n_rep = 2

    expanded = repeat_kv(kv, n_rep=n_rep)

    assert expanded.shape == (batch_size, num_kv_heads * n_rep, seq_len, head_dim)

    # Check that each KV head was duplicated twice consecutively
    for h in range(num_kv_heads):
        assert torch.equal(expanded[:, h * 2], kv[:, h])
        assert torch.equal(expanded[:, h * 2 + 1], kv[:, h])


def test_attention_parameter_breakdown(base_config: ModelConfig) -> None:
    """Test parameter breakdown calculation for attention."""
    attn = CausalSelfAttention(base_config)
    breakdown = attn.parameter_breakdown()

    # q: 256 -> 256 = 65,536
    # k: 256 -> 128 = 32,768
    # v: 256 -> 128 = 32,768
    # o: 256 -> 256 = 65,536
    assert breakdown["q_proj"] == 256 * 256
    assert breakdown["k_proj"] == 256 * 128
    assert breakdown["v_proj"] == 256 * 128
    assert breakdown["o_proj"] == 256 * 256
    assert breakdown["total"] == 65536 + 32768 + 32768 + 65536
    assert breakdown["total"] == 196608
