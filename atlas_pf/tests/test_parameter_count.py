"""
Unit tests for parameter accounting and calculation accuracy.
"""

import pytest

try:
    from model.config import ModelConfig
    from model.transformer import TransformerLM
except ImportError:
    from atlas_pf.model.config import ModelConfig
    from atlas_pf.model.transformer import TransformerLM


@pytest.fixture
def baseline_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=10000,
        hidden_size=256,
        num_layers=4,
        num_attention_heads=8,
        num_kv_heads=4,
        head_dim=32,
        ffn_hidden_size=1024,
        max_sequence_length=256,
        norm_eps=1e-5,
    )


def test_parameter_accounting_exact_values(baseline_config: ModelConfig) -> None:
    """
    Verify that every component parameter count exactly matches the theoretical formula.
    """
    model = TransformerLM(baseline_config)
    breakdown = model.count_parameters()

    # 1. Embeddings
    expected_token_emb = 10000 * 256  # 2,560,000
    expected_pos_emb = 256 * 256      # 65,536
    expected_total_emb = expected_token_emb + expected_pos_emb  # 2,625,536

    assert breakdown["token_embedding"] == expected_token_emb
    assert breakdown["position_embedding"] == expected_pos_emb
    assert breakdown["total_embedding"] == expected_total_emb

    # 2. Attention
    expected_attn_layer = (256 * 256) + (256 * 128) + (256 * 128) + (256 * 256)  # 196,608
    expected_all_attn = expected_attn_layer * 4  # 786,432

    assert breakdown["total_attention"] == expected_all_attn

    # 3. SwiGLU / MLP
    expected_mlp_layer = (256 * 1024) + (256 * 1024) + (1024 * 256)  # 786,432
    expected_all_mlp = expected_mlp_layer * 4  # 3,145,728

    assert breakdown["total_mlp"] == expected_all_mlp

    # 4. Normalization
    expected_layer_norm = (256 + 256) * 4  # 2,048
    expected_final_norm = 256
    expected_total_norm = expected_layer_norm + expected_final_norm  # 2,304

    assert breakdown["total_norm"] == expected_total_norm
    assert breakdown["final_norm"] == expected_final_norm

    # 5. LM Head
    expected_lm_head = 256 * 10000  # 2,560,000
    assert breakdown["lm_head"] == expected_lm_head

    # 6. Total
    expected_total = (
        expected_total_emb
        + expected_all_attn
        + expected_all_mlp
        + expected_total_norm
        + expected_lm_head
    )  # 9,120,000

    assert breakdown["total_trainable"] == expected_total

    # Verify against actual sum of parameters in PyTorch model
    actual_pytorch_total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert actual_pytorch_total == expected_total

    # 7. MLP Percentages
    expected_mlp_pct_total = (expected_all_mlp / expected_total) * 100.0  # 34.4925%
    expected_non_emb = expected_total - expected_total_emb  # 6,494,464
    expected_mlp_pct_non_emb = (expected_all_mlp / expected_non_emb) * 100.0  # 48.4371%

    assert abs(breakdown["mlp_percentage_total"] - expected_mlp_pct_total) < 1e-4
    assert abs(breakdown["mlp_percentage_non_embedding"] - expected_mlp_pct_non_emb) < 1e-4


def test_parameter_memory_estimates(baseline_config: ModelConfig) -> None:
    """Verify FP32 and FP16 memory calculation formulas."""
    model = TransformerLM(baseline_config)
    breakdown = model.count_parameters()

    total_params = breakdown["total_trainable"]
    expected_fp32_mb = (total_params * 4) / (1024 * 1024)
    expected_fp16_mb = (total_params * 2) / (1024 * 1024)

    assert abs(breakdown["memory_fp32_mb"] - expected_fp32_mb) < 1e-4
    assert abs(breakdown["memory_fp16_mb"] - expected_fp16_mb) < 1e-4
