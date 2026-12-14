"""
Unit tests for full TransformerLM, TransformerBlock, RMSNorm, and ModelConfig.
"""

import pytest
import torch

try:
    from model.config import ModelConfig
    from model.transformer import RMSNorm, TransformerBlock, TransformerLM
except ImportError:
    from atlas_pf.model.config import ModelConfig
    from atlas_pf.model.transformer import RMSNorm, TransformerBlock, TransformerLM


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
        norm_eps=1e-5,
    )


def test_config_validation() -> None:
    """Test configuration validation constraints."""
    # Valid config
    cfg = ModelConfig(hidden_size=256, num_attention_heads=8, num_kv_heads=4)
    assert cfg.head_dim == 32

    # Non-divisible hidden_size / num_attention_heads
    with pytest.raises(ValueError):
        ModelConfig(hidden_size=250, num_attention_heads=8)

    # Non-divisible num_attention_heads / num_kv_heads
    with pytest.raises(ValueError):
        ModelConfig(hidden_size=256, num_attention_heads=8, num_kv_heads=3)

    # Negative parameter
    with pytest.raises(ValueError):
        ModelConfig(vocab_size=-100)


def test_rmsnorm_behavior() -> None:
    """Test RMSNorm output shape and scaling."""
    dim = 256
    norm = RMSNorm(dim, eps=1e-5)
    x = torch.randn(2, 8, dim) * 5.0

    out = norm(x)
    assert out.shape == x.shape

    # RMS of normalized output should be close to 1.0 (since weights are initialized to 1.0)
    rms = torch.sqrt(out.pow(2).mean(-1))
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3)


def test_transformer_block_forward(base_config: ModelConfig) -> None:
    """Test TransformerBlock forward pass shape."""
    block = TransformerBlock(base_config, layer_idx=0)
    batch_size, seq_len = 2, 16
    x = torch.randn(batch_size, seq_len, base_config.hidden_size)

    out, attn_weights = block(x, return_attn_weights=True)
    assert out.shape == (batch_size, seq_len, base_config.hidden_size)
    assert attn_weights is not None
    assert attn_weights.shape == (batch_size, base_config.num_attention_heads, seq_len, seq_len)


def test_transformer_lm_forward(base_config: ModelConfig) -> None:
    """Test full TransformerLM forward pass and output logits shape."""
    model = TransformerLM(base_config)
    batch_size, seq_len = 2, 16
    input_ids = torch.randint(0, base_config.vocab_size, (batch_size, seq_len))

    output = model(input_ids=input_ids)
    assert output.logits.shape == (batch_size, seq_len, base_config.vocab_size)
    assert output.loss is None


def test_transformer_lm_loss_computation(base_config: ModelConfig) -> None:
    """Test next-token prediction loss calculation."""
    model = TransformerLM(base_config)
    batch_size, seq_len = 2, 16
    input_ids = torch.randint(0, base_config.vocab_size, (batch_size, seq_len))
    targets = input_ids.clone()

    output = model(input_ids=input_ids, targets=targets)
    assert output.loss is not None
    assert isinstance(output.loss.item(), float)
    assert output.loss.item() > 0.0


def test_transformer_lm_sequence_length_exceeded(base_config: ModelConfig) -> None:
    """Test error when input sequence length exceeds max_sequence_length."""
    model = TransformerLM(base_config)
    too_long = base_config.max_sequence_length + 10
    input_ids = torch.randint(0, base_config.vocab_size, (1, too_long))

    with pytest.raises(ValueError):
        model(input_ids)


def test_transformer_tied_embeddings() -> None:
    """Test tied embeddings configuration."""
    cfg = ModelConfig(
        vocab_size=1000,
        hidden_size=128,
        num_layers=2,
        num_attention_heads=4,
        num_kv_heads=2,
        ffn_hidden_size=512,
        tie_word_embeddings=True,
    )
    model = TransformerLM(cfg)
    assert model.lm_head.weight is model.embed_tokens.weight

    breakdown = model.count_parameters()
    assert breakdown["lm_head"] == 0
