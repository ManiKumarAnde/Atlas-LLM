"""
tests/unit/model/test_embeddings.py

Unit tests for atlas.model.embeddings.TokenEmbedding.

All tests are FULLY OFFLINE — no network, no HuggingFace downloads.

Covers:
  - Construction via __init__ and from_config
  - Output shape [B, S, H]
  - Output dtype matches module dtype (float32 default)
  - weight is an nn.Parameter (gradient-tracked)
  - vocab_size and hidden_size properties
  - TensorSpec validation fires (output must be 3-D)
  - repr string
  - debug and qwen3-4b presets construct without error
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from atlas.config.model_config import ModelConfig
from atlas.core.tensor_spec import TensorSpec
from atlas.model.embeddings import TokenEmbedding


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _debug_cfg() -> ModelConfig:
    return ModelConfig.from_preset("debug")


def _make_ids(B: int, S: int, vocab_size: int) -> torch.Tensor:
    """Random int64 token IDs in [0, vocab_size)."""
    return torch.randint(0, vocab_size, (B, S), dtype=torch.long)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

class TestTokenEmbeddingConstruction:
    def test_direct_init(self) -> None:
        emb = TokenEmbedding(vocab_size=100, hidden_size=32)
        assert emb.vocab_size == 100
        assert emb.hidden_size == 32

    def test_from_config_debug(self) -> None:
        cfg = _debug_cfg()
        emb = TokenEmbedding.from_config(cfg)
        assert emb.vocab_size == cfg.vocab_size
        assert emb.hidden_size == cfg.hidden_size

    def test_from_config_qwen3_4b(self) -> None:
        """Qwen3-4B preset must construct without error."""
        cfg = ModelConfig.from_preset("qwen3-4b")
        emb = TokenEmbedding.from_config(cfg)
        assert emb.vocab_size == 151_936
        assert emb.hidden_size == 2_560


# ---------------------------------------------------------------------------
# Output shape
# ---------------------------------------------------------------------------

class TestTokenEmbeddingShape:
    def test_single_item_shape(self) -> None:
        cfg = _debug_cfg()
        emb = TokenEmbedding.from_config(cfg)
        ids = _make_ids(1, 5, cfg.vocab_size)
        out = emb(ids)
        assert out.shape == (1, 5, cfg.hidden_size)

    def test_batch_shape(self) -> None:
        cfg = _debug_cfg()
        emb = TokenEmbedding.from_config(cfg)
        ids = _make_ids(4, 8, cfg.vocab_size)
        out = emb(ids)
        assert out.shape == (4, 8, cfg.hidden_size)

    def test_output_is_3d(self) -> None:
        cfg = _debug_cfg()
        emb = TokenEmbedding.from_config(cfg)
        ids = _make_ids(2, 3, cfg.vocab_size)
        out = emb(ids)
        assert out.ndim == 3

    def test_tensorspec_ndim(self) -> None:
        """Output ndim must match TensorSpec.EMBEDDINGS.ndim == 3."""
        assert TensorSpec.EMBEDDINGS.ndim == 3
        cfg = _debug_cfg()
        emb = TokenEmbedding.from_config(cfg)
        ids = _make_ids(2, 4, cfg.vocab_size)
        out = emb(ids)
        assert out.ndim == TensorSpec.EMBEDDINGS.ndim

    def test_seq_len_one(self) -> None:
        cfg = _debug_cfg()
        emb = TokenEmbedding.from_config(cfg)
        ids = _make_ids(1, 1, cfg.vocab_size)
        out = emb(ids)
        assert out.shape == (1, 1, cfg.hidden_size)


# ---------------------------------------------------------------------------
# Output dtype
# ---------------------------------------------------------------------------

class TestTokenEmbeddingDtype:
    def test_default_dtype_is_float32(self) -> None:
        cfg = _debug_cfg()
        emb = TokenEmbedding.from_config(cfg)
        ids = _make_ids(1, 4, cfg.vocab_size)
        out = emb(ids)
        assert out.dtype == torch.float32

    def test_dtype_follows_module_dtype(self) -> None:
        """After .to(bfloat16) the output dtype changes too."""
        cfg = _debug_cfg()
        emb = TokenEmbedding.from_config(cfg).to(torch.bfloat16)
        ids = _make_ids(1, 4, cfg.vocab_size)
        out = emb(ids)
        assert out.dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# Parameter
# ---------------------------------------------------------------------------

class TestTokenEmbeddingParameter:
    def test_weight_is_nn_parameter(self) -> None:
        emb = TokenEmbedding(vocab_size=50, hidden_size=16)
        assert isinstance(emb.weight, nn.Parameter)

    def test_weight_requires_grad(self) -> None:
        emb = TokenEmbedding(vocab_size=50, hidden_size=16)
        assert emb.weight.requires_grad

    def test_weight_shape(self) -> None:
        emb = TokenEmbedding(vocab_size=100, hidden_size=32)
        assert emb.weight.shape == (100, 32)

    def test_weight_appears_in_parameters(self) -> None:
        emb = TokenEmbedding(vocab_size=50, hidden_size=16)
        param_names = [n for n, _ in emb.named_parameters()]
        # The internal nn.Embedding weight is exposed via the property.
        assert any("weight" in n for n in param_names)

    def test_total_parameters(self) -> None:
        emb = TokenEmbedding(vocab_size=100, hidden_size=32)
        total = sum(p.numel() for p in emb.parameters())
        assert total == 100 * 32


# ---------------------------------------------------------------------------
# Vocab range
# ---------------------------------------------------------------------------

class TestTokenEmbeddingVocabRange:
    def test_zero_token_id(self) -> None:
        """Token ID 0 (pad) must not raise."""
        emb = TokenEmbedding(vocab_size=100, hidden_size=16)
        ids = torch.zeros(1, 1, dtype=torch.long)
        out = emb(ids)
        assert out.shape == (1, 1, 16)

    def test_max_valid_token_id(self) -> None:
        """Token ID == vocab_size - 1 must not raise."""
        emb = TokenEmbedding(vocab_size=100, hidden_size=16)
        ids = torch.tensor([[99]], dtype=torch.long)
        out = emb(ids)
        assert out.shape == (1, 1, 16)

    def test_out_of_range_token_raises(self) -> None:
        """Token ID >= vocab_size must raise (PyTorch's own check)."""
        emb = TokenEmbedding(vocab_size=100, hidden_size=16)
        ids = torch.tensor([[100]], dtype=torch.long)  # 100 == vocab_size → out of range
        with pytest.raises((IndexError, RuntimeError)):
            emb(ids)


# ---------------------------------------------------------------------------
# Repr
# ---------------------------------------------------------------------------

class TestTokenEmbeddingRepr:
    def test_repr_contains_vocab_size(self) -> None:
        emb = TokenEmbedding(vocab_size=1024, hidden_size=64)
        assert "1024" in repr(emb)

    def test_repr_contains_hidden_size(self) -> None:
        emb = TokenEmbedding(vocab_size=1024, hidden_size=64)
        assert "64" in repr(emb)
