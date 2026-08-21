"""
tests/unit/model/test_transformer.py

Unit tests for atlas.model.transformer.AtlasTransformer.

All tests are FULLY OFFLINE — no network, no HuggingFace downloads.

Covers:
  - Construction from ModelConfig
  - Forward pass with InputBatch
  - Forward pass with raw tensor input
  - Output shape [B, S, vocab_size] and dtype torch.float32
  - Layer count matches config.num_layers
  - Weight tying (tie_embeddings=True shares Parameter object, tie_embeddings=False does not)
  - Parameter counting utility
  - Repr string
  - Qwen3-4B structural verification (lightweight metadata checks without full forward pass)
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from atlas.config.model_config import ModelConfig
from atlas.model.decoder_block import DecoderBlock
from atlas.model.embeddings import TokenEmbedding
from atlas.model.input_prep import InputBatch
from atlas.model.rms_norm import RMSNorm
from atlas.model.transformer import AtlasTransformer


def _debug_cfg(tie_embeddings: bool = True) -> ModelConfig:
    cfg = ModelConfig.from_preset("debug")
    if cfg.tie_embeddings != tie_embeddings:
        return ModelConfig(
            vocab_size=cfg.vocab_size,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            num_heads=cfg.num_heads,
            num_kv_heads=cfg.num_kv_heads,
            intermediate_size=cfg.intermediate_size,
            max_seq_len=cfg.max_seq_len,
            rope_theta=cfg.rope_theta,
            rms_norm_eps=cfg.rms_norm_eps,
            tie_embeddings=tie_embeddings,
            dtype=cfg.dtype,
            model_type=cfg.model_type,
        )
    return cfg


def _make_batch(B: int = 2, S: int = 4, vocab_size: int = 1024) -> InputBatch:
    input_ids = torch.randint(0, vocab_size, (B, S), dtype=torch.long)
    attention_mask = torch.ones(B, S, dtype=torch.long)
    position_ids = torch.arange(S, dtype=torch.long).unsqueeze(0).expand(B, -1)
    return InputBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
    )


class TestAtlasTransformerConstruction:
    def test_from_config_debug(self) -> None:
        cfg = _debug_cfg()
        model = AtlasTransformer.from_config(cfg)
        assert isinstance(model.embedding, TokenEmbedding)
        assert isinstance(model.norm, RMSNorm)
        assert isinstance(model.lm_head, nn.Linear)
        assert len(model.layers) == cfg.num_layers
        for layer in model.layers:
            assert isinstance(layer, DecoderBlock)

    def test_weight_tying_true(self) -> None:
        cfg = _debug_cfg(tie_embeddings=True)
        model = AtlasTransformer.from_config(cfg)
        # Exactly identical Parameter object
        assert model.lm_head.weight is model.embedding.weight

    def test_weight_tying_false(self) -> None:
        cfg = _debug_cfg(tie_embeddings=False)
        model = AtlasTransformer.from_config(cfg)
        # Distinct Parameter objects
        assert model.lm_head.weight is not model.embedding.weight

    def test_parameter_count(self) -> None:
        cfg = _debug_cfg(tie_embeddings=True)
        model = AtlasTransformer.from_config(cfg)
        param_count = model.count_parameters()
        assert param_count > 0
        non_emb_count = model.count_parameters(non_embedding=True)
        assert non_emb_count < param_count


class TestAtlasTransformerForward:
    def test_forward_with_input_batch(self) -> None:
        cfg = _debug_cfg()
        model = AtlasTransformer.from_config(cfg)
        batch = _make_batch(B=2, S=4, vocab_size=cfg.vocab_size)
        logits = model(batch)
        assert logits.shape == (2, 4, cfg.vocab_size)
        assert logits.dtype == torch.float32
        assert torch.all(torch.isfinite(logits))

    def test_forward_with_raw_tensor(self) -> None:
        cfg = _debug_cfg()
        model = AtlasTransformer.from_config(cfg)
        input_ids = torch.randint(0, cfg.vocab_size, (1, 5), dtype=torch.long)
        logits = model(input_ids)
        assert logits.shape == (1, 5, cfg.vocab_size)
        assert logits.dtype == torch.float32
        assert torch.all(torch.isfinite(logits))

    def test_forward_single_token(self) -> None:
        cfg = _debug_cfg()
        model = AtlasTransformer.from_config(cfg)
        input_ids = torch.tensor([[42]], dtype=torch.long)
        logits = model(input_ids)
        assert logits.shape == (1, 1, cfg.vocab_size)
        assert logits.dtype == torch.float32

    def test_repr(self) -> None:
        cfg = _debug_cfg()
        model = AtlasTransformer.from_config(cfg)
        r = repr(model)
        assert "AtlasTransformer" in r
        assert "layers=2" in r


class TestQwen34BStructuralVerification:
    def test_qwen3_4b_structure(self) -> None:
        """Lightweight architecture check without full tensor forward pass or 4B memory allocation."""
        cfg = ModelConfig.from_preset("qwen3-4b")
        with torch.device("meta"):
            model = AtlasTransformer.from_config(cfg)

        # 36 decoder blocks
        assert len(model.layers) == 36

        # Embedding dimensions
        assert model.embedding.hidden_size == 2560
        assert model.embedding.vocab_size == 151936

        # Attention dimensions
        first_layer = model.layers[0]
        assert first_layer.attn.hidden_size == 2560
        assert first_layer.attn.num_heads == 32
        assert first_layer.attn.num_kv_heads == 8
        assert first_layer.attn.head_dim == 128

        # MLP dimensions
        assert first_layer.mlp.hidden_size == 2560
        assert first_layer.mlp.intermediate_size == 9728

        # LM Head & Weight Tying
        assert model.lm_head.in_features == 2560
        assert model.lm_head.out_features == 151936
        assert model.lm_head.weight is model.embedding.weight
        assert cfg.tie_embeddings is True
