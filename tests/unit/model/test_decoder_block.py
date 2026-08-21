"""
tests/unit/model/test_decoder_block.py

Unit tests for atlas.model.decoder_block.DecoderBlock.

All tests are FULLY OFFLINE — no network, no HuggingFace downloads.

Covers:
  - Construction from ModelConfig
  - Child module existence: attn_norm, attn, mlp_norm, mlp
  - Independent parameters for attn_norm vs mlp_norm
  - Residual shape preservation [B, S, H] -> [B, S, H]
  - Output finiteness (no NaN/Inf)
  - Different inputs yield different outputs
  - Padding mask handling
  - Dtype preservation (float32, bfloat16)
  - Qwen3-4B structural dimensions verification
"""

from __future__ import annotations

import pytest
import torch

from atlas.config.model_config import ModelConfig
from atlas.model.attention import GroupedQueryAttention
from atlas.model.decoder_block import DecoderBlock
from atlas.model.mlp import SwiGLUMLP
from atlas.model.rms_norm import RMSNorm


def _debug_cfg() -> ModelConfig:
    return ModelConfig.from_preset("debug")


def _make_inputs(B: int = 2, S: int = 4, H: int = 128) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hidden_states = torch.randn(B, S, H)
    position_ids = torch.arange(S, dtype=torch.long).unsqueeze(0).expand(B, -1)
    attention_mask = torch.ones(B, S, dtype=torch.long)
    return hidden_states, position_ids, attention_mask


class TestDecoderBlockConstruction:
    def test_from_config(self) -> None:
        cfg = _debug_cfg()
        block = DecoderBlock.from_config(cfg)
        assert block.hidden_size == cfg.hidden_size

    def test_child_modules_exist(self) -> None:
        cfg = _debug_cfg()
        block = DecoderBlock.from_config(cfg)
        assert hasattr(block, "attn_norm")
        assert isinstance(block.attn_norm, RMSNorm)
        assert hasattr(block, "attn")
        assert isinstance(block.attn, GroupedQueryAttention)
        assert hasattr(block, "mlp_norm")
        assert isinstance(block.mlp_norm, RMSNorm)
        assert hasattr(block, "mlp")
        assert isinstance(block.mlp, SwiGLUMLP)

    def test_independent_norms(self) -> None:
        """attn_norm and mlp_norm must be independent parameters."""
        cfg = _debug_cfg()
        block = DecoderBlock.from_config(cfg)
        assert block.attn_norm.weight is not block.mlp_norm.weight


class TestDecoderBlockForward:
    def test_output_shape(self) -> None:
        cfg = _debug_cfg()
        block = DecoderBlock.from_config(cfg)
        hs, pos, mask = _make_inputs(B=2, S=6, H=cfg.hidden_size)
        out = block(hs, pos, mask)
        assert out.shape == hs.shape

    def test_batch_single(self) -> None:
        cfg = _debug_cfg()
        block = DecoderBlock.from_config(cfg)
        hs, pos, mask = _make_inputs(B=1, S=1, H=cfg.hidden_size)
        out = block(hs, pos, mask)
        assert out.shape == (1, 1, cfg.hidden_size)

    def test_output_finite(self) -> None:
        cfg = _debug_cfg()
        block = DecoderBlock.from_config(cfg)
        hs, pos, mask = _make_inputs(B=2, S=8, H=cfg.hidden_size)
        out = block(hs, pos, mask)
        assert torch.all(torch.isfinite(out))

    def test_different_inputs_produce_different_outputs(self) -> None:
        cfg = _debug_cfg()
        block = DecoderBlock.from_config(cfg)
        hs1, pos, mask = _make_inputs(B=2, S=4, H=cfg.hidden_size)
        hs2 = hs1 + 2.0
        out1 = block(hs1, pos, mask)
        out2 = block(hs2, pos, mask)
        assert not torch.allclose(out1, out2)

    def test_padding_mask_supported(self) -> None:
        cfg = _debug_cfg()
        block = DecoderBlock.from_config(cfg)
        B, S = 2, 6
        hs = torch.randn(B, S, cfg.hidden_size)
        pos = torch.arange(S, dtype=torch.long).unsqueeze(0).expand(B, -1)
        mask = torch.ones(B, S, dtype=torch.long)
        mask[1, 3:] = 0  # Second item has 3 padding tokens
        out = block(hs, pos, mask)
        assert out.shape == (B, S, cfg.hidden_size)
        assert torch.all(torch.isfinite(out))

    def test_dtype_preservation(self) -> None:
        cfg = _debug_cfg()
        block = DecoderBlock.from_config(cfg).to(torch.bfloat16)
        hs = torch.randn(2, 4, cfg.hidden_size, dtype=torch.bfloat16)
        pos = torch.arange(4, dtype=torch.long).unsqueeze(0).expand(2, -1)
        mask = torch.ones(2, 4, dtype=torch.long)
        out = block(hs, pos, mask)
        assert out.dtype == torch.bfloat16


class TestDecoderBlockQwen3Structure:
    def test_qwen3_4b_block_dimensions(self) -> None:
        """Verify single Qwen3-4B block dimensions without allocating whole model."""
        cfg = ModelConfig.from_preset("qwen3-4b")
        block = DecoderBlock.from_config(cfg)
        assert block.hidden_size == 2560
        assert block.attn_norm.weight.shape == (2560,)
        assert block.mlp_norm.weight.shape == (2560,)
        assert block.attn.head_dim == 128
        assert block.attn.num_heads == 32
        assert block.attn.num_kv_heads == 8
        assert block.mlp.intermediate_size == 9728
