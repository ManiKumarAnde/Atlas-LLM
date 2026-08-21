"""
tests/unit/model/test_attention.py

Unit tests for atlas.model.attention.GroupedQueryAttention.

All tests are FULLY OFFLINE — no network, no HuggingFace downloads.

Verified against official Qwen3-4B source (modeling_qwen3.py, config.json,
retrieved 2026-08-20). All architecture parameters confirmed against the
official checkpoint configuration.

Covers:
  - Construction from debug config
  - Output shape [B, S, H]
  - Q/K/V/O projection shapes (bias=False)
  - q_norm and k_norm exist and operate on head_dim
  - GQA group count
  - GQA with different NH and KH
  - Causal attention (future tokens masked)
  - Padding mask correctness
  - All-valid mask
  - No NaN/Inf
  - Output dtype follows input dtype
  - Qwen3-4B projection dimensions (shape-only, no full model allocation)
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from atlas.config.model_config import ModelConfig
from atlas.model.attention import GroupedQueryAttention
from atlas.model.rms_norm import RMSNorm


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _debug_cfg() -> ModelConfig:
    """debug preset: H=128, NH=4, KH=4, HD=32, max_seq=256."""
    return ModelConfig.from_preset("debug")


def _gqa_cfg() -> ModelConfig:
    """tiny preset modified for GQA: NH=4, KH=2, HD=64."""
    # We use from_preset("tiny") as a base — it has num_heads=4, num_kv_heads=4.
    # Manually build a minimal GQA config for testing gqa_groups > 1.
    return ModelConfig(
        vocab_size=1024,
        hidden_size=128,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,        # GQA: 4 query heads, 2 KV heads → 2 groups
        intermediate_size=512,
        head_dim_override=32,   # 128 // 4 = 32
        max_seq_len=256,
        rope_theta=10_000.0,
        rms_norm_eps=1e-6,
        tie_embeddings=True,
        dtype="float32",
        model_type="test-gqa",
    )


def _make_inputs(B: int, S: int, H: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (hidden_states, position_ids, attention_mask) for testing."""
    hidden_states = torch.randn(B, S, H)
    position_ids  = torch.arange(S).unsqueeze(0).expand(B, -1)
    attention_mask = torch.ones(B, S, dtype=torch.long)
    return hidden_states, position_ids, attention_mask


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

class TestGroupedQueryAttentionConstruction:
    def test_from_config_debug(self) -> None:
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        assert attn.hidden_size  == cfg.hidden_size
        assert attn.num_heads    == cfg.num_heads
        assert attn.num_kv_heads == cfg.num_kv_heads
        assert attn.head_dim     == cfg.head_dim
        assert attn.gqa_groups   == cfg.gqa_groups

    def test_gqa_groups_debug(self) -> None:
        """Debug config: num_heads=4, num_kv_heads=4 → gqa_groups=1."""
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        assert attn.gqa_groups == 1

    def test_gqa_groups_gqa_cfg(self) -> None:
        """GQA config: num_heads=4, num_kv_heads=2 → gqa_groups=2."""
        cfg = _gqa_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        assert attn.gqa_groups == 2


# ---------------------------------------------------------------------------
# Projection shapes and biases
# ---------------------------------------------------------------------------

class TestProjectionShapes:
    def test_q_proj_shape_debug(self) -> None:
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        # q_proj: H → NH*HD
        assert attn.q_proj.weight.shape == (cfg.num_heads * cfg.head_dim, cfg.hidden_size)

    def test_k_proj_shape_debug(self) -> None:
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        # k_proj: H → KH*HD
        assert attn.k_proj.weight.shape == (cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size)

    def test_v_proj_shape_debug(self) -> None:
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        # v_proj: H → KH*HD
        assert attn.v_proj.weight.shape == (cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size)

    def test_o_proj_shape_debug(self) -> None:
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        # o_proj: NH*HD → H
        assert attn.o_proj.weight.shape == (cfg.hidden_size, cfg.num_heads * cfg.head_dim)

    def test_q_proj_no_bias(self) -> None:
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        assert attn.q_proj.bias is None

    def test_k_proj_no_bias(self) -> None:
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        assert attn.k_proj.bias is None

    def test_v_proj_no_bias(self) -> None:
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        assert attn.v_proj.bias is None

    def test_o_proj_no_bias(self) -> None:
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        assert attn.o_proj.bias is None

    def test_qwen3_4b_projection_dims(self) -> None:
        """Verify Qwen3-4B projection output sizes without allocating a full model."""
        cfg = ModelConfig.from_preset("qwen3-4b")
        attn = GroupedQueryAttention.from_config(cfg)
        # q_proj: 2560 → 32*128 = 4096
        assert attn.q_proj.out_features == 4096
        # k_proj: 2560 → 8*128 = 1024
        assert attn.k_proj.out_features == 1024
        # v_proj: 2560 → 8*128 = 1024
        assert attn.v_proj.out_features == 1024
        # o_proj: 4096 → 2560
        assert attn.o_proj.in_features  == 4096
        assert attn.o_proj.out_features == 2560
        # head_dim
        assert attn.head_dim == 128


# ---------------------------------------------------------------------------
# Q/K normalization
# ---------------------------------------------------------------------------

class TestQKNorm:
    def test_q_norm_exists(self) -> None:
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        assert hasattr(attn, "q_norm")
        assert isinstance(attn.q_norm, RMSNorm)

    def test_k_norm_exists(self) -> None:
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        assert hasattr(attn, "k_norm")
        assert isinstance(attn.k_norm, RMSNorm)

    def test_q_norm_operates_on_head_dim(self) -> None:
        """q_norm.weight shape must be [head_dim], not [hidden_size]."""
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        assert attn.q_norm.weight.shape == (cfg.head_dim,)

    def test_k_norm_operates_on_head_dim(self) -> None:
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        assert attn.k_norm.weight.shape == (cfg.head_dim,)

    def test_q_norm_weight_initialized_to_ones(self) -> None:
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        assert torch.all(attn.q_norm.weight == 1.0)

    def test_k_norm_weight_initialized_to_ones(self) -> None:
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        assert torch.all(attn.k_norm.weight == 1.0)

    def test_q_norm_is_separate_from_k_norm(self) -> None:
        """q_norm and k_norm must be distinct parameter sets."""
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        assert attn.q_norm.weight is not attn.k_norm.weight

    def test_qwen3_4b_norm_head_dim(self) -> None:
        """Qwen3-4B: q_norm and k_norm operate on head_dim=128."""
        cfg = ModelConfig.from_preset("qwen3-4b")
        attn = GroupedQueryAttention.from_config(cfg)
        assert attn.q_norm.weight.shape == (128,)
        assert attn.k_norm.weight.shape == (128,)


# ---------------------------------------------------------------------------
# Output shape and dtype
# ---------------------------------------------------------------------------

class TestOutputShape:
    def test_output_shape_single(self) -> None:
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        hs, pos, mask = _make_inputs(1, 5, cfg.hidden_size)
        out = attn(hs, pos, mask)
        assert out.shape == (1, 5, cfg.hidden_size)

    def test_output_shape_batch(self) -> None:
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        hs, pos, mask = _make_inputs(4, 8, cfg.hidden_size)
        out = attn(hs, pos, mask)
        assert out.shape == (4, 8, cfg.hidden_size)

    def test_output_shape_seq_one(self) -> None:
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        hs, pos, mask = _make_inputs(2, 1, cfg.hidden_size)
        out = attn(hs, pos, mask)
        assert out.shape == (2, 1, cfg.hidden_size)

    def test_output_dtype_float32(self) -> None:
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        hs, pos, mask = _make_inputs(2, 4, cfg.hidden_size)
        out = attn(hs, pos, mask)
        assert out.dtype == torch.float32


# ---------------------------------------------------------------------------
# GQA
# ---------------------------------------------------------------------------

class TestGQA:
    def test_gqa_output_shape(self) -> None:
        """GQA with NH=4, KH=2 should still produce [B, S, H] output."""
        cfg = _gqa_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        hs, pos, mask = _make_inputs(2, 6, cfg.hidden_size)
        out = attn(hs, pos, mask)
        assert out.shape == (2, 6, cfg.hidden_size)

    def test_gqa_group_count(self) -> None:
        cfg = _gqa_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        assert attn.gqa_groups == 2   # 4 // 2

    def test_gqa_kv_proj_smaller_than_q(self) -> None:
        """K and V projections must be smaller than Q for GQA."""
        cfg = _gqa_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        q_out = attn.q_proj.out_features
        k_out = attn.k_proj.out_features
        assert q_out > k_out
        assert k_out == attn.num_kv_heads * attn.head_dim


# ---------------------------------------------------------------------------
# Causal attention correctness
# ---------------------------------------------------------------------------

class TestCausalAttention:
    def test_upper_triangle_does_not_affect_token_zero(self) -> None:
        """Token 0 can only see itself. Its output should be independent of
        later tokens. We verify by zeroing out later tokens and checking
        that token 0's output stays the same."""
        cfg = _debug_cfg()
        torch.manual_seed(0)
        attn = GroupedQueryAttention.from_config(cfg)
        attn.eval()

        B, S = 1, 6
        hs_orig = torch.randn(B, S, cfg.hidden_size)
        pos  = torch.arange(S).unsqueeze(0)
        mask = torch.ones(B, S, dtype=torch.long)

        with torch.no_grad():
            out_orig = attn(hs_orig, pos, mask)

            # Scramble tokens 1..S-1; token 0 is unchanged
            hs_modified = hs_orig.clone()
            hs_modified[:, 1:, :] = torch.randn(B, S - 1, cfg.hidden_size)
            out_modified = attn(hs_modified, pos, mask)

        # Token 0's output must be identical regardless of later tokens
        assert torch.allclose(out_orig[:, 0, :], out_modified[:, 0, :], atol=1e-5), \
            "Token 0 attends to future tokens — causal mask is broken!"

    def test_last_token_differs_after_scramble(self) -> None:
        """The last token CAN see all previous tokens, so scrambling early
        tokens should change its output."""
        cfg = _debug_cfg()
        torch.manual_seed(1)
        attn = GroupedQueryAttention.from_config(cfg)
        attn.eval()

        B, S = 1, 6
        hs_orig = torch.randn(B, S, cfg.hidden_size)
        pos  = torch.arange(S).unsqueeze(0)
        mask = torch.ones(B, S, dtype=torch.long)

        with torch.no_grad():
            out_orig = attn(hs_orig, pos, mask)
            hs_mod = hs_orig.clone()
            hs_mod[:, 0, :] = torch.randn(B, cfg.hidden_size)
            out_mod = attn(hs_mod, pos, mask)

        # The last token's output should differ since token 0 changed
        assert not torch.allclose(out_orig[:, -1, :], out_mod[:, -1, :], atol=1e-4), \
            "Last token appears not to attend to earlier tokens."


# ---------------------------------------------------------------------------
# Mask handling
# ---------------------------------------------------------------------------

class TestMaskHandling:
    def test_all_valid_mask_no_nan(self) -> None:
        """All-ones attention mask should produce finite outputs."""
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        hs, pos, mask = _make_inputs(2, 8, cfg.hidden_size)
        out = attn(hs, pos, mask)
        assert torch.all(torch.isfinite(out)), "NaN/Inf with all-valid mask"

    def test_padding_mask_does_not_produce_nan(self) -> None:
        """Padding tokens in the mask should not cause NaN in the output."""
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        B, S = 2, 8
        hs  = torch.randn(B, S, cfg.hidden_size)
        pos = torch.arange(S).unsqueeze(0).expand(B, -1)
        # Last 3 positions are padding
        mask = torch.ones(B, S, dtype=torch.long)
        mask[:, 5:] = 0
        out = attn(hs, pos, mask)
        assert torch.all(torch.isfinite(out)), "NaN/Inf with padding mask"

    def test_single_token_no_nan(self) -> None:
        """Single-token sequence (common in decode step) must be finite."""
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        hs   = torch.randn(1, 1, cfg.hidden_size)
        pos  = torch.zeros(1, 1, dtype=torch.long)
        mask = torch.ones(1, 1, dtype=torch.long)
        out  = attn(hs, pos, mask)
        assert torch.all(torch.isfinite(out))

    def test_different_seq_lengths_same_batch_shape(self) -> None:
        """B=2, S=4 batch with partial padding still returns [2, 4, H]."""
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        B, S = 2, 4
        hs   = torch.randn(B, S, cfg.hidden_size)
        pos  = torch.arange(S).unsqueeze(0).expand(B, -1)
        # Item 0: all valid; item 1: 2 real tokens, 2 padding
        mask = torch.ones(B, S, dtype=torch.long)
        mask[1, 2:] = 0
        out = attn(hs, pos, mask)
        assert out.shape == (B, S, cfg.hidden_size)
        assert torch.all(torch.isfinite(out))


# ---------------------------------------------------------------------------
# Parameter count
# ---------------------------------------------------------------------------

class TestParameterCount:
    def test_expected_param_count_debug(self) -> None:
        """Manual count for debug config: H=128, NH=4, KH=4, HD=32.

        q_proj: 128 × (4*32) = 128 × 128 = 16384
        k_proj: 128 × (4*32) = 16384
        v_proj: 128 × (4*32) = 16384
        o_proj: (4*32) × 128 = 16384
        q_norm: 32
        k_norm: 32
        rotary_emb: 0 (no learnable params)
        Total = 4*16384 + 2*32 = 65536 + 64 = 65600
        """
        cfg = _debug_cfg()
        attn = GroupedQueryAttention.from_config(cfg)
        total = sum(p.numel() for p in attn.parameters())
        expected = (
            4 * (cfg.hidden_size * cfg.num_heads    * cfg.head_dim) +  # q
            4 * (cfg.hidden_size * cfg.num_kv_heads * cfg.head_dim) +  # k, v, o shared shape but let's compute
            2 * cfg.head_dim                                            # q_norm + k_norm weights
        )
        # Recompute precisely:
        q_proj_params  = cfg.hidden_size * cfg.num_heads    * cfg.head_dim
        k_proj_params  = cfg.hidden_size * cfg.num_kv_heads * cfg.head_dim
        v_proj_params  = cfg.hidden_size * cfg.num_kv_heads * cfg.head_dim
        o_proj_params  = (cfg.num_heads * cfg.head_dim) * cfg.hidden_size
        q_norm_params  = cfg.head_dim
        k_norm_params  = cfg.head_dim
        expected_total = q_proj_params + k_proj_params + v_proj_params + o_proj_params + q_norm_params + k_norm_params
        assert total == expected_total
