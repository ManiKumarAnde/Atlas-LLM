"""
tests/unit/model/test_kv_cache.py

Unit tests for atlas.model.kv_cache.KVCache and incremental forward execution.

All tests are FULLY OFFLINE — no network, no HuggingFace downloads.

Covers:
  A. Empty cache: construction, initial state, normal forward
  B. Append: cache sequence length increases accurately
  C. Multiple layers: independent K/V storage per layer
  D. GQA: cache stores num_kv_heads (KH), not query heads (NH)
  E. Position IDs: incremental positions start at cached sequence length
  F. Incremental Equivalence: Full forward vs Step-by-step cached forward
"""

from __future__ import annotations

import pytest
import torch

from atlas.config.model_config import ModelConfig
from atlas.model.kv_cache import KVCache
from atlas.model.transformer import AtlasTransformer


def _debug_cfg() -> ModelConfig:
    return ModelConfig.from_preset("debug")


def _gqa_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=512,
        hidden_size=128,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,        # GQA: 4 query heads, 2 KV heads
        intermediate_size=512,
        head_dim_override=32,
        max_seq_len=256,
        rope_theta=10_000.0,
        rms_norm_eps=1e-6,
        tie_embeddings=True,
        dtype="float32",
        model_type="test-gqa-kv",
    )


class TestKVCacheBasics:
    def test_empty_cache(self) -> None:
        cache = KVCache(num_layers=4)
        assert cache.num_layers == 4
        assert cache.is_empty
        assert len(cache) == 0
        assert cache.get_seq_length(0) == 0
        assert cache.get(0) is None

    def test_from_config(self) -> None:
        cfg = _debug_cfg()
        cache = KVCache.from_config(cfg)
        assert cache.num_layers == cfg.num_layers

    def test_append_increases_length(self) -> None:
        cache = KVCache(num_layers=2)
        B, KH, HD = 2, 4, 32

        # Step 1: Append 3 tokens
        k1 = torch.randn(B, KH, 3, HD)
        v1 = torch.randn(B, KH, 3, HD)
        k_out, v_out = cache.update(0, k1, v1)
        assert k_out.shape == (B, KH, 3, HD)
        assert len(cache) == 3
        assert not cache.is_empty

        # Step 2: Append 1 token
        k2 = torch.randn(B, KH, 1, HD)
        v2 = torch.randn(B, KH, 1, HD)
        k_out, v_out = cache.update(0, k2, v2)
        assert k_out.shape == (B, KH, 4, HD)
        assert len(cache) == 4

    def test_multiple_layers_independent(self) -> None:
        cache = KVCache(num_layers=3)
        B, KH, HD = 1, 2, 16

        k0 = torch.randn(B, KH, 2, HD)
        v0 = torch.randn(B, KH, 2, HD)
        cache.update(0, k0, v0)

        k1 = torch.randn(B, KH, 5, HD)
        v1 = torch.randn(B, KH, 5, HD)
        cache.update(1, k1, v1)

        assert cache.get_seq_length(0) == 2
        assert cache.get_seq_length(1) == 5
        assert cache.get_seq_length(2) == 0

    def test_clear(self) -> None:
        cache = KVCache(num_layers=2)
        k = torch.randn(1, 2, 3, 16)
        v = torch.randn(1, 2, 3, 16)
        cache.update(0, k, v)
        assert not cache.is_empty
        cache.clear()
        assert cache.is_empty
        assert len(cache) == 0

    def test_out_of_bounds_layer_raises(self) -> None:
        cache = KVCache(num_layers=2)
        k = torch.randn(1, 2, 1, 16)
        v = torch.randn(1, 2, 1, 16)
        with pytest.raises(IndexError):
            cache.update(2, k, v)


class TestGQAAndKVCache:
    def test_cache_stores_num_kv_heads_not_num_heads(self) -> None:
        """Cache must store [B, KH, S, HD] (KH=2), not NH=4."""
        cfg = _gqa_cfg()
        model = AtlasTransformer.from_config(cfg)
        cache = KVCache.from_config(cfg)

        B, S = 2, 5
        input_ids = torch.randint(0, cfg.vocab_size, (B, S), dtype=torch.long)
        model(input_ids, kv_cache=cache)

        for layer_idx in range(cfg.num_layers):
            cached = cache.get(layer_idx)
            assert cached is not None
            k, v = cached
            # Verified: second dimension is num_kv_heads (2), NOT num_heads (4)
            assert k.shape == (B, cfg.num_kv_heads, S, cfg.head_dim)
            assert v.shape == (B, cfg.num_kv_heads, S, cfg.head_dim)


class TestIncrementalEquivalence:
    def test_full_vs_incremental_logits_match(self) -> None:
        """CRITICAL EQUIVALENCE TEST:
        Full forward pass on tokens [t0, t1, t2, t3] must produce the exact same
        logits at each position as step-by-step cached forward passes.
        """
        cfg = _debug_cfg()
        torch.manual_seed(42)
        model = AtlasTransformer.from_config(cfg)
        model.eval()

        B, S = 1, 5
        input_ids = torch.randint(0, cfg.vocab_size, (B, S), dtype=torch.long)

        # -------------------------------------------------------------
        # 1. Full Sequence Forward Pass (No Cache)
        # -------------------------------------------------------------
        with torch.no_grad():
            logits_full = model(input_ids)  # [1, 5, vocab_size]

        # -------------------------------------------------------------
        # 2. Incremental Forward Pass (Step-by-Step with KVCache)
        # -------------------------------------------------------------
        cache = KVCache.from_config(cfg)
        incremental_logits_list: list[torch.Tensor] = []

        with torch.no_grad():
            # Step A: Prefill first token (or prompt)
            token_0 = input_ids[:, 0:1]  # [1, 1]
            pos_0 = torch.tensor([[0]], dtype=torch.long)
            out_0 = model(token_0, position_ids=pos_0, kv_cache=cache)
            incremental_logits_list.append(out_0)

            # Step B: Generate token-by-token
            for i in range(1, S):
                token_i = input_ids[:, i:i+1]  # [1, 1]
                pos_i = torch.tensor([[i]], dtype=torch.long)
                out_i = model(token_i, position_ids=pos_i, kv_cache=cache)
                incremental_logits_list.append(out_i)

        logits_incremental = torch.cat(incremental_logits_list, dim=1)  # [1, 5, vocab_size]

        # -------------------------------------------------------------
        # 3. Assert Equivalence
        # -------------------------------------------------------------
        max_diff = (logits_full - logits_incremental).abs().max().item()
        assert torch.allclose(logits_full, logits_incremental, atol=1e-4), (
            f"Logits mismatch! Max absolute difference: {max_diff}"
        )
        assert len(cache) == S

    def test_batch_incremental_equivalence(self) -> None:
        """Equivalence check with batch size > 1."""
        cfg = _debug_cfg()
        torch.manual_seed(100)
        model = AtlasTransformer.from_config(cfg)
        model.eval()

        B, S = 2, 4
        input_ids = torch.randint(0, cfg.vocab_size, (B, S), dtype=torch.long)

        with torch.no_grad():
            logits_full = model(input_ids)

            cache = KVCache.from_config(cfg)
            step_logits = []
            for i in range(S):
                tok = input_ids[:, i:i+1]
                pos = torch.full((B, 1), i, dtype=torch.long)
                step_out = model(tok, position_ids=pos, kv_cache=cache)
                step_logits.append(step_out)

            logits_cached = torch.cat(step_logits, dim=1)

        diff = (logits_full - logits_cached).abs().max().item()
        assert torch.allclose(logits_full, logits_cached, atol=1e-4), (
            f"Batch incremental mismatch: {diff}"
        )
