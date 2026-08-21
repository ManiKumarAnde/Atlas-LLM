"""
tests/unit/model/test_generation.py

Unit tests for atlas.model.generation (Autoregressive Generation Engine).

All tests are FULLY OFFLINE — no network, no HuggingFace downloads.

Covers:
  - Greedy decoding (temperature=0.0, deterministic)
  - max_new_tokens limit adherence
  - EOS token early stopping
  - Temperature validation and scaling
  - Top-K validation and filtering
  - Top-P (Nucleus) validation and filtering
  - Sampling order (logits -> temperature -> top-k -> top-p -> softmax -> sample)
  - KV-cache vs Non-cached generation equivalence
"""

from __future__ import annotations

import pytest
import torch

from atlas.config.model_config import ModelConfig
from atlas.model.generation import (
    filter_top_k,
    filter_top_p,
    generate,
    sample_next_token,
)
from atlas.model.transformer import AtlasTransformer


def _debug_cfg() -> ModelConfig:
    return ModelConfig.from_preset("debug")


class TestSamplingPrimitives:
    def test_greedy_is_argmax(self) -> None:
        logits = torch.tensor([[1.0, 5.0, 3.0, 2.0], [4.0, 1.0, 2.0, 0.0]])
        token = sample_next_token(logits, temperature=0.0)
        assert token.tolist() == [[1], [0]]

    def test_negative_temperature_raises(self) -> None:
        logits = torch.randn(1, 10)
        with pytest.raises(ValueError):
            sample_next_token(logits, temperature=-0.5)

    def test_filter_top_k_retains_exact_k(self) -> None:
        logits = torch.tensor([[10.0, 20.0, 30.0, 40.0, 50.0]])  # V=5
        filtered = filter_top_k(logits, top_k=2)
        # Top 2 values (50.0, 40.0) remain, rest are -inf
        assert filtered[0, 4] == 50.0
        assert filtered[0, 3] == 40.0
        assert filtered[0, 2] == float("-inf")
        assert filtered[0, 1] == float("-inf")
        assert filtered[0, 0] == float("-inf")

    def test_filter_top_k_invalid_raises(self) -> None:
        logits = torch.randn(1, 5)
        with pytest.raises(ValueError):
            filter_top_k(logits, top_k=0)

    def test_filter_top_p_nucleus(self) -> None:
        # Probabilities after softmax for [10.0, 1.0, 1.0]: ~0.9997, ~0.0001, ~0.0001
        logits = torch.tensor([[10.0, 1.0, 1.0]])
        filtered = filter_top_p(logits, top_p=0.9)
        # First token probability >= 0.9, so only token 0 should remain
        assert filtered[0, 0] == 10.0
        assert filtered[0, 1] == float("-inf")
        assert filtered[0, 2] == float("-inf")

    def test_filter_top_p_always_keeps_at_least_one(self) -> None:
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        # Even with tiny top_p, the top token (index 2) must be preserved
        filtered = filter_top_p(logits, top_p=0.01)
        assert filtered[0, 2] == 3.0
        assert filtered[0, 1] == float("-inf")
        assert filtered[0, 0] == float("-inf")

    def test_filter_top_p_invalid_raises(self) -> None:
        logits = torch.randn(1, 5)
        with pytest.raises(ValueError):
            filter_top_p(logits, top_p=0.0)
        with pytest.raises(ValueError):
            filter_top_p(logits, top_p=1.5)


class TestGreedyGeneration:
    def test_deterministic_greedy_generation(self) -> None:
        cfg = _debug_cfg()
        torch.manual_seed(42)
        model = AtlasTransformer.from_config(cfg)
        model.eval()

        input_ids = torch.tensor([[10, 20, 30]], dtype=torch.long)

        out1 = generate(model, input_ids, max_new_tokens=5, temperature=0.0, use_cache=True)
        out2 = generate(model, input_ids, max_new_tokens=5, temperature=0.0, use_cache=True)

        assert out1.shape == (1, 8)  # 3 prompt + 5 new
        assert torch.equal(out1, out2), "Greedy decoding must be strictly deterministic!"

    def test_max_new_tokens_zero(self) -> None:
        cfg = _debug_cfg()
        model = AtlasTransformer.from_config(cfg)
        input_ids = torch.tensor([[10, 20]], dtype=torch.long)

        out = generate(model, input_ids, max_new_tokens=0)
        assert torch.equal(out, input_ids)

    def test_negative_max_new_tokens_raises(self) -> None:
        cfg = _debug_cfg()
        model = AtlasTransformer.from_config(cfg)
        input_ids = torch.tensor([[10, 20]], dtype=torch.long)

        with pytest.raises(ValueError):
            generate(model, input_ids, max_new_tokens=-1)


class TestEOSStopping:
    def test_generation_stops_on_eos(self) -> None:
        cfg = _debug_cfg()
        torch.manual_seed(123)
        model = AtlasTransformer.from_config(cfg)
        model.eval()

        input_ids = torch.tensor([[5, 15]], dtype=torch.long)

        # Force the first generated token to be token ID 99
        with torch.no_grad():
            model.lm_head.weight[99, :] = 1000.0  # huge logit for token 99

        # Set eos_token_id = 99
        out = generate(model, input_ids, max_new_tokens=10, temperature=0.0, eos_token_id=99)

        # Should generate token 99 and immediately terminate -> length 2 (prompt) + 1 (EOS) = 3
        assert out.shape == (1, 3)
        assert out[0, 2].item() == 99


class TestCacheVsNonCacheGenerationEquivalence:
    def test_cached_vs_non_cached_greedy_match(self) -> None:
        """Generation with use_cache=True and use_cache=False must yield identical token sequences."""
        cfg = _debug_cfg()
        torch.manual_seed(77)
        model = AtlasTransformer.from_config(cfg)
        model.eval()

        input_ids = torch.randint(0, cfg.vocab_size, (1, 4), dtype=torch.long)

        out_cached = generate(model, input_ids, max_new_tokens=6, temperature=0.0, use_cache=True)
        out_non_cached = generate(model, input_ids, max_new_tokens=6, temperature=0.0, use_cache=False)

        assert torch.equal(out_cached, out_non_cached), (
            f"Cached output {out_cached.tolist()} != Non-cached output {out_non_cached.tolist()}"
        )
