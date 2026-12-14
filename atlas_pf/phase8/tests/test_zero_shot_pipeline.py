"""
Unit tests for ATLAS-PF Phase 8 Zero-Shot Evaluation Pipeline components.
"""

import math
import torch
import torch.nn as nn
import pytest

from atlas_pf.phase8.evaluation.activation_metrics import compute_activation_statistics
from atlas_pf.phase8.evaluation.perplexity_evaluator import (
    HELD_OUT_PASSAGES,
    evaluate_model_perplexity,
)


class MockLM(nn.Module):
    def __init__(self, vocab_size=1000):
        super().__init__()
        self.vocab_size = vocab_size
        self.linear = nn.Linear(32, vocab_size)

    def forward(self, input_ids):
        # input_ids: [1, seq_len]
        seq_len = input_ids.size(1)
        hidden = torch.randn(1, seq_len, 32)
        logits = self.linear(hidden)
        
        class Output:
            pass
        out = Output()
        out.logits = logits
        return out


class MockTokenizer:
    def __call__(self, text, return_tensors="pt"):
        class Enc:
            pass
        e = Enc()
        # Mock tokens from word count
        num_tokens = max(len(text.split()), 2)
        e.input_ids = torch.randint(10, 500, (1, num_tokens))
        return e


def test_held_out_passages_integrity():
    assert len(HELD_OUT_PASSAGES) >= 6
    for passage in HELD_OUT_PASSAGES:
        assert len(passage.split()) >= 20


def test_perplexity_evaluator_mock_execution():
    mock_model = MockLM(vocab_size=1000)
    mock_tokenizer = MockTokenizer()

    res = evaluate_model_perplexity(mock_model, mock_tokenizer, device="cpu")
    assert res["total_evaluated_tokens"] > 0
    assert "overall_perplexity" in res
    assert "mean_negative_log_likelihood" in res
    assert len(res["per_passage_breakdown"]) == len(HELD_OUT_PASSAGES)


def test_activation_statistics_percentiles():
    class IdentityMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(16, 16, bias=False)
        def forward(self, x):
            return x

    class ShiftMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(16, 16, bias=False)
        def forward(self, x):
            return x + 0.1

    dense = IdentityMLP()
    comp = ShiftMLP()
    sample = torch.randn(2, 4, 16)

    stats = compute_activation_statistics(dense, comp, sample)
    assert stats["num_tokens_evaluated"] == 8
    assert stats["mean_relative_l2_error"] > 0.0
    assert stats["p95_relative_l2_error"] >= stats["median_relative_l2_error"]
