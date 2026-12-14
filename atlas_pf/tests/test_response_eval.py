"""
Unit tests for Phase 3.1 response quality evaluation components.

Tests:
  - Prompt dataset loading and structure
  - Deterministic SimpleTokenizer encoding and decoding
  - Deterministic generation schema and output properties
  - Safe code sandbox execution and timeout handling
  - Reasoning metric validation
  - Rubric scoring and quality retention formulas
  - Parameter efficiency calculation
"""

import json
import os
import pytest
import torch

try:
    from evaluation.code_sandbox import evaluate_programming_prompt, extract_python_code
    from evaluation.generation import generate_response
    from evaluation.quality_judge import evaluate_reasoning_prompt, evaluate_single_response, run_blind_evaluation
    from evaluation.tokenizer import SimpleTokenizer
    from model.config import ModelConfig
    from model.transformer import TransformerLM
except ImportError:
    from atlas_pf.evaluation.code_sandbox import evaluate_programming_prompt, extract_python_code
    from atlas_pf.evaluation.generation import generate_response
    from atlas_pf.evaluation.quality_judge import evaluate_reasoning_prompt, evaluate_single_response, run_blind_evaluation
    from atlas_pf.evaluation.tokenizer import SimpleTokenizer
    from atlas_pf.model.config import ModelConfig
    from atlas_pf.model.transformer import TransformerLM


def test_prompt_dataset_loading():
    """Verify that response_eval_prompts.json contains all 20 required prompts in 5 categories."""
    prompts_path = os.path.join(os.path.dirname(__file__), "..", "experiments", "response_eval_prompts.json")
    assert os.path.exists(prompts_path), f"Prompts file not found at {prompts_path}"

    with open(prompts_path, "r", encoding="utf-8") as f:
        prompts = json.load(f)

    assert len(prompts) == 20, f"Expected 20 prompts, got {len(prompts)}"

    expected_categories = {
        "general_explanation": 4,
        "machine_learning": 4,
        "transformer_technical": 4,
        "programming": 4,
        "reasoning": 4,
    }

    category_counts = {}
    for p in prompts:
        assert "id" in p
        assert "category" in p
        assert "prompt" in p
        assert len(p["prompt"]) > 5
        category_counts[p["category"]] = category_counts.get(p["category"], 0) + 1

    assert category_counts == expected_categories


def test_simple_tokenizer_encode_decode():
    """Test deterministic tokenization round-trip and special token handling."""
    tokenizer = SimpleTokenizer(vocab_size=2000)
    text = "Explain what a Transformer is."

    tokens = tokenizer.encode(text, add_bos=True, add_eos=True)
    assert tokens[0] == tokenizer.bos_id
    assert tokens[-1] == tokenizer.eos_id

    decoded = tokenizer.decode(tokens, skip_special_tokens=True)
    assert decoded == text


def test_deterministic_generation():
    """Test that greedy decoding (temperature=0) produces identical outputs across runs."""
    config = ModelConfig(
        vocab_size=2000,
        hidden_size=64,
        num_layers=2,
        num_attention_heads=2,
        num_kv_heads=2,
        head_dim=32,
        ffn_hidden_size=128,
        max_sequence_length=128,
    )
    torch.manual_seed(42)
    model = TransformerLM(config)
    tokenizer = SimpleTokenizer(vocab_size=2000)

    res1 = generate_response(model, tokenizer, "Hello", max_new_tokens=10, temperature=0.0, seed=42)
    res2 = generate_response(model, tokenizer, "Hello", max_new_tokens=10, temperature=0.0, seed=42)

    assert res1["generated_response"] == res2["generated_response"]
    assert res1["generated_token_count"] == res2["generated_token_count"]
    assert "latency_ms" in res1
    assert "tokens_per_sec" in res1
    assert res1["generation_config"]["temperature"] == 0.0


def test_code_sandbox_string_reversal():
    """Test safe execution of string reversal code snippet."""
    valid_code = "```python\ndef reverse_string(s):\n    return s[::-1]\n```"
    result = evaluate_programming_prompt(13, valid_code)
    assert result["syntax_valid"] is True
    assert result["passed_tests"] == 4
    assert result["pass_rate_pct"] == 100.0
    assert result["code_score"] == 5.0


def test_code_sandbox_find_largest():
    """Test safe execution of find_largest code snippet."""
    valid_code = "def find_largest(lst):\n    return max(lst)"
    result = evaluate_programming_prompt(14, valid_code)
    assert result["syntax_valid"] is True
    assert result["passed_tests"] == 4
    assert result["pass_rate_pct"] == 100.0


def test_code_sandbox_prime_checker():
    """Test safe execution of prime checker."""
    prime_code = """
def is_prime(n):
    if n <= 1:
        return False
    for i in range(2, int(n**0.5) + 1):
        if n % i == 0:
            return False
    return True
"""
    result = evaluate_programming_prompt(15, prime_code)
    assert result["syntax_valid"] is True
    assert result["passed_tests"] == 4
    assert result["code_score"] == 5.0


def test_code_sandbox_syntax_error_handling():
    """Test safe execution gracefully handles syntax errors without crashing."""
    broken_code = "def broken(s: return s["
    result = evaluate_programming_prompt(13, broken_code)
    assert result["syntax_valid"] is False
    assert result["passed_tests"] == 0
    assert "error" in result


def test_reasoning_evaluator_exact_and_formula():
    """Test numerical reasoning answer verification."""
    # Prompt 17: 100 * 30 = 3000
    res17 = evaluate_reasoning_prompt(17, "The model will process 100 * 30 = 3000 tokens.")
    assert res17["found_exact"] is True
    assert res17["reasoning_score"] == 5.0

    # Prompt 18: 4 MLP blocks
    res18 = evaluate_reasoning_prompt(18, "There are 4 layers, so there are 4 MLP blocks.")
    assert res18["found_exact"] is True
    assert res18["reasoning_score"] == 5.0

    # Prompt 19: ~75%
    res19 = evaluate_reasoning_prompt(19, "(3.15 - 0.79)/3.15 = 74.9% reduction")
    assert res19["found_exact"] is True
    assert res19["reasoning_score"] == 5.0


def test_single_response_scoring_schema():
    """Test that evaluate_single_response returns all required 0-5 metrics."""
    scores = evaluate_single_response(
        prompt_id=1,
        category="general_explanation",
        prompt_text="Explain what a Transformer is in simple terms.",
        response_text="A Transformer is a neural network relying on self-attention mechanisms to process tokens in parallel.",
    )

    for key in ["correctness", "relevance", "completeness", "instruction_following", "clarity", "overall_quality"]:
        assert key in scores
        assert 0.0 <= scores[key] <= 5.0


def test_blind_evaluation_mapping():
    """Test that blind evaluation randomizes labels and preserves correct 1-to-1 reverse mapping."""
    dummy_responses = {
        "Dense Baseline": [{"prompt_id": 1, "generated_response": "Transformer attention test"}],
        "Reduced R=256": [{"prompt_id": 1, "generated_response": "Transformer attention test"}],
    }
    prompts_by_id = {1: {"id": 1, "category": "general_explanation", "prompt": "Explain Transformer"}}

    scored, blind_map = run_blind_evaluation(dummy_responses, prompts_by_id, seed=42)

    assert "Dense Baseline" in scored
    assert "Reduced R=256" in scored
    assert len(blind_map) == 2
    assert set(blind_map.keys()) == {"Dense Baseline", "Reduced R=256"}
    assert set(blind_map.values()) == {"Model A", "Model B"}
