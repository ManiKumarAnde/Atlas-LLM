"""
Unit tests for Phase 4 quality-first experiment components.

Tests:
  - Quality curriculum dataset telemetry
  - Extended code sandbox for 9 algorithms
  - Mathematical and logical reasoning ground truth evaluators
  - Phase 4 50-prompts dataset schema and category counts
"""

import json
import os
import pytest
import torch

try:
    from data.quality_corpus import (
        QUALITY_CURRICULUM_DATA,
        QualityTextDataset,
        analyze_dataset_telemetry,
        format_qa_pair,
    )
    from evaluation.phase4_eval import (
        evaluate_extended_code,
        evaluate_extended_reasoning,
        evaluate_phase4_response,
    )
    from evaluation.tokenizer import SimpleTokenizer
except ImportError:
    from atlas_pf.data.quality_corpus import (
        QUALITY_CURRICULUM_DATA,
        QualityTextDataset,
        analyze_dataset_telemetry,
        format_qa_pair,
    )
    from atlas_pf.evaluation.phase4_eval import (
        evaluate_extended_code,
        evaluate_extended_reasoning,
        evaluate_phase4_response,
    )
    from atlas_pf.evaluation.tokenizer import SimpleTokenizer


def test_phase4_prompt_dataset_schema():
    """Verify that phase4_eval_prompts.json contains all 50 prompts in 10 categories."""
    p_path = os.path.join(os.path.dirname(__file__), "..", "experiments", "phase4_eval_prompts.json")
    assert os.path.exists(p_path)

    with open(p_path, "r", encoding="utf-8") as f:
        prompts = json.load(f)

    assert len(prompts) == 50
    cat_counts = {}
    for p in prompts:
        assert "id" in p and "category" in p and "prompt" in p
        cat_counts[p["category"]] = cat_counts.get(p["category"], 0) + 1

    expected_cats = {
        "general_knowledge": 5,
        "machine_learning": 5,
        "transformer_llm_concepts": 5,
        "mathematics_arithmetic": 5,
        "logical_reasoning": 5,
        "python_programming": 5,
        "algorithmic_problems": 5,
        "summarization": 5,
        "instruction_following": 5,
        "structured_generation": 5,
    }
    assert cat_counts == expected_cats


def test_dataset_telemetry():
    """Test statistical dataset telemetry analyzer."""
    tokenizer = SimpleTokenizer(vocab_size=2000)
    stats = analyze_dataset_telemetry(QUALITY_CURRICULUM_DATA, tokenizer=tokenizer, val_split=0.2, seed=42)

    assert stats["total_examples"] == len(QUALITY_CURRICULUM_DATA)
    assert stats["num_training_examples"] > stats["num_validation_examples"]
    assert stats["total_train_tokens"] > 0
    assert stats["unique_vocab_tokens_used"] > 50
    assert stats["train_val_overlap_count"] == 0


def test_extended_code_palindrome():
    """Test safe sandbox execution of palindrome checker."""
    code = "def is_palindrome(s):\n    return s == s[::-1]"
    res = evaluate_extended_code("Write Python code to check if a string is a palindrome.", code)
    assert res["syntax_valid"] is True
    assert res["passed_tests"] == 4
    assert res["code_score"] >= 4.5


def test_extended_code_binary_search():
    """Test safe sandbox execution of binary search."""
    code = """
def binary_search(lst, target):
    low, high = 0, len(lst) - 1
    while low <= high:
        mid = (low + high) // 2
        if lst[mid] == target:
            return mid
        elif lst[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1
"""
    res = evaluate_extended_code("Write Python code to perform binary search on a sorted list.", code)
    assert res["syntax_valid"] is True
    assert res["passed_tests"] == 4


def test_extended_code_fibonacci():
    """Test safe sandbox execution of Fibonacci DP."""
    code = """
def fibonacci(n):
    if n <= 0:
        return 0
    if n == 1:
        return 1
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b
"""
    res = evaluate_extended_code("Write Python code to compute the nth Fibonacci number.", code)
    assert res["syntax_valid"] is True
    assert res["passed_tests"] == 4


def test_extended_reasoning_evaluators():
    """Test mathematical and logical reasoning verifiers."""
    r1 = evaluate_extended_reasoning("What is 15 percent of 200?", "15% of 200 is 30.")
    assert r1["found_exact"] is True
    assert r1["reasoning_score"] == 5.0

    r2 = evaluate_extended_reasoning("Solve for x: 3 * x + 9 = 24.", "Subtract 9: 3x = 15, so x = 5.")
    assert r2["found_exact"] is True
    assert r2["reasoning_score"] == 5.0

    r3 = evaluate_extended_reasoning("What is the next number in the sequence: 2, 4, 8, 16, ...?", "Next is 32.")
    assert r3["found_exact"] is True
    assert r3["reasoning_score"] == 5.0

    r4 = evaluate_extended_reasoning("What is the time complexity of binary search?", "It has logarithmic time complexity O(log n).")
    assert r4["found_exact"] is True
    assert r4["reasoning_score"] == 5.0


def test_phase4_response_scoring_schema():
    """Test overall quality scoring schema."""
    sc = evaluate_phase4_response(
        prompt_id=1,
        category="general_knowledge",
        prompt_text="Explain what a Transformer model is.",
        response_text="A Transformer is a deep neural network architecture relying on self-attention mechanisms to process tokens in parallel.",
    )
    for k in ["correctness", "relevance", "completeness", "instruction_following", "clarity", "overall_quality"]:
        assert k in sc
        assert 0.0 <= sc[k] <= 5.0
