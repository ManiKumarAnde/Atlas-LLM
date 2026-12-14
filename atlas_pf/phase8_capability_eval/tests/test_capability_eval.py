"""
Unit tests for ATLAS-PF Phase 8 Capability Retention Evaluation.
"""

import pytest

from atlas_pf.phase8_capability_eval.dataset import PROMPTS_240
from atlas_pf.phase8_capability_eval.evaluator import (
    evaluate_python_sandbox,
    evaluate_single_response,
)


def test_prompts_dataset_balance_and_count():
    assert len(PROMPTS_240) == 240
    categories = [p["category"] for p in PROMPTS_240]
    expected_categories = [
        "mathematics",
        "reasoning",
        "coding",
        "instruction_following",
        "general_knowledge",
        "language_comprehension",
    ]
    for cat in expected_categories:
        assert categories.count(cat) == 40


def test_prompts_strictly_unique_and_no_duplicates():
    prompt_texts = [p["prompt"].strip().lower() for p in PROMPTS_240]
    assert len(prompt_texts) == len(set(prompt_texts))
    prompt_ids = [p["id"] for p in PROMPTS_240]
    assert len(prompt_ids) == len(set(prompt_ids))


def test_python_code_sandbox_safety_and_assertions():
    valid_code = "def add(a: int, b: int) -> int:\n    return a + b"
    passed_tests = "assert add(2, 3) == 5\nassert add(0, 0) == 0"
    failed_tests = "assert add(2, 3) == 6"

    p1, msg1 = evaluate_python_sandbox(valid_code, passed_tests)
    assert p1 is True
    assert msg1 == "PASSED_ALL_TESTS"

    p2, msg2 = evaluate_python_sandbox(valid_code, failed_tests)
    assert p2 is False
    assert "AssertionError" in msg2

    syntax_err_code = "def add(a, b\n    return a + b"
    p3, msg3 = evaluate_python_sandbox(syntax_err_code, passed_tests)
    assert p3 is False
    assert "SyntaxError" in msg3


def test_json_validation_evaluator():
    item = {
        "scoring_type": "json_validate",
        "required_keys": ["status", "code"],
        "expected_values": {"status": "ok", "code": 200},
    }
    valid_resp = '{"status": "ok", "code": 200}'
    score, detail = evaluate_single_response(item, valid_resp)
    assert score == 1.0

    invalid_resp = '{"status": "error", "code": 404}'
    score2, detail2 = evaluate_single_response(item, invalid_resp)
    assert score2 == 0.0


def test_capability_retention_formula():
    dense_score = 90.0
    reduced_score = 85.5
    drop = dense_score - reduced_score
    retention = (reduced_score / dense_score) * 100.0
    assert pytest.approx(drop, abs=1e-2) == 4.5
    assert pytest.approx(retention, abs=1e-2) == 95.0


def test_parameter_accounting():
    dense_total = 7615616512
    dense_mlp = 5703204864
    reduced_total = 4762293760
    reduced_mlp = 2849882112

    mlp_red = (dense_mlp - reduced_mlp) / dense_mlp * 100.0
    total_red = (dense_total - reduced_total) / dense_total * 100.0

    assert pytest.approx(mlp_red, abs=1e-2) == 50.03
    assert pytest.approx(total_red, abs=1e-2) == 37.47
