"""
Unit tests for ATLAS-PF Phase 8 100-Prompt Validation Suite and Objective Benchmark Scorers.
"""

import pytest

from atlas_pf.phase8.evaluation.objective_benchmarks import (
    evaluate_response,
    extract_code_block,
    run_code_sandbox,
    score_model_generations,
)
from atlas_pf.phase8.evaluation.validation_prompts_100 import STAGE3_VALIDATION_PROMPTS_100


def test_validation_prompts_suite_structure():
    assert len(STAGE3_VALIDATION_PROMPTS_100) == 100
    categories = [p["category"] for p in STAGE3_VALIDATION_PROMPTS_100]
    
    assert categories.count("general_knowledge") == 20
    assert categories.count("logical_reasoning") == 20
    assert categories.count("mathematics") == 20
    assert categories.count("python") == 20
    assert categories.count("instruction_following") == 20


def test_objective_evaluator_math_and_logic():
    # Math prompt
    math_item = {"id": "math_01", "category": "mathematics", "eval_type": "numerical", "expected_number": 102}
    passed, score, _ = evaluate_response(math_item, "The sum is 102.")
    assert passed is True
    assert score == 1.0

    passed_fail, score_fail, _ = evaluate_response(math_item, "The sum is 99.")
    assert passed_fail is False
    assert score_fail == 0.0

    # Logic prompt
    logic_item = {"id": "logic_01", "category": "logical_reasoning", "eval_type": "exact_or_substring", "expected_answer": "Yes"}
    passed_l, score_l, _ = evaluate_response(logic_item, "Yes, all dogs are warm-blooded.")
    assert passed_l is True
    assert score_l == 1.0


def test_code_sandbox_execution():
    code_success = "```python\ndef is_even(n):\n    return n % 2 == 0\n```"
    passed, msg = run_code_sandbox(code_success, "is_even", [(4, True), (7, False), (0, True)])
    assert passed is True

    code_fail = "def is_even(n):\n    return True\n"
    passed_f, msg_f = run_code_sandbox(code_fail, "is_even", [(4, True), (7, False)])
    assert passed_f is False


def test_instruction_following_constraints():
    # Single word constraint
    item_word = {"category": "instruction_following", "constraint_type": "exact_single_word", "expected_output": "CONFIRMED"}
    passed_w, _, _ = evaluate_response(item_word, "CONFIRMED")
    assert passed_w is True
    passed_w2, _, _ = evaluate_response(item_word, "CONFIRMED definitely")
    assert passed_w2 is False

    # JSON key-value constraint
    item_json = {"category": "instruction_following", "constraint_type": "valid_json_key_value", "expected_key": "status", "expected_val": "ok"}
    passed_j, _, _ = evaluate_response(item_json, '{"status": "ok"}')
    assert passed_j is True
