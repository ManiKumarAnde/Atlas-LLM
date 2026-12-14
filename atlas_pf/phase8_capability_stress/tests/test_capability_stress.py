"""
Unit tests for ATLAS-PF Phase 8 Deep Capability Stress Test.
"""

import pytest

from atlas_pf.phase8_capability_stress.stress_dataset import STRESS_PROMPTS_420
from atlas_pf.phase8_capability_stress.stress_evaluator import (
    classify_stress_failure,
    evaluate_python_sandbox_stress,
    evaluate_stress_response,
)


def test_stress_prompts_count_and_distribution():
    assert len(STRESS_PROMPTS_420) == 420
    math_p = [p for p in STRESS_PROMPTS_420 if p["category"] == "mathematics"]
    reason_p = [p for p in STRESS_PROMPTS_420 if p["category"] == "reasoning"]
    coding_p = [p for p in STRESS_PROMPTS_420 if p["category"] == "coding"]

    assert len(math_p) == 200
    assert len(reason_p) == 200
    assert len(coding_p) == 20

    for lvl in [1, 2, 3, 4]:
        assert len([p for p in math_p if p["difficulty"] == lvl]) == 50
        assert len([p for p in reason_p if p["difficulty"] == lvl]) == 50


def test_stress_prompts_uniqueness():
    prompt_texts = [p["prompt"].strip().lower() for p in STRESS_PROMPTS_420]
    assert len(prompt_texts) == len(set(prompt_texts))
    prompt_ids = [p["id"] for p in STRESS_PROMPTS_420]
    assert len(prompt_ids) == len(set(prompt_ids))


def test_stress_coding_sandbox():
    valid_code = "def two_sum(nums, target):\n    for i in range(len(nums)):\n        for j in range(i+1, len(nums)):\n            if nums[i] + nums[j] == target: return [i, j]\n    return []"
    tests = "assert two_sum([2, 7, 11, 15], 9) in [[0, 1], [1, 0]]"
    passed, msg = evaluate_python_sandbox_stress(valid_code, tests)
    assert passed is True
    assert msg == "PASSED_ALL_TESTS"


def test_stress_evaluator_number_matching():
    item = {"scoring_type": "exact_number", "expected_answer": "42"}
    score, _ = evaluate_stress_response(item, "The final result is 42.")
    assert score == 1.0

    score2, _ = evaluate_stress_response(item, "The result is 100.")
    assert score2 == 0.0


def test_failure_classification_mapping():
    math_l4_item = {"category": "mathematics", "difficulty": 4}
    f_type = classify_stress_failure(math_l4_item, 1.0, 0.0)
    assert f_type == "intermediate_state_error"

    reason_l4_item = {"category": "reasoning", "difficulty": 4}
    f_type2 = classify_stress_failure(reason_l4_item, 1.0, 0.0)
    assert f_type2 == "constraint_tracking_failure"
