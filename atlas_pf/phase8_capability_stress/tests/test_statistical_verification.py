"""
Unit tests for ATLAS-PF Phase 8 Statistical Verification of Deep Capability Stress Test.
"""

import numpy as np
import pytest

from atlas_pf.phase8_capability_stress.statistical_verifier import (
    compute_all_aggregates,
    fit_logistic_regression,
    fit_multivariable_logistic,
    load_raw_data,
    perform_domain_comparison,
    perform_domain_statistical_tests,
    verify_dataset_integrity,
    verify_failure_taxonomy,
    wilson_score_interval,
)


@pytest.fixture
def stress_data():
    base_dir = "atlas_pf/phase8_capability_stress"
    results, prompts = load_raw_data(
        f"{base_dir}/results_stress.json",
        f"{base_dir}/prompts_stress.json",
    )
    return results, prompts


def test_integrity_check(stress_data):
    results, prompts = stress_data
    integrity = verify_dataset_integrity(results, prompts)
    assert integrity["n_results"] == 420
    assert integrity["n_prompts"] == 420
    assert integrity["unique_res_ids"] == 420
    assert integrity["unique_prompt_ids"] == 420
    assert integrity["unique_res_texts"] == 420
    assert integrity["unique_prompt_texts"] == 420
    assert integrity["math_total"] == 200
    assert integrity["reasoning_total"] == 200
    assert integrity["coding_total"] == 20
    assert integrity["schema_complete"] is True


def test_wilson_interval():
    low, high = wilson_score_interval(48, 50, 0.95)
    assert 0.85 < low < 0.90
    assert 0.98 < high <= 1.0


def test_logistic_regression_fit():
    x = np.array([1, 1, 2, 2, 3, 3, 4, 4], dtype=float)
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1], dtype=float)
    model = fit_logistic_regression(x, y)
    assert model["beta1"] > 0
    assert model["odds_ratio"] > 1.0
    assert not np.isnan(model["pval1"])


def test_aggregates_recalculation(stress_data):
    results, _ = stress_data
    aggs = compute_all_aggregates(results)

    # Math aggregates
    math_aggs = aggs["by_category"]["mathematics"]
    assert math_aggs[1]["dense_correct"] == 49
    assert math_aggs[1]["reduced_correct"] == 48
    assert math_aggs[2]["dense_correct"] == 46
    assert math_aggs[2]["reduced_correct"] == 43
    assert math_aggs[3]["dense_correct"] == 42
    assert math_aggs[3]["reduced_correct"] == 36
    assert math_aggs[4]["dense_correct"] == 38
    assert math_aggs[4]["reduced_correct"] == 28

    # Reasoning aggregates
    reason_aggs = aggs["by_category"]["reasoning"]
    assert reason_aggs[1]["dense_correct"] == 50
    assert reason_aggs[1]["reduced_correct"] == 49
    assert reason_aggs[2]["dense_correct"] == 49
    assert reason_aggs[2]["reduced_correct"] == 48
    assert reason_aggs[3]["dense_correct"] == 48
    assert reason_aggs[3]["reduced_correct"] == 45
    assert reason_aggs[4]["dense_correct"] == 45
    assert reason_aggs[4]["reduced_correct"] == 40


def test_domain_statistical_tests(stress_data):
    results, _ = stress_data
    math_stats = perform_domain_statistical_tests(results, "mathematics")
    reason_stats = perform_domain_statistical_tests(results, "reasoning")

    # Math p-value should be < 0.001
    assert math_stats["student_failure_analysis"]["logistic_regression"]["pval1"] < 0.001
    assert math_stats["student_failure_analysis"]["spearman_p"] < 0.001
    assert math_stats["student_failure_analysis"]["logistic_regression"]["odds_ratio"] > 2.0

    # Reasoning p-value should be < 0.05
    assert reason_stats["student_failure_analysis"]["logistic_regression"]["pval1"] < 0.05
    assert reason_stats["student_failure_analysis"]["spearman_p"] < 0.05


def test_failure_taxonomy_verification(stress_data):
    results, _ = stress_data
    tax = verify_failure_taxonomy(results)
    assert tax["total_failures"] == 33
    assert tax["counts_by_difficulty"][1] == 2
    assert tax["counts_by_difficulty"][2] == 4
    assert tax["counts_by_difficulty"][3] == 9
    assert tax["counts_by_difficulty"][4] == 18
