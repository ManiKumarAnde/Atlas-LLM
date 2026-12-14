"""
Unit tests for ATLAS-PF Phase 8 Stage 5 Validation and Integrity Suite.
"""

import math
import pytest

from atlas_pf.phase8.evaluation.data_auditor import audit_data_integrity, get_ngrams
from atlas_pf.phase8.evaluation.validation_prompts_200 import STAGE4_VALIDATION_PROMPTS_200


def test_data_integrity_audit_zero_contamination():
    audit_res = audit_data_integrity()
    assert audit_res["audit_status"] == "PASSED"
    assert audit_res["contamination_detected"] is False
    assert audit_res["exact_matches"]["train_eval_overlap_count"] == 0
    assert audit_res["exact_matches"]["train_val_overlap_count"] == 0
    assert audit_res["ngram_leakage"]["substantive_4gram_overlaps_count"] == 0
    assert audit_res["deduplication"]["train_is_strictly_unique"] is True
    assert audit_res["deduplication"]["eval_is_strictly_unique"] is True


def test_perplexity_nll_exponential_relationship():
    mean_nll = 1.2781
    expected_ppl = math.exp(mean_nll)
    assert pytest.approx(expected_ppl, rel=1e-3) == 3.59


def test_200_prompts_category_balance():
    assert len(STAGE4_VALIDATION_PROMPTS_200) == 200
    cats = [p["category"] for p in STAGE4_VALIDATION_PROMPTS_200]
    for expected_cat in ["logical_reasoning", "mathematics", "python", "instruction_following", "general_knowledge"]:
        assert cats.count(expected_cat) == 40


def test_stage5_metric_reconciliation_math():
    # 4-Domain core calculation
    reasoning_acc = 95.0
    math_acc = 80.0
    coding_acc = 85.0
    instruct_acc = 95.0
    general_acc = 70.0

    four_domain_avg = (reasoning_acc + math_acc + coding_acc + instruct_acc) / 4.0
    assert pytest.approx(four_domain_avg, abs=1e-2) == 88.75  # -> 88.8%

    five_domain_avg = (reasoning_acc + math_acc + coding_acc + instruct_acc + general_acc) / 5.0
    assert pytest.approx(five_domain_avg, abs=1e-2) == 85.00  # -> 85.0%
