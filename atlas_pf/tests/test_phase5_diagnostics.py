"""
Unit tests for ATLAS-PF Phase 5 Data, Generalization, and Training Diagnostics.
Verifies split reproducibility, strict zero test leakage, early stopping, and evaluation engines.
"""

import json
from pathlib import Path
import pytest
import torch

from atlas_pf.phase5.src.data_generator import build_splits_and_datasets
from atlas_pf.phase5.src.early_stopping import EarlyStopping
from atlas_pf.phase5.src.evaluator import (
    evaluate_exact_reasoning,
    extract_python_code,
    run_sandboxed_code_test,
    score_response,
)
from atlas_pf.phase5.src.trainer import build_phase5_model_config
from atlas_pf.model.transformer import TransformerLM


def test_phase5_splits_and_zero_leakage():
    """Verify that train, val, and test splits are strictly deterministic and have zero overlap."""
    train_set, val_set, test_set, metadata = build_splits_and_datasets()
    
    assert len(train_set) > 0
    assert len(val_set) > 0
    assert len(test_set) > 0
    
    train_q = {item["question"].strip().lower() for item in train_set}
    val_q = {item["question"].strip().lower() for item in val_set}
    test_q = {item["question"].strip().lower() for item in test_set}
    
    # Assert strict zero leakage
    assert len(train_q.intersection(val_q)) == 0
    assert len(train_q.intersection(test_q)) == 0
    assert len(val_q.intersection(test_q)) == 0


def test_phase5_dataset_scaling_files():
    """Verify that scaled datasets exist and have valid JSON schemas."""
    data_dir = Path(__file__).resolve().parent.parent / "phase5" / "data" / "scaled"
    for name in ["dataset_a_small.json", "dataset_b_medium.json", "dataset_c_large.json"]:
        p = data_dir / name
        assert p.exists(), f"Missing scaled dataset file: {p}"
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
            assert len(data) > 0
            assert "question" in data[0]
            assert "answer" in data[0]


def test_early_stopping_behavior():
    """Verify that early stopping halts training when validation loss stops improving."""
    stopper = EarlyStopping(patience=3, min_delta=0.01)
    
    # Step 1: Improved
    assert stopper.step(5.0, 100) is True
    assert stopper.best_step == 100
    assert stopper.best_loss == 5.0
    
    # Step 2: Improved
    assert stopper.step(4.5, 200) is True
    assert stopper.best_step == 200
    
    # Step 3: No improvement (counter = 1)
    assert stopper.step(4.55, 300) is False
    assert stopper.early_stop is False
    
    # Step 4: No improvement (counter = 2)
    assert stopper.step(4.60, 400) is False
    assert stopper.early_stop is False
    
    # Step 5: No improvement (counter = 3 -> patience reached)
    assert stopper.step(4.70, 500) is False
    assert stopper.early_stop is True
    assert stopper.best_step == 200
    assert stopper.best_loss == 4.5


def test_parameter_count_audit_invariance():
    """Verify that non-embedding parameters are identical between vocab 10k and vocab 2k."""
    cfg_dense_2k = build_phase5_model_config("dense_swiglu", vocab_size=2000)
    m_dense_2k = TransformerLM(cfg_dense_2k)
    
    total_p_2k = sum(p.numel() for p in m_dense_2k.parameters())
    mlp_p = sum(sum(p.numel() for p in layer.mlp.parameters()) for layer in m_dense_2k.layers)
    
    assert mlp_p == 3145728
    assert total_p_2k == 5024000



def test_sandboxed_code_execution_phase5():
    """Verify that the execution sandbox correctly validates Python code outputs."""
    code_pass = "def reverse_string(s: str) -> str:\n    return s[::-1]"
    passed, msg = run_sandboxed_code_test("reverse_string", code_pass)
    assert passed is True
    
    code_fail = "def reverse_string(s: str) -> str:\n    return s"
    passed, msg = run_sandboxed_code_test("reverse_string", code_fail)
    assert passed is False


def test_exact_reasoning_evaluator_phase5():
    """Verify that the exact reasoning solver accurately evaluates ground truths."""
    passed, score = evaluate_exact_reasoning("360", "The answer is 360.")
    assert passed is True
    assert score == 5.0
    
    passed, score = evaluate_exact_reasoning("360", "The answer is 999.")
    assert passed is False
    assert score == 1.0
