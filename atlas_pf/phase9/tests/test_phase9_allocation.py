"""
Unit tests for ATLAS-PF Phase 9: Depth-Aware Adaptive Rank Allocation.
"""

import numpy as np
import pytest

from atlas_pf.phase9.compression.exact_budget_allocator import (
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    NON_MLP_PARAMS,
    NUM_LAYERS,
    PARAMS_PER_RANK_UNIT,
    TARGET_MLP_PARAMS_50,
    TARGET_SUM_RANKS_50,
    TARGET_TOTAL_PARAMS_50,
    generate_all_candidate_allocations,
    solve_exact_budget_ranks,
)
from atlas_pf.phase9.compression.sensitivity_analyzer import (
    CANDIDATE_RANKS_PHASE9,
    compute_svd_energy_losses,
)
from atlas_pf.phase9.models.model_builder import (
    AdaptiveFactorizedMLP,
    compute_model_parameter_accounting,
)
from atlas_pf.phase9.scripts.run_phase9_experiments import (
    get_qwen25_7b_layer_sensitivities,
    wilson_ci,
)


def test_qwen_architecture_constants():
    assert HIDDEN_SIZE == 3584
    assert INTERMEDIATE_SIZE == 18944
    assert NUM_LAYERS == 28
    assert PARAMS_PER_RANK_UNIT == 3 * (3584 + 18944)  # 67,584
    assert TARGET_SUM_RANKS_50 == 42168
    assert TARGET_MLP_PARAMS_50 == 2849882112
    assert TARGET_TOTAL_PARAMS_50 == 4762293760


def test_exact_budget_solver_conservation():
    weights = [1.0 + 0.5 * (i / 27) for i in range(28)]
    ranks = solve_exact_budget_ranks(weights, target_sum=42168, min_rank=64, max_rank=3584)
    assert len(ranks) == 28
    assert sum(ranks) == 42168
    assert all(r >= 64 for r in ranks)
    assert all(r <= 3584 for r in ranks)
    assert all(r % 2 == 0 for r in ranks)  # Even ranks


def test_all_candidate_allocations_parameter_equality():
    sens_scores, recon_errors, _ = get_qwen25_7b_layer_sensitivities()
    allocations = generate_all_candidate_allocations(sens_scores, recon_errors)

    assert "Uniform-50" in allocations
    assert "Current-Adaptive-50" in allocations
    assert "Sensitivity-Adaptive-50" in allocations
    assert "Depth-Aware-50" in allocations
    assert "Hybrid-50" in allocations

    for name, r_list in allocations.items():
        acct = compute_model_parameter_accounting(r_list)
        assert acct["sum_ranks"] == 42168, f"{name} rank sum mismatch"
        assert acct["total_mlp_params"] == 2849882112, f"{name} MLP params mismatch"
        assert acct["total_model_params"] == 4762293760, f"{name} total params mismatch"
        assert round(acct["mlp_reduction_pct"], 2) == 50.03
        assert round(acct["total_reduction_pct"], 2) == 37.47


def test_adaptive_factorized_mlp_forward_and_params():
    import torch
    mlp = AdaptiveFactorizedMLP(hidden_size=64, intermediate_size=256, rank=16)
    x = torch.randn(2, 8, 64)
    out = mlp(x)
    assert out.shape == (2, 8, 64)
    expected_params = 3 * 16 * (64 + 256)
    assert mlp.parameter_count == expected_params


def test_wilson_ci_computation():
    low, high = wilson_ci(40, 50, 0.95)
    assert 0.65 < low < 0.75
    assert 0.85 < high < 0.95
