"""
Unit tests for ATLAS-PF Phase 8 Stage 6: Adaptive Low-Rank Allocation.
"""

import pytest
import torch
import torch.nn as nn

from atlas_pf.phase8.compression.adaptive_allocator import (
    generate_adaptive_allocations,
    solve_exact_budget_ranks,
)
from atlas_pf.phase8.models.mlp_adapters import (
    QwenFactorizedMLP,
    replace_qwen_mlp,
    restore_qwen_mlp,
)


def test_budget_solver_exact_conservation():
    raw_weights = [1.0 + 0.1 * i for i in range(28)]
    for target_r in [1506, 904, 482]:
        ranks = solve_exact_budget_ranks(raw_weights, target_r)
        assert len(ranks) == 28
        assert sum(ranks) == 28 * target_r
        for r in ranks:
            assert isinstance(r, int)
            assert r % 2 == 0  # even integer
            assert 64 <= r <= 3584


def test_adaptive_allocations_generation_and_equality():
    sensitivity = [0.5 + 0.02 * i for i in range(28)]
    recon_err = [0.4 + 0.01 * i for i in range(28)]

    allocs = generate_adaptive_allocations(sensitivity, recon_err)
    assert "50%" in allocs
    assert "70%" in allocs
    assert "84%" in allocs

    for name, data in allocs.items():
        assert data["parameter_difference"] == 0
        assert data["conservation_percentage"] == 100.0
        assert len(data["strategy_c_hybrid"]) == 28


def test_variable_rank_factorized_mlp_instantiation():
    hidden_size = 3584
    intermediate_size = 18944

    # Test distinct ranks on different layers
    ranks_sample = [1200, 1506, 1800]
    for r in ranks_sample:
        mlp = QwenFactorizedMLP(hidden_size, intermediate_size, rank=r)
        x = torch.randn(2, 4, hidden_size)
        out = mlp(x)
        assert out.shape == (2, 4, hidden_size)
        expected_params = 3 * r * (hidden_size + intermediate_size)
        actual_params = sum(p.numel() for p in mlp.parameters())
        assert actual_params == expected_params
