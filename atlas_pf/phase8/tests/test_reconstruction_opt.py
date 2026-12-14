"""
Unit tests for ATLAS-PF Phase 8 Reconstruction Optimizer and Random Initializer.
"""

import torch
import torch.nn as nn
import pytest

from atlas_pf.phase8.initialization.random_init import (
    init_factorized_mlp_random,
    init_reduced_mlp_random,
)
from atlas_pf.phase8.initialization.reconstruction_optimizer import (
    generate_calibration_activations,
    optimize_mlp_reconstruction,
)
from atlas_pf.phase8.models.mlp_adapters import (
    QwenFactorizedMLP,
    QwenReducedWidthMLP,
)


class MockDenseMLP(nn.Module):
    def __init__(self, hidden_size=64, intermediate_size=128):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = nn.functional.silu

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def test_random_initialization_reduced_and_factorized():
    red_mlp = init_reduced_mlp_random(hidden_size=64, reduced_size=32, dtype=torch.float32)
    assert isinstance(red_mlp, QwenReducedWidthMLP)
    assert red_mlp.gate_proj.weight.shape == (32, 64)
    assert red_mlp.down_proj.weight.shape == (64, 32)
    assert torch.std(red_mlp.gate_proj.weight.data) > 0.0

    fact_mlp = init_factorized_mlp_random(hidden_size=64, intermediate_size=128, rank=16, dtype=torch.float32)
    assert isinstance(fact_mlp, QwenFactorizedMLP)
    assert fact_mlp.gate_proj.A.weight.shape == (16, 64)
    assert fact_mlp.gate_proj.B.weight.shape == (128, 16)


def test_reconstruction_optimizer_loss_reduction():
    dense_mlp = MockDenseMLP(hidden_size=64, intermediate_size=128).to(torch.float32)
    red_mlp = QwenReducedWidthMLP(hidden_size=64, intermediate_size=32, bias=False).to(torch.float32)

    train_x, val_x = generate_calibration_activations(hidden_size=64, num_samples=8, seq_len=4, dtype=torch.float32)

    res = optimize_mlp_reconstruction(
        dense_mlp=dense_mlp,
        compressed_mlp=red_mlp,
        train_x=train_x,
        val_x=val_x,
        num_steps=15,
        lr=5e-3,
    )

    assert res["num_steps"] == 15
    assert res["final_train_mse"] < res["initial_train_mse"]
    assert res["train_relative_improvement_pct"] > 0.0
    assert res["final_val_relative_l2_error"] < 2.0
