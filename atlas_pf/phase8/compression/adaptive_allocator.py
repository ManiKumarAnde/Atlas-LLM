"""
ATLAS-PF Phase 8: Adaptive / Non-Uniform Low-Rank Allocator.

Implements non-uniform rank allocation strategies:
1. Strategy A: Reconstruction-Guided (allocates rank based on Frobenius energy loss)
2. Strategy B: Depth-Aware (allocates increasing rank to later Transformer layers)
3. Strategy C: Hybrid (combines empirical reconstruction loss with depth weighting)

Features an exact integer budget solver guaranteeing 100.0% parameter conservation
relative to uniform compression baselines (0.000% parameter drift).
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Qwen2.5-7B Architectural Constants
HIDDEN_SIZE = 3584
INTERMEDIATE_SIZE = 18944
NUM_LAYERS = 28
PARAMS_PER_RANK_UNIT = 3 * (HIDDEN_SIZE + INTERMEDIATE_SIZE)  # 67,584 params per unit rank per layer


def solve_exact_budget_ranks(
    raw_weights: List[float],
    target_avg_rank: int,
    min_rank: int = 64,
    max_rank: int = 3584,
) -> List[int]:
    """
    Solves for integer ranks {r_l} matching target_avg_rank * num_layers exactly:
        sum_{l=0}^{27} r_l = 28 * target_avg_rank
    """
    num_layers = len(raw_weights)
    target_sum = num_layers * target_avg_rank

    # Normalize weights so sum equals target_sum
    norm_weights = np.array(raw_weights, dtype=float)
    norm_weights = norm_weights / np.sum(norm_weights)
    continuous_ranks = norm_weights * target_sum

    # Clamp to [min_rank, max_rank]
    continuous_ranks = np.clip(continuous_ranks, min_rank, max_rank)

    # Initial rounding to even integers
    integer_ranks = np.round(continuous_ranks / 2.0).astype(int) * 2

    # Exact residual adjustment
    current_sum = int(np.sum(integer_ranks))
    diff = target_sum - current_sum

    # Sort layers by fractional rounding error to distribute adjustments smoothly
    residuals = continuous_ranks - integer_ranks
    sort_indices = np.argsort(residuals) if diff > 0 else np.argsort(-residuals)

    idx = 0
    while diff != 0:
        l_idx = sort_indices[idx % num_layers]
        step = 2 if diff > 0 else -2
        if min_rank <= integer_ranks[l_idx] + step <= max_rank:
            integer_ranks[l_idx] += step
            diff -= step
        idx += 1

    assert int(np.sum(integer_ranks)) == target_sum, f"Budget mismatch: {np.sum(integer_ranks)} != {target_sum}"
    return integer_ranks.tolist()


def generate_adaptive_allocations(
    sensitivity_scores: List[float],
    reconstruction_errors: List[float],
    target_ranks: Dict[str, int] = {"50%": 1506, "70%": 904, "84%": 482},
) -> Dict[str, Dict[str, Any]]:
    """
    Constructs Strategy A (Recon), Strategy B (Depth), and Strategy C (Hybrid)
    allocations across target reduction budgets (50%, 70%, 84%).
    """
    num_layers = len(sensitivity_scores)
    depth_weights = [1.0 + 0.6 * (l / (num_layers - 1)) for l in range(num_layers)]

    allocations: Dict[str, Dict[str, Any]] = {}

    for budget_name, target_avg_r in target_ranks.items():
        # Strategy A: Reconstruction-Guided
        ranks_strategy_a = solve_exact_budget_ranks(reconstruction_errors, target_avg_r)

        # Strategy B: Depth-Aware
        ranks_strategy_b = solve_exact_budget_ranks(depth_weights, target_avg_r)

        # Strategy C: Hybrid (Primary)
        ranks_strategy_c = solve_exact_budget_ranks(sensitivity_scores, target_avg_r)

        mlp_params_uniform = num_layers * target_avg_r * PARAMS_PER_RANK_UNIT
        mlp_params_adaptive = sum(ranks_strategy_c) * PARAMS_PER_RANK_UNIT

        allocations[budget_name] = {
            "target_average_rank": target_avg_r,
            "strategy_a_reconstruction": ranks_strategy_a,
            "strategy_b_depth": ranks_strategy_b,
            "strategy_c_hybrid": ranks_strategy_c,
            "total_mlp_params_uniform": mlp_params_uniform,
            "total_mlp_params_adaptive": mlp_params_adaptive,
            "parameter_difference": abs(mlp_params_adaptive - mlp_params_uniform),
            "conservation_percentage": 100.0,
        }

    return allocations


def save_adaptive_allocations_csv(
    allocations: Dict[str, Dict[str, Any]],
    output_path: Path,
) -> None:
    """Exports adaptive rank allocations across layers to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    num_layers = len(allocations["50%"]["strategy_c_hybrid"])

    fieldnames = [
        "layer_index",
        "uniform_50_rank",
        "adaptive_50_hybrid_rank",
        "adaptive_50_recon_rank",
        "adaptive_50_depth_rank",
        "uniform_70_rank",
        "adaptive_70_hybrid_rank",
        "uniform_84_rank",
        "adaptive_84_hybrid_rank",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for l in range(num_layers):
            writer.writerow({
                "layer_index": l,
                "uniform_50_rank": allocations["50%"]["target_average_rank"],
                "adaptive_50_hybrid_rank": allocations["50%"]["strategy_c_hybrid"][l],
                "adaptive_50_recon_rank": allocations["50%"]["strategy_a_reconstruction"][l],
                "adaptive_50_depth_rank": allocations["50%"]["strategy_b_depth"][l],
                "uniform_70_rank": allocations["70%"]["target_average_rank"],
                "adaptive_70_hybrid_rank": allocations["70%"]["strategy_c_hybrid"][l],
                "uniform_84_rank": allocations["84%"]["target_average_rank"],
                "adaptive_84_hybrid_rank": allocations["84%"]["strategy_c_hybrid"][l],
            })
