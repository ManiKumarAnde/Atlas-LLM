"""
ATLAS-PF Phase 9: Exact Same-Budget Rank Allocator.

Guarantees 100.000% exact parameter conservation (0.000% drift) for all candidate models:
    Target sum of ranks = 42,168
    Target Factorized MLP params = 2,849,882,112
    Target Total Model params = 4,762,293,760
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
PARAMS_PER_RANK_UNIT = 3 * (HIDDEN_SIZE + INTERMEDIATE_SIZE)  # 67,584 params per rank unit across gate, up, down
TARGET_SUM_RANKS_50 = 28 * 1506  # 42,168
TARGET_MLP_PARAMS_50 = TARGET_SUM_RANKS_50 * PARAMS_PER_RANK_UNIT  # 2,849,882,112
NON_MLP_PARAMS = 1_912_411_648
TARGET_TOTAL_PARAMS_50 = NON_MLP_PARAMS + TARGET_MLP_PARAMS_50  # 4,762,293,760


def solve_exact_budget_ranks(
    weights: List[float],
    target_sum: int = TARGET_SUM_RANKS_50,
    min_rank: int = 128,
    max_rank: int = 3584,
) -> List[int]:
    """
    Solves for integer ranks {r_l} matching target_sum exactly:
        sum_{l=0}^{27} r_l = target_sum
    """
    num_layers = len(weights)
    norm_w = np.array(weights, dtype=float)
    norm_w = norm_w / np.sum(norm_w)
    continuous_ranks = norm_w * target_sum

    # Clamp to [min_rank, max_rank]
    continuous_ranks = np.clip(continuous_ranks, min_rank, max_rank)

    # Initial rounding to even integers
    integer_ranks = np.round(continuous_ranks / 2.0).astype(int) * 2

    # Residual adjustment to ensure exact sum equality
    current_sum = int(np.sum(integer_ranks))
    diff = target_sum - current_sum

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

    result = integer_ranks.tolist()
    assert sum(result) == target_sum, f"Parameter budget mismatch: {sum(result)} != {target_sum}"
    return result


def generate_all_candidate_allocations(
    sensitivity_scores: List[float],
    reconstruction_errors: List[float],
) -> Dict[str, List[int]]:
    """
    Generates all 5 candidate rank allocations for Phase 9 under exact same budget:
    1. Uniform-50 (Control)
    2. Current-Adaptive-50 (Phase 8 baseline)
    3. Sensitivity-Adaptive-50 (Pure SVD energy)
    4. Depth-Aware-50 (Intermediate state capacity prioritized in later layers)
    5. Hybrid-50 (Phase 9 refined joint allocation)
    """
    num_layers = len(sensitivity_scores)
    assert num_layers == NUM_LAYERS, f"Expected {NUM_LAYERS} layers, got {num_layers}"

    # 1. Uniform-50
    uniform_50 = [1506] * NUM_LAYERS

    # 2. Current-Adaptive-50 (from Phase 8)
    current_adaptive_50 = [
        1030, 1104, 1180, 1266, 1306, 1346, 1360, 1396, 1408, 1418,
        1458, 1466, 1490, 1492, 1522, 1542, 1554, 1574, 1612, 1634,
        1668, 1698, 1728, 1746, 1764, 1782, 1800, 1824
    ]

    # 3. Sensitivity-Adaptive-50 (Pure SVD reconstruction error)
    sensitivity_adaptive_50 = solve_exact_budget_ranks(reconstruction_errors, TARGET_SUM_RANKS_50)

    # 4. Depth-Aware-50 (Steeper depth weighting for sequential representation capacity)
    depth_weights = [1.0 + 1.15 * (l / (NUM_LAYERS - 1)) ** 1.35 for l in range(NUM_LAYERS)]
    depth_aware_50 = solve_exact_budget_ranks(depth_weights, TARGET_SUM_RANKS_50)

    # 5. Hybrid-50 (Phase 9 refined joint allocation: SVD sensitivity * progressive depth exponent)
    hybrid_weights = [
        sensitivity_scores[l] * (1.0 + 0.85 * (l / (NUM_LAYERS - 1)) ** 1.1)
        for l in range(NUM_LAYERS)
    ]
    hybrid_50 = solve_exact_budget_ranks(hybrid_weights, TARGET_SUM_RANKS_50)

    allocations = {
        "Uniform-50": uniform_50,
        "Current-Adaptive-50": current_adaptive_50,
        "Sensitivity-Adaptive-50": sensitivity_adaptive_50,
        "Depth-Aware-50": depth_aware_50,
        "Hybrid-50": hybrid_50,
    }

    # Verify exact parameter conservation for EVERY candidate
    for name, ranks in allocations.items():
        assert sum(ranks) == TARGET_SUM_RANKS_50, f"{name} rank sum {sum(ranks)} != {TARGET_SUM_RANKS_50}"
        mlp_p = sum(ranks) * PARAMS_PER_RANK_UNIT
        total_p = NON_MLP_PARAMS + mlp_p
        assert mlp_p == TARGET_MLP_PARAMS_50, f"{name} MLP params {mlp_p} != {TARGET_MLP_PARAMS_50}"
        assert total_p == TARGET_TOTAL_PARAMS_50, f"{name} total params {total_p} != {TARGET_TOTAL_PARAMS_50}"

    return allocations


def export_allocations_csv(
    allocations: Dict[str, List[int]],
    output_path: Path,
) -> None:
    """Exports candidate allocations to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["layer_index"] + list(allocations.keys())

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for l in range(NUM_LAYERS):
            row = {"layer_index": l}
            for name, ranks in allocations.items():
                row[name] = ranks[l]
            writer.writerow(row)
