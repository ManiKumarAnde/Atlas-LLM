"""
ATLAS-PF Phase 8: Layer-wise Compression Sensitivity Benchmark.

Evaluates SVD, Reduced-Width, and Reconstruction initializations across layer depth:
- Early layer: Layer 0
- Middle layer: Layer 13
- Late layer: Layer 27

Optimized with single-pass SVD decomposition per projection and multi-rank slicing.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from safetensors.torch import load_file

from atlas_pf.phase8.evaluation.activation_metrics import compute_activation_statistics
from atlas_pf.phase8.initialization.random_init import (
    init_factorized_mlp_random,
    init_reduced_mlp_random,
)
from atlas_pf.phase8.initialization.reconstruction_optimizer import (
    generate_calibration_activations,
    optimize_mlp_reconstruction,
)
from atlas_pf.phase8.initialization.weight_transfer import (
    init_reduced_mlp_from_dense,
)
from atlas_pf.phase8.models.mlp_adapters import (
    LowRankLinear,
    QwenFactorizedMLP,
    QwenReducedWidthMLP,
)
from atlas_pf.phase8.scripts.single_layer_experiment import DenseQwen2MLP


def find_safetensors_shard_for_layer(layer_idx: int) -> Path:
    cache_base = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-7B-Instruct" / "snapshots"
    snapshot_dir = next(cache_base.glob("*"))

    index_path = snapshot_dir / "model.safetensors.index.json"
    with open(index_path, "r", encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]

    target_key = f"model.layers.{layer_idx}.mlp.gate_proj.weight"
    shard_filename = weight_map.get(target_key, "model-00001-of-00004.safetensors")
    return snapshot_dir / shard_filename


def load_dense_mlp_for_layer(layer_idx: int) -> nn.Module:
    shard_path = find_safetensors_shard_for_layer(layer_idx)
    print(f"Loading Layer {layer_idx} weights from {shard_path.name}...", flush=True)
    tensors = load_file(str(shard_path))

    dense_mlp = DenseQwen2MLP(hidden_size=3584, intermediate_size=18944).to(torch.float16)
    dense_mlp.gate_proj.weight.data.copy_(tensors[f"model.layers.{layer_idx}.mlp.gate_proj.weight"])
    dense_mlp.up_proj.weight.data.copy_(tensors[f"model.layers.{layer_idx}.mlp.up_proj.weight"])
    dense_mlp.down_proj.weight.data.copy_(tensors[f"model.layers.{layer_idx}.mlp.down_proj.weight"])

    return dense_mlp


def compute_svd_cache_for_projections(dense_mlp: nn.Module) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Computes full SVD for gate, up, and down projections once."""
    print("  Decomposing weight matrices via SVD (single pass)...", flush=True)
    cache = {}
    for name in ["gate_proj", "up_proj", "down_proj"]:
        linear = getattr(dense_mlp, name)
        W = linear.weight.data.float()
        # W: [out_features, in_features]
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        cache[name] = (U, S, Vh)
    return cache


def create_factorized_linear_from_svd_cache(
    U: torch.Tensor,
    S: torch.Tensor,
    Vh: torch.Tensor,
    rank: int,
    in_features: int,
    out_features: int,
    bias: nn.Parameter = None,
    dtype: torch.dtype = torch.float16,
) -> LowRankLinear:
    """Instantiates a LowRankLinear by slicing precomputed SVD factors."""
    fact_linear = LowRankLinear(in_features, out_features, rank, bias=bias is not None).to(dtype=dtype)

    U_r = U[:, :rank]
    S_r = S[:rank]
    Vh_r = Vh[:rank, :]

    sqrt_S = torch.sqrt(S_r)
    # A: [r, in_features]
    A_weight = sqrt_S.unsqueeze(1) * Vh_r
    # B: [out_features, r]
    B_weight = U_r * sqrt_S.unsqueeze(0)

    fact_linear.A.weight.data.copy_(A_weight.to(dtype))
    fact_linear.B.weight.data.copy_(B_weight.to(dtype))

    if bias is not None and fact_linear.bias is not None:
        fact_linear.bias.data.copy_(bias.data)

    return fact_linear


def init_factorized_mlp_from_cache(
    dense_mlp: nn.Module,
    svd_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    rank: int,
) -> QwenFactorizedMLP:
    hidden_size = dense_mlp.gate_proj.in_features
    intermediate_size = dense_mlp.gate_proj.out_features
    dtype = dense_mlp.gate_proj.weight.dtype

    fact_mlp = QwenFactorizedMLP(hidden_size, intermediate_size, rank=rank, bias=False).to(dtype=dtype)

    U_g, S_g, Vh_g = svd_cache["gate_proj"]
    fact_mlp.gate_proj = create_factorized_linear_from_svd_cache(U_g, S_g, Vh_g, rank, hidden_size, intermediate_size, dtype=dtype)

    U_u, S_u, Vh_u = svd_cache["up_proj"]
    fact_mlp.up_proj = create_factorized_linear_from_svd_cache(U_u, S_u, Vh_u, rank, hidden_size, intermediate_size, dtype=dtype)

    U_d, S_d, Vh_d = svd_cache["down_proj"]
    fact_mlp.down_proj = create_factorized_linear_from_svd_cache(U_d, S_d, Vh_d, rank, intermediate_size, hidden_size, dtype=dtype)

    return fact_mlp


def profile_layer_sensitivity(layer_indices: List[int] = [0, 13, 27]) -> Dict[str, Any]:
    print("=" * 80, flush=True)
    print("   ATLAS-PF PHASE 8: LAYER-WISE COMPRESSION SENSITIVITY PROFILE", flush=True)
    print("=" * 80, flush=True)

    # Fixed calibration activations [num_samples=16, seq_len=16, d=3584] = 256 tokens
    train_x, val_x = generate_calibration_activations(hidden_size=3584, num_samples=16, seq_len=16, seed=42)

    layer_results: Dict[str, Any] = {}

    for l_idx in layer_indices:
        print(f"\n>>> Profiling Layer {l_idx}...", flush=True)
        dense_mlp = load_dense_mlp_for_layer(l_idx)
        svd_cache = compute_svd_cache_for_projections(dense_mlp)

        layer_data: Dict[str, Any] = {"layer_index": l_idx, "variants": {}}

        # 1. Reduced-Width R=7104 (SVD/Energy vs Random vs Reconstruction)
        print("  - Evaluating Reduced-Width R=7104 (Energy Truncation)...", flush=True)
        red_energy = init_reduced_mlp_from_dense(dense_mlp, reduced_size=7104)
        stats_energy = compute_activation_statistics(dense_mlp, red_energy, val_x)
        layer_data["variants"]["reduced_energy"] = stats_energy

        print("  - Evaluating Reduced-Width R=7104 (Random)...", flush=True)
        red_rand = init_reduced_mlp_random(hidden_size=3584, reduced_size=7104, seed=42 + l_idx)
        stats_rand = compute_activation_statistics(dense_mlp, red_rand, val_x)
        layer_data["variants"]["reduced_random"] = stats_rand

        print("  - Evaluating Reduced-Width R=7104 (Reconstruction Optimization)...", flush=True)
        red_recon = init_reduced_mlp_from_dense(dense_mlp, reduced_size=7104)
        recon_telemetry = optimize_mlp_reconstruction(dense_mlp, red_recon, train_x, val_x, num_steps=30, lr=1e-3)
        stats_recon = compute_activation_statistics(dense_mlp, red_recon, val_x)
        stats_recon["reconstruction_training"] = recon_telemetry
        layer_data["variants"]["reduced_reconstruction"] = stats_recon

        # 2. Factorized-50% r=1506
        print("  - Evaluating Factorized-50% r=1506 (SVD)...", flush=True)
        fact50_svd = init_factorized_mlp_from_cache(dense_mlp, svd_cache, rank=1506)
        stats_f50_svd = compute_activation_statistics(dense_mlp, fact50_svd, val_x)
        layer_data["variants"]["factorized_50_svd"] = stats_f50_svd

        print("  - Evaluating Factorized-50% r=1506 (Reconstruction Optimization)...", flush=True)
        fact50_recon = init_factorized_mlp_from_cache(dense_mlp, svd_cache, rank=1506)
        f50_recon_telemetry = optimize_mlp_reconstruction(dense_mlp, fact50_recon, train_x, val_x, num_steps=30, lr=1e-3)
        stats_f50_recon = compute_activation_statistics(dense_mlp, fact50_recon, val_x)
        stats_f50_recon["reconstruction_training"] = f50_recon_telemetry
        layer_data["variants"]["factorized_50_reconstruction"] = stats_f50_recon

        # 3. Factorized-70% r=904 (SVD)
        print("  - Evaluating Factorized-70% r=904 (SVD)...", flush=True)
        fact70_svd = init_factorized_mlp_from_cache(dense_mlp, svd_cache, rank=904)
        stats_f70_svd = compute_activation_statistics(dense_mlp, fact70_svd, val_x)
        layer_data["variants"]["factorized_70_svd"] = stats_f70_svd

        # 4. Factorized-84% r=482 (SVD)
        print("  - Evaluating Factorized-84% r=482 (SVD)...", flush=True)
        fact84_svd = init_factorized_mlp_from_cache(dense_mlp, svd_cache, rank=482)
        stats_f84_svd = compute_activation_statistics(dense_mlp, fact84_svd, val_x)
        layer_data["variants"]["factorized_84_svd"] = stats_f84_svd

        layer_results[f"layer_{l_idx}"] = layer_data

    return layer_results


def save_layerwise_reports(results: Dict[str, Any], results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)

    json_path = results_dir / "layerwise_sensitivity.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    print(f"\n  Saved: {json_path}", flush=True)

    # Generate Markdown Table
    md_lines = [
        "# ATLAS-PF Phase 8: Layer-wise Compression Sensitivity Profile",
        "",
        "Evaluates relative activation L2 error distributions (Mean, Median, P90, P95) across depth:",
        "- Early Layer (Layer 0)",
        "- Middle Layer (Layer 13)",
        "- Late Layer (Layer 27)",
        "",
        "| Layer | Variant | Init Strategy | Mean Rel L2 Error | Median Rel L2 Error | P90 Rel L2 Error | P95 Rel L2 Error |",
        "|---|---|---|---|---|---|---|",
    ]

    for l_key, l_data in results.items():
        l_idx = l_data["layer_index"]
        variants = l_data["variants"]
        for v_name, stats in variants.items():
            init_strat = "Energy Truncation" if "energy" in v_name else ("Random" if "random" in v_name else ("Reconstruction Opt" if "recon" in v_name else "Truncated SVD"))
            md_lines.append(
                f"| Layer {l_idx} | `{v_name}` | {init_strat} | {stats['mean_relative_l2_error']:.4f} | {stats['median_relative_l2_error']:.4f} | {stats['p90_relative_l2_error']:.4f} | {stats['p95_relative_l2_error']:.4f} |"
            )

    md_path = results_dir / "layerwise_sensitivity.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print(f"  Saved: {md_path}", flush=True)


if __name__ == "__main__":
    results_dir = Path(__file__).resolve().parent.parent / "results"
    res = profile_layer_sensitivity([0, 13, 27])
    save_layerwise_reports(res, results_dir)
