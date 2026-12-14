"""
ATLAS-PF Phase 8: Single-Layer SVD Initialization and Reconstruction Benchmark.

Loads Layer 0 dense SwiGLU MLP weights directly from pretrained checkpoint shards
or instantiated model, executes SVD factorization and Energy truncation, and measures
Frobenius error and activation discrepancy.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from safetensors.torch import load_file

from atlas_pf.phase8.initialization.weight_transfer import (
    evaluate_single_layer_reconstruction,
    init_factorized_mlp_from_dense,
    init_reduced_mlp_from_dense,
)
from atlas_pf.phase8.models.mlp_adapters import (
    QwenFactorizedMLP,
    QwenReducedWidthMLP,
)


class DenseQwen2MLP(nn.Module):
    def __init__(self, hidden_size=3584, intermediate_size=18944):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = nn.functional.silu

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def load_layer0_dense_mlp() -> nn.Module:
    """Loads Layer 0 MLP weights directly from local safetensors cache."""
    cache_base = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-7B-Instruct" / "snapshots"
    snapshot_dir = next(cache_base.glob("*"))
    shard1_path = snapshot_dir / "model-00001-of-00004.safetensors"

    print(f"Loading Layer 0 weights from {shard1_path.name}...", flush=True)
    tensors = load_file(str(shard1_path))

    dense_mlp = DenseQwen2MLP(hidden_size=3584, intermediate_size=18944).to(torch.float16)
    dense_mlp.gate_proj.weight.data.copy_(tensors["model.layers.0.mlp.gate_proj.weight"])
    dense_mlp.up_proj.weight.data.copy_(tensors["model.layers.0.mlp.up_proj.weight"])
    dense_mlp.down_proj.weight.data.copy_(tensors["model.layers.0.mlp.down_proj.weight"])

    return dense_mlp


def run_single_layer_experiment(dense_mlp: nn.Module = None, layer_idx: int = 0) -> Dict[str, Any]:
    if dense_mlp is None:
        dense_mlp = load_layer0_dense_mlp()

    print(f"Running Single-Layer Reconstruction Benchmark on Layer {layer_idx} MLP...", flush=True)

    hidden_size = dense_mlp.gate_proj.in_features
    intermediate_size = dense_mlp.gate_proj.out_features

    # Representative activation batch [batch_size=4, seq_len=16, hidden_size=3584]
    torch.manual_seed(42)
    sample_activations = torch.randn(4, 16, hidden_size, dtype=dense_mlp.gate_proj.weight.dtype)

    experiment_results = {
        "layer_index": layer_idx,
        "dense_mlp_params": sum(p.numel() for p in dense_mlp.parameters()),
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "evaluated_variants": {},
    }

    # 1. Reduced-Width MLP (R = 7104)
    print("  Evaluating Reduced-Width MLP (R=7104)...", flush=True)
    reduced_mlp = init_reduced_mlp_from_dense(dense_mlp, reduced_size=7104)
    red_metrics = evaluate_single_layer_reconstruction(dense_mlp, reduced_mlp, sample_activations)
    experiment_results["evaluated_variants"]["reduced_width_R7104"] = {
        "variant_type": "reduced_width",
        "intermediate_size": 7104,
        "parameters": sum(p.numel() for p in reduced_mlp.parameters()),
        "mlp_reduction_pct": 62.50,
        "metrics": red_metrics,
    }

    # 2. Factorized MLP across derived ranks (1506, 904, 482)
    for r in [1506, 904, 482]:
        print(f"  Evaluating Factorized MLP (r={r})...", flush=True)
        fact_mlp = init_factorized_mlp_from_dense(dense_mlp, rank=r)
        fact_metrics = evaluate_single_layer_reconstruction(dense_mlp, fact_mlp, sample_activations)
        actual_red = ((203685888 - (3 * r * (3584 + 18944))) / 203685888) * 100.0
        experiment_results["evaluated_variants"][f"factorized_rank_{r}"] = {
            "variant_type": "factorized_svd",
            "rank": r,
            "parameters": sum(p.numel() for p in fact_mlp.parameters()),
            "mlp_reduction_pct": round(actual_red, 2),
            "metrics": fact_metrics,
        }

    return experiment_results


def save_single_layer_results(results_data: Dict[str, Any], results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "single_layer_reconstruction.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_data, f, indent=4)
    print(f"  Saved: {json_path}")


if __name__ == "__main__":
    results_dir = Path(__file__).resolve().parent.parent / "results"
    res = run_single_layer_experiment(layer_idx=0)
    save_single_layer_results(res, results_dir)
