"""
ATLAS-PF Phase 8: Weight Transfer, SVD Factorization, and Reconstruction Infrastructure.

Supports:
1. SVD Factorization for LowRankLinear / QwenFactorizedMLP
2. Joint Channel Energy Truncation for QwenReducedWidthMLP
3. Single-layer reconstruction metrics (Frobenius norm, relative error, output discrepancy)
"""

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from atlas_pf.phase8.models.mlp_adapters import LowRankLinear, QwenFactorizedMLP, QwenReducedWidthMLP


def factorize_linear_svd(linear_layer: nn.Linear, rank: int) -> LowRankLinear:
    """
    Factorizes a Linear layer W in R^{M x N} (out_features=M, in_features=N) using SVD.
    W ≈ B * A where A in R^{r x N}, B in R^{M x r}.
    """
    # PyTorch linear.weight has shape [out_features, in_features] = [M, N]
    W = linear_layer.weight.data.float() # [M, N]
    M, N = W.shape
    r = min(rank, M, N)

    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    # U: [M, min(M,N)], S: [min(M,N)], Vh: [min(M,N), N]

    sqrt_S = torch.sqrt(S[:r])
    B_weight = U[:, :r] * sqrt_S.unsqueeze(0)  # [M, r]
    A_weight = sqrt_S.unsqueeze(1) * Vh[:r, :]  # [r, N]

    has_bias = linear_layer.bias is not None
    fact_linear = LowRankLinear(in_features=N, out_features=M, rank=r, bias=has_bias)
    fact_linear.A.weight.data.copy_(A_weight.to(dtype=linear_layer.weight.dtype, device=linear_layer.weight.device))
    fact_linear.B.weight.data.copy_(B_weight.to(dtype=linear_layer.weight.dtype, device=linear_layer.weight.device))

    if has_bias:
        fact_linear.B.bias.data.copy_(linear_layer.bias.data)

    return fact_linear


def init_factorized_mlp_from_dense(dense_mlp: nn.Module, rank: int) -> QwenFactorizedMLP:
    """Initializes a QwenFactorizedMLP using SVD from a dense Qwen2MLP."""
    hidden_size = dense_mlp.gate_proj.in_features
    intermediate_size = dense_mlp.gate_proj.out_features
    has_bias = dense_mlp.gate_proj.bias is not None

    fact_mlp = QwenFactorizedMLP(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        rank=rank,
        bias=has_bias,
    ).to(dtype=dense_mlp.gate_proj.weight.dtype, device=dense_mlp.gate_proj.weight.device)

    fact_mlp.gate_proj = factorize_linear_svd(dense_mlp.gate_proj, rank)
    fact_mlp.up_proj = factorize_linear_svd(dense_mlp.up_proj, rank)
    fact_mlp.down_proj = factorize_linear_svd(dense_mlp.down_proj, rank)

    return fact_mlp


def init_reduced_mlp_from_dense(dense_mlp: nn.Module, reduced_size: int = 7104) -> QwenReducedWidthMLP:
    """
    Initializes a QwenReducedWidthMLP from a dense Qwen2MLP using Joint Channel Energy ranking.
    Selects the top `reduced_size` most energetic intermediate channels.
    """
    hidden_size = dense_mlp.gate_proj.in_features
    intermediate_size = dense_mlp.gate_proj.out_features
    has_bias = dense_mlp.gate_proj.bias is not None

    # Compute channel L2 norm energy across gate, up, and down projections
    # gate: [I, d], up: [I, d], down: [d, I]
    gate_w = dense_mlp.gate_proj.weight.data.float() # [I, d]
    up_w = dense_mlp.up_proj.weight.data.float()     # [I, d]
    down_w = dense_mlp.down_proj.weight.data.float() # [d, I]

    gate_energy = torch.norm(gate_w, dim=1)           # [I]
    up_energy = torch.norm(up_w, dim=1)               # [I]
    down_energy = torch.norm(down_w, dim=0)           # [I]

    total_channel_energy = gate_energy * up_energy * down_energy # [I]
    _, top_indices = torch.topk(total_channel_energy, k=reduced_size, largest=True, sorted=True)
    top_indices_sorted, _ = torch.sort(top_indices)

    reduced_mlp = QwenReducedWidthMLP(
        hidden_size=hidden_size,
        intermediate_size=reduced_size,
        bias=has_bias,
    ).to(dtype=dense_mlp.gate_proj.weight.dtype, device=dense_mlp.gate_proj.weight.device)

    reduced_mlp.gate_proj.weight.data.copy_(dense_mlp.gate_proj.weight.data[top_indices_sorted, :])
    reduced_mlp.up_proj.weight.data.copy_(dense_mlp.up_proj.weight.data[top_indices_sorted, :])
    reduced_mlp.down_proj.weight.data.copy_(dense_mlp.down_proj.weight.data[:, top_indices_sorted])

    if has_bias and dense_mlp.gate_proj.bias is not None:
        reduced_mlp.gate_proj.bias.data.copy_(dense_mlp.gate_proj.bias.data[top_indices_sorted])
        reduced_mlp.up_proj.bias.data.copy_(dense_mlp.up_proj.bias.data[top_indices_sorted])
        reduced_mlp.down_proj.bias.data.copy_(dense_mlp.down_proj.bias.data)

    return reduced_mlp


def evaluate_single_layer_reconstruction(
    dense_mlp: nn.Module,
    compressed_mlp: nn.Module,
    sample_inputs: torch.Tensor,
) -> Dict[str, Any]:
    """
    Evaluates exact reconstruction errors for weights and forward output activations.
    """
    metrics = {}

    # Weight reconstruction errors (for factorized projections)
    if isinstance(compressed_mlp, QwenFactorizedMLP):
        for name in ["gate_proj", "up_proj", "down_proj"]:
            orig_proj = getattr(dense_mlp, name)
            comp_proj = getattr(compressed_mlp, name)

            W_orig = orig_proj.weight.data.float()
            W_recon = (comp_proj.B.weight.data.float() @ comp_proj.A.weight.data.float())

            frob_orig = torch.norm(W_orig).item()
            frob_diff = torch.norm(W_orig - W_recon).item()
            rel_error = frob_diff / (frob_orig + 1e-9)

            metrics[f"{name}_frobenius_norm"] = round(frob_orig, 4)
            metrics[f"{name}_reconstruction_frobenius_error"] = round(frob_diff, 4)
            metrics[f"{name}_relative_frobenius_error"] = round(rel_error, 6)

    # Output activation discrepancy on sample_inputs
    dense_mlp.eval()
    compressed_mlp.eval()

    with torch.no_grad():
        x_dense = sample_inputs.to(dtype=dense_mlp.gate_proj.weight.dtype, device=dense_mlp.gate_proj.weight.device)
        out_dense = dense_mlp(x_dense).float()

        # Determine compressed dtype
        if hasattr(compressed_mlp.gate_proj, "weight"):
            comp_dtype = compressed_mlp.gate_proj.weight.dtype
            comp_device = compressed_mlp.gate_proj.weight.device
        else:
            comp_dtype = compressed_mlp.gate_proj.A.weight.dtype
            comp_device = compressed_mlp.gate_proj.A.weight.device

        x_comp = sample_inputs.to(dtype=comp_dtype, device=comp_device)
        out_comp = compressed_mlp(x_comp).float()

        diff = out_dense - out_comp
        l2_diff = torch.norm(diff).item()
        l2_orig = torch.norm(out_dense).item()
        rel_output_error = l2_diff / (l2_orig + 1e-9)
        max_abs_diff = torch.max(torch.abs(diff)).item()

        metrics["output_activation_metrics"] = {
            "dense_output_mean": round(out_dense.mean().item(), 6),
            "dense_output_std": round(out_dense.std().item(), 6),
            "dense_output_norm": round(l2_orig, 4),
            "dense_max_abs_value": round(torch.max(torch.abs(out_dense)).item(), 6),
            "compressed_output_mean": round(out_comp.mean().item(), 6),
            "compressed_output_std": round(out_comp.std().item(), 6),
            "compressed_output_norm": round(torch.norm(out_comp).item(), 4),
            "compressed_max_abs_value": round(torch.max(torch.abs(out_comp)).item(), 6),
            "relative_activation_l2_error": round(rel_output_error, 6),
            "max_absolute_activation_error": round(max_abs_diff, 6),
        }

    return metrics
