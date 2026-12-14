"""
ATLAS-PF Phase 7: Weight Initialization Strategies.

Implements:
1. Random Gaussian initialization with standard layer scaling
2. SVD Factorization for Factorized Low-Rank MLP (optimal Frobenius norm low-rank approximation)
3. Principal Component / SVD Projection for Reduced-Width MLP
"""

import math
from typing import Literal, Optional
import torch
import torch.nn as nn


def init_random_weights(module: nn.Module, std: float = 0.02) -> None:
    """Random normal initialization for weights, zeros for biases."""
    for p in module.parameters():
        if p.dim() > 1:
            nn.init.normal_(p, mean=0.0, std=std)
        else:
            nn.init.zeros_(p)


def factorize_weight_svd(W: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Decompose matrix W [out_features, in_features] into B [out_features, rank] and A [rank, in_features]
    such that W ≈ B @ A using Singular Value Decomposition.
    """
    orig_dtype = W.dtype
    orig_device = W.device

    # Compute SVD in float32 for numerical stability
    W_f32 = W.detach().to(torch.float32)
    U, S, Vh = torch.linalg.svd(W_f32, full_matrices=False)

    U_r = U[:, :rank]
    S_r = S[:rank]
    Vh_r = Vh[:rank, :]

    sqrt_S = torch.diag(torch.sqrt(S_r))

    # A: [rank, in_features]
    A = (sqrt_S @ Vh_r).to(dtype=orig_dtype, device=orig_device)
    # B: [out_features, rank]
    B = (U_r @ sqrt_S).to(dtype=orig_dtype, device=orig_device)

    return A, B


def project_reduced_width_svd(W: torch.Tensor, R: int, selected_indices: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Project matrix W to dimension R along its large dimension (5632 -> R = 2112)
    using top-R channel energy (L2 norm) ranking.
    """
    orig_dtype = W.dtype
    orig_device = W.device

    if W.shape[0] > R:
        # Gate / Up projection: [5632, 2048] -> [R, 2048]
        if selected_indices is None:
            row_norms = torch.norm(W, dim=1)
            _, top_indices = torch.topk(row_norms, R)
            top_indices = torch.sort(top_indices).values
        else:
            top_indices = selected_indices
        return W[top_indices, :].to(dtype=orig_dtype, device=orig_device)
    elif W.shape[1] > R:
        # Down projection: [2048, 5632] -> [2048, R]
        if selected_indices is None:
            col_norms = torch.norm(W, dim=0)
            _, top_indices = torch.topk(col_norms, R)
            top_indices = torch.sort(top_indices).values
        else:
            top_indices = selected_indices
        return W[:, top_indices].to(dtype=orig_dtype, device=orig_device)
    else:
        return W[:R, :].clone()


def initialize_factorized_layer_from_dense(factorized_mlp: nn.Module, dense_mlp: nn.Module) -> None:
    """Initialize factorized gate, up, and down projections using SVD from dense weights."""
    rank = factorized_mlp.rank

    # Gate proj: dense.gate_proj.weight is [5632, 2048]
    A_gate, B_gate = factorize_weight_svd(dense_mlp.gate_proj.weight, rank)
    factorized_mlp.gate_proj.A.weight.data.copy_(A_gate)
    factorized_mlp.gate_proj.B.weight.data.copy_(B_gate)

    # Up proj: dense.up_proj.weight is [5632, 2048]
    A_up, B_up = factorize_weight_svd(dense_mlp.up_proj.weight, rank)
    factorized_mlp.up_proj.A.weight.data.copy_(A_up)
    factorized_mlp.up_proj.B.weight.data.copy_(B_up)

    # Down proj: dense.down_proj.weight is [2048, 5632]
    A_down, B_down = factorize_weight_svd(dense_mlp.down_proj.weight, rank)
    factorized_mlp.down_proj.A.weight.data.copy_(A_down)
    factorized_mlp.down_proj.B.weight.data.copy_(B_down)


def initialize_reduced_layer_from_dense(reduced_mlp: nn.Module, dense_mlp: nn.Module) -> None:
    """Initialize reduced-width gate, up, and down projections using joint channel energy ranking."""
    R = reduced_mlp.intermediate_size

    # Compute joint energy across gate, up, and down projections for each intermediate neuron
    gate_w = dense_mlp.gate_proj.weight  # [5632, 2048]
    up_w = dense_mlp.up_proj.weight      # [5632, 2048]
    down_w = dense_mlp.down_proj.weight  # [2048, 5632]

    joint_energy = torch.norm(gate_w, dim=1) + torch.norm(up_w, dim=1) + torch.norm(down_w, dim=0)
    _, top_indices = torch.topk(joint_energy, R)
    top_indices = torch.sort(top_indices).values

    # Gate proj: [5632, 2048] -> [R, 2048]
    W_gate = project_reduced_width_svd(dense_mlp.gate_proj.weight, R, selected_indices=top_indices)
    reduced_mlp.gate_proj.weight.data.copy_(W_gate)

    # Up proj: [5632, 2048] -> [R, 2048]
    W_up = project_reduced_width_svd(dense_mlp.up_proj.weight, R, selected_indices=top_indices)
    reduced_mlp.up_proj.weight.data.copy_(W_up)

    # Down proj: [2048, 5632] -> [2048, R]
    W_down = project_reduced_width_svd(dense_mlp.down_proj.weight, R, selected_indices=top_indices)
    reduced_mlp.down_proj.weight.data.copy_(W_down)


def transfer_model_weights(
    compressed_model: nn.Module,
    dense_model: nn.Module,
    compression_type: Literal["reduced", "factorized"],
    method: Literal["random", "svd"] = "svd",
    std: float = 0.02
) -> None:
    """
    Initialize all compressed MLP layers in compressed_model from dense_model.
    """
    num_layers = len(compressed_model.model.layers)
    for i in range(num_layers):
        comp_mlp = compressed_model.model.layers[i].mlp
        dense_mlp = dense_model.model.layers[i].mlp

        if method == "random":
            init_random_weights(comp_mlp, std=std / math.sqrt(2.0 * num_layers))
        elif method == "svd":
            if compression_type == "factorized":
                initialize_factorized_layer_from_dense(comp_mlp, dense_mlp)
            elif compression_type == "reduced":
                initialize_reduced_layer_from_dense(comp_mlp, dense_mlp)
        else:
            raise ValueError(f"Unknown initialization method: {method}")
