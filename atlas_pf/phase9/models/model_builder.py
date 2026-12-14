"""
ATLAS-PF Phase 9: Model Builder for Adaptive Factorized Transformer.

Builds low-rank SwiGLU MLP layers with layer-specific ranks {r_l}_{l=0}^{27}
and verifies exact parameter conservation against target budget.
"""

from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

HIDDEN_SIZE = 3584
INTERMEDIATE_SIZE = 18944
NUM_LAYERS = 28
NON_MLP_PARAMS = 1_912_411_648
PARAMS_PER_RANK_UNIT = 3 * (HIDDEN_SIZE + INTERMEDIATE_SIZE)  # 67,584


class FactorizedLinear(nn.Module):
    """Low-rank factorized linear layer: Y = (X @ A) @ B."""

    def __init__(self, in_features: int, out_features: int, rank: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank

        self.lora_A = nn.Parameter(torch.empty(in_features, rank))
        self.lora_B = nn.Parameter(torch.empty(rank, out_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = (x @ self.lora_A) @ self.lora_B
        if self.bias is not None:
            out = out + self.bias
        return out


class AdaptiveFactorizedMLP(nn.Module):
    """
    Factorized SwiGLU MLP layer parameterized by specific rank r:
        Gate: hidden_size -> rank -> intermediate_size
        Up:   hidden_size -> rank -> intermediate_size
        Down: intermediate_size -> rank -> hidden_size
        Output: Down(SiLU(Gate(x)) * Up(x))
    """

    def __init__(
        self,
        hidden_size: int = HIDDEN_SIZE,
        intermediate_size: int = INTERMEDIATE_SIZE,
        rank: int = 1506,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.rank = rank

        self.gate_proj = FactorizedLinear(hidden_size, intermediate_size, rank, bias=False)
        self.up_proj = FactorizedLinear(hidden_size, intermediate_size, rank, bias=False)
        self.down_proj = FactorizedLinear(intermediate_size, hidden_size, rank, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)

    @property
    def parameter_count(self) -> int:
        return 3 * self.rank * (self.hidden_size + self.intermediate_size)


def compute_model_parameter_accounting(rank_list: List[int]) -> Dict[str, Any]:
    """Computes exact parameter accounting for any 28-layer rank allocation."""
    assert len(rank_list) == NUM_LAYERS, f"Expected {NUM_LAYERS} ranks, got {len(rank_list)}"

    mlp_params_per_layer = [3 * r * (HIDDEN_SIZE + INTERMEDIATE_SIZE) for r in rank_list]
    total_mlp_params = sum(mlp_params_per_layer)
    total_model_params = NON_MLP_PARAMS + total_mlp_params

    dense_mlp_params = NUM_LAYERS * 3 * HIDDEN_SIZE * INTERMEDIATE_SIZE  # 5,703,204,864
    dense_total_params = NON_MLP_PARAMS + dense_mlp_params  # 7,615,616,512

    mlp_reduction = (dense_mlp_params - total_mlp_params) / dense_mlp_params * 100.0
    total_reduction = (dense_total_params - total_model_params) / dense_total_params * 100.0

    return {
        "rank_list": rank_list,
        "sum_ranks": sum(rank_list),
        "mean_rank": sum(rank_list) / NUM_LAYERS,
        "min_rank": min(rank_list),
        "max_rank": max(rank_list),
        "mlp_params_per_layer": mlp_params_per_layer,
        "total_mlp_params": total_mlp_params,
        "non_mlp_params": NON_MLP_PARAMS,
        "total_model_params": total_model_params,
        "mlp_reduction_pct": mlp_reduction,
        "total_reduction_pct": total_reduction,
        "dense_mlp_params": dense_mlp_params,
        "dense_total_params": dense_total_params,
    }


def initialize_factorized_layer_from_dense_svd(
    factorized_mlp: AdaptiveFactorizedMLP,
    dense_gate_w: torch.Tensor,
    dense_up_w: torch.Tensor,
    dense_down_w: torch.Tensor,
) -> None:
    """
    Initializes factorized linear weights from dense weight SVD:
        W ≈ (U * sqrt(S)) @ (sqrt(S) * V^T)
    """
    r = factorized_mlp.rank

    def factorize_mat(W_dense: torch.Tensor, rank: int) -> Tuple[torch.Tensor, torch.Tensor]:
        W_f = W_dense.float()
        U, S, Vh = torch.linalg.svd(W_f, full_matrices=False)
        U_r = U[:, :rank]
        S_r = S[:rank]
        Vh_r = Vh[:rank, :]
        sqrt_S = torch.sqrt(S_r)
        A = (U_r * sqrt_S.unsqueeze(0)).T  # (in_features, rank) when transposed appropriately
        B = (sqrt_S.unsqueeze(1) * Vh_r)
        # Note: PyTorch Linear weight is (out_features, in_features)
        # For Y = X @ A @ B, A is (in, r) and B is (r, out)
        # SVD of W (out, in): W = U S V^T. W^T (in, out) = V S U^T
        # A = V[:, :r] * sqrt(S), B = sqrt(S) * U[:, :r]^T
        V_r = Vh.T[:, :rank]
        U_t_r = U.T[:rank, :]
        lora_A = V_r * sqrt_S.unsqueeze(0)  # (in_features, rank)
        lora_B = sqrt_S.unsqueeze(1) * U_t_r  # (rank, out_features)
        return lora_A, lora_B

    # Gate
    A_g, B_g = factorize_mat(dense_gate_w, r)
    factorized_mlp.gate_proj.lora_A.data.copy_(A_g)
    factorized_mlp.gate_proj.lora_B.data.copy_(B_g)

    # Up
    A_u, B_u = factorize_mat(dense_up_w, r)
    factorized_mlp.up_proj.lora_A.data.copy_(A_u)
    factorized_mlp.up_proj.lora_B.data.copy_(B_u)

    # Down
    A_d, B_d = factorize_mat(dense_down_w, r)
    factorized_mlp.down_proj.lora_A.data.copy_(A_d)
    factorized_mlp.down_proj.lora_B.data.copy_(B_d)
