"""
ATLAS-PF Phase 8: Layer-wise Activation Reconstruction Metrics Collector.

Computes exact relative L2 error statistics (mean, median, p90, p95, max)
between dense MLP outputs and compressed MLP outputs across representative sample activations.
"""

from typing import Any, Dict, List
import numpy as np
import torch
import torch.nn as nn


def compute_activation_statistics(
    dense_mlp: nn.Module,
    compressed_mlp: nn.Module,
    sample_activations: torch.Tensor,
) -> Dict[str, Any]:
    """
    Evaluates sample-by-sample relative L2 errors and computes percentile distribution.
    sample_activations: [B, seq_len, hidden_size]
    """
    dense_mlp.eval()
    compressed_mlp.eval()

    device = dense_mlp.gate_proj.weight.device
    dtype = dense_mlp.gate_proj.weight.dtype

    with torch.no_grad():
        x_dense = sample_activations.to(dtype=dtype, device=device)
        out_dense = dense_mlp(x_dense).float() # [B, S, d]

        if hasattr(compressed_mlp.gate_proj, "weight"):
            comp_dtype = compressed_mlp.gate_proj.weight.dtype
        else:
            comp_dtype = compressed_mlp.gate_proj.A.weight.dtype

        x_comp = sample_activations.to(dtype=comp_dtype, device=device)
        out_comp = compressed_mlp(x_comp).float() # [B, S, d]

        # Token-wise relative L2 errors: [B * S]
        diff = (out_dense - out_comp).view(-1, out_dense.size(-1)) # [N, d]
        target = out_dense.view(-1, out_dense.size(-1))            # [N, d]

        diff_l2 = torch.norm(diff, dim=-1)                         # [N]
        target_l2 = torch.norm(target, dim=-1) + 1e-9              # [N]

        rel_l2_errors = (diff_l2 / target_l2).cpu().numpy()

    # Compute percentiles
    mean_err = float(np.mean(rel_l2_errors))
    median_err = float(np.median(rel_l2_errors))
    p90_err = float(np.percentile(rel_l2_errors, 90))
    p95_err = float(np.percentile(rel_l2_errors, 95))
    max_err = float(np.max(rel_l2_errors))

    return {
        "num_tokens_evaluated": int(len(rel_l2_errors)),
        "mean_relative_l2_error": round(mean_err, 6),
        "median_relative_l2_error": round(median_err, 6),
        "p90_relative_l2_error": round(p90_err, 6),
        "p95_relative_l2_error": round(p95_err, 6),
        "max_relative_l2_error": round(max_err, 6),
    }
