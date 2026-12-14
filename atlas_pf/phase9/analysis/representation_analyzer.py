"""
ATLAS-PF Phase 9: Representation Reconstruction Analyzer.

Measures layer-wise hidden state cosine similarity, MSE, and Frobenius error
across layers [0, 4, 9, 13, 18, 23, 27] and all 28 layers before and after recovery.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_PROBE_LAYERS: List[int] = [0, 4, 9, 13, 18, 23, 27]


def compute_layer_representation_discrepancy(
    teacher_hidden_states: List[torch.Tensor],
    student_hidden_states: List[torch.Tensor],
) -> Dict[str, Any]:
    """
    Computes representation error between teacher and student hidden states:
    - Relative Frobenius Norm Error: ||H_t - H_s||_F / ||H_t||_F
    - Cosine Similarity: mean(cosine_sim(H_t, H_s))
    - Mean Squared Error (MSE)
    """
    num_layers = len(teacher_hidden_states)
    assert len(student_hidden_states) == num_layers, "Layer count mismatch"

    layer_metrics: List[Dict[str, Any]] = []

    for l_idx in range(num_layers):
        ht = teacher_hidden_states[l_idx].float()
        hs = student_hidden_states[l_idx].float()

        diff = ht - hs
        frob_err = torch.norm(diff, p="fro") / (torch.norm(ht, p="fro") + 1e-9)
        mse = F.mse_loss(hs, ht)
        cos_sim = F.cosine_similarity(ht.view(-1, ht.shape[-1]), hs.view(-1, hs.shape[-1]), dim=-1).mean()

        layer_metrics.append({
            "layer_index": l_idx,
            "relative_frobenius_error": float(frob_err.item()),
            "cosine_similarity": float(cos_sim.item()),
            "mse": float(mse.item()),
        })

    sampled_metrics = {
        f"layer_{l}": layer_metrics[l] for l in SAMPLE_PROBE_LAYERS if l < num_layers
    }

    mean_frob = np.mean([m["relative_frobenius_error"] for m in layer_metrics])
    mean_cos = np.mean([m["cosine_similarity"] for m in layer_metrics])
    early_frob = np.mean([m["relative_frobenius_error"] for m in layer_metrics[:9]])
    late_frob = np.mean([m["relative_frobenius_error"] for m in layer_metrics[19:]])

    return {
        "num_layers": num_layers,
        "mean_relative_frobenius_error": float(mean_frob),
        "mean_cosine_similarity": float(mean_cos),
        "early_layers_frobenius_error": float(early_frob),
        "late_layers_frobenius_error": float(late_frob),
        "sampled_layers": sampled_metrics,
        "all_layers": layer_metrics,
    }
