"""
Evaluation routines for ATLAS-PF baseline Transformer.
"""

import math
from typing import Dict, Union

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    from model.transformer import TransformerLM
except ImportError:
    from atlas_pf.model.transformer import TransformerLM


def evaluate_model(
    model: TransformerLM,
    dataloader: DataLoader,
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, float]:
    """
    Evaluate the model on a given dataloader.

    Computes:
      - Average Cross-Entropy Loss
      - Perplexity: exp(loss)
      - Top-1 Next-Token Accuracy

    Args:
        model: TransformerLM model
        dataloader: Evaluation DataLoader
        device: Target device (CPU or GPU)

    Returns:
        Dictionary with evaluation metrics.
    """
    model.eval()
    device = torch.device(device)
    model.to(device)

    total_loss = 0.0
    total_tokens = 0
    correct_tokens = 0

    with torch.no_grad():
        for input_ids, targets in dataloader:
            input_ids = input_ids.to(device)
            targets = targets.to(device)

            output = model(input_ids=input_ids, targets=targets)
            loss = output.loss
            logits = output.logits

            # Shift logits and targets
            shift_logits = logits[..., :-1, :].contiguous()
            shift_targets = targets[..., 1:].contiguous()

            predictions = shift_logits.argmax(dim=-1)
            valid_mask = shift_targets != -100

            num_valid = valid_mask.sum().item()
            num_correct = (
                (predictions == shift_targets) & valid_mask
            ).sum().item()

            if loss is not None:
                total_loss += loss.item() * num_valid

            total_tokens += num_valid
            correct_tokens += num_correct

    avg_loss = total_loss / max(total_tokens, 1)
    perplexity = math.exp(min(avg_loss, 100.0))
    accuracy = (correct_tokens / max(total_tokens, 1)) * 100.0

    return {
        "loss": avg_loss,
        "perplexity": perplexity,
        "accuracy_pct": accuracy,
        "total_tokens": total_tokens,
    }
