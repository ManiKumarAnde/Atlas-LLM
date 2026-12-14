"""
ATLAS-PF Phase 8: Deterministic Held-Out Perplexity Evaluator.

Measures negative log-likelihood and perplexity (PPL) on a fixed, contamination-free
held-out validation corpus across all model variants under identical conditions.
"""

import math
from typing import Any, Dict, List
import torch
import torch.nn as nn

# Fixed held-out evaluation passages (completely separate from calibration and benchmark prompts)
HELD_OUT_PASSAGES: List[str] = [
    (
        "The architecture of modern deep neural networks relies extensively on attention mechanisms "
        "and feed-forward transformations. In large language models, the multi-layer perceptron (MLP) "
        "block accounts for a substantial majority of the total parameter budget. Optimizing these "
        "matrices through structured compression preserves representations while reducing computational memory."
    ),
    (
        "Thermodynamics is a branch of physics that deals with heat, work, and temperature, and their "
        "relation to energy, radiation, and physical properties of matter. The behavior of these quantities "
        "is governed by the four laws of thermodynamics which convey a quantitative description using "
        "measurable macroscopic physical quantities."
    ),
    (
        "In computer science, an algorithm is a finite sequence of rigorous instructions, typically used "
        "to solve a class of specific problems or to perform a computation. Algorithms are used as specifications "
        "for performing calculations, data processing, automated reasoning, and other tasks."
    ),
    (
        "Photosynthesis is a biological process used by plants, algae, and certain bacteria to convert "
        "light energy into chemical energy stored in glucose. The overall chemical equation involves carbon "
        "dioxide, water, and photons producing sugar and molecular oxygen as a vital byproduct."
    ),
    (
        "A binary search tree is a rooted binary tree data structure whose internal nodes each store a key "
        "greater than all the keys in the node's left subtree and less than those in its right subtree. "
        "This ordering property makes lookups, additions, and removals executable in logarithmic average time."
    ),
    (
        "Quantum mechanics is a fundamental theory in physics that provides a description of the physical "
        "properties of nature at the scale of atoms and subatomic particles. It is the foundation of all "
        "quantum physics including quantum chemistry, quantum field theory, and quantum technology."
    ),
]


def evaluate_model_perplexity(
    model: nn.Module,
    tokenizer: Any,
    device: str = "cpu",
    max_length: int = 512,
    stride: int = 256,
) -> Dict[str, Any]:
    """
    Computes deterministic cross-entropy loss and Perplexity over the fixed held-out corpus.
    """
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    passage_results = []

    loss_fn = nn.CrossEntropyLoss(reduction="sum")

    with torch.no_grad():
        for p_idx, text in enumerate(HELD_OUT_PASSAGES):
            encodings = tokenizer(text, return_tensors="pt")
            input_ids = encodings.input_ids.to(device)
            seq_len = input_ids.size(1)

            if seq_len < 2:
                continue

            # Compute logits
            outputs = model(input_ids)
            logits = outputs.logits.float() # [1, seq_len, vocab_size]

            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = input_ids[..., 1:].contiguous()

            # Flatten
            loss = loss_fn(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

            n_tok = shift_labels.numel()
            total_nll += loss.item()
            total_tokens += n_tok

            p_nll = loss.item() / n_tok
            p_ppl = math.exp(min(p_nll, 100.0))

            passage_results.append({
                "passage_index": p_idx,
                "token_count": n_tok,
                "nll": round(p_nll, 4),
                "perplexity": round(p_ppl, 2) if p_ppl < 1e6 else float("inf"),
            })

    mean_nll = total_nll / max(total_tokens, 1)
    overall_ppl = math.exp(min(mean_nll, 100.0))

    return {
        "total_evaluated_tokens": total_tokens,
        "mean_negative_log_likelihood": round(mean_nll, 4),
        "overall_perplexity": round(overall_ppl, 2) if overall_ppl < 1e6 else float("inf"),
        "per_passage_breakdown": passage_results,
    }
