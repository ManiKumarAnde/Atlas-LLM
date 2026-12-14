"""
ATLAS-PF Phase 7: Perplexity and Cross-Entropy Evaluation.

Computes exact next-token prediction cross-entropy loss and perplexity on held-out text corpora.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional
import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizer


def compute_cross_entropy_and_perplexity(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    texts: List[str],
    max_length: int = 512,
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Computes average cross-entropy loss and perplexity across a list of text documents.
    """
    model.eval()
    model.to(device)

    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for text in texts:
            encodings = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
            input_ids = encodings.input_ids.to(device)
            target_ids = input_ids.clone()

            if input_ids.size(1) < 2:
                continue

            outputs = model(input_ids, labels=target_ids)
            loss = outputs.loss
            num_tokens = input_ids.size(1) - 1

            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

    if total_tokens == 0:
        return {"avg_loss": 0.0, "perplexity": 0.0, "total_tokens": 0}

    avg_loss = total_loss / total_tokens
    perplexity = math.exp(min(20.0, avg_loss))

    return {
        "avg_loss": round(avg_loss, 4),
        "perplexity": round(perplexity, 2),
        "total_tokens": total_tokens
    }


def evaluate_corpus_perplexity(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    corpus_json_path: Path,
    max_length: int = 512,
    device: str = "cpu"
) -> Dict[str, Any]:
    """Load corpus JSON and compute perplexity."""
    with open(corpus_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    texts = [item["text"] for item in data if "text" in item and len(item["text"].strip()) > 0]
    return compute_cross_entropy_and_perplexity(model, tokenizer, texts, max_length=max_length, device=device)
