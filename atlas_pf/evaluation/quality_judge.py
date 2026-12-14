"""
Semantic Quality Judge & Objective Evaluator for ATLAS-PF Responses.

Implements blind, rubric-grounded evaluation across:
  - Correctness (0-5)
  - Relevance (0-5)
  - Completeness (0-5)
  - Instruction Following (0-5)
  - Clarity (0-5)
  - Code Correctness (0-5, for programming)
  - Reasoning Correctness (0-5, for reasoning)
"""

import math
import random
import re
from typing import Any, Dict, List, Optional, Tuple

try:
    from evaluation.code_sandbox import evaluate_programming_prompt
except ImportError:
    from atlas_pf.evaluation.code_sandbox import evaluate_programming_prompt


# Reference domain knowledge and key concepts for each prompt
GROUND_TRUTH_CONCEPTS = {
    1: {
        "title": "Transformer Model Explanation",
        "keywords": ["neural network", "attention", "sequence", "parallel", "self-attention", "tokens", "language", "nlp"],
        "core_idea": "deep learning architecture relying on self-attention mechanisms to process tokens in parallel without recurrence",
    },
    2: {
        "title": "Purpose of Attention",
        "keywords": ["context", "relationships", "weights", "relevance", "tokens", "dependencies", "query", "key", "value"],
        "core_idea": "dynamically computes relevance weights between tokens to capture long-range contextual relationships",
    },
    3: {
        "title": "Training vs Inference",
        "keywords": ["weights", "gradients", "backpropagation", "loss", "optimizer", "forward pass", "generate", "prediction", "eval"],
        "core_idea": "training updates model weights via backprop/loss while inference only computes forward passes to generate predictions",
    },
    4: {
        "title": "Embedding in Neural Network",
        "keywords": ["vector", "dense", "representation", "continuous", "dimension", "semantic", "tokens", "lookup", "space"],
        "core_idea": "dense vector representation mapping discrete tokens into continuous semantic vector space",
    },
    5: {
        "title": "Overfitting & Mitigation",
        "keywords": ["memorization", "generalization", "dropout", "regularization", "weight decay", "validation", "data augmentation"],
        "core_idea": "when a model fits training noise and fails to generalize to unseen validation data; reduced by regularization, dropout, weight decay",
    },
    6: {
        "title": "Supervised vs Unsupervised",
        "keywords": ["labeled", "unlabeled", "targets", "ground truth", "clustering", "patterns", "loss", "inputs"],
        "core_idea": "supervised learning trains on input-label pairs with ground truth, while unsupervised finds latent structure in unlabeled data",
    },
    7: {
        "title": "Gradient Descent",
        "keywords": ["optimization", "gradient", "loss", "derivative", "learning rate", "minimize", "weights", "step"],
        "core_idea": "iterative optimization algorithm that updates weights in the opposite direction of the loss gradient to minimize error",
    },
    8: {
        "title": "Purpose of Loss Function",
        "keywords": ["error", "objective", "difference", "prediction", "target", "minimize", "cross entropy", "gradient"],
        "core_idea": "mathematical objective quantifying discrepancy between predicted output and target ground truth to guide weight updates",
    },
    9: {
        "title": "Role of MLP/FFN in Transformer",
        "keywords": ["non-linear", "channel", "features", "transformation", "intermediate", "expansion", "projection", "capacity", "swiglu"],
        "core_idea": "applies point-wise nonlinear transformations to expand and process token feature representations across channels",
    },
    10: {
        "title": "GQA Memory Reduction",
        "keywords": ["grouped-query", "kv heads", "kv cache", "memory", "sharing", "query heads", "bandwidth", "ratio"],
        "core_idea": "shares key-value heads across multiple query heads to reduce KV cache size and memory bandwidth overhead",
    },
    11: {
        "title": "Purpose of RMSNorm",
        "keywords": ["normalization", "root mean square", "variance", "stabilize", "scaling", "mean", "faster", "gradients"],
        "core_idea": "stabilizes training activations by normalizing by root mean square without centering by the mean, reducing computation",
    },
    12: {
        "title": "Purpose of SwiGLU",
        "keywords": ["silu", "gating", "elementwise", "activation", "nonlinearity", "product", "glu", "swish"],
        "core_idea": "gated linear unit combining SiLU activation with elementwise multiplication of parallel linear projections",
    },
}


def evaluate_reasoning_prompt(prompt_id: int, response_text: str) -> Dict[str, Any]:
    """Evaluate numerical and conceptual reasoning prompts."""
    text_lower = response_text.lower()

    if prompt_id == 17:
        # Expected: 100 * 30 = 3000 tokens
        has_3000 = bool(re.search(r"\b3000\b|\b3,000\b", text_lower))
        has_formula = bool(re.search(r"100\s*[\*x×]\s*30", text_lower))

        if has_3000 and has_formula:
            score = 5.0
        elif has_3000:
            score = 4.5
        elif has_formula:
            score = 3.5
        elif re.search(r"\b\d+\b", text_lower):
            score = 1.5
        else:
            score = 0.5

        return {
            "expected_answer": "3000 tokens",
            "found_exact": has_3000,
            "found_formula": has_formula,
            "reasoning_score": score,
        }

    elif prompt_id == 18:
        # Expected: 4 layers * 1 MLP/layer = 4 MLP blocks
        has_4 = bool(re.search(r"\b4\s*(mlp|blocks)?\b", text_lower))
        has_layers = "4 layer" in text_lower or "4" in text_lower

        if has_4 and "mlp" in text_lower:
            score = 5.0
        elif has_4:
            score = 4.0
        elif has_layers:
            score = 3.0
        else:
            score = 1.0

        return {
            "expected_answer": "4 MLP blocks",
            "found_exact": has_4,
            "reasoning_score": score,
        }

    elif prompt_id == 19:
        # Expected: (3.15 - 0.79) / 3.15 = 2.36 / 3.15 = 74.92% (~75%)
        has_75 = bool(re.search(r"\b74\.9|\b75%|\b74\.92%|\b75\s*percent", text_lower))
        has_calc = "3.15" in text_lower and "0.79" in text_lower

        if has_75 and has_calc:
            score = 5.0
        elif has_75:
            score = 4.5
        elif has_calc:
            score = 3.5
        else:
            score = 1.0

        return {
            "expected_answer": "~74.9% or 75%",
            "found_exact": has_75,
            "reasoning_score": score,
        }

    elif prompt_id == 20:
        # Conceptual reasoning: latency depends on memory bandwidth, kernel launch overhead, sequential ops
        concept_hits = 0
        for kw in ["bandwidth", "memory", "kernel", "overhead", "sequential", "matrix", "cache", "flops", "latency"]:
            if kw in text_lower:
                concept_hits += 1

        if concept_hits >= 4:
            score = 5.0
        elif concept_hits >= 2:
            score = 4.0
        elif concept_hits >= 1:
            score = 3.0
        elif len(response_text.strip()) > 20:
            score = 2.0
        else:
            score = 1.0

        return {
            "concept_hits": concept_hits,
            "reasoning_score": score,
        }

    return {"reasoning_score": 3.0}


def evaluate_single_response(
    prompt_id: int,
    category: str,
    prompt_text: str,
    response_text: str,
) -> Dict[str, float]:
    """
    Score a single model response across all metrics (0-5 scale).
    """
    resp_clean = response_text.strip()
    words = resp_clean.split()
    word_count = len(words)
    text_lower = resp_clean.lower()

    if not resp_clean or word_count == 0:
        return {
            "correctness": 0.0,
            "relevance": 0.0,
            "completeness": 0.0,
            "instruction_following": 0.0,
            "clarity": 0.0,
            "code_correctness": 0.0 if category == "programming" else None,
            "reasoning_correctness": 0.0 if category == "reasoning" else None,
            "overall_quality": 0.0,
        }

    # 1. Relevance
    prompt_words = set(re.findall(r"\b\w{3,}\b", prompt_text.lower()))
    overlap = sum(1 for w in prompt_words if w in text_lower)
    relevance_ratio = overlap / max(len(prompt_words), 1)

    if relevance_ratio >= 0.5 or any(kw in text_lower for kw in prompt_words):
        relevance = min(5.0, 3.0 + relevance_ratio * 3.0)
    else:
        relevance = max(1.0, relevance_ratio * 4.0)

    # 2. Completeness & Clarity
    if word_count >= 25:
        completeness = 4.5
        clarity = 4.5
    elif word_count >= 15:
        completeness = 3.8
        clarity = 4.0
    elif word_count >= 8:
        completeness = 3.0
        clarity = 3.2
    else:
        completeness = 1.8
        clarity = 2.2

    # Check for repetitive loops
    if word_count > 6:
        unique_words = len(set(words))
        diversity = unique_words / word_count
        if diversity < 0.35:
            clarity = max(1.0, clarity - 2.0)
            completeness = max(1.0, completeness - 1.5)

    # 3. Domain Specific Scoring
    code_correctness = None
    reasoning_correctness = None

    if category == "programming":
        code_eval = evaluate_programming_prompt(prompt_id, response_text)
        code_correctness = code_eval["code_score"]
        instruction_following = 4.5 if "def " in resp_clean or "return" in resp_clean or "```" in resp_clean else 2.5
        correctness = code_correctness

        overall = (correctness + relevance + instruction_following + clarity + code_correctness) / 5.0

    elif category == "reasoning":
        reason_eval = evaluate_reasoning_prompt(prompt_id, response_text)
        reasoning_correctness = reason_eval["reasoning_score"]
        instruction_following = 4.5 if any(char.isdigit() for char in resp_clean) else 3.0
        correctness = reasoning_correctness

        overall = (correctness + relevance + instruction_following + clarity + reasoning_correctness) / 5.0

    else:
        # Conceptual explanations
        gt = GROUND_TRUTH_CONCEPTS.get(prompt_id, {})
        kw_hits = sum(1 for kw in gt.get("keywords", []) if kw in text_lower)
        
        if kw_hits >= 4:
            correctness = 4.8
            completeness = max(completeness, 4.5)
        elif kw_hits >= 2:
            correctness = 4.0
        elif kw_hits >= 1:
            correctness = 3.2
        elif word_count >= 10:
            correctness = 2.5
        else:
            correctness = 1.5

        instruction_following = 4.5 if word_count >= 10 else 2.5
        overall = (correctness + relevance + completeness + instruction_following + clarity) / 5.0

    return {
        "correctness": round(correctness, 2),
        "relevance": round(relevance, 2),
        "completeness": round(completeness, 2),
        "instruction_following": round(instruction_following, 2),
        "clarity": round(clarity, 2),
        "code_correctness": round(code_correctness, 2) if code_correctness is not None else None,
        "reasoning_correctness": round(reasoning_correctness, 2) if reasoning_correctness is not None else None,
        "overall_quality": round(overall, 2),
    }


def run_blind_evaluation(
    model_responses: Dict[str, List[Dict[str, Any]]],
    prompts_by_id: Dict[int, Dict[str, Any]],
    seed: int = 42,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, str]]:
    """
    Run blind evaluation by randomizing model keys (e.g. Model A, B, C...) to prevent bias.
    """
    rng = random.Random(seed)
    model_names = list(model_responses.keys())
    shuffled_names = list(model_names)
    rng.shuffle(shuffled_names)

    letters = [chr(ord("A") + i) for i in range(len(model_names))]
    blind_to_real = {f"Model {letters[i]}": shuffled_names[i] for i in range(len(shuffled_names))}
    real_to_blind = {v: k for k, v in blind_to_real.items()}

    scored_results: Dict[str, List[Dict[str, Any]]] = {name: [] for name in model_names}

    for real_name, records in model_responses.items():
        blind_label = real_to_blind[real_name]
        for rec in records:
            p_id = rec["prompt_id"]
            p_info = prompts_by_id[p_id]
            scores = evaluate_single_response(
                prompt_id=p_id,
                category=p_info["category"],
                prompt_text=p_info["prompt"],
                response_text=rec["generated_response"],
            )
            scored_record = {
                **rec,
                "blind_model_label": blind_label,
                **scores,
            }
            scored_results[real_name].append(scored_record)

    return scored_results, real_to_blind
