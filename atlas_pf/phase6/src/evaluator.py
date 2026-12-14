"""
ATLAS-PF Phase 6: Evaluator + Inference Benchmarker.

Thin wrapper around Phase 5 evaluator. Adds inference benchmarking.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from atlas_pf.evaluation.generation import generate_response
    from atlas_pf.evaluation.tokenizer import SimpleTokenizer
    from atlas_pf.phase5.src.evaluator import score_response
except ImportError:
    from evaluation.generation import generate_response
    from evaluation.tokenizer import SimpleTokenizer
    from phase5.src.evaluator import score_response


def run_eval_suite(
    model: torch.nn.Module,
    tokenizer: SimpleTokenizer,
    prompts_path: Path,
) -> Dict[str, Any]:
    """
    Evaluate model on Phase 5 eval suite (unchanged for Phase 6 cross-scale comparison).

    Returns dict with: overall_quality, reasoning_score, programming_score,
                       prog_accuracy, reason_accuracy, category_averages.
    """
    try:
        with open(prompts_path, "r", encoding="utf-8") as f:
            prompts = json.load(f)
    except Exception as e:
        print(f"    [WARN] Could not load eval prompts: {e}", flush=True)
        return {
            "overall_quality": 0.0, "reasoning_score": 0.0, "programming_score": 0.0,
            "prog_accuracy": 0.0, "reason_accuracy": 0.0, "category_averages": {},
        }

    model.eval()
    scores: List[Dict[str, Any]] = []
    category_scores: Dict[str, List[float]] = {}
    prog_correct = prog_total = reason_correct = reason_total = 0

    for item in prompts:
        try:
            prompt_text = item["prompt"]
            cat = item["category"]
            eval_type = item.get("eval_type", "standard")

            gen_out = generate_response(model, tokenizer, prompt_text, max_new_tokens=48, temperature=0.0)
            gen_text = gen_out["generated_response"] if isinstance(gen_out, dict) else str(gen_out)
            res = score_response(item, gen_text)
            scores.append(res)

            category_scores.setdefault(cat, []).append(res["overall_quality"])

            if eval_type == "code_exec":
                prog_total += 1
                if res["passed_test"]:
                    prog_correct += 1
            elif eval_type == "exact_reasoning":
                reason_total += 1
                if res["passed_test"]:
                    reason_correct += 1
        except Exception as e:
            print(f"    [WARN] Eval item failed: {e}", flush=True)

    if not scores:
        return {
            "overall_quality": 0.0, "reasoning_score": 0.0, "programming_score": 0.0,
            "prog_accuracy": 0.0, "reason_accuracy": 0.0, "category_averages": {},
        }

    return {
        "overall_quality":   round(sum(s["overall_quality"] for s in scores) / len(scores), 3),
        "reasoning_score":   round(sum(s.get("reasoning_score", 0.0) for s in scores) / max(1, reason_total), 3),
        "programming_score": round(sum(s.get("code_score", 0.0) for s in scores) / max(1, prog_total), 3),
        "prog_accuracy":     round(prog_correct / max(1, prog_total) * 100.0, 1),
        "reason_accuracy":   round(reason_correct / max(1, reason_total) * 100.0, 1),
        "category_averages": {k: round(sum(v) / len(v), 3) for k, v in category_scores.items()},
    }


def benchmark_inference(
    model: torch.nn.Module,
    tokenizer: SimpleTokenizer,
    prompt: str = "Explain how attention works in Transformers.",
    warmup_tokens: int = 10,
    benchmark_tokens: int = 32,
) -> Dict[str, float]:
    """
    Benchmark inference speed and memory.

    Returns dict with: tokens_per_sec, latency_ms_per_token, memory_mb.
    """
    model.eval()

    # Warmup
    try:
        generate_response(model, tokenizer, prompt, max_new_tokens=warmup_tokens, temperature=0.0)
    except Exception:
        pass

    # Benchmark
    try:
        t0 = time.perf_counter()
        generate_response(model, tokenizer, prompt, max_new_tokens=benchmark_tokens, temperature=0.0)
        elapsed = time.perf_counter() - t0
        tok_per_sec = round(benchmark_tokens / max(1e-6, elapsed), 2)
        latency_ms  = round(elapsed / benchmark_tokens * 1000.0, 3)
    except Exception as e:
        print(f"    [WARN] Inference benchmark failed: {e}", flush=True)
        tok_per_sec = 0.0
        latency_ms  = 0.0

    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    memory_mb   = round(param_bytes / 1024 / 1024, 2)

    return {
        "tokens_per_sec":       tok_per_sec,
        "latency_ms_per_token": latency_ms,
        "memory_mb":            memory_mb,
    }
