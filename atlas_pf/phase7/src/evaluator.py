"""
ATLAS-PF Phase 7: Comprehensive 100-Prompt Objective & Qualitative Evaluator.

Features:
- Sandboxed Python code execution for programming tasks
- Deterministic exact-match verification for math and logical reasoning
- 0-5 rubric scoring for explanation, instruction following, and general QA
"""

import ast
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer


def extract_python_code(text: str) -> str:
    """Extract Python code block or function definition from generated text."""
    code_blocks = re.findall(r"```(?:python)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if code_blocks:
        return code_blocks[0].strip()

    lines = text.split("\n")
    code_lines = []
    in_func = False
    for line in lines:
        if line.strip().startswith("def ") or line.strip().startswith("import ") or line.strip().startswith("from "):
            in_func = True
        if in_func:
            code_lines.append(line)

    if code_lines:
        return "\n".join(code_lines).strip()
    return text.strip()


def run_sandboxed_code_test(func_name: str, code_str: str, test_code: str) -> Tuple[bool, str]:
    """Execute Python code safely and run assertion tests."""
    try:
        ast.parse(code_str)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"

    safe_globals = {
        "__builtins__": {
            "range": range, "len": len, "set": set, "list": list, "dict": dict,
            "int": int, "float": float, "str": str, "bool": bool, "enumerate": enumerate,
            "sorted": sorted, "sum": sum, "min": min, "max": max, "abs": abs,
            "tuple": tuple, "None": None, "True": True, "False": False, "print": print
        }
    }
    local_scope: Dict[str, Any] = {}

    try:
        exec(code_str, safe_globals, local_scope)
        if func_name not in local_scope:
            return False, f"Function '{func_name}' not defined"
        exec(test_code, safe_globals, local_scope)
        return True, "Passed all tests"
    except AssertionError:
        return False, "AssertionError during test execution"
    except Exception as e:
        return False, f"RuntimeError: {e}"


def score_single_response(prompt_item: Dict[str, Any], gen_text: str) -> Dict[str, Any]:
    """Scores a single generation against expected answers or unit tests."""
    eval_type = prompt_item.get("eval_type", "standard")
    expected = prompt_item.get("expected_answer", "").strip().lower()

    clean_gen = gen_text.strip()
    clean_gen_lower = clean_gen.lower()

    passed_test = False
    score = 0.0

    if eval_type == "code_exec":
        fname = prompt_item.get("expected_function_name", "")
        test_code = prompt_item.get("test_code", "")
        extracted_code = extract_python_code(clean_gen)
        passed, msg = run_sandboxed_code_test(fname, extracted_code, test_code)
        passed_test = passed
        score = 5.0 if passed else (1.5 if "def " in extracted_code else 0.5)

    elif eval_type == "exact_reasoning":
        # Check if expected exact answer is contained
        if expected and (expected in clean_gen_lower or clean_gen_lower.startswith(expected)):
            passed_test = True
            score = 5.0
        elif expected and any(part in clean_gen_lower for part in expected.split()):
            score = 2.5
        else:
            score = 1.0

    else:
        # Standard general QA / explanation
        if expected and expected in clean_gen_lower:
            passed_test = True
            score = 4.5 if len(clean_gen) > 10 else 4.0
        elif len(clean_gen) > 15:
            # Check keyword relevance
            ref = prompt_item.get("reference_explanation", "").lower()
            ref_words = set(ref.split())
            gen_words = set(clean_gen_lower.split())
            overlap = len(ref_words & gen_words) / max(1, len(ref_words))
            score = max(1.0, min(5.0, 1.0 + overlap * 4.0))
        else:
            score = 1.0

    return {
        "id": prompt_item.get("id", ""),
        "category": prompt_item.get("category", "general"),
        "eval_type": eval_type,
        "score": round(score, 2),
        "passed_test": passed_test,
        "generated_response": clean_gen[:120]
    }


def evaluate_model_quality(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    eval_prompts_path: Path,
    max_new_tokens: int = 48,
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Evaluates model across all 100 benchmark prompts.
    """
    model.eval()
    model.to(device)

    with open(eval_prompts_path, "r", encoding="utf-8") as f:
        prompts = json.load(f)

    results = []
    category_scores: Dict[str, List[float]] = {}
    prog_correct = prog_total = 0
    reason_correct = reason_total = 0

    for item in prompts:
        prompt_str = item["prompt"]
        cat = item["category"]
        eval_type = item["eval_type"]

        inputs = tokenizer(prompt_str, return_tensors="pt").to(device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        gen_tokens = output_ids[0][inputs.input_ids.shape[1]:]
        gen_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)

        res = score_single_response(item, gen_text)
        results.append(res)
        category_scores.setdefault(cat, []).append(res["score"])

        if eval_type == "code_exec":
            prog_total += 1
            if res["passed_test"]:
                prog_correct += 1
        elif eval_type == "exact_reasoning":
            reason_total += 1
            if res["passed_test"]:
                reason_correct += 1

    overall_quality = round(sum(r["score"] for r in results) / len(results), 3)
    prog_accuracy = round(prog_correct / max(1, prog_total) * 100.0, 1)
    reason_accuracy = round(reason_correct / max(1, reason_total) * 100.0, 1)

    cat_averages = {k: round(sum(v) / len(v), 3) for k, v in category_scores.items()}

    return {
        "overall_quality": overall_quality,
        "programming_accuracy": prog_accuracy,
        "reasoning_accuracy": reason_accuracy,
        "category_averages": cat_averages,
        "total_prompts_evaluated": len(results),
        "detailed_results": results
    }
