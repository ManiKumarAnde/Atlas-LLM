"""
ATLAS-PF Phase 8: Objective Benchmark Scoring & Automated Evaluation Engine.

Provides programmatic, non-subjective scoring across all 100 benchmark prompts:
- General Knowledge keyword precision
- Logical Reasoning exactness
- Mathematics numerical precision
- Python code execution sandbox & syntax parsing
- Instruction following & strict constraint compliance
"""

import ast
import json
import re
from typing import Any, Dict, List, Tuple


def extract_code_block(text: str) -> str:
    """Extracts code from markdown code blocks or returns the raw text."""
    code_match = re.search(r"```(?:python)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if code_match:
        return code_match.group(1).strip()
    return text.strip()


def run_code_sandbox(code_str: str, test_fn: str, test_cases: List[Tuple]) -> Tuple[bool, str]:
    """Safely executes generated Python code against unit test cases."""
    code = extract_code_block(code_str)
    safe_globals: Dict[str, Any] = {"__builtins__": __builtins__}
    local_scope: Dict[str, Any] = {}

    try:
        # Check syntax
        ast.parse(code)
        exec(code, safe_globals, local_scope)
    except Exception as e:
        return False, f"Syntax/Import error: {e}"

    if test_fn not in local_scope:
        return False, f"Function '{test_fn}' not found in output"

    fn = local_scope[test_fn]
    for case in test_cases:
        args = case[:-1]
        expected = case[-1]
        try:
            res = fn(*args)
            if res != expected:
                return False, f"Test failed for args {args}: expected {expected}, got {res}"
        except Exception as e:
            return False, f"Execution exception on args {args}: {e}"

    return True, "All test cases passed"


def evaluate_response(item: Dict[str, Any], response: str) -> Tuple[bool, float, str]:
    """
    Evaluates a single model generation against the prompt's objective criteria.
    Returns (is_correct, score [0.0 - 1.0], reason).
    """
    resp_clean = response.strip()
    eval_type = item.get("eval_type", "")
    category = item.get("category", "")

    # 1. Keyword Match (General Knowledge)
    if eval_type == "keyword_match":
        keywords = item.get("expected_keywords", [])
        for kw in keywords:
            if kw.lower() in resp_clean.lower():
                return True, 1.0, f"Matched keyword '{kw}'"
        return False, 0.0, f"No keyword in {keywords} matched"

    # 2. Exact or Substring (Logic / Python concepts)
    if eval_type == "exact_or_substring":
        expected = item.get("expected_answer", "")
        if expected.lower() in resp_clean.lower():
            return True, 1.0, f"Matched expected answer '{expected}'"
        return False, 0.0, f"Expected '{expected}' not found in response"

    # 3. Substring Case-Insensitive (Logic tricks)
    if eval_type == "substring_ci":
        expected = item.get("expected_answer", "")
        if expected.lower() in resp_clean.lower():
            return True, 1.0, f"Matched '{expected}'"
        return False, 0.0, f"Expected '{expected}' not found"

    # 4. Numerical Equality (Mathematics)
    if eval_type == "numerical":
        expected_num = item.get("expected_number", 0)
        # Extract all numbers/integers in response
        numbers = re.findall(r"-?\b\d+\.?\d*\b", resp_clean)
        for num_str in numbers:
            try:
                num = float(num_str) if "." in num_str else int(num_str)
                if num == expected_num:
                    return True, 1.0, f"Matched expected numerical value {expected_num}"
            except ValueError:
                continue
        return False, 0.0, f"Expected number {expected_num} not found in {numbers}"

    # 5. Code Execution (Python)
    if eval_type == "code_execution":
        test_fn = item.get("test_fn", "")
        test_cases = item.get("test_cases", [])
        passed, msg = run_code_sandbox(resp_clean, test_fn, test_cases)
        return passed, 1.0 if passed else 0.0, msg

    # 6. Instruction Following & Constraints
    if category == "instruction_following":
        ctype = item.get("constraint_type", "")

        if ctype == "exact_single_word":
            exp = item.get("expected_output", "")
            tokens = resp_clean.split()
            if len(tokens) == 1 and tokens[0].strip(".,!?:;\"'").upper() == exp.upper():
                return True, 1.0, "Exact single word match"
            return False, 0.0, f"Expected single word '{exp}', got '{resp_clean}'"

        if ctype == "comma_separated_3":
            parts = [p.strip() for p in resp_clean.split(",") if p.strip()]
            if len(parts) == 3:
                return True, 1.0, "Matched 3 comma-separated elements"
            return False, 0.0, f"Expected 3 comma-separated items, got {len(parts)}"

        if ctype == "valid_json_key_value":
            exp_k = item.get("expected_key", "")
            exp_v = item.get("expected_val", "")
            try:
                # Find JSON block or raw JSON
                json_match = re.search(r"\{.*?\}", resp_clean, re.DOTALL)
                target = json_match.group(0) if json_match else resp_clean
                data = json.loads(target)
                if exp_k in data and (data[exp_k] == exp_v or str(data[exp_k]) == str(exp_v)):
                    return True, 1.0, f"Valid JSON with key '{exp_k}' and value '{exp_v}'"
                return False, 0.0, f"Key/Value mismatch in JSON: {data}"
            except Exception as e:
                return False, 0.0, f"Invalid JSON: {e}"

        if ctype == "valid_json_list":
            exp_list = item.get("expected_list", [])
            try:
                json_match = re.search(r"\[.*?\]", resp_clean, re.DOTALL)
                target = json_match.group(0) if json_match else resp_clean
                data = json.loads(target)
                if data == exp_list:
                    return True, 1.0, f"Valid JSON list matching {exp_list}"
                return False, 0.0, f"List mismatch: got {data}"
            except Exception as e:
                return False, 0.0, f"Invalid JSON list: {e}"

        if ctype == "uppercase_only":
            exp_t = item.get("expected_text", "")
            if exp_t in resp_clean and resp_clean.upper() == resp_clean:
                return True, 1.0, "Matched uppercase constraint"
            return False, 0.0, "Failed uppercase constraint"

        if ctype == "lowercase_only":
            exp_t = item.get("expected_text", "")
            if exp_t in resp_clean and resp_clean.lower() == resp_clean:
                return True, 1.0, "Matched lowercase constraint"
            return False, 0.0, "Failed lowercase constraint"

        if ctype == "word_repeated_3":
            exp_out = item.get("expected_output", "")
            if exp_out.lower() in resp_clean.lower():
                return True, 1.0, "Matched 3-word repetition"
            return False, 0.0, "Failed 3-word repetition"

        if ctype == "single_sentence":
            # Sentences should be at most 1 (or 2 if terminal dot)
            sentences = [s for s in re.split(r"[.!?]+", resp_clean) if s.strip()]
            if len(sentences) <= 1:
                return True, 1.0, "Single sentence constraint satisfied"
            return False, 0.0, f"Multiple sentences detected ({len(sentences)})"

        if ctype == "boolean_choice":
            exp_out = item.get("expected_output", "")
            if exp_out.lower() in resp_clean.lower():
                return True, 1.0, f"Matched boolean choice '{exp_out}'"
            return False, 0.0, f"Failed boolean choice '{exp_out}'"

        if ctype == "exact_match":
            exp_out = item.get("expected_output", "")
            if exp_out.lower() in resp_clean.lower():
                return True, 1.0, f"Matched '{exp_out}'"
            return False, 0.0, f"Expected '{exp_out}' not found"

        if ctype == "single_digit":
            exp_out = item.get("expected_output", "")
            digits = re.findall(r"\b\d\b", resp_clean)
            if exp_out in digits:
                return True, 1.0, f"Matched single digit '{exp_out}'"
            return False, 0.0, f"Digit '{exp_out}' not found"

        if ctype == "exact_word_count":
            exp_cnt = item.get("expected_count", 4)
            words = resp_clean.split()
            if len(words) == exp_cnt:
                return True, 1.0, f"Exact word count {exp_cnt} satisfied"
            return False, 0.0, f"Word count was {len(words)}, expected {exp_cnt}"

    return False, 0.0, "Unknown evaluation condition"


def score_model_generations(
    prompts_suite: List[Dict[str, Any]],
    generations: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Computes category-wise and overall objective accuracy metrics across all evaluated prompts.
    """
    gen_map = {g["prompt_id"]: g["response"] for g in generations}

    category_stats: Dict[str, Dict[str, Any]] = {}
    detailed_results = []
    total_correct = 0

    for item in prompts_suite:
        pid = item["id"]
        cat = item["category"]
        response = gen_map.get(pid, "")

        is_correct, score, reason = evaluate_response(item, response)

        if is_correct:
            total_correct += 1

        if cat not in category_stats:
            category_stats[cat] = {"total": 0, "correct": 0}

        category_stats[cat]["total"] += 1
        if is_correct:
            category_stats[cat]["correct"] += 1

        detailed_results.append({
            "prompt_id": pid,
            "category": cat,
            "prompt": item["prompt"],
            "response": response,
            "is_correct": is_correct,
            "score": score,
            "reason": reason,
        })

    # Summary per category
    summary: Dict[str, Any] = {}
    for cat, stats in category_stats.items():
        tot = stats["total"]
        cor = stats["correct"]
        acc = (cor / tot) * 100.0 if tot > 0 else 0.0
        summary[f"{cat}_accuracy_pct"] = round(acc, 2)
        summary[f"{cat}_score"] = f"{cor}/{tot}"

    total_prompts = len(prompts_suite)
    overall_acc = (total_correct / total_prompts) * 100.0 if total_prompts > 0 else 0.0

    summary["overall_accuracy_pct"] = round(overall_acc, 2)
    summary["overall_score"] = f"{total_correct}/{total_prompts}"
    summary["detailed_evaluations"] = detailed_results

    return summary
