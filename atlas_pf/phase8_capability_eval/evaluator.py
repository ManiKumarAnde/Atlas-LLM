"""
ATLAS-PF Phase 8: Sandboxed Objective Capability Evaluator.

Implements objective, deterministic, and sandboxed evaluation for all 6 capability domains:
- Mathematics (numerical, algebraic, fractional)
- Logical Reasoning (exact choice, pattern, keyword)
- Python Coding (sandboxed AST execution with test assertions)
- Instruction Following (JSON schema, constraints, formatting)
- General Knowledge (factual, scientific)
- Language Comprehension (reading comprehension, grammatical extraction)
"""

import ast
import json
import re
import traceback
from typing import Any, Dict, List, Optional, Tuple


def evaluate_python_sandbox(code_str: str, test_cases_code: str, timeout_sec: float = 2.0) -> Tuple[bool, str]:
    """
    Executes generated Python code alongside unit test assertions in a restricted sandbox.
    """
    # Extract code from markdown fences if present
    code_clean = code_str
    if "```python" in code_clean:
        parts = code_clean.split("```python")
        if len(parts) > 1:
            code_clean = parts[1].split("```")[0]
    elif "```" in code_clean:
        parts = code_clean.split("```")
        if len(parts) > 1:
            code_clean = parts[1]

    code_to_exec = code_clean.strip() + "\n\n" + test_cases_code.strip()

    # Syntax check
    try:
        ast.parse(code_to_exec)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"

    # Restricted execution environment
    safe_globals = {
        "__builtins__": {
            "abs": abs,
            "all": all,
            "any": any,
            "bool": bool,
            "dict": dict,
            "enumerate": enumerate,
            "filter": filter,
            "float": float,
            "int": int,
            "len": len,
            "list": list,
            "map": map,
            "max": max,
            "min": min,
            "pow": pow,
            "range": range,
            "reversed": reversed,
            "round": round,
            "set": set,
            "sorted": sorted,
            "str": str,
            "sum": sum,
            "tuple": tuple,
            "zip": zip,
            "AssertionError": AssertionError,
            "Exception": Exception,
            "ValueError": ValueError,
            "TypeError": TypeError,
            "IndexError": IndexError,
            "KeyError": KeyError,
        },
        "Any": Any,
        "List": List,
        "Dict": Dict,
        "Tuple": Tuple,
        "Optional": Optional,
    }

    try:
        exec(code_to_exec, safe_globals, safe_globals)
        return True, "PASSED_ALL_TESTS"
    except AssertionError as e:
        return False, f"AssertionError: Test case failed"
    except Exception as e:
        return False, f"RuntimeError: {type(e).__name__}: {e}"


def evaluate_single_response(prompt_item: Dict[str, Any], response_text: str) -> Tuple[float, str]:
    """
    Scores a single response against its defined objective criteria.
    Returns (score: 0.0 or 1.0, details: str).
    """
    s_type = prompt_item.get("scoring_type", "exact_keyword")
    expected = str(prompt_item.get("expected_answer", "")).strip()
    resp = response_text.strip()

    # 1. Python Code Sandbox
    if s_type == "python_sandbox":
        tests = prompt_item.get("test_cases", "")
        passed, msg = evaluate_python_sandbox(resp, tests)
        return (1.0 if passed else 0.0), msg

    # 2. Exact Number
    if s_type == "exact_number":
        # Look for the expected number as a standalone token or at end of answer
        nums = re.findall(r"[-+]?\d*\.?\d+", resp)
        if expected in nums:
            return 1.0, f"Found expected number {expected}"
        # Direct check
        if expected in resp:
            return 1.0, f"String matched number {expected}"
        return 0.0, f"Expected number {expected}, found {nums}"

    # 3. Exact Choice (e.g. Yes/No)
    if s_type == "exact_choice":
        exp_clean = expected.lower()
        # Look at the first word or line
        tokens = [w.strip(".,!?\"'") for w in resp.lower().split() if w.strip()]
        if exp_clean in tokens[:5]:
            return 1.0, f"Matched choice {expected}"
        return 0.0, f"Expected choice {expected}, got {tokens[:5]}"

    # 4. JSON Validation
    if s_type == "json_validate":
        # Clean json
        json_cand = resp
        if "```json" in json_cand:
            json_cand = json_cand.split("```json")[1].split("```")[0]
        elif "```" in json_cand:
            json_cand = json_cand.split("```")[1].split("```")[0]

        try:
            parsed = json.loads(json_cand.strip())
            req_keys = prompt_item.get("required_keys", [])
            for k in req_keys:
                if k not in parsed:
                    return 0.0, f"Missing required key '{k}'"
            exp_vals = prompt_item.get("expected_values", {})
            for k, v in exp_vals.items():
                if parsed.get(k) != v:
                    return 0.0, f"Key '{k}' value mismatch: expected {v}, got {parsed.get(k)}"
            return 1.0, "Valid JSON matching schema and values"
        except Exception as e:
            return 0.0, f"JSON parse error: {e}"

    # 5. JSON List Validation
    if s_type == "json_list_validate":
        json_cand = resp
        if "```" in json_cand:
            json_cand = json_cand.split("```")[1].split("```")[0]
        try:
            parsed = json.loads(json_cand.strip())
            if parsed == prompt_item.get("expected_list", []):
                return 1.0, "Valid JSON list matching expected"
            return 0.0, f"List mismatch: expected {prompt_item.get('expected_list')}, got {parsed}"
        except Exception as e:
            return 0.0, f"JSON parse error: {e}"

    # 6. Negative Letter / Word Constraint
    if s_type == "negative_letter":
        forbidden = prompt_item.get("forbidden_letter", "").lower()
        if forbidden and forbidden in resp.lower():
            return 0.0, f"Contains forbidden letter '{forbidden}'"
        return 1.0, f"Successfully avoided letter '{forbidden}'"

    # 7. Constraint Text (must contain X, must not contain Y)
    if s_type == "constraint_text":
        must_c = prompt_item.get("must_contain", [])
        must_not_c = prompt_item.get("must_not_contain", [])
        resp_lower = resp.lower()
        for mc in must_c:
            if mc.lower() not in resp_lower:
                return 0.0, f"Missing required word '{mc}'"
        for mnc in must_not_c:
            if mnc.lower() in resp_lower:
                return 0.0, f"Contains forbidden word '{mnc}'"
        return 1.0, "Satisfied text constraints"

    # 8. Word Count Exact
    if s_type == "word_count_exact":
        exp_count = prompt_item.get("word_count", 0)
        words = [w for w in resp.split() if w.strip()]
        if len(words) != exp_count:
            return 0.0, f"Expected {exp_count} words, got {len(words)}"
        if "ends_with" in prompt_item and not resp.endswith(prompt_item["ends_with"]):
            return 0.0, f"Missing ending {prompt_item['ends_with']}"
        return 1.0, f"Exact {exp_count} words"

    # 9. Alliteration
    if s_type == "alliteration":
        req_l = prompt_item.get("letter", "p").lower()
        words = [w.strip(".,!?\"'") for w in resp.split() if w.strip()]
        if len(words) < prompt_item.get("word_count", 3):
            return 0.0, "Not enough words"
        if all(w.lower().startswith(req_l) for w in words[:prompt_item.get("word_count", 3)]):
            return 1.0, f"All words start with '{req_l}'"
        return 0.0, f"Not all words start with '{req_l}'"

    # 10. Contains All Keywords
    if s_type == "contains_all_keywords":
        kws = prompt_item.get("keywords", [])
        resp_lower = resp.lower()
        for kw in kws:
            if kw.lower() not in resp_lower:
                return 0.0, f"Missing keyword '{kw}'"
        return 1.0, "All keywords present"

    # 11. Contains Any Keyword
    if s_type == "contains_any_keyword":
        kws = prompt_item.get("keywords", [])
        resp_lower = resp.lower()
        for kw in kws:
            if kw.lower() in resp_lower:
                return 1.0, f"Matched keyword '{kw}'"
        return 0.0, "No matching keywords found"

    # 12. Exact Case Insensitive
    if s_type == "exact_case_insensitive":
        if expected.lower() in resp.lower():
            return 1.0, f"Matched '{expected}' case-insensitively"
        return 0.0, f"Expected '{expected}'"

    # 13. Exact String
    if s_type == "exact_string":
        if expected in resp or expected.lower() in resp.lower():
            return 1.0, f"Matched exact string '{expected}'"
        return 0.0, f"Expected exact string '{expected}'"

    # 14. Fallback Keyword Match
    if expected.lower() in resp.lower():
        return 1.0, f"Matched keyword '{expected}'"
    return 0.0, f"Expected '{expected}', got '{resp}'"
