"""
ATLAS-PF Phase 8: Deep Capability Stress Evaluator.

Implements objective scoring and failure classification for:
- Mathematics (exact number, fraction, numerical tolerance)
- Logical Reasoning (exact choice, deduction verification)
- Coding (AST sandbox unit-test execution)
"""

import ast
import json
import re
from typing import Any, Dict, List, Optional, Tuple


def evaluate_python_sandbox_stress(code_str: str, test_cases_code: str) -> Tuple[bool, str]:
    """Executes generated Python code alongside unit test assertions in a restricted sandbox."""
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

    try:
        ast.parse(code_to_exec)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"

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
    except AssertionError:
        return False, "AssertionError: Test case failed"
    except Exception as e:
        return False, f"RuntimeError: {type(e).__name__}: {e}"


def evaluate_stress_response(prompt_item: Dict[str, Any], response_text: str) -> Tuple[float, str]:
    """Scores a response against expected answer for math, reasoning, and coding."""
    s_type = prompt_item.get("scoring_type", "exact_number")
    expected = str(prompt_item.get("expected_answer", "")).strip()
    resp = response_text.strip()

    # 1. Coding Sandbox
    if s_type == "python_sandbox":
        tests = prompt_item.get("test_cases", "")
        passed, msg = evaluate_python_sandbox_stress(resp, tests)
        return (1.0 if passed else 0.0), msg

    # 2. Exact Choice (Yes / No)
    if s_type == "exact_choice":
        exp_clean = expected.lower()
        tokens = [w.strip(".,!?\"'") for w in resp.lower().split() if w.strip()]
        if exp_clean in tokens[:6]:
            return 1.0, f"Matched choice '{expected}'"
        return 0.0, f"Expected '{expected}', got {tokens[:6]}"

    # 3. Exact Number & Tolerance
    if s_type == "exact_number":
        # Check direct substring
        if expected in resp:
            return 1.0, f"Matched number '{expected}'"
        # Check numerical extraction
        nums = re.findall(r"[-+]?\d*\.?\d+", resp)
        if expected in nums:
            return 1.0, f"Found number '{expected}' in output"
        try:
            exp_val = float(expected)
            for n in nums:
                if abs(float(n) - exp_val) < 1e-2 or (exp_val != 0 and abs(float(n) - exp_val) / abs(exp_val) < 0.02):
                    return 1.0, f"Matched float {n} approx {expected}"
        except Exception:
            pass
        return 0.0, f"Expected '{expected}', found numbers {nums}"

    # Fallback
    if expected.lower() in resp.lower():
        return 1.0, f"Matched keyword '{expected}'"
    return 0.0, f"Expected '{expected}', got '{resp}'"


def classify_stress_failure(prompt_item: Dict[str, Any], dense_score: float, reduced_score: float) -> Optional[str]:
    """Classifies failure mode when Dense is correct but Reduced is incorrect."""
    if dense_score != 1.0 or reduced_score != 0.0:
        return None

    cat = prompt_item.get("category", "")
    diff = prompt_item.get("difficulty", 1)

    if cat == "mathematics":
        if diff == 1:
            return "arithmetic_error"
        elif diff == 2:
            return "arithmetic_error"
        elif diff == 3:
            return "intermediate_state_error"
        else:
            return "intermediate_state_error"

    elif cat == "reasoning":
        if diff == 1:
            return "direct_deduction_error"
        elif diff == 2:
            return "conditional_tracking_failure"
        elif diff == 3:
            return "reasoning_chain_break"
        else:
            return "constraint_tracking_failure"

    elif cat == "coding":
        if diff == 1:
            return "syntax_or_type_error"
        else:
            return "algorithmic_state_error"

    return "general_error"
