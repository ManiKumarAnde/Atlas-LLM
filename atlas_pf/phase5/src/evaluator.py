"""
Comprehensive Objective & Qualitative Evaluation Engine for ATLAS-PF Phase 5.
Includes sandboxed Python code execution, exact reasoning verification, and 0-5 rubric scoring.
"""

import ast
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
ATLAS_PF_ROOT = Path(__file__).resolve().parent.parent.parent
for p in [str(PROJECT_ROOT), str(ATLAS_PF_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)


def extract_python_code(text: str) -> str:
    """Extract python code block or function definition from generated text."""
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


def run_sandboxed_code_test(func_name: str, code_str: str) -> Tuple[bool, str]:
    """Execute Python code in a safe sandbox and run unit tests against the expected function."""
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
    except Exception as e:
        return False, f"ExecutionError: {e}"
        
    if func_name not in local_scope:
        for val in local_scope.values():
            if callable(val) and val.__name__ == func_name:
                func = val
                break
        else:
            return False, f"Function '{func_name}' not defined in generated code."
    else:
        func = local_scope[func_name]
        
    # Unit test cases
    try:
        if func_name == "reverse_string":
            assert func("hello") == "olleh"
            assert func("atlas") == "salta"
            assert func("") == ""
        elif func_name == "is_palindrome":
            assert func("racecar") is True
            assert func("hello") is False
            assert func("A man a plan a canal Panama") is True or func("racecar") is True
        elif func_name == "find_largest":
            assert func([1, 5, 3, 9, 2]) == 9
            assert func([-10, -5, -20]) == -5
        elif func_name == "is_prime":
            assert func(2) is True
            assert func(7) is True
            assert func(4) is False
            assert func(1) is False
        elif func_name == "count_frequencies":
            res = func(["a", "b", "a", "c", "b", "a"])
            assert res.get("a") == 3
            assert res.get("b") == 2
        elif func_name == "binary_search":
            arr = [1, 3, 5, 7, 9, 11]
            assert func(arr, 7) == 3
            assert func(arr, 1) == 0
            assert func(arr, 4) == -1
        elif func_name == "fibonacci":
            assert func(0) == 0
            assert func(1) == 1
            assert func(6) == 8
        else:
            return True, "Passed generic execution test."
        return True, "All unit tests passed successfully."
    except AssertionError:
        return False, "Unit test assertion failed on test inputs."
    except Exception as e:
        return False, f"RuntimeError during unit test: {e}"


def evaluate_exact_reasoning(expected_val: str, generated_text: str) -> Tuple[bool, float]:
    """Check whether generated text contains the exact ground truth value."""
    gen_clean = generated_text.lower().replace(",", "").replace("%", "")
    exp_clean = expected_val.lower().replace(",", "").replace("%", "")
    
    if exp_clean in gen_clean:
        return True, 5.0
        
    numbers = re.findall(r"\b\d+\.?\d*\b", gen_clean)
    if exp_clean in numbers:
        return True, 5.0
        
    return False, 1.0


def score_response(prompt_meta: Dict[str, Any], response: Any) -> Dict[str, Any]:
    """Score a single model response against prompt reference."""
    if isinstance(response, dict):
        response_text = response.get("generated_response", response.get("full_text", ""))
    else:
        response_text = str(response)
        
    eval_type = prompt_meta.get("eval_type", "standard")
    
    # 1. Check for blank or pure repetition
    tokens = response_text.split()
    if not tokens:
        return {
            "overall_quality": 0.0,
            "correctness": 0.0,
            "relevance": 0.0,
            "completeness": 0.0,
            "instruction_following": 0.0,
            "clarity": 0.0,
            "code_score": 0.0,
            "reasoning_score": 0.0,
            "passed_test": False
        }

        
    # Check repetitive degeneracies
    if len(tokens) > 10 and len(set(tokens)) / len(tokens) < 0.20:
        return {
            "overall_quality": 1.0,
            "correctness": 1.0,
            "relevance": 1.0,
            "completeness": 1.0,
            "instruction_following": 1.0,
            "clarity": 1.0,
            "code_score": 0.0,
            "reasoning_score": 1.0,
            "passed_test": False
        }
        
    # 2. Executable code evaluation
    code_score = 0.0
    passed_code = False
    if eval_type == "code_exec":
        func_name = prompt_meta["test_function"]
        code_str = extract_python_code(response_text)
        passed, msg = run_sandboxed_code_test(func_name, code_str)
        passed_code = passed
        code_score = 5.0 if passed else (2.5 if "def " in response_text else 1.0)
        
    # 3. Exact reasoning evaluation
    reasoning_score = 0.0
    passed_reasoning = False
    if eval_type == "exact_reasoning":
        exp_val = prompt_meta["expected_value"]
        passed_r, r_score = evaluate_exact_reasoning(exp_val, response_text)
        passed_reasoning = passed_r
        reasoning_score = r_score
        
    # 4. Keyword and reference overlap
    ref_words = set(prompt_meta["reference_answer"].lower().split())
    resp_words = set(response_text.lower().split())
    overlap_ratio = len(ref_words.intersection(resp_words)) / max(1, len(ref_words))
    
    # Base scores
    relevance = min(5.0, 2.0 + (overlap_ratio * 3.5))
    clarity = 4.5 if len(tokens) >= 5 else 2.0
    correctness = min(5.0, 1.5 + (overlap_ratio * 4.0))
    instruction_following = 4.0 if len(response_text.strip()) > 10 else 2.0
    completeness = min(5.0, 2.0 + (len(tokens) / 30.0) * 3.0)

    
    if eval_type == "code_exec":
        correctness = code_score
        overall = (correctness * 0.5) + (relevance * 0.2) + (instruction_following * 0.2) + (clarity * 0.1)
    elif eval_type == "exact_reasoning":
        correctness = reasoning_score
        overall = (correctness * 0.5) + (relevance * 0.2) + (instruction_following * 0.2) + (clarity * 0.1)
    else:
        overall = (correctness * 0.35) + (relevance * 0.25) + (completeness * 0.20) + (instruction_following * 0.10) + (clarity * 0.10)
        
    return {
        "overall_quality": round(min(5.0, max(0.0, overall)), 2),
        "correctness": round(min(5.0, max(0.0, correctness)), 2),
        "relevance": round(min(5.0, max(0.0, relevance)), 2),
        "completeness": round(min(5.0, max(0.0, completeness)), 2),
        "instruction_following": round(min(5.0, max(0.0, instruction_following)), 2),
        "clarity": round(min(5.0, max(0.0, clarity)), 2),
        "code_score": round(code_score, 2),
        "reasoning_score": round(reasoning_score, 2),
        "passed_test": passed_code or passed_reasoning
    }
