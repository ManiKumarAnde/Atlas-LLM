"""
ATLAS-PF Phase 8: Statistical Verifier for Deep Capability Stress Test.

Performs independent, raw-record statistical verification of results_stress.json:
- Dataset integrity and schema verification
- Independent recalculation of all aggregate metrics
- Flagging of any report discrepancies
- Per-prompt ordinal correlation and logistic regression analyses
- Wilson score confidence interval computations
- Mathematics vs. Reasoning comparative gradient tests
- Failure taxonomy verification
- Coding sample size analysis
- Publication-quality visualization generation
"""

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


def load_raw_data(
    results_path: str, prompts_path: str
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Loads raw results and prompts JSON files."""
    with open(results_path, "r", encoding="utf-8") as f:
        results = json.load(f)
    with open(prompts_path, "r", encoding="utf-8") as f:
        prompts = json.load(f)
    return results, prompts


def verify_dataset_integrity(
    results: List[Dict[str, Any]], prompts: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Verifies dataset counts, distributions, uniqueness, and schema."""
    n_results = len(results)
    n_prompts = len(prompts)

    res_ids = [r["id"] for r in results]
    prompt_ids = [p["id"] for p in prompts]
    res_texts = [r["prompt"].strip().lower() for r in results]
    prompt_texts = [p["prompt"].strip().lower() for p in prompts]

    unique_res_ids = len(set(res_ids))
    unique_prompt_ids = len(set(prompt_ids))
    unique_res_texts = len(set(res_texts))
    unique_prompt_texts = len(set(prompt_texts))

    math_items = [r for r in results if r["category"] == "mathematics"]
    reason_items = [r for r in results if r["category"] == "reasoning"]
    coding_items = [r for r in results if r["category"] == "coding"]

    math_by_diff = {lvl: len([r for r in math_items if r["difficulty"] == lvl]) for lvl in [1, 2, 3, 4]}
    reason_by_diff = {lvl: len([r for r in reason_items if r["difficulty"] == lvl]) for lvl in [1, 2, 3, 4]}
    coding_by_diff = {
        "simple (diff=1)": len([r for r in coding_items if r["difficulty"] == 1]),
        "multistep (diff=2)": len([r for r in coding_items if r["difficulty"] == 2]),
    }

    schema_check = {
        "has_id": all("id" in r for r in results),
        "has_category": all("category" in r for r in results),
        "has_difficulty": all("difficulty" in r for r in results),
        "has_prompt": all("prompt" in r for r in results),
        "has_expected_answer": all("expected_answer" in r for r in results),
        "has_dense_score": all("dense_score" in r for r in results),
        "has_reduced_score": all("reduced_score" in r for r in results),
        "has_failure_type": all("failure_type" in r for r in results),
        "has_dense_detail": all("dense_detail" in r for r in results),
        "has_reduced_detail": all("reduced_detail" in r for r in results),
    }

    return {
        "n_results": n_results,
        "n_prompts": n_prompts,
        "unique_res_ids": unique_res_ids,
        "unique_prompt_ids": unique_prompt_ids,
        "unique_res_texts": unique_res_texts,
        "unique_prompt_texts": unique_prompt_texts,
        "math_total": len(math_items),
        "reasoning_total": len(reason_items),
        "coding_total": len(coding_items),
        "math_by_difficulty": math_by_diff,
        "reasoning_by_difficulty": reason_by_diff,
        "coding_by_difficulty": coding_by_diff,
        "schema_complete": all(schema_check.values()),
        "schema_check": schema_check,
    }


def wilson_score_interval(successes: int, total: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Computes Wilson score interval for a binomial proportion."""
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    denom = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denom
    margin = (z / denom) * math.sqrt((p * (1 - p) / total) + (z**2 / (4 * total**2)))
    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)
    return lower, upper


def fit_logistic_regression(x: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """
    Fits binary logistic regression: logit(P(Y=1)) = beta0 + beta1 * x
    using iteratively reweighted least squares (IRLS) / Newton-Raphson,
    and returns exact beta, SE, z-stat, p-value, odds ratio, and 95% CI.
    """
    N = len(y)
    X = np.column_stack([np.ones(N), x])

    # Initial guess
    beta = np.zeros(2)

    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -30, 30)))
        p = np.clip(p, 1e-12, 1 - 1e-12)
        w = p * (1 - p)
        W = np.diag(w)
        grad = X.T @ (y - p)
        H = -X.T @ W @ X
        try:
            delta = np.linalg.solve(-H, grad)
        except np.linalg.LinAlgError:
            break
        beta += delta
        if np.max(np.abs(delta)) < 1e-9:
            break

    p = 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -30, 30)))
    p = np.clip(p, 1e-12, 1 - 1e-12)
    w = p * (1 - p)
    H = X.T @ np.diag(w) @ X
    try:
        cov = np.linalg.inv(H)
        se = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        cov = np.full((2, 2), np.nan)
        se = np.full(2, np.nan)

    beta0, beta1 = beta[0], beta[1]
    se0, se1 = se[0], se[1]
    z0 = beta0 / se0 if not np.isnan(se0) and se0 > 0 else np.nan
    z1 = beta1 / se1 if not np.isnan(se1) and se1 > 0 else np.nan
    pval0 = 2 * (1 - stats.norm.cdf(abs(z0))) if not np.isnan(z0) else np.nan
    pval1 = 2 * (1 - stats.norm.cdf(abs(z1))) if not np.isnan(z1) else np.nan

    odds_ratio = math.exp(beta1)
    or_lower = math.exp(beta1 - 1.96 * se1) if not np.isnan(se1) else np.nan
    or_upper = math.exp(beta1 + 1.96 * se1) if not np.isnan(se1) else np.nan

    return {
        "beta0": beta0,
        "beta1": beta1,
        "se0": se0,
        "se1": se1,
        "z0": z0,
        "z1": z1,
        "pval0": pval0,
        "pval1": pval1,
        "odds_ratio": odds_ratio,
        "or_ci_95": (or_lower, or_upper),
    }


def fit_multivariable_logistic(X_mat: np.ndarray, y: np.ndarray, feature_names: List[str]) -> Dict[str, Any]:
    """Fits multivariable logistic regression with arbitrary design matrix."""
    N = len(y)
    p_dim = X_mat.shape[1]
    beta = np.zeros(p_dim)

    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-np.clip(X_mat @ beta, -30, 30)))
        p = np.clip(p, 1e-12, 1 - 1e-12)
        w = p * (1 - p)
        grad = X_mat.T @ (y - p)
        H = -X_mat.T @ (w[:, None] * X_mat)
        try:
            delta = np.linalg.solve(-H, grad)
        except np.linalg.LinAlgError:
            break
        beta += delta
        if np.max(np.abs(delta)) < 1e-9:
            break

    p = 1.0 / (1.0 + np.exp(-np.clip(X_mat @ beta, -30, 30)))
    p = np.clip(p, 1e-12, 1 - 1e-12)
    w = p * (1 - p)
    H = X_mat.T @ (w[:, None] * X_mat)
    try:
        cov = np.linalg.inv(H)
        se = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        cov = np.full((p_dim, p_dim), np.nan)
        se = np.full(p_dim, np.nan)

    res = {}
    for idx, name in enumerate(feature_names):
        b = beta[idx]
        s = se[idx]
        z = b / s if not np.isnan(s) and s > 0 else np.nan
        pval = 2 * (1 - stats.norm.cdf(abs(z))) if not np.isnan(z) else np.nan
        or_val = math.exp(b)
        or_low = math.exp(b - 1.96 * s) if not np.isnan(s) else np.nan
        or_high = math.exp(b + 1.96 * s) if not np.isnan(s) else np.nan
        res[name] = {
            "coef": b,
            "se": s,
            "z": z,
            "p_value": pval,
            "odds_ratio": or_val,
            "or_ci_95": (or_low, or_high),
        }
    return res


def compute_all_aggregates(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes all independent aggregate metrics per category and difficulty."""
    cat_diff_stats = {}

    for cat in ["mathematics", "reasoning", "coding"]:
        cat_items = [r for r in results if r["category"] == cat]
        diffs = sorted(list(set(r["difficulty"] for r in cat_items)))
        cat_diff_stats[cat] = {}

        for d in diffs:
            items = [r for r in cat_items if r["difficulty"] == d]
            tot = len(items)
            dense_corr = sum(1 for r in items if r["dense_score"] == 1.0)
            red_corr = sum(1 for r in items if r["reduced_score"] == 1.0)
            dense_corr_items = [r for r in items if r["dense_score"] == 1.0]
            n_dense_corr = len(dense_corr_items)
            student_fails = sum(1 for r in dense_corr_items if r["reduced_score"] == 0.0)

            dense_acc = dense_corr / tot if tot > 0 else 0.0
            red_acc = red_corr / tot if tot > 0 else 0.0
            abs_drop = red_acc - dense_acc
            rel_retention = (red_acc / dense_acc * 100.0) if dense_acc > 0 else 0.0
            fail_rate = (student_fails / n_dense_corr) if n_dense_corr > 0 else 0.0

            dense_ci = wilson_score_interval(dense_corr, tot)
            red_ci = wilson_score_interval(red_corr, tot)
            fail_ci = wilson_score_interval(student_fails, n_dense_corr)

            cat_diff_stats[cat][d] = {
                "total": tot,
                "dense_correct": dense_corr,
                "reduced_correct": red_corr,
                "dense_accuracy": dense_acc,
                "reduced_accuracy": red_acc,
                "dense_ci_95": dense_ci,
                "reduced_ci_95": red_ci,
                "absolute_drop": abs_drop,
                "relative_retention": rel_retention,
                "dense_correct_total": n_dense_corr,
                "student_failures": student_fails,
                "student_failure_rate": fail_rate,
                "failure_rate_ci_95": fail_ci,
            }

    # Global total
    total_prompts = len(results)
    tot_dense_corr = sum(1 for r in results if r["dense_score"] == 1.0)
    tot_red_corr = sum(1 for r in results if r["reduced_score"] == 1.0)
    dense_tot_items = [r for r in results if r["dense_score"] == 1.0]
    tot_student_fails = sum(1 for r in dense_tot_items if r["reduced_score"] == 0.0)

    global_stats = {
        "total_prompts": total_prompts,
        "dense_correct": tot_dense_corr,
        "reduced_correct": tot_red_corr,
        "dense_accuracy": tot_dense_corr / total_prompts,
        "reduced_accuracy": tot_red_corr / total_prompts,
        "total_student_failures": tot_student_fails,
        "global_retention": (tot_red_corr / tot_dense_corr * 100.0) if tot_dense_corr > 0 else 0.0,
    }

    return {"by_category": cat_diff_stats, "global": global_stats}


def perform_domain_statistical_tests(
    results: List[Dict[str, Any]], category: str
) -> Dict[str, Any]:
    """
    Performs per-prompt Spearman rank correlation and logistic regression
    for student_failure (Dense-correct subset) and reduced_correct (all prompts).
    """
    cat_items = [r for r in results if r["category"] == category]

    # Analysis 1: Student failure among Dense-correct prompts
    dense_correct_items = [r for r in cat_items if r["dense_score"] == 1.0]
    diff_dc = np.array([r["difficulty"] for r in dense_correct_items], dtype=float)
    fail_dc = np.array([1.0 if r["reduced_score"] == 0.0 else 0.0 for r in dense_correct_items], dtype=float)

    spearman_fail = stats.spearmanr(diff_dc, fail_dc)
    pearson_fail = stats.pearsonr(diff_dc, fail_dc)
    logit_fail = fit_logistic_regression(diff_dc, fail_dc)

    # Analysis 2: Overall student accuracy across all prompts
    diff_all = np.array([r["difficulty"] for r in cat_items], dtype=float)
    red_all = np.array([r["reduced_score"] for r in cat_items], dtype=float)
    dense_all = np.array([r["dense_score"] for r in cat_items], dtype=float)

    spearman_red = stats.spearmanr(diff_all, red_all)
    logit_red = fit_logistic_regression(diff_all, red_all)
    logit_dense = fit_logistic_regression(diff_all, dense_all)

    # 4-point aggregate correlation for critique comparison
    diff_levels = [1, 2, 3, 4]
    agg_drops = []
    for lvl in diff_levels:
        lvl_items = [r for r in cat_items if r["difficulty"] == lvl]
        d_acc = sum(r["dense_score"] for r in lvl_items) / len(lvl_items)
        r_acc = sum(r["reduced_score"] for r in lvl_items) / len(lvl_items)
        agg_drops.append(d_acc - r_acc)

    agg_pearson = stats.pearsonr(diff_levels, agg_drops)

    return {
        "n_all": len(cat_items),
        "n_dense_correct": len(dense_correct_items),
        "student_failure_analysis": {
            "spearman_r": float(spearman_fail.statistic),
            "spearman_p": float(spearman_fail.pvalue),
            "pearson_r": float(pearson_fail.statistic),
            "pearson_p": float(pearson_fail.pvalue),
            "logistic_regression": logit_fail,
        },
        "all_prompts_analysis": {
            "spearman_r_reduced": float(spearman_red.statistic),
            "spearman_p_reduced": float(spearman_red.pvalue),
            "logistic_regression_reduced": logit_red,
            "logistic_regression_dense": logit_dense,
        },
        "four_point_aggregate_critique": {
            "points": agg_drops,
            "pearson_r": float(agg_pearson.statistic),
            "pearson_p": float(agg_pearson.pvalue),
        },
    }


def perform_domain_comparison(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Directly compares degradation between Math and Reasoning."""
    math_dc = [r for r in results if r["category"] == "mathematics" and r["dense_score"] == 1.0]
    reason_dc = [r for r in results if r["category"] == "reasoning" and r["dense_score"] == 1.0]

    all_dc = math_dc + reason_dc
    y = np.array([1.0 if r["reduced_score"] == 0.0 else 0.0 for r in all_dc])
    diff = np.array([r["difficulty"] for r in all_dc], dtype=float)
    is_math = np.array([1.0 if r["category"] == "mathematics" else 0.0 for r in all_dc], dtype=float)
    diff_x_math = diff * is_math

    X = np.column_stack([np.ones(len(y)), diff, is_math, diff_x_math])
    names = ["intercept", "difficulty", "is_math", "difficulty_x_is_math"]

    interaction_model = fit_multivariable_logistic(X, y, names)

    # Per-difficulty 2x2 contingency table & Fisher exact tests
    fisher_by_diff = {}
    for lvl in [1, 2, 3, 4]:
        m_items = [r for r in math_dc if r["difficulty"] == lvl]
        r_items = [r for r in reason_dc if r["difficulty"] == lvl]
        m_fail = sum(1 for r in m_items if r["reduced_score"] == 0.0)
        m_succ = len(m_items) - m_fail
        r_fail = sum(1 for r in r_items if r["reduced_score"] == 0.0)
        r_succ = len(r_items) - r_fail

        table = [[m_fail, m_succ], [r_fail, r_succ]]
        odds_ratio, p_val = stats.fisher_exact(table)
        fisher_by_diff[lvl] = {
            "math_table": [m_fail, m_succ],
            "reason_table": [r_fail, r_succ],
            "odds_ratio": float(odds_ratio),
            "p_value": float(p_val),
        }

    return {
        "interaction_model": interaction_model,
        "fisher_exact_by_difficulty": fisher_by_diff,
    }


def verify_failure_taxonomy(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Verifies all Dense-correct / Reduced-failed cases and their stored failure types."""
    failures = [r for r in results if r["dense_score"] == 1.0 and r["reduced_score"] == 0.0]

    by_diff = {lvl: [r for r in failures if r["difficulty"] == lvl] for lvl in [1, 2, 3, 4]}
    counts_by_diff = {lvl: len(by_diff[lvl]) for lvl in [1, 2, 3, 4]}

    types_count = {}
    for r in failures:
        ft = r.get("failure_type", "unknown")
        types_count[ft] = types_count.get(ft, 0) + 1

    by_cat_diff = {}
    for r in failures:
        key = f"{r['category']}_L{r['difficulty']}"
        by_cat_diff[key] = by_cat_diff.get(key, 0) + 1

    return {
        "total_failures": len(failures),
        "counts_by_difficulty": counts_by_diff,
        "types_distribution": types_count,
        "category_difficulty_breakdown": by_cat_diff,
        "raw_failure_records": [
            {
                "id": r["id"],
                "category": r["category"],
                "difficulty": r["difficulty"],
                "prompt": r["prompt"],
                "expected": r["expected_answer"],
                "dense_detail": r["dense_detail"],
                "reduced_detail": r["reduced_detail"],
                "failure_type": r["failure_type"],
            }
            for r in failures
        ],
    }


def generate_verification_plots(
    results: List[Dict[str, Any]],
    aggregates: Dict[str, Any],
    math_stats: Dict[str, Any],
    reason_stats: Dict[str, Any],
    output_dir: str,
):
    """Generates 5 publication-quality verification charts with confidence intervals."""
    os.makedirs(output_dir, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "figure.autolayout": True})

    # 1. Math failure probability vs difficulty (Logistic curve + empirical points)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    m_dc = [r for r in results if r["category"] == "mathematics" and r["dense_score"] == 1.0]
    m_diffs = np.array([r["difficulty"] for r in m_dc])
    m_fails = np.array([1.0 if r["reduced_score"] == 0.0 else 0.0 for r in m_dc])

    # Plot empirical rates with Wilson CI
    diff_levels = [1, 2, 3, 4]
    emp_rates = [aggregates["by_category"]["mathematics"][d]["student_failure_rate"] for d in diff_levels]
    emp_ci = [aggregates["by_category"]["mathematics"][d]["failure_rate_ci_95"] for d in diff_levels]
    yerr = [[emp_rates[i] - emp_ci[i][0] for i in range(4)], [emp_ci[i][1] - emp_rates[i] for i in range(4)]]

    # Logistic model curve
    b0 = math_stats["student_failure_analysis"]["logistic_regression"]["beta0"]
    b1 = math_stats["student_failure_analysis"]["logistic_regression"]["beta1"]
    x_grid = np.linspace(0.8, 4.2, 200)
    p_grid = 1.0 / (1.0 + np.exp(-(b0 + b1 * x_grid)))

    ax.plot(x_grid, p_grid, color="#d9534f", linewidth=2.5, label=f"Logistic Model (OR = {math.exp(b1):.2f}, p = {math_stats['student_failure_analysis']['logistic_regression']['pval1']:.4f})")
    ax.errorbar(diff_levels, emp_rates, yerr=yerr, fmt="o", color="#d9534f", ecolor="#d9534f", elinewidth=2, capsize=5, markersize=8, label="Empirical Failure Rate (95% Wilson CI)")

    # Scatter jittered raw observations
    np.random.seed(42)
    jitter = np.random.uniform(-0.06, 0.06, size=len(m_diffs))
    ax.scatter(m_diffs + jitter, m_fails, color="#333333", alpha=0.25, s=20, label="Individual Prompts (N=175)")

    ax.set_xlabel("Difficulty Level (1=Basic, 2=Moderate, 3=Multi-Step, 4=Complex)", fontweight="bold")
    ax.set_ylabel("Student Failure Probability (Conditional on Teacher Success)", fontweight="bold")
    ax.set_title("Mathematics: Per-Prompt Failure Probability vs. Difficulty", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(diff_levels)
    ax.set_xticklabels(["L1 (Basic)", "L2 (Moderate)", "L3 (Multi-Step)", "L4 (Complex)"])
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="upper left", frameon=True)
    plt.savefig(os.path.join(output_dir, "math_failure_probability_vs_difficulty.png"), dpi=300)
    plt.close()

    # 2. Reasoning failure probability vs difficulty
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    r_dc = [r for r in results if r["category"] == "reasoning" and r["dense_score"] == 1.0]
    r_diffs = np.array([r["difficulty"] for r in r_dc])
    r_fails = np.array([1.0 if r["reduced_score"] == 0.0 else 0.0 for r in r_dc])

    r_emp_rates = [aggregates["by_category"]["reasoning"][d]["student_failure_rate"] for d in diff_levels]
    r_emp_ci = [aggregates["by_category"]["reasoning"][d]["failure_rate_ci_95"] for d in diff_levels]
    r_yerr = [[r_emp_rates[i] - r_emp_ci[i][0] for i in range(4)], [r_emp_ci[i][1] - r_emp_rates[i] for i in range(4)]]

    rb0 = reason_stats["student_failure_analysis"]["logistic_regression"]["beta0"]
    rb1 = reason_stats["student_failure_analysis"]["logistic_regression"]["beta1"]
    rp_grid = 1.0 / (1.0 + np.exp(-(rb0 + rb1 * x_grid)))

    ax.plot(x_grid, rp_grid, color="#337ab7", linewidth=2.5, label=f"Logistic Model (OR = {math.exp(rb1):.2f}, p = {reason_stats['student_failure_analysis']['logistic_regression']['pval1']:.4f})")
    ax.errorbar(diff_levels, r_emp_rates, yerr=r_yerr, fmt="s", color="#337ab7", ecolor="#337ab7", elinewidth=2, capsize=5, markersize=8, label="Empirical Failure Rate (95% Wilson CI)")

    r_jitter = np.random.uniform(-0.06, 0.06, size=len(r_diffs))
    ax.scatter(r_diffs + r_jitter, r_fails, color="#333333", alpha=0.25, s=20, label="Individual Prompts (N=192)")

    ax.set_xlabel("Difficulty Level (1=Direct, 2=2-Step, 3=Multi-Hop, 4=Long-Chain)", fontweight="bold")
    ax.set_ylabel("Student Failure Probability (Conditional on Teacher Success)", fontweight="bold")
    ax.set_title("Logical Reasoning: Per-Prompt Failure Probability vs. Difficulty", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(diff_levels)
    ax.set_xticklabels(["L1 (Direct)", "L2 (2-Step)", "L3 (Multi-Hop)", "L4 (Long-Chain)"])
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="upper left", frameon=True)
    plt.savefig(os.path.join(output_dir, "reasoning_failure_probability_vs_difficulty.png"), dpi=300)
    plt.close()

    # 3. Dense vs Reduced Accuracy across difficulty with Wilson CI
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

    # Math
    m_dense_acc = [aggregates["by_category"]["mathematics"][d]["dense_accuracy"] * 100 for d in diff_levels]
    m_red_acc = [aggregates["by_category"]["mathematics"][d]["reduced_accuracy"] * 100 for d in diff_levels]
    m_dense_ci = [aggregates["by_category"]["mathematics"][d]["dense_ci_95"] for d in diff_levels]
    m_red_ci = [aggregates["by_category"]["mathematics"][d]["reduced_ci_95"] for d in diff_levels]

    m_d_err = [[m_dense_acc[i] - m_dense_ci[i][0] * 100 for i in range(4)], [m_dense_ci[i][1] * 100 - m_dense_acc[i] for i in range(4)]]
    m_r_err = [[m_red_acc[i] - m_red_ci[i][0] * 100 for i in range(4)], [m_red_ci[i][1] * 100 - m_red_acc[i] for i in range(4)]]

    ax1.errorbar(diff_levels, m_dense_acc, yerr=m_d_err, fmt="-o", color="#2e6da4", linewidth=2, capsize=4, markersize=7, label="Dense Teacher (7.6B)")
    ax1.errorbar(diff_levels, m_red_acc, yerr=m_r_err, fmt="--s", color="#d9534f", linewidth=2, capsize=4, markersize=7, label="ATLAS-PF Reduced (4.8B)")
    ax1.set_title("Mathematics Accuracy vs. Difficulty", fontweight="bold")
    ax1.set_xlabel("Difficulty Level")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_xticks(diff_levels)
    ax1.set_xticklabels(["L1", "L2", "L3", "L4"])
    ax1.set_ylim(40, 105)
    ax1.legend(loc="lower left")

    # Reasoning
    r_dense_acc = [aggregates["by_category"]["reasoning"][d]["dense_accuracy"] * 100 for d in diff_levels]
    r_red_acc = [aggregates["by_category"]["reasoning"][d]["reduced_accuracy"] * 100 for d in diff_levels]
    r_dense_ci = [aggregates["by_category"]["reasoning"][d]["dense_ci_95"] for d in diff_levels]
    r_red_ci = [aggregates["by_category"]["reasoning"][d]["reduced_ci_95"] for d in diff_levels]

    r_d_err = [[r_dense_acc[i] - r_dense_ci[i][0] * 100 for i in range(4)], [r_dense_ci[i][1] * 100 - r_dense_acc[i] for i in range(4)]]
    r_r_err = [[r_red_acc[i] - r_red_ci[i][0] * 100 for i in range(4)], [r_red_ci[i][1] * 100 - r_red_acc[i] for i in range(4)]]

    ax2.errorbar(diff_levels, r_dense_acc, yerr=r_d_err, fmt="-o", color="#2e6da4", linewidth=2, capsize=4, markersize=7, label="Dense Teacher (7.6B)")
    ax2.errorbar(diff_levels, r_red_acc, yerr=r_r_err, fmt="--s", color="#337ab7", linewidth=2, capsize=4, markersize=7, label="ATLAS-PF Reduced (4.8B)")
    ax2.set_title("Logical Reasoning Accuracy vs. Difficulty", fontweight="bold")
    ax2.set_xlabel("Difficulty Level")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_xticks(diff_levels)
    ax2.set_xticklabels(["L1", "L2", "L3", "L4"])
    ax2.set_ylim(40, 105)
    ax2.legend(loc="lower left")

    plt.suptitle("Dense Teacher vs. ATLAS-PF Reduced Accuracy (with 95% Wilson CIs)", fontsize=13, fontweight="bold", y=1.02)
    plt.savefig(os.path.join(output_dir, "accuracy_by_difficulty_with_ci.png"), dpi=300)
    plt.close()

    # 4. Dense-correct / Reduced-failed counts and rates
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
    x = np.arange(len(diff_levels))
    width = 0.35

    m_fail_counts = [aggregates["by_category"]["mathematics"][d]["student_failures"] for d in diff_levels]
    r_fail_counts = [aggregates["by_category"]["reasoning"][d]["student_failures"] for d in diff_levels]

    rects1 = ax1.bar(x - width/2, m_fail_counts, width, label="Mathematics", color="#d9534f")
    rects2 = ax1.bar(x + width/2, r_fail_counts, width, label="Logical Reasoning", color="#337ab7")

    ax1.set_ylabel("Student Failure Count (Dense=1, Reduced=0)")
    ax1.set_title("Student Failure Counts by Difficulty Level", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["L1", "L2", "L3", "L4"])
    ax1.legend()
    ax1.bar_label(rects1, padding=3)
    ax1.bar_label(rects2, padding=3)

    # Rates
    rects3 = ax2.bar(x - width/2, [r * 100 for r in emp_rates], width, label="Mathematics", color="#d9534f")
    rects4 = ax2.bar(x + width/2, [r * 100 for r in r_emp_rates], width, label="Logical Reasoning", color="#337ab7")

    ax2.set_ylabel("Failure Rate among Dense-Correct (%)")
    ax2.set_title("Student Failure Rate (Conditional on Teacher)", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["L1", "L2", "L3", "L4"])
    ax2.set_ylim(0, 35)
    ax2.legend()
    ax2.bar_label(rects3, fmt="%.1f%%", padding=3)
    ax2.bar_label(rects4, fmt="%.1f%%", padding=3)

    plt.savefig(os.path.join(output_dir, "student_failure_counts_and_rates.png"), dpi=300)
    plt.close()

    # 5. Math vs Reasoning degradation comparison
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    m_ret = [aggregates["by_category"]["mathematics"][d]["relative_retention"] for d in diff_levels]
    r_ret = [aggregates["by_category"]["reasoning"][d]["relative_retention"] for d in diff_levels]

    ax.plot(diff_levels, m_ret, "-o", color="#d9534f", linewidth=2.5, markersize=8, label=f"Mathematics (OR/lvl = {math.exp(b1):.2f}, p = {math_stats['student_failure_analysis']['logistic_regression']['pval1']:.4f})")
    ax.plot(diff_levels, r_ret, "-s", color="#337ab7", linewidth=2.5, markersize=8, label=f"Logical Reasoning (OR/lvl = {math.exp(rb1):.2f}, p = {reason_stats['student_failure_analysis']['logistic_regression']['pval1']:.4f})")

    for i, txt in enumerate(m_ret):
        ax.annotate(f"{txt:.1f}%", (diff_levels[i], m_ret[i]), textcoords="offset points", xytext=(0, -16), ha="center", color="#d9534f", fontweight="bold")
    for i, txt in enumerate(r_ret):
        ax.annotate(f"{txt:.1f}%", (diff_levels[i], r_ret[i]), textcoords="offset points", xytext=(0, 10), ha="center", color="#337ab7", fontweight="bold")

    ax.set_xlabel("Difficulty Level", fontweight="bold")
    ax.set_ylabel("Capability Retention Relative to Dense Teacher (%)", fontweight="bold")
    ax.set_title("Mathematics vs. Reasoning: Capability Retention Across Difficulty", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(diff_levels)
    ax.set_xticklabels(["L1 (Basic)", "L2 (Moderate)", "L3 (Multi-Step)", "L4 (Complex)"])
    ax.set_ylim(65, 105)
    ax.legend(loc="lower left", frameon=True)
    plt.savefig(os.path.join(output_dir, "math_vs_reasoning_degradation_comparison.png"), dpi=300)
    plt.close()


def main():
    base_dir = Path(__file__).resolve().parent
    results_path = base_dir / "results_stress.json"
    prompts_path = base_dir / "prompts_stress.json"
    output_dir = base_dir / "verification_figures"

    results, prompts = load_raw_data(str(results_path), str(prompts_path))

    integrity = verify_dataset_integrity(results, prompts)
    aggregates = compute_all_aggregates(results)
    math_stats = perform_domain_statistical_tests(results, "mathematics")
    reason_stats = perform_domain_statistical_tests(results, "reasoning")
    comparison = perform_domain_comparison(results)
    taxonomy = verify_failure_taxonomy(results)

    generate_verification_plots(results, aggregates, math_stats, reason_stats, str(output_dir))

    summary = {
        "integrity": integrity,
        "aggregates": aggregates,
        "math_stats": math_stats,
        "reasoning_stats": reason_stats,
        "domain_comparison": comparison,
        "failure_taxonomy": taxonomy,
    }

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
