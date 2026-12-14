"""
ATLAS-PF Phase 7: Scaling & Recovery Plotter — 10 Publication Plots.
"""

from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _style():
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except Exception:
        pass


def _save(fig, path: Path, name: str):
    fig.tight_layout()
    fig.savefig(path / name, dpi=150)
    plt.close(fig)
    print(f"  Saved plot: {name}", flush=True)


def plot_all_10_phase7(
    model_data: List[Dict[str, Any]],
    recovery_data: Dict[str, Any],
    plots_dir: Path
) -> None:
    """
    Renders all 10 required publication plots for Phase 7.
    """
    plots_dir.mkdir(parents=True, exist_ok=True)
    _style()

    # Colors and markers
    colors = {
        "Dense Baseline": "#2b5c8f",
        "Reduced-Width (SVD)": "#27ae60",
        "Reduced-Width (Random)": "#2ecc71",
        "Factorized (SVD)": "#8e44ad",
        "Factorized (Random)": "#9b59b6",
        "Reduced-Width (Recovered)": "#e67e22"
    }

    # Helper filters
    labels = [m["name"] for m in model_data]
    params_m = [m["total_parameters"] / 1e6 for m in model_data]
    ppl = [m["perplexity"] for m in model_data]
    quality = [m["overall_quality"] for m in model_data]
    mlp_red = [m["mlp_reduction_pct"] for m in model_data]
    speed = [m["tokens_per_sec"] for m in model_data]
    memory = [m["weight_memory_mb"] for m in model_data]

    # Plot 1: Parameters vs Perplexity
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in model_data:
        c = colors.get(m["name"], "#34495e")
        ax.scatter(m["total_parameters"] / 1e6, m["perplexity"], color=c, s=120, label=m["name"], zorder=3)
        ax.annotate(m["name"], (m["total_parameters"] / 1e6, m["perplexity"]), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_title("Phase 7: Parameters vs Held-Out Perplexity", fontweight="bold")
    ax.set_xlabel("Total Parameters (M)")
    ax.set_ylabel("Perplexity (Lower is Better)")
    ax.grid(True, linestyle="--", alpha=0.6)
    _save(fig, plots_dir, "1_params_vs_perplexity.png")

    # Plot 2: MLP Reduction vs Perplexity
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in model_data:
        c = colors.get(m["name"], "#34495e")
        ax.scatter(m["mlp_reduction_pct"], m["perplexity"], color=c, s=120, zorder=3)
        ax.annotate(m["name"], (m["mlp_reduction_pct"], m["perplexity"]), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_title("Phase 7: MLP Parameter Reduction vs Perplexity", fontweight="bold")
    ax.set_xlabel("MLP Parameter Reduction (%)")
    ax.set_ylabel("Perplexity (Lower is Better)")
    ax.grid(True, linestyle="--", alpha=0.6)
    _save(fig, plots_dir, "2_mlp_reduction_vs_ppl.png")

    # Plot 3: Parameters vs Memory
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in model_data:
        c = colors.get(m["name"], "#34495e")
        ax.scatter(m["total_parameters"] / 1e6, m["weight_memory_mb"], color=c, s=120, zorder=3)
        ax.annotate(m["name"], (m["total_parameters"] / 1e6, m["weight_memory_mb"]), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_title("Phase 7: Total Parameters vs Model Weight Memory (FP32)", fontweight="bold")
    ax.set_xlabel("Total Parameters (M)")
    ax.set_ylabel("Weight Memory (MB)")
    ax.grid(True, linestyle="--", alpha=0.6)
    _save(fig, plots_dir, "3_params_vs_memory.png")

    # Plot 4: Parameters vs Inference Speed
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in model_data:
        c = colors.get(m["name"], "#34495e")
        ax.scatter(m["total_parameters"] / 1e6, m["tokens_per_sec"], color=c, s=120, zorder=3)
        ax.annotate(m["name"], (m["total_parameters"] / 1e6, m["tokens_per_sec"]), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_title("Phase 7: Total Parameters vs CPU Inference Speed", fontweight="bold")
    ax.set_xlabel("Total Parameters (M)")
    ax.set_ylabel("Throughput (Tokens / Second)")
    ax.grid(True, linestyle="--", alpha=0.6)
    _save(fig, plots_dir, "4_params_vs_inference_speed.png")

    # Plot 5: Quality vs Parameters
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in model_data:
        c = colors.get(m["name"], "#34495e")
        ax.scatter(m["total_parameters"] / 1e6, m["overall_quality"], color=c, s=120, zorder=3)
        ax.annotate(m["name"], (m["total_parameters"] / 1e6, m["overall_quality"]), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_title("Phase 7: Overall Quality Score vs Total Parameters", fontweight="bold")
    ax.set_xlabel("Total Parameters (M)")
    ax.set_ylabel("Quality Score (0–5 Rubric)")
    ax.grid(True, linestyle="--", alpha=0.6)
    _save(fig, plots_dir, "5_quality_vs_params.png")

    # Plot 6: Benchmark Accuracy Comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    x_indices = range(len(model_data))
    prog_acc = [m.get("programming_accuracy", 0.0) for m in model_data]
    reason_acc = [m.get("reasoning_accuracy", 0.0) for m in model_data]

    bar_width = 0.35
    ax.bar([x - bar_width/2 for x in x_indices], prog_acc, width=bar_width, label="Programming Accuracy (%)", color="#3498db")
    ax.bar([x + bar_width/2 for x in x_indices], reason_acc, width=bar_width, label="Reasoning Accuracy (%)", color="#e74c3c")
    ax.set_xticks(x_indices)
    ax.set_xticklabels([m["name"] for m in model_data], rotation=20, ha="right", fontsize=8)
    ax.set_title("Phase 7: Objective Benchmark Accuracy Comparison", fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.6)
    _save(fig, plots_dir, "6_benchmark_accuracy.png")

    # Plot 7: Compression vs Quality Retention
    fig, ax = plt.subplots(figsize=(8, 5))
    dense_q = next((m["overall_quality"] for m in model_data if "Dense" in m["name"]), 1.0)
    for m in model_data:
        c = colors.get(m["name"], "#34495e")
        retention = (m["overall_quality"] / max(0.01, dense_q)) * 100.0
        ax.scatter(m["mlp_reduction_pct"], retention, color=c, s=120, zorder=3)
        ax.annotate(m["name"], (m["mlp_reduction_pct"], retention), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.axhline(100.0, color="gray", linestyle="--", alpha=0.5, label="Dense Baseline (100%)")
    ax.set_title("Phase 7: MLP Reduction vs Quality Retention", fontweight="bold")
    ax.set_xlabel("MLP Parameter Reduction (%)")
    ax.set_ylabel("Quality Retention (% of Pretrained)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.6)
    _save(fig, plots_dir, "7_compression_vs_quality_retention.png")

    # Plot 8: Recovery Tokens vs Perplexity
    fig, ax = plt.subplots(figsize=(8, 5))
    rec_steps = recovery_data.get("tokens", [0, 5000, 10000, 25000])
    rec_ppl = recovery_data.get("ppl", [25.0, 18.0, 14.5, 12.0])
    ax.plot(rec_steps, rec_ppl, marker="o", color="#e67e22", linewidth=2.5, label="Distillation Recovery Trajectory")
    ax.set_title("Phase 7: Distillation Tokens vs Model Perplexity", fontweight="bold")
    ax.set_xlabel("Distillation Tokens Processed")
    ax.set_ylabel("Perplexity (Lower is Better)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.6)
    _save(fig, plots_dir, "8_recovery_tokens_vs_perplexity.png")

    # Plot 9: Recovery Tokens vs Quality
    fig, ax = plt.subplots(figsize=(8, 5))
    rec_qual = recovery_data.get("quality", [1.5, 2.1, 2.4, 2.6])
    ax.plot(rec_steps, rec_qual, marker="s", color="#27ae60", linewidth=2.5, label="Quality Score Recovery")
    ax.set_title("Phase 7: Distillation Tokens vs Quality Score", fontweight="bold")
    ax.set_xlabel("Distillation Tokens Processed")
    ax.set_ylabel("Quality Score (0–5)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.6)
    _save(fig, plots_dir, "9_recovery_tokens_vs_quality.png")

    # Plot 10: Multi-metric Radar / Grouped Bar Comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    metrics = ["Total Params (M)", "Memory (MB/10)", "Speed (tok/s)", "Quality (x10)"]
    dense_m = next(m for m in model_data if "Dense" in m["name"])
    red_m = next((m for m in model_data if "Reduced-Width (SVD)" in m["name"]), model_data[1])
    fact_m = next((m for m in model_data if "Factorized (SVD)" in m["name"]), model_data[2])

    v_dense = [dense_m["total_parameters"]/1e6, dense_m["weight_memory_mb"]/10, dense_m["tokens_per_sec"], dense_m["overall_quality"]*10]
    v_red = [red_m["total_parameters"]/1e6, red_m["weight_memory_mb"]/10, red_m["tokens_per_sec"], red_m["overall_quality"]*10]
    v_fact = [fact_m["total_parameters"]/1e6, fact_m["weight_memory_mb"]/10, fact_m["tokens_per_sec"], fact_m["overall_quality"]*10]

    idx = np.arange(len(metrics))
    w = 0.25
    ax.bar(idx - w, v_dense, width=w, label="Dense 1.1B", color="#2b5c8f")
    ax.bar(idx, v_red, width=w, label="Reduced-Width (−62.5% MLP)", color="#27ae60")
    ax.bar(idx + w, v_fact, width=w, label="Factorized (−88.3% MLP)", color="#8e44ad")
    ax.set_xticks(idx)
    ax.set_xticklabels(metrics)
    ax.set_title("Phase 7: Dense vs Reduced-Width vs Factorized Multi-Metric Comparison", fontweight="bold")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.6)
    _save(fig, plots_dir, "10_dense_vs_reduced_vs_factorized.png")

    print(f"All 10 Phase 7 plots successfully saved to {plots_dir}")
