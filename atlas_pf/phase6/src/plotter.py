"""
ATLAS-PF Phase 6: Scaling Curve Plotter — 10 Publication Plots.
"""

import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

_COLORS = {
    "dense_swiglu":    "#2b5c8f",
    "lowrank_gated":   "#27ae60",
    "factorized_gated":"#8e44ad",
}
_LABELS = {
    "dense_swiglu":    "Dense SwiGLU",
    "lowrank_gated":   "Reduced-Width",
    "factorized_gated":"Factorized",
}
_MARKERS = {"dense_swiglu": "o", "lowrank_gated": "s", "factorized_gated": "^"}
SCALE_ORDER = ["Small", "Medium", "Large", "XL"]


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


def plot_all_10(
    rows: List[Dict[str, Any]],
    step_histories: Dict[str, List[Dict[str, Any]]],
    plots_dir: Path,
) -> None:
    """
    Generate all 10 Phase 6 scaling plots.

    rows: list of result dicts, each with scale, mlp_type, total_parameters,
          total_mlp_params, best_val_loss, quality_score, tokens_per_sec,
          memory_mb, reasoning_score, programming_score, mlp_reduction_pct,
          quality_retention.
    step_histories: {run_key: [step_dicts]} for training curves.
    """
    plots_dir.mkdir(parents=True, exist_ok=True)
    _style()

    # Helper: group by mlp_type
    def by_type(rows, key):
        out = {}
        for r in rows:
            out.setdefault(r["mlp_type"], []).append(r[key])
        return out

    def scale_x(rows):
        return [SCALE_ORDER.index(r["scale"]) for r in rows]

    mlp_types = ["dense_swiglu", "lowrank_gated", "factorized_gated"]

    # ---- 1: Total Parameters vs Scale ----
    fig, ax = plt.subplots(figsize=(8, 5))
    for mt in mlp_types:
        sub = [r for r in rows if r["mlp_type"] == mt]
        if not sub:
            continue
        xs = [SCALE_ORDER.index(r["scale"]) for r in sub]
        ys = [r["total_parameters"] / 1e6 for r in sub]
        ax.plot(xs, ys, marker=_MARKERS[mt], color=_COLORS[mt], label=_LABELS[mt], linewidth=2)
    ax.set_xticks(range(len(SCALE_ORDER)))
    ax.set_xticklabels(SCALE_ORDER)
    ax.set_title("Phase 6: Total Parameters vs Scale", fontweight="bold")
    ax.set_ylabel("Total Parameters (M)")
    ax.legend()
    _save(fig, plots_dir, "1_total_params_vs_scale.png")

    # ---- 2: MLP Parameters vs Scale ----
    fig, ax = plt.subplots(figsize=(8, 5))
    for mt in mlp_types:
        sub = [r for r in rows if r["mlp_type"] == mt]
        if not sub:
            continue
        xs = [SCALE_ORDER.index(r["scale"]) for r in sub]
        ys = [r["total_mlp_params"] / 1e6 for r in sub]
        ax.plot(xs, ys, marker=_MARKERS[mt], color=_COLORS[mt], label=_LABELS[mt], linewidth=2)
    ax.set_xticks(range(len(SCALE_ORDER)))
    ax.set_xticklabels(SCALE_ORDER)
    ax.set_title("Phase 6: MLP Parameters vs Scale", fontweight="bold")
    ax.set_ylabel("MLP Parameters (M)")
    ax.legend()
    _save(fig, plots_dir, "2_mlp_params_vs_scale.png")

    # ---- 3: Val Loss vs Total Parameters ----
    fig, ax = plt.subplots(figsize=(8, 5))
    for mt in mlp_types:
        sub = [r for r in rows if r["mlp_type"] == mt]
        if not sub:
            continue
        xs = [r["total_parameters"] / 1e6 for r in sub]
        ys = [r["best_val_loss"] for r in sub]
        ax.plot(xs, ys, marker=_MARKERS[mt], color=_COLORS[mt], label=_LABELS[mt], linewidth=2)
    ax.set_title("Phase 6: Validation Loss vs Total Parameters", fontweight="bold")
    ax.set_xlabel("Total Parameters (M)")
    ax.set_ylabel("Best Validation Loss")
    ax.legend()
    _save(fig, plots_dir, "3_val_loss_vs_total_params.png")

    # ---- 4: Val Loss vs Training Tokens ----
    fig, ax = plt.subplots(figsize=(8, 5))
    for mt in mlp_types:
        sub = [r for r in rows if r["mlp_type"] == mt]
        if not sub:
            continue
        xs = [r.get("total_tokens_trained", 0) / 1e6 for r in sub]
        ys = [r["best_val_loss"] for r in sub]
        ax.scatter(xs, ys, marker=_MARKERS[mt], color=_COLORS[mt], label=_LABELS[mt], s=80)
    ax.set_title("Phase 6: Validation Loss vs Training Tokens", fontweight="bold")
    ax.set_xlabel("Training Tokens (M)")
    ax.set_ylabel("Best Validation Loss")
    ax.legend()
    _save(fig, plots_dir, "4_val_loss_vs_training_tokens.png")

    # ---- 5: Quality vs Total Parameters ----
    fig, ax = plt.subplots(figsize=(8, 5))
    for mt in mlp_types:
        sub = [r for r in rows if r["mlp_type"] == mt]
        if not sub:
            continue
        xs = [r["total_parameters"] / 1e6 for r in sub]
        ys = [r["quality_score"] for r in sub]
        ax.plot(xs, ys, marker=_MARKERS[mt], color=_COLORS[mt], label=_LABELS[mt], linewidth=2)
    ax.set_title("Phase 6: Response Quality vs Total Parameters", fontweight="bold")
    ax.set_xlabel("Total Parameters (M)")
    ax.set_ylabel("Quality Score (0–5)")
    ax.legend()
    _save(fig, plots_dir, "5_quality_vs_total_params.png")

    # ---- 6: Quality Retention vs MLP Reduction ----
    fig, ax = plt.subplots(figsize=(8, 5))
    for mt in ["lowrank_gated", "factorized_gated"]:
        sub = [r for r in rows if r["mlp_type"] == mt]
        if not sub:
            continue
        xs = [r["mlp_reduction_pct"] for r in sub]
        ys = [r["quality_retention"] for r in sub]
        for r in sub:
            ax.scatter(r["mlp_reduction_pct"], r["quality_retention"],
                       marker=_MARKERS[mt], color=_COLORS[mt], s=90, zorder=3)
            ax.annotate(r["scale"], (r["mlp_reduction_pct"], r["quality_retention"]),
                        textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.axhline(100.0, color="gray", linestyle="--", alpha=0.5, label="Dense baseline (100%)")
    ax.set_title("Phase 6: Quality Retention vs MLP Reduction", fontweight="bold")
    ax.set_xlabel("MLP Parameter Reduction (%)")
    ax.set_ylabel("Quality Retention (% of Dense)")
    ax.legend()
    _save(fig, plots_dir, "6_quality_retention_vs_mlp_reduction.png")

    # ---- 7: Inference Speed vs Total Parameters ----
    fig, ax = plt.subplots(figsize=(8, 5))
    for mt in mlp_types:
        sub = [r for r in rows if r["mlp_type"] == mt]
        if not sub:
            continue
        xs = [r["total_parameters"] / 1e6 for r in sub]
        ys = [r["tokens_per_sec"] for r in sub]
        ax.plot(xs, ys, marker=_MARKERS[mt], color=_COLORS[mt], label=_LABELS[mt], linewidth=2)
    ax.set_title("Phase 6: CPU Inference Speed vs Total Parameters", fontweight="bold")
    ax.set_xlabel("Total Parameters (M)")
    ax.set_ylabel("Inference Speed (tok/s)")
    ax.legend()
    _save(fig, plots_dir, "7_inference_speed_vs_params.png")

    # ---- 8: Memory vs Total Parameters ----
    fig, ax = plt.subplots(figsize=(8, 5))
    for mt in mlp_types:
        sub = [r for r in rows if r["mlp_type"] == mt]
        if not sub:
            continue
        xs = [r["total_parameters"] / 1e6 for r in sub]
        ys = [r["memory_mb"] for r in sub]
        ax.plot(xs, ys, marker=_MARKERS[mt], color=_COLORS[mt], label=_LABELS[mt], linewidth=2)
    ax.set_title("Phase 6: Model Memory (FP32) vs Total Parameters", fontweight="bold")
    ax.set_xlabel("Total Parameters (M)")
    ax.set_ylabel("Memory (MB, FP32)")
    ax.legend()
    _save(fig, plots_dir, "8_memory_vs_params.png")

    # ---- 9: Reasoning Accuracy vs Scale ----
    fig, ax = plt.subplots(figsize=(8, 5))
    for mt in mlp_types:
        sub = [r for r in rows if r["mlp_type"] == mt]
        if not sub:
            continue
        xs = [SCALE_ORDER.index(r["scale"]) for r in sub]
        ys = [r["reasoning_score"] for r in sub]
        ax.plot(xs, ys, marker=_MARKERS[mt], color=_COLORS[mt], label=_LABELS[mt], linewidth=2)
    ax.set_xticks(range(len(SCALE_ORDER)))
    ax.set_xticklabels(SCALE_ORDER)
    ax.set_title("Phase 6: Reasoning Accuracy vs Scale", fontweight="bold")
    ax.set_ylabel("Reasoning Score (0–5)")
    ax.legend()
    _save(fig, plots_dir, "9_reasoning_vs_scale.png")

    # ---- 10: Programming Accuracy vs Scale ----
    fig, ax = plt.subplots(figsize=(8, 5))
    for mt in mlp_types:
        sub = [r for r in rows if r["mlp_type"] == mt]
        if not sub:
            continue
        xs = [SCALE_ORDER.index(r["scale"]) for r in sub]
        ys = [r["programming_score"] for r in sub]
        ax.plot(xs, ys, marker=_MARKERS[mt], color=_COLORS[mt], label=_LABELS[mt], linewidth=2)
    ax.set_xticks(range(len(SCALE_ORDER)))
    ax.set_xticklabels(SCALE_ORDER)
    ax.set_title("Phase 6: Programming Accuracy vs Scale", fontweight="bold")
    ax.set_ylabel("Programming Score (0–5)")
    ax.legend()
    _save(fig, plots_dir, "10_programming_vs_scale.png")

    print(f"  All 10 plots saved to {plots_dir}", flush=True)
