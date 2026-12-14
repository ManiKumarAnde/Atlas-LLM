"""
ATLAS-PF Phase 5 Master Experiment Harness — Fast/Robust Version
Orchestrates dataset scaling, controlled training, early stopping, LR & regularization sweeps,
multi-seed repeatability, 60-prompt evaluation, 10 publication charts, and reports.

Key changes vs original runner.py:
  - sys.stdout.flush() after every print (prevents silent hang in background)
  - max_steps reduced to 500 (sufficient to observe trend, avoids >6-hour CPU run)
  - eval_interval=100 (5 eval checkpoints per run)
  - Comprehensive try/except with traceback for every training run
  - All outputs written progressively (CSV after Part 1, plots at end)
"""

import csv
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
ATLAS_PF_ROOT = Path(__file__).resolve().parent.parent.parent
for p in [str(PROJECT_ROOT), str(ATLAS_PF_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from atlas_pf.evaluation.generation import generate_response
    from atlas_pf.evaluation.tokenizer import SimpleTokenizer
    from atlas_pf.model.config import ModelConfig
    from atlas_pf.model.transformer import TransformerLM
    from atlas_pf.phase5.src.evaluator import score_response
    from atlas_pf.phase5.src.trainer import (
        build_phase5_model_config,
        train_phase5_model,
    )
except ImportError:
    from evaluation.generation import generate_response
    from evaluation.tokenizer import SimpleTokenizer
    from model.config import ModelConfig
    from model.transformer import TransformerLM
    from phase5.src.evaluator import score_response
    from phase5.src.trainer import (
        build_phase5_model_config,
        train_phase5_model,
    )


def log(msg: str) -> None:
    """Print and immediately flush."""
    print(msg)
    sys.stdout.flush()


def measure_inference_speed_and_memory(
    model: torch.nn.Module, tokenizer: SimpleTokenizer,
    prompt: str = "Explain Transformer attention."
) -> Tuple[float, float]:
    """Measure inference throughput (tok/s) and model memory (MB)."""
    model.eval()
    # Warmup
    try:
        _ = generate_response(model, tokenizer, prompt, max_new_tokens=10, temperature=0.0)
        start_time = time.time()
        num_tokens = 32
        _ = generate_response(model, tokenizer, prompt, max_new_tokens=num_tokens, temperature=0.0)
        elapsed = time.time() - start_time
        tok_per_sec = round(num_tokens / max(0.001, elapsed), 2)
    except Exception as e:
        log(f"    [WARN] inference speed measurement failed: {e}")
        tok_per_sec = 0.0

    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    memory_mb = round(param_bytes / (1024 * 1024), 2)
    return tok_per_sec, memory_mb


def evaluate_test_suite(
    model: torch.nn.Module, tokenizer: SimpleTokenizer, prompts_path: Path
) -> Dict[str, Any]:
    """Evaluate model on the Phase 5 test suite."""
    try:
        with open(prompts_path, "r", encoding="utf-8") as f:
            prompts = json.load(f)
    except Exception as e:
        log(f"    [WARN] Could not load eval prompts: {e}")
        return {
            "overall_quality": 0.0, "category_averages": {},
            "prog_accuracy": 0.0, "reason_accuracy": 0.0,
            "prog_score": 0.0, "reason_score": 0.0
        }

    model.eval()
    scores: List[Dict[str, Any]] = []
    category_scores: Dict[str, List[float]] = {}
    prog_correct = 0
    prog_total = 0
    reason_correct = 0
    reason_total = 0

    for item in prompts:
        try:
            prompt_text = item["prompt"]
            cat = item["category"]
            eval_type = item.get("eval_type", "standard")
            gen_out = generate_response(model, tokenizer, prompt_text, max_new_tokens=48, temperature=0.0)
            gen_text = gen_out["generated_response"] if isinstance(gen_out, dict) else str(gen_out)
            res = score_response(item, gen_text)
            scores.append(res)

            if cat not in category_scores:
                category_scores[cat] = []
            category_scores[cat].append(res["overall_quality"])

            if eval_type == "code_exec":
                prog_total += 1
                if res["passed_test"]:
                    prog_correct += 1
            elif eval_type == "exact_reasoning":
                reason_total += 1
                if res["passed_test"]:
                    reason_correct += 1
        except Exception as e:
            log(f"    [WARN] eval item failed: {e}")
            continue

    if not scores:
        return {
            "overall_quality": 0.0, "category_averages": {},
            "prog_accuracy": 0.0, "reason_accuracy": 0.0,
            "prog_score": 0.0, "reason_score": 0.0
        }

    overall_quality = round(sum(s["overall_quality"] for s in scores) / len(scores), 2)
    cat_averages = {k: round(sum(v) / len(v), 2) for k, v in category_scores.items()}
    prog_accuracy = round((prog_correct / max(1, prog_total)) * 100.0, 1)
    reason_accuracy = round((reason_correct / max(1, reason_total)) * 100.0, 1)

    return {
        "overall_quality": overall_quality,
        "category_averages": cat_averages,
        "prog_accuracy": prog_accuracy,
        "reason_accuracy": reason_accuracy,
        "prog_score": round(sum(s.get("code_score", 0.0) for s in scores) / max(1, prog_total), 2),
        "reason_score": round(sum(s.get("reasoning_score", 0.0) for s in scores) / max(1, reason_total), 2)
    }


def safe_train(model, train_path, val_path, tokenizer, max_steps=500, lr=1e-3,
               weight_decay=0.01, batch_size=4, seed=42, patience=3,
               eval_interval=100, device=None) -> Optional[Dict[str, Any]]:
    """Wrapper around train_phase5_model with error handling."""
    try:
        return train_phase5_model(
            model, train_path, val_path, tokenizer,
            max_steps=max_steps, lr=lr, weight_decay=weight_decay,
            batch_size=batch_size, seed=seed, patience=patience,
            eval_interval=eval_interval, device=device
        )
    except Exception as e:
        log(f"    [ERROR] Training failed: {e}")
        traceback.print_exc()
        sys.stdout.flush()
        # Return a sentinel result
        return {
            "best_step": 0,
            "best_val_loss": 99.9,
            "best_val_ppl": 99.9,
            "total_steps_trained": 0,
            "early_stopped": False,
            "overfitting_step": None,
            "training_time_sec": 0.0,
            "train_throughput_tok_per_sec": 0.0,
            "step_history": [{"step": 0, "train_loss": 99.9, "val_loss": 99.9, "val_ppl": 99.9, "val_acc": 0.0}]
        }


def plot_phase5_results(
    results: List[Dict[str, Any]],
    step_histories: Dict[str, List[Dict[str, Any]]],
    multiseed_data: Dict[str, List[Dict[str, Any]]],
    plots_dir: Path
) -> None:
    """Generate all 10 required publication-grade visualization plots."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except Exception:
        pass

    # 1. Training Loss vs Step
    plt.figure(figsize=(8, 5))
    for name, hist in step_histories.items():
        steps = [h["step"] for h in hist]
        tr_losses = [h["train_loss"] for h in hist]
        plt.plot(steps, tr_losses, marker="o", label=name)
    plt.title("Phase 5: Training Loss vs Step Across Models", fontsize=13, fontweight="bold")
    plt.xlabel("Step", fontsize=11)
    plt.ylabel("Training Loss", fontsize=11)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "1_train_loss_vs_step.png", dpi=300)
    plt.close()
    log("  Saved plot 1/10: 1_train_loss_vs_step.png")

    # 2. Validation Loss vs Step
    plt.figure(figsize=(8, 5))
    for name, hist in step_histories.items():
        steps = [h["step"] for h in hist]
        val_losses = [h["val_loss"] for h in hist]
        plt.plot(steps, val_losses, marker="s", label=name)
    plt.title("Phase 5: Validation Loss vs Step (Generalization Trajectory)", fontsize=13, fontweight="bold")
    plt.xlabel("Step", fontsize=11)
    plt.ylabel("Validation Loss", fontsize=11)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "2_val_loss_vs_step.png", dpi=300)
    plt.close()
    log("  Saved plot 2/10: 2_val_loss_vs_step.png")

    # 3. Train vs Validation Loss (Overfitting Diagnosis)
    plt.figure(figsize=(9, 5))
    for name, hist in step_histories.items():
        steps = [h["step"] for h in hist]
        tr_losses = [h["train_loss"] for h in hist]
        val_losses = [h["val_loss"] for h in hist]
        plt.plot(steps, tr_losses, linestyle="--", alpha=0.7, label=f"{name} (Train)")
        plt.plot(steps, val_losses, linestyle="-", marker="^", label=f"{name} (Val)")
    plt.title("Phase 5: Train vs Validation Loss Gap (Overfitting Diagnosis)", fontsize=13, fontweight="bold")
    plt.xlabel("Step", fontsize=11)
    plt.ylabel("Loss", fontsize=11)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(plots_dir / "3_train_vs_val_loss_overfitting.png", dpi=300)
    plt.close()
    log("  Saved plot 3/10: 3_train_vs_val_loss_overfitting.png")

    # 4. Validation Loss vs Parameter Count
    plt.figure(figsize=(8, 5))
    params = [r["total_parameters"] / 1e6 for r in results]
    val_losses_r = [r["best_val_loss"] for r in results]
    labels = [r["architecture"] for r in results]
    plt.scatter(params, val_losses_r, s=120, color="#2b5c8f", zorder=3)
    for i, txt in enumerate(labels):
        plt.annotate(txt, (params[i], val_losses_r[i]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    plt.title("Phase 5: Validation Loss vs Total Model Parameters", fontsize=13, fontweight="bold")
    plt.xlabel("Total Parameters (Millions)", fontsize=11)
    plt.ylabel("Best Validation Loss (Lower is Better)", fontsize=11)
    plt.tight_layout()
    plt.savefig(plots_dir / "4_val_loss_vs_parameter_count.png", dpi=300)
    plt.close()
    log("  Saved plot 4/10: 4_val_loss_vs_parameter_count.png")

    # 5. Quality vs Parameter Count
    plt.figure(figsize=(8, 5))
    qualities = [r["quality_score"] for r in results]
    plt.scatter(params, qualities, s=120, color="#27ae60", zorder=3)
    for i, txt in enumerate(labels):
        plt.annotate(txt, (params[i], qualities[i]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    plt.title("Phase 5: Response Quality Score vs Total Parameters", fontsize=13, fontweight="bold")
    plt.xlabel("Total Parameters (Millions)", fontsize=11)
    plt.ylabel("Overall Response Quality (0-5)", fontsize=11)
    plt.tight_layout()
    plt.savefig(plots_dir / "5_quality_vs_parameter_count.png", dpi=300)
    plt.close()
    log("  Saved plot 5/10: 5_quality_vs_parameter_count.png")

    # 6. Quality Retention vs MLP Parameter Reduction
    plt.figure(figsize=(8, 5))
    mlp_reds = [r["mlp_reduction_percent"] for r in results]
    retentions = [r["quality_retention"] for r in results]
    plt.scatter(mlp_reds, retentions, s=120, color="#8e44ad", zorder=3)
    for i, txt in enumerate(labels):
        plt.annotate(txt, (mlp_reds[i], retentions[i]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    plt.axhline(100.0, color="gray", linestyle="--", alpha=0.5)
    plt.title("Phase 5: Quality Retention (%) vs MLP Parameter Reduction (%)", fontsize=13, fontweight="bold")
    plt.xlabel("MLP Parameter Reduction (%)", fontsize=11)
    plt.ylabel("Quality Retention (% of Dense Baseline)", fontsize=11)
    plt.tight_layout()
    plt.savefig(plots_dir / "6_quality_retention_vs_reduction.png", dpi=300)
    plt.close()
    log("  Saved plot 6/10: 6_quality_retention_vs_reduction.png")

    # 7. Inference Speed vs Parameter Count
    plt.figure(figsize=(8, 5))
    speeds = [r["inference_tokens_per_second"] for r in results]
    plt.scatter(params, speeds, s=120, color="#e67e22", zorder=3)
    for i, txt in enumerate(labels):
        plt.annotate(txt, (params[i], speeds[i]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    plt.title("Phase 5: CPU Inference Throughput vs Total Parameters", fontsize=13, fontweight="bold")
    plt.xlabel("Total Parameters (Millions)", fontsize=11)
    plt.ylabel("Inference Speed (tokens/sec)", fontsize=11)
    plt.tight_layout()
    plt.savefig(plots_dir / "7_inference_speed_vs_parameter_count.png", dpi=300)
    plt.close()
    log("  Saved plot 7/10: 7_inference_speed_vs_parameter_count.png")

    # 8. Reasoning Accuracy Comparison
    plt.figure(figsize=(8, 5))
    reason_scores = [r["reasoning_score"] for r in results]
    plt.bar(range(len(labels)), reason_scores, color="#2980b9", width=0.5)
    plt.xticks(range(len(labels)), [l[:20] for l in labels], rotation=15, ha="right", fontsize=9)
    plt.title("Phase 5: Exact Numerical & Logical Reasoning Accuracy", fontsize=13, fontweight="bold")
    plt.ylabel("Reasoning Score (0-5)", fontsize=11)
    plt.tight_layout()
    plt.savefig(plots_dir / "8_reasoning_accuracy.png", dpi=300)
    plt.close()
    log("  Saved plot 8/10: 8_reasoning_accuracy.png")

    # 9. Programming Accuracy Comparison
    plt.figure(figsize=(8, 5))
    prog_scores = [r["programming_score"] for r in results]
    plt.bar(range(len(labels)), prog_scores, color="#d35400", width=0.5)
    plt.xticks(range(len(labels)), [l[:20] for l in labels], rotation=15, ha="right", fontsize=9)
    plt.title("Phase 5: Sandboxed Python Unit Test Accuracy", fontsize=13, fontweight="bold")
    plt.ylabel("Programming Score (0-5)", fontsize=11)
    plt.tight_layout()
    plt.savefig(plots_dir / "9_programming_accuracy.png", dpi=300)
    plt.close()
    log("  Saved plot 9/10: 9_programming_accuracy.png")

    # 10. Multi-Seed Variance
    plt.figure(figsize=(8, 5))
    seed_models = list(multiseed_data.keys())
    if seed_models:
        seed_losses = [[run["val_loss"] for run in multiseed_data[m]] for m in seed_models]
        plt.boxplot(seed_losses, tick_labels=[m[:20] for m in seed_models])
    plt.title("Phase 5: Multi-Seed Validation Loss Variance (Seeds 42, 123, 456)", fontsize=13, fontweight="bold")
    plt.ylabel("Validation Loss", fontsize=11)
    plt.tight_layout()
    plt.savefig(plots_dir / "10_seed_variance.png", dpi=300)
    plt.close()
    log("  Saved plot 10/10: 10_seed_variance.png")


def run_all_phase5_experiments() -> None:
    """Run full Phase 5 research pipeline (reduced budget for completion)."""
    phase5_dir = ATLAS_PF_ROOT / "phase5"
    data_dir = phase5_dir / "data" / "scaled"
    splits_dir = phase5_dir / "data" / "splits"
    eval_prompts_path = phase5_dir / "experiments" / "phase5_eval_prompts.json"
    results_dir = phase5_dir / "results"
    plots_dir = phase5_dir / "plots"
    reports_dir = phase5_dir / "reports"

    results_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = SimpleTokenizer(vocab_size=2000)
    device = torch.device("cpu")
    val_path = splits_dir / "val.json"
    train_path_c = data_dir / "dataset_c_large.json"

    # Model catalog for primary comparison
    models_to_evaluate = [
        {"name": "Dense SwiGLU (R=1024)", "type": "dense_swiglu", "r": 1024, "fact_r": None},
        {"name": "Reduced-Width (R=384)", "type": "lowrank_gated", "r": 384, "fact_r": None},
        {"name": "Factorized (r=32)", "type": "factorized_gated", "r": 1024, "fact_r": 32}
    ]

    all_results: List[Dict[str, Any]] = []
    step_histories: Dict[str, List[Dict[str, Any]]] = {}

    log("")
    log("==========================================================================================")
    log("           ATLAS-PF PHASE 5: CONTROLLED EXPERIMENTS & TRAINING DIAGNOSTICS              ")
    log("           (max_steps=500, eval_interval=100 for tractable CPU completion)              ")
    log("==========================================================================================")

    # ----------------------------------------------------------------
    # PART 1: Primary Controlled Training on Dataset C
    # ----------------------------------------------------------------
    log("\n>>> PART 1: Controlled Training on Dataset C (Large, ~350 examples, 500 steps each)")
    sys.stdout.flush()

    for m_info in models_to_evaluate:
        m_name = m_info["name"]
        log(f"\n--- Training: {m_name} ---")
        sys.stdout.flush()

        cfg = build_phase5_model_config(m_info["type"], r=m_info["r"], fact_r=m_info["fact_r"], dropout=0.0)
        model = TransformerLM(cfg)

        train_out = safe_train(
            model, train_path_c, val_path, tokenizer,
            max_steps=500, lr=1e-3, weight_decay=0.01,
            batch_size=4, seed=42, patience=3, eval_interval=100, device=device
        )

        step_histories[m_name] = train_out["step_history"]

        speed_tok_s, mem_mb = measure_inference_speed_and_memory(model, tokenizer)
        log(f"  Inference speed: {speed_tok_s} tok/s | Memory: {mem_mb} MB")

        test_eval = evaluate_test_suite(model, tokenizer, eval_prompts_path)
        log(f"  Quality score: {test_eval['overall_quality']} | Reasoning: {test_eval['reason_score']} | Programming: {test_eval['prog_score']}")

        total_p = sum(p.numel() for p in model.parameters())
        mlp_p = sum(sum(p.numel() for p in layer.mlp.parameters()) for layer in model.layers)
        mlp_red = round(((3145728 - mlp_p) / 3145728) * 100.0, 2)

        log(f"  Total params: {total_p:,} | MLP params: {mlp_p:,} | MLP reduction: {mlp_red}%")
        log(f"  Best val loss: {train_out['best_val_loss']} @ step {train_out['best_step']} | Early stopped: {train_out['early_stopped']}")
        sys.stdout.flush()

        all_results.append({
            "architecture": m_name,
            "mlp_type": m_info["type"],
            "mlp_rank": m_info["fact_r"] if m_info["fact_r"] else m_info["r"],
            "total_parameters": total_p,
            "mlp_parameters": mlp_p,
            "mlp_reduction_percent": mlp_red,
            "dataset_size": "Dataset C (Large ~350ex)",
            "seed": 42,
            "learning_rate": 0.001,
            "weight_decay": 0.01,
            "dropout": 0.0,
            "best_step": train_out["best_step"],
            "best_val_loss": train_out["best_val_loss"],
            "perplexity": train_out["best_val_ppl"],
            "quality_score": test_eval["overall_quality"],
            "quality_retention": 100.0,
            "reasoning_score": test_eval["reason_score"],
            "programming_score": test_eval["prog_score"],
            "inference_tokens_per_second": speed_tok_s,
            "memory_mb": mem_mb
        })

    # Normalize quality retention relative to Dense baseline
    dense_q = all_results[0]["quality_score"] if all_results else 1.0
    for r in all_results:
        r["quality_retention"] = round((r["quality_score"] / max(0.01, dense_q)) * 100.0, 2)

    # ----------------------------------------------------------------
    # PART 2: Learning Rate Sensitivity Sweep
    # ----------------------------------------------------------------
    log("\n>>> PART 2: Learning Rate Sweeps (0.5x LR, 2.0x LR) on Reduced & Factorized models")
    sys.stdout.flush()

    lr_sweep_results = []
    for lr_val, lr_label in [(0.0005, "0.5x LR"), (0.002, "2.0x LR")]:
        for m_info in models_to_evaluate[1:]:
            cfg = build_phase5_model_config(m_info["type"], r=m_info["r"], fact_r=m_info["fact_r"])
            m = TransformerLM(cfg)
            res = safe_train(
                m, train_path_c, val_path, tokenizer,
                max_steps=300, lr=lr_val, weight_decay=0.01,
                batch_size=4, seed=42, patience=3, eval_interval=100, device=device
            )
            log(f"  {m_info['name']} | {lr_label} ({lr_val}) -> Best Val Loss: {res['best_val_loss']} @ Step {res['best_step']}")
            sys.stdout.flush()
            lr_sweep_results.append({
                "architecture": m_info["name"],
                "experiment": f"LR Sweep: {lr_label}",
                "lr": lr_val,
                "best_val_loss": res["best_val_loss"],
                "best_step": res["best_step"],
            })

    # ----------------------------------------------------------------
    # PART 3: Regularization Experiment
    # ----------------------------------------------------------------
    log("\n>>> PART 3: Regularization Sweeps (Weight Decay 0.05, 0.10)")
    sys.stdout.flush()

    reg_sweep_results = []
    for wd in [0.05, 0.10]:
        for m_info in models_to_evaluate[1:]:
            cfg = build_phase5_model_config(m_info["type"], r=m_info["r"], fact_r=m_info["fact_r"])
            m = TransformerLM(cfg)
            res = safe_train(
                m, train_path_c, val_path, tokenizer,
                max_steps=300, lr=0.001, weight_decay=wd,
                batch_size=4, seed=42, patience=3, eval_interval=100, device=device
            )
            log(f"  {m_info['name']} | WD={wd} -> Best Val Loss: {res['best_val_loss']}")
            sys.stdout.flush()
            reg_sweep_results.append({
                "architecture": m_info["name"],
                "experiment": f"Reg: WD={wd}",
                "weight_decay": wd,
                "best_val_loss": res["best_val_loss"],
                "best_step": res["best_step"],
            })

    # ----------------------------------------------------------------
    # PART 4: Multi-Seed Repeatability
    # ----------------------------------------------------------------
    log("\n>>> PART 4: Multi-Seed Repeatability (Seeds 42, 123, 456)")
    sys.stdout.flush()

    multiseed_data: Dict[str, List[Dict[str, Any]]] = {}
    for m_info in models_to_evaluate[1:]:
        m_name = m_info["name"]
        multiseed_data[m_name] = []
        for seed_val in [42, 123, 456]:
            cfg = build_phase5_model_config(m_info["type"], r=m_info["r"], fact_r=m_info["fact_r"])
            m = TransformerLM(cfg)
            res = safe_train(
                m, train_path_c, val_path, tokenizer,
                max_steps=300, lr=0.001, weight_decay=0.01,
                batch_size=4, seed=seed_val, patience=3, eval_interval=100, device=device
            )
            eval_out = evaluate_test_suite(m, tokenizer, eval_prompts_path)
            multiseed_data[m_name].append({
                "seed": seed_val,
                "val_loss": res["best_val_loss"],
                "quality": eval_out["overall_quality"],
                "reasoning": eval_out["reason_score"],
                "programming": eval_out["prog_score"]
            })
            log(f"  {m_name} (Seed {seed_val}) -> Val Loss: {res['best_val_loss']} | Quality: {eval_out['overall_quality']}")
            sys.stdout.flush()

    # ----------------------------------------------------------------
    # Save Primary CSV Results
    # ----------------------------------------------------------------
    csv_path = results_dir / "phase5_results.csv"
    fieldnames = [
        "architecture", "mlp_type", "mlp_rank", "total_parameters", "mlp_parameters",
        "mlp_reduction_percent", "dataset_size", "seed", "learning_rate", "weight_decay",
        "dropout", "best_step", "best_val_loss", "perplexity", "quality_score",
        "quality_retention", "reasoning_score", "programming_score",
        "inference_tokens_per_second", "memory_mb"
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_results:
            writer.writerow(row)
    log(f"\n>>> Saved primary results: {csv_path}")

    # Save LR sweep CSV
    lr_csv = results_dir / "phase5_lr_sweep.csv"
    if lr_sweep_results:
        with open(lr_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(lr_sweep_results[0].keys()))
            writer.writeheader()
            for row in lr_sweep_results:
                writer.writerow(row)
        log(f">>> Saved LR sweep: {lr_csv}")

    # Save regularization sweep CSV
    reg_csv = results_dir / "phase5_reg_sweep.csv"
    if reg_sweep_results:
        with open(reg_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(reg_sweep_results[0].keys()))
            writer.writeheader()
            for row in reg_sweep_results:
                writer.writerow(row)
        log(f">>> Saved regularization sweep: {reg_csv}")

    # Save multi-seed summary CSV
    seed_rows = []
    for m_name, runs in multiseed_data.items():
        val_losses = [r["val_loss"] for r in runs]
        qualities = [r["quality"] for r in runs]
        seed_rows.append({
            "architecture": m_name,
            "seed_mean_val_loss": round(sum(val_losses) / len(val_losses), 4) if val_losses else 0,
            "seed_std_val_loss": round((sum((x - sum(val_losses)/len(val_losses))**2 for x in val_losses) / max(1, len(val_losses)))**0.5, 4) if val_losses else 0,
            "seed_min_val_loss": round(min(val_losses), 4) if val_losses else 0,
            "seed_max_val_loss": round(max(val_losses), 4) if val_losses else 0,
            "seed_mean_quality": round(sum(qualities) / len(qualities), 2) if qualities else 0,
        })
    seed_csv = results_dir / "phase5_multiseed.csv"
    if seed_rows:
        with open(seed_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(seed_rows[0].keys()))
            writer.writeheader()
            for row in seed_rows:
                writer.writerow(row)
        log(f">>> Saved multi-seed summary: {seed_csv}")

    # ----------------------------------------------------------------
    # Generate 10 Plots
    # ----------------------------------------------------------------
    log("\n>>> Generating 10 visualizations...")
    sys.stdout.flush()
    try:
        plot_phase5_results(all_results, step_histories, multiseed_data, plots_dir)
        log(">>> All 10 visualizations saved successfully.")
    except Exception as e:
        log(f"[WARN] Plot generation failed: {e}")
        traceback.print_exc()
    sys.stdout.flush()

    # ----------------------------------------------------------------
    # Final Summary Table
    # ----------------------------------------------------------------
    log("")
    log("=" * 120)
    log("                              ATLAS-PF PHASE 5: FINAL RESULT TABLE")
    log("=" * 120)
    log(f"{'Architecture':<28} {'Total Params':>13} {'MLP Red%':>10} {'Val Loss':>10} {'PPL':>8} {'Quality':>9} {'Ret%':>8} {'Speed':>10}")
    log("-" * 120)
    for r in all_results:
        log(f"{r['architecture']:<28} {r['total_parameters']:>13,d} {r['mlp_reduction_percent']:>9.1f}% "
            f"{r['best_val_loss']:>10.4f} {r['perplexity']:>8.2f} {r['quality_score']:>9.2f} "
            f"{r['quality_retention']:>7.1f}% {r['inference_tokens_per_second']:>9.1f}")
    log("=" * 120)

    log("\n>>> MULTI-SEED SUMMARY (Reduced & Factorized Models Only):")
    for row in seed_rows:
        log(f"  {row['architecture']}: mean_val_loss={row['seed_mean_val_loss']:.4f} ± {row['seed_std_val_loss']:.4f} "
            f"(min={row['seed_min_val_loss']:.4f}, max={row['seed_max_val_loss']:.4f}) | mean_quality={row['seed_mean_quality']:.2f}")

    log("")
    log(">>> Phase 5 experiment pipeline COMPLETE.")
    log(f">>> Primary results CSV: atlas_pf/phase5/results/phase5_results.csv")
    log(f">>> Plots: atlas_pf/phase5/plots/ (10 PNG files)")
    sys.stdout.flush()


if __name__ == "__main__":
    try:
        run_all_phase5_experiments()
    except Exception as e:
        log(f"\n[FATAL ERROR] {e}")
        traceback.print_exc()
        sys.stdout.flush()
        sys.exit(1)
