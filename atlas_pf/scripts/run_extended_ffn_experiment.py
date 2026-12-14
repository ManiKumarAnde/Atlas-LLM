"""
Extended Training & Robust Validation Harness for ATLAS-PF Phase 2.1.

Conducts controlled extended training (1000+ steps), multi-step evaluation,
statistical inference profiling (mean/median/std), runtime memory monitoring,
multi-seed repeatability testing, and generates publication-grade plots.
"""

import argparse
import csv
import json
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

# Ensure atlas_pf root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt
import psutil
import torch
from torch.utils.data import DataLoader

try:
    from data.dataset import SyntheticDataset
    from evaluation.evaluate import evaluate_model
    from model.config import ModelConfig
    from model.transformer import TransformerLM
    from training.train import Trainer, TrainingConfig
except ImportError:
    from atlas_pf.data.dataset import SyntheticDataset
    from atlas_pf.evaluation.evaluate import evaluate_model
    from atlas_pf.model.config import ModelConfig
    from atlas_pf.model.transformer import TransformerLM
    from atlas_pf.training.train import Trainer, TrainingConfig


def get_current_process_memory_mb() -> float:
    """Return current process Resident Set Size (RSS) memory in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def build_config(model_type: str, rank: int = 256, vocab_size: int = 2000) -> ModelConfig:
    """Build ModelConfig for given variant specification."""
    if model_type == "baseline":
        return ModelConfig(
            vocab_size=vocab_size,
            hidden_size=256,
            num_layers=4,
            num_attention_heads=8,
            num_kv_heads=4,
            head_dim=32,
            ffn_hidden_size=1024,
            mlp_type="dense_swiglu",
            max_sequence_length=256,
            norm_eps=1e-5,
            dropout=0.0,
        )
    elif model_type == "lowrank":
        return ModelConfig(
            vocab_size=vocab_size,
            hidden_size=256,
            num_layers=4,
            num_attention_heads=8,
            num_kv_heads=4,
            head_dim=32,
            ffn_hidden_size=rank,
            mlp_type="lowrank_gated",
            max_sequence_length=256,
            norm_eps=1e-5,
            dropout=0.0,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def benchmark_inference_statistical(
    config: ModelConfig, num_runs: int = 50, seq_len: int = 64
) -> Dict[str, float]:
    """
    Run multi-iteration inference benchmark and compute statistical metrics.
    """
    torch.manual_seed(42)
    model = TransformerLM(config)
    model.eval()

    dummy_input = torch.randint(0, config.vocab_size, (1, seq_len))

    # Warm-up (10 runs)
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)

    latencies_ms: List[float] = []
    throughputs: List[float] = []

    mem_before = get_current_process_memory_mb()

    with torch.no_grad():
        for _ in range(num_runs):
            t0 = time.perf_counter()
            _ = model(dummy_input)
            t1 = time.perf_counter()

            lat_ms = (t1 - t0) * 1000.0
            tok_s = seq_len / (t1 - t0)
            latencies_ms.append(lat_ms)
            throughputs.append(tok_s)

    mem_after = get_current_process_memory_mb()

    return {
        "infer_latency_mean_ms": statistics.mean(latencies_ms),
        "infer_latency_median_ms": statistics.median(latencies_ms),
        "infer_latency_std_ms": statistics.stdev(latencies_ms) if len(latencies_ms) > 1 else 0.0,
        "infer_tok_per_sec_mean": statistics.mean(throughputs),
        "infer_tok_per_sec_median": statistics.median(throughputs),
        "infer_tok_per_sec_std": statistics.stdev(throughputs) if len(throughputs) > 1 else 0.0,
        "infer_process_memory_mb": mem_after,
    }


def train_extended(
    model_name: str,
    model_type: str,
    rank: int,
    total_steps: int = 1000,
    eval_interval: int = 100,
    learning_rate: float = 1e-3,
    seed: int = 42,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Train model for extended steps and track validation trajectory.
    """
    vocab_size = 2000
    seq_len = 64
    batch_size = 4

    config = build_config(model_type=model_type, rank=rank, vocab_size=vocab_size)

    train_ds = SyntheticDataset(
        num_samples=128,
        seq_len=seq_len,
        vocab_size=vocab_size,
        pattern="repeat_cycle",
        seed=seed,
    )
    val_ds = SyntheticDataset(
        num_samples=32,
        seq_len=seq_len,
        vocab_size=vocab_size,
        pattern="repeat_cycle",
        seed=seed + 1000,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    torch.manual_seed(seed)
    model = TransformerLM(config)
    param_bd = model.count_parameters()

    train_cfg = TrainingConfig(
        learning_rate=learning_rate,
        weight_decay=0.01,
        batch_size=batch_size,
        num_epochs=1000,
        max_steps=total_steps,
        grad_clip=1.0,
        device="cpu",
    )

    trainer = Trainer(model=model, train_loader=train_loader, config=train_cfg)

    # Initial evaluation at Step 0
    init_eval = evaluate_model(model, val_loader, device="cpu")
    step_records: List[Dict[str, Any]] = []

    best_val_loss = init_eval["loss"]
    best_step = 0
    best_ppl = init_eval["perplexity"]
    best_acc = init_eval["accuracy_pct"]

    step_records.append(
        {
            "model_name": model_name,
            "model_type": model_type,
            "rank": rank,
            "seed": seed,
            "step": 0,
            "train_loss": float("nan"),
            "val_loss": init_eval["loss"],
            "val_perplexity": init_eval["perplexity"],
            "val_accuracy_pct": init_eval["accuracy_pct"],
        }
    )

    print(
        f"Step 0000 | Train Loss:   N/A   | Val Loss: {init_eval['loss']:.4f} | "
        f"Val PPL: {init_eval['perplexity']:.2f} | Acc: {init_eval['accuracy_pct']:.2f}%"
    )

    start_time = time.time()
    recent_losses: List[float] = []

    while trainer.step < total_steps:
        for bx, by in train_loader:
            loss_val = trainer.train_step(bx, by)
            recent_losses.append(loss_val)

            if trainer.step % eval_interval == 0 or trainer.step == total_steps:
                cur_step = trainer.step
                avg_recent_train_loss = (
                    sum(recent_losses) / len(recent_losses) if recent_losses else loss_val
                )
                recent_losses = []

                val_metrics = evaluate_model(model, val_loader, device="cpu")
                cur_val_loss = val_metrics["loss"]

                if cur_val_loss < best_val_loss:
                    best_val_loss = cur_val_loss
                    best_step = cur_step
                    best_ppl = val_metrics["perplexity"]
                    best_acc = val_metrics["accuracy_pct"]

                step_records.append(
                    {
                        "model_name": model_name,
                        "model_type": model_type,
                        "rank": rank,
                        "seed": seed,
                        "step": cur_step,
                        "train_loss": avg_recent_train_loss,
                        "val_loss": cur_val_loss,
                        "val_perplexity": val_metrics["perplexity"],
                        "val_accuracy_pct": val_metrics["accuracy_pct"],
                    }
                )

                print(
                    f"Step {cur_step:04d} | Train Loss: {avg_recent_train_loss:.4f} | "
                    f"Val Loss: {cur_val_loss:.4f} | Val PPL: {val_metrics['perplexity']:.2f} | "
                    f"Acc: {val_metrics['accuracy_pct']:.2f}%"
                )

            if trainer.step >= total_steps:
                break

    elapsed = time.time() - start_time
    total_tokens_trained = total_steps * batch_size * seq_len
    train_tokens_per_sec = total_tokens_trained / max(elapsed, 1e-6)
    runtime_memory_mb = get_current_process_memory_mb()

    # Statistical inference benchmark
    infer_metrics = benchmark_inference_statistical(config, num_runs=50, seq_len=seq_len)

    final_record = {
        "model_name": model_name,
        "model_type": model_type,
        "rank": rank,
        "seed": seed,
        "total_steps": total_steps,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "total_params": param_bd["total_trainable"],
        "mlp_params": param_bd["total_mlp"],
        "mlp_pct_total": param_bd["mlp_percentage_total"],
        "mlp_pct_non_emb": param_bd["mlp_percentage_non_embedding"],
        "fp32_mb": param_bd["memory_fp32_mb"],
        "fp16_mb": param_bd["memory_fp16_mb"],
        "process_memory_mb": runtime_memory_mb,
        "train_time_sec": elapsed,
        "train_tok_per_sec": train_tokens_per_sec,
        "final_train_loss": step_records[-1]["train_loss"],
        "final_val_loss": step_records[-1]["val_loss"],
        "best_val_loss": best_val_loss,
        "step_at_best_val_loss": best_step,
        "perplexity_at_best_val_loss": best_ppl,
        "val_accuracy_at_best_val_loss": best_acc,
        **infer_metrics,
    }

    return final_record, step_records


def generate_learning_curve_plot(
    all_step_records: List[Dict[str, Any]], output_path: str
) -> None:
    """Generate Validation Loss vs Training Steps comparison plot."""
    plt.figure(figsize=(10, 6), dpi=300)
    colors = {
        "Baseline SwiGLU (R=1024)": "#1f77b4",
        "LowRank Gated (R=256)": "#2ca02c",
        "LowRank Gated (R=384)": "#ff7f0e",
        "LowRank Gated (R=512)": "#d62728",
    }
    markers = {
        "Baseline SwiGLU (R=1024)": "o",
        "LowRank Gated (R=256)": "s",
        "LowRank Gated (R=384)": "^",
        "LowRank Gated (R=512)": "d",
    }

    # Group records by model_name (for seed 42)
    models_data: Dict[str, List[Tuple[int, float]]] = {}
    for r in all_step_records:
        if r.get("seed", 42) == 42:
            m_name = r["model_name"]
            models_data.setdefault(m_name, []).append((r["step"], r["val_loss"]))

    for m_name, pts in models_data.items():
        pts.sort(key=lambda x: x[0])
        steps = [p[0] for p in pts]
        losses = [p[1] for p in pts]
        plt.plot(
            steps,
            losses,
            label=m_name,
            color=colors.get(m_name, "#333333"),
            marker=markers.get(m_name, "o"),
            linewidth=2,
            markersize=5,
        )

    plt.title("ATLAS-PF Phase 2.1: Validation Loss vs Training Steps", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Training Steps", fontsize=12)
    plt.ylabel("Validation Cross-Entropy Loss", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(frameon=True, fontsize=10, loc="upper right")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved learning curve plot to: {output_path}")


def generate_pareto_plot(
    results: List[Dict[str, Any]], output_path: str
) -> None:
    """Generate Pareto frontier analysis plots."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    # Filter to primary seed (42) results
    primary_res = [r for r in results if r.get("seed", 42) == 42]

    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]

    # Panel 1: Parameters vs Best Validation Loss
    for i, r in enumerate(primary_res):
        ax1.scatter(
            r["total_params"] / 1e6,
            r["best_val_loss"],
            color=colors[i % len(colors)],
            s=120,
            zorder=3,
            label=r["model_name"],
        )
        ax1.annotate(
            r["model_name"].split(" (")[0] + f" ({r['rank']})",
            (r["total_params"] / 1e6, r["best_val_loss"]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
            fontweight="semibold",
        )

    ax1.set_title("Pareto Analysis: Parameters vs Loss", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Total Parameters (Millions)", fontsize=11)
    ax1.set_ylabel("Best Validation Loss (Lower is Better)", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.6)

    # Panel 2: Parameters vs Inference Throughput
    for i, r in enumerate(primary_res):
        ax2.scatter(
            r["total_params"] / 1e6,
            r["infer_tok_per_sec_mean"],
            color=colors[i % len(colors)],
            s=120,
            zorder=3,
            label=r["model_name"],
        )
        ax2.annotate(
            r["model_name"].split(" (")[0] + f" ({r['rank']})",
            (r["total_params"] / 1e6, r["infer_tok_per_sec_mean"]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
            fontweight="semibold",
        )

    ax2.set_title("Inference Throughput vs Parameters", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Total Parameters (Millions)", fontsize=11)
    ax2.set_ylabel("CPU Inference Throughput (Tokens/sec)", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.suptitle("ATLAS-PF Phase 2.1: Parameter Efficiency & Pareto Trade-Offs", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"Saved Pareto efficiency plot to: {output_path}")


def run_extended_suite(
    total_steps: int = 1000,
    eval_interval: int = 100,
    run_multiseed: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Execute complete Phase 2.1 extended suite."""
    specs = [
        ("Baseline SwiGLU (R=1024)", "baseline", 1024),
        ("LowRank Gated (R=256)", "lowrank", 256),
        ("LowRank Gated (R=384)", "lowrank", 384),
        ("LowRank Gated (R=512)", "lowrank", 512),
    ]

    all_results: List[Dict[str, Any]] = []
    all_step_records: List[Dict[str, Any]] = []

    print("\n" + "=" * 80)
    print(f"    ATLAS-PF PHASE 2.1: EXTENDED TRAINING ({total_steps} STEPS PER MODEL)")
    print("=" * 80)

    # Primary runs (Seed 42)
    for name, m_type, rank in specs:
        print(f"\n>>> Running Extended Training: {name} (Steps: {total_steps}, Seed: 42)")
        rec, steps_data = train_extended(
            model_name=name,
            model_type=m_type,
            rank=rank,
            total_steps=total_steps,
            eval_interval=eval_interval,
            seed=42,
        )
        all_results.append(rec)
        all_step_records.extend(steps_data)

    # Baseline reduction calculations for primary runs
    base_mlp = all_results[0]["mlp_params"]
    base_total = all_results[0]["total_params"]
    base_loss = all_results[0]["best_val_loss"]

    for r in all_results:
        r["mlp_reduction_pct"] = ((base_mlp - r["mlp_params"]) / base_mlp) * 100.0
        r["total_reduction_pct"] = ((base_total - r["total_params"]) / base_total) * 100.0
        r["val_loss_diff_from_baseline"] = r["best_val_loss"] - base_loss
        r["val_loss_pct_diff_from_baseline"] = (
            (r["best_val_loss"] - base_loss) / base_loss * 100.0
        )

    # Multi-seed repeatability check (Seeds: 1337, 2026 for Baseline, R=256, R=384)
    multiseed_summary: Dict[str, List[float]] = {}
    if run_multiseed:
        print("\n" + "=" * 80)
        print("          MULTI-SEED REPEATABILITY CHECK (SEEDS: 1337, 2026)          ")
        print("=" * 80)
        multiseed_specs = [
            ("Baseline SwiGLU (R=1024)", "baseline", 1024),
            ("LowRank Gated (R=256)", "lowrank", 256),
            ("LowRank Gated (R=384)", "lowrank", 384),
        ]
        extra_seeds = [1337, 2026]

        for name, m_type, rank in multiseed_specs:
            # Seed 42 is already recorded
            val_losses = [r["best_val_loss"] for r in all_results if r["model_name"] == name]
            for s in extra_seeds:
                print(f"\n>>> Repeatability Run: {name} (Seed: {s})")
                rec, steps_data = train_extended(
                    model_name=name,
                    model_type=m_type,
                    rank=rank,
                    total_steps=total_steps,
                    eval_interval=eval_interval,
                    seed=s,
                )
                all_results.append(rec)
                all_step_records.extend(steps_data)
                val_losses.append(rec["best_val_loss"])
            multiseed_summary[name] = val_losses

    # Formatted Summary Output
    print("\n" + "=" * 135)
    print("                                      ATLAS-PF PHASE 2.1: FINAL EXTENDED BENCHMARK TABLE                                      ")
    print("=" * 135)
    header = (
        f"{'Model Variant':<26} {'Params':>11} {'MLP Red%':>9} {'FP32 MB':>8} {'RAM MB':>7} "
        f"{'Best Loss':>10} {'Diff Base':>10} {'Best PPL':>10} {'Infer ms':>9} {'Infer tok/s (Mean±Std)':>24}"
    )
    print(header)
    print("-" * 135)

    for r in all_results[:4]:  # Primary seed 42 models
        infer_str = f"{r['infer_tok_per_sec_mean']:.1f} ± {r['infer_tok_per_sec_std']:.1f}"
        diff_str = f"{r['val_loss_diff_from_baseline']:+.4f}" if r['model_type'] != 'baseline' else "0.0000"
        print(
            f"{r['model_name']:<26} {r['total_params']:>11,} {r['mlp_reduction_pct']:>8.1f}% "
            f"{r['fp32_mb']:>7.2f}M {r['process_memory_mb']:>6.1f}M {r['best_val_loss']:>10.4f} "
            f"{diff_str:>10} {r['perplexity_at_best_val_loss']:>10.2f} {r['infer_latency_mean_ms']:>8.2f}m "
            f"{infer_str:>24}"
        )
    print("=" * 135)

    if multiseed_summary:
        print("\nMULTI-SEED REPEATABILITY ANALYSIS (3 SEEDS: 42, 1337, 2026):")
        print("-" * 75)
        print(f"{'Model Variant':<28} {'Best Val Losses':<25} {'Mean ± Std':>18}")
        print("-" * 75)
        for m_name, losses in multiseed_summary.items():
            mean_l = statistics.mean(losses)
            std_l = statistics.stdev(losses) if len(losses) > 1 else 0.0
            losses_str = ", ".join(f"{l:.4f}" for l in losses)
            print(f"{m_name:<28} [{losses_str}] {mean_l:.4f} ± {std_l:.4f}")
        print("=" * 75)

    # Export Artifacts
    exp_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "experiments"))
    os.makedirs(exp_dir, exist_ok=True)

    # 1. JSON
    json_path = os.path.join(exp_dir, "results_phase2_extended.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved JSON results to: {json_path}")

    # 2. CSV Results
    csv_path = os.path.join(exp_dir, "results_phase2_extended.csv")
    if all_results:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_results[0].keys()))
            writer.writeheader()
            writer.writerows(all_results)
        print(f"Saved CSV results to: {csv_path}")

    # 3. Learning curves CSV
    lc_path = os.path.join(exp_dir, "learning_curves.csv")
    if all_step_records:
        with open(lc_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_step_records[0].keys()))
            writer.writeheader()
            writer.writerows(all_step_records)
        print(f"Saved learning curves CSV to: {lc_path}")

    # 4. Plots
    val_loss_plot = os.path.join(exp_dir, "validation_loss.png")
    generate_learning_curve_plot(all_step_records, val_loss_plot)

    pareto_plot = os.path.join(exp_dir, "parameter_efficiency.png")
    generate_pareto_plot(all_results, pareto_plot)

    return all_results, all_step_records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run ATLAS-PF Phase 2.1 Extended Experiment Suite."
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["baseline", "lowrank"],
        default="baseline",
        help="Model variant",
    )
    parser.add_argument(
        "--rank",
        type=int,
        choices=[256, 384, 512],
        default=256,
        help="Latent dimension R for LowRank model",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1000,
        help="Number of extended training steps (default: 1000)",
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=100,
        help="Interval for validation evaluation (default: 100)",
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Run all 4 model variants in extended suite",
    )
    parser.add_argument(
        "--run-multiseed",
        action="store_true",
        default=True,
        help="Run multi-seed repeatability checks",
    )
    args = parser.parse_args()

    if args.run_all:
        run_extended_suite(
            total_steps=args.steps,
            eval_interval=args.eval_interval,
            run_multiseed=args.run_multiseed,
        )
    else:
        name = (
            "Baseline SwiGLU (R=1024)"
            if args.model == "baseline"
            else f"LowRank Gated (R={args.rank})"
        )
        rec, steps_data = train_extended(
            model_name=name,
            model_type=args.model,
            rank=args.rank,
            total_steps=args.steps,
            eval_interval=args.eval_interval,
            seed=42,
        )
        print(json.dumps(rec, indent=2))
