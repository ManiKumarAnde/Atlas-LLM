"""
Reproducible Experiment Harness for ATLAS-PF Phase 3: Factorized Low-Rank Gated MLP.

Evaluates:
  - Frozen Controls: Dense SwiGLU (R=1024), Reduced-Width (R=256, R=384)
  - Factorized Low-Rank Variants: r in {32, 64, 128, 256} with R=1024

Stages:
  1. Tiny Overfitting Sanity Checks
  2. Standardized 1,000-Step Training & Validation Trajectories
  3. Multi-Seed Repeatability Testing
  4. Statistical CPU Inference Benchmarking
  5. Publication-Grade Pareto & Comparison Visualizations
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
matplotlib.use("Agg")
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
    """Return process RSS memory in MB."""
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def build_variant_config(
    model_type: str,
    r: int = 1024,
    fact_r: Optional[int] = None,
    vocab_size: int = 2000,
) -> ModelConfig:
    """Build ModelConfig for given model type and rank specification."""
    if model_type == "dense_swiglu":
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
    elif model_type == "lowrank_gated":
        return ModelConfig(
            vocab_size=vocab_size,
            hidden_size=256,
            num_layers=4,
            num_attention_heads=8,
            num_kv_heads=4,
            head_dim=32,
            ffn_hidden_size=r,
            mlp_type="lowrank_gated",
            max_sequence_length=256,
            norm_eps=1e-5,
            dropout=0.0,
        )
    elif model_type == "factorized_gated":
        return ModelConfig(
            vocab_size=vocab_size,
            hidden_size=256,
            num_layers=4,
            num_attention_heads=8,
            num_kv_heads=4,
            head_dim=32,
            ffn_hidden_size=1024,
            mlp_type="factorized_gated",
            factorization_rank=fact_r,
            max_sequence_length=256,
            norm_eps=1e-5,
            dropout=0.0,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def run_tiny_overfit(
    config: ModelConfig, steps: int = 150, lr: float = 2e-3
) -> Dict[str, Any]:
    """Run tiny overfitting sanity check."""
    num_samples = 4
    seq_len = 32
    vocab_size = 1000

    overfit_cfg = ModelConfig(
        vocab_size=vocab_size,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        num_attention_heads=config.num_attention_heads,
        num_kv_heads=config.num_kv_heads,
        head_dim=config.head_dim,
        ffn_hidden_size=config.ffn_hidden_size,
        mlp_type=config.mlp_type,
        factorization_rank=config.factorization_rank,
        max_sequence_length=config.max_sequence_length,
    )

    dataset = SyntheticDataset(
        num_samples=num_samples,
        seq_len=seq_len,
        vocab_size=vocab_size,
        pattern="repeat_cycle",
        seed=1337,
    )
    loader = DataLoader(dataset, batch_size=num_samples, shuffle=False)

    torch.manual_seed(42)
    model = TransformerLM(overfit_cfg)

    train_cfg = TrainingConfig(
        learning_rate=lr,
        weight_decay=0.0,
        batch_size=num_samples,
        num_epochs=steps,
        max_steps=steps,
        grad_clip=1.0,
        device="cpu",
    )

    trainer = Trainer(model=model, train_loader=loader, config=train_cfg)

    with torch.no_grad():
        for bx, by in loader:
            initial_loss = model(bx, by).loss.item()
            break

    start_t = time.time()
    for step in range(1, steps + 1):
        for bx, by in loader:
            loss_val = trainer.train_step(bx, by)
    elapsed = time.time() - start_t

    final_loss = loss_val
    reduction_pct = ((initial_loss - final_loss) / initial_loss) * 100.0

    return {
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "loss_reduction_pct": reduction_pct,
        "steps": steps,
        "time_sec": elapsed,
        "succeeded": final_loss < 0.05,
    }


def benchmark_inference_statistical(
    config: ModelConfig, num_runs: int = 50, seq_len: int = 64
) -> Dict[str, float]:
    """Run statistical CPU inference benchmark (mean/median/std)."""
    torch.manual_seed(42)
    model = TransformerLM(config)
    model.eval()

    dummy_input = torch.randint(0, config.vocab_size, (1, seq_len))

    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)

    latencies_ms: List[float] = []
    throughputs: List[float] = []

    with torch.no_grad():
        for _ in range(num_runs):
            t0 = time.perf_counter()
            _ = model(dummy_input)
            t1 = time.perf_counter()

            lat_ms = (t1 - t0) * 1000.0
            tok_s = seq_len / (t1 - t0)
            latencies_ms.append(lat_ms)
            throughputs.append(tok_s)

    mem_rss = get_current_process_memory_mb()

    return {
        "infer_latency_mean_ms": statistics.mean(latencies_ms),
        "infer_latency_median_ms": statistics.median(latencies_ms),
        "infer_latency_std_ms": statistics.stdev(latencies_ms) if len(latencies_ms) > 1 else 0.0,
        "infer_tok_per_sec_mean": statistics.mean(throughputs),
        "infer_tok_per_sec_median": statistics.median(throughputs),
        "infer_tok_per_sec_std": statistics.stdev(throughputs) if len(throughputs) > 1 else 0.0,
        "infer_process_memory_mb": mem_rss,
    }


def train_variant(
    model_name: str,
    model_type: str,
    r: int,
    fact_r: Optional[int],
    total_steps: int = 1000,
    eval_interval: int = 100,
    learning_rate: float = 1e-3,
    seed: int = 42,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Execute standardized training & validation for a single model variant."""
    vocab_size = 2000
    seq_len = 64
    batch_size = 4

    config = build_variant_config(
        model_type=model_type, r=r, fact_r=fact_r, vocab_size=vocab_size
    )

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
            "r": r,
            "fact_r": fact_r,
            "seed": seed,
            "step": 0,
            "train_loss": float("nan"),
            "val_loss": init_eval["loss"],
            "val_perplexity": init_eval["perplexity"],
            "val_accuracy_pct": init_eval["accuracy_pct"],
        }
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
                        "r": r,
                        "fact_r": fact_r,
                        "seed": seed,
                        "step": cur_step,
                        "train_loss": avg_recent_train_loss,
                        "val_loss": cur_val_loss,
                        "val_perplexity": val_metrics["perplexity"],
                        "val_accuracy_pct": val_metrics["accuracy_pct"],
                    }
                )

                print(
                    f"Step {cur_step:04d} | Train: {avg_recent_train_loss:.4f} | "
                    f"Val: {cur_val_loss:.4f} | PPL: {val_metrics['perplexity']:.2f} | "
                    f"Acc: {val_metrics['accuracy_pct']:.2f}%"
                )

            if trainer.step >= total_steps:
                break

    elapsed = time.time() - start_time
    total_tokens_trained = total_steps * batch_size * seq_len
    train_tokens_per_sec = total_tokens_trained / max(elapsed, 1e-6)
    runtime_memory_mb = get_current_process_memory_mb()

    # Theoretical FLOPs
    if model_type in ("dense_swiglu", "lowrank_gated"):
        mlp_flops = 4 * (6 * config.hidden_size * r + 2 * r)
    else:
        mlp_flops = 4 * (3 * 2 * (config.hidden_size * fact_r + r * fact_r) + 2 * r)

    # Statistical inference benchmark
    infer_metrics = benchmark_inference_statistical(config, num_runs=50, seq_len=seq_len)

    final_record = {
        "model_name": model_name,
        "model_type": model_type,
        "r": r,
        "fact_r": fact_r,
        "seed": seed,
        "total_steps": total_steps,
        "learning_rate": learning_rate,
        "total_params": param_bd["total_trainable"],
        "mlp_params": param_bd["total_mlp"],
        "mlp_pct_total": param_bd["mlp_percentage_total"],
        "mlp_pct_non_emb": param_bd["mlp_percentage_non_embedding"],
        "fp32_mb": param_bd["memory_fp32_mb"],
        "fp16_mb": param_bd["memory_fp16_mb"],
        "process_memory_mb": runtime_memory_mb,
        "est_mlp_flops_tok": mlp_flops,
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


def generate_phase3_plots(
    all_results: List[Dict[str, Any]],
    all_step_records: List[Dict[str, Any]],
    exp_dir: str,
) -> None:
    """Generate Phase 3 plots."""
    # 1. Learning curves plot
    plt.figure(figsize=(11, 6), dpi=300)
    colors = {
        "Dense SwiGLU (R=1024)": "#1f77b4",
        "Reduced-Width (R=256)": "#2ca02c",
        "Reduced-Width (R=384)": "#ff7f0e",
        "Factorized Low-Rank (r=32)": "#9467bd",
        "Factorized Low-Rank (r=64)": "#8c564b",
        "Factorized Low-Rank (r=128)": "#e377c2",
        "Factorized Low-Rank (r=256)": "#7f7f7f",
    }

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
            linewidth=2,
            marker="o",
            markersize=4,
        )

    plt.title("ATLAS-PF Phase 3: Validation Loss Trajectories Across Architectures", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Training Steps", fontsize=11)
    plt.ylabel("Validation Loss", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(frameon=True, fontsize=9, loc="upper right")
    plt.tight_layout()
    lc_path = os.path.join(exp_dir, "phase3_learning_curves.png")
    plt.savefig(lc_path)
    plt.close()
    print(f"Saved learning curves plot to: {lc_path}")

    # 2. Pareto efficiency plot
    primary_res = [r for r in all_results if r.get("seed", 42) == 42]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

    for r in primary_res:
        m_name = r["model_name"]
        p_m = r["total_params"] / 1e6
        c = colors.get(m_name, "#333333")

        # Panel 1: Params vs Val Loss
        ax1.scatter(p_m, r["best_val_loss"], color=c, s=120, zorder=3)
        ax1.annotate(
            m_name.replace("Factorized Low-Rank", "Fact").replace("Reduced-Width", "Red"),
            (p_m, r["best_val_loss"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
            fontweight="bold",
        )

        # Panel 2: Params vs Throughput
        ax2.scatter(p_m, r["infer_tok_per_sec_mean"], color=c, s=120, zorder=3)
        ax2.annotate(
            m_name.replace("Factorized Low-Rank", "Fact").replace("Reduced-Width", "Red"),
            (p_m, r["infer_tok_per_sec_mean"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
            fontweight="bold",
        )

    ax1.set_title("Pareto: Total Parameters vs Best Validation Loss", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Total Parameters (Millions)", fontsize=10)
    ax1.set_ylabel("Best Validation Loss (Lower is Better)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2.set_title("Pareto: Total Parameters vs CPU Inference Throughput", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Total Parameters (Millions)", fontsize=10)
    ax2.set_ylabel("Inference Throughput (Tokens/sec)", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.suptitle("ATLAS-PF Phase 3: Architecture Trade-Off Analysis", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    pe_path = os.path.join(exp_dir, "phase3_parameter_efficiency.png")
    plt.savefig(pe_path, bbox_inches="tight")
    plt.close()
    print(f"Saved Pareto efficiency plot to: {pe_path}")

    # 3. Quality vs parameters plot
    plt.figure(figsize=(9, 5.5), dpi=300)
    for r in primary_res:
        m_name = r["model_name"]
        p_mlp_k = r["mlp_params"] / 1e3
        c = colors.get(m_name, "#333333")
        plt.scatter(p_mlp_k, r["best_val_loss"], color=c, s=130, zorder=3)
        plt.annotate(
            m_name,
            (p_mlp_k, r["best_val_loss"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
            fontweight="bold",
        )
    plt.title("Phase 3: FFN Parameter Footprint vs Best Validation Loss", fontsize=12, fontweight="bold")
    plt.xlabel("MLP Parameters (Thousands)", fontsize=10)
    plt.ylabel("Best Validation Loss", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    q_path = os.path.join(exp_dir, "phase3_quality_vs_parameters.png")
    plt.savefig(q_path)
    plt.close()
    print(f"Saved quality vs parameters plot to: {q_path}")

    # 4. Speed vs parameters plot
    plt.figure(figsize=(9, 5.5), dpi=300)
    for r in primary_res:
        m_name = r["model_name"]
        p_mlp_k = r["mlp_params"] / 1e3
        c = colors.get(m_name, "#333333")
        plt.scatter(p_mlp_k, r["infer_tok_per_sec_mean"], color=c, s=130, zorder=3)
        plt.annotate(
            m_name,
            (p_mlp_k, r["infer_tok_per_sec_mean"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
            fontweight="bold",
        )
    plt.title("Phase 3: FFN Parameter Footprint vs Inference Throughput", fontsize=12, fontweight="bold")
    plt.xlabel("MLP Parameters (Thousands)", fontsize=10)
    plt.ylabel("Inference Tokens/sec", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    s_path = os.path.join(exp_dir, "phase3_speed_vs_parameters.png")
    plt.savefig(s_path)
    plt.close()
    print(f"Saved speed vs parameters plot to: {s_path}")


def run_phase3_suite(
    total_steps: int = 1000,
    eval_interval: int = 100,
    run_multiseed: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run full Phase 3 experimental suite."""
    # Stage 1: Tiny Overfit Tests for all factorized ranks
    print("\n" + "=" * 90)
    print("                STAGE 1: TINY OVERFITTING SANITY CHECKS (r in {32, 64, 128, 256})                ")
    print("=" * 90)

    for rank in [32, 64, 128, 256]:
        cfg = build_variant_config(model_type="factorized_gated", fact_r=rank)
        overfit_res = run_tiny_overfit(cfg, steps=150)
        status = "PASSED" if overfit_res["succeeded"] else "FAILED"
        print(
            f"Factorized Low-Rank (r={rank:3d}): Initial={overfit_res['initial_loss']:.4f} -> "
            f"Final={overfit_res['final_loss']:.6f} ({overfit_res['loss_reduction_pct']:.2f}% reduction in "
            f"{overfit_res['time_sec']:.2f}s) [{status}]"
        )

    # Stage 2: Standardized 1,000-Step Controlled Training Suite
    print("\n" + "=" * 90)
    print(f"       STAGE 2: CONTROLLED 1,000-STEP TRAINING & VALIDATION (ALL VARIANTS, SEED 42)       ")
    print("=" * 90)

    specs = [
        ("Dense SwiGLU (R=1024)", "dense_swiglu", 1024, None),
        ("Reduced-Width (R=256)", "lowrank_gated", 256, None),
        ("Reduced-Width (R=384)", "lowrank_gated", 384, None),
        ("Factorized Low-Rank (r=32)", "factorized_gated", 1024, 32),
        ("Factorized Low-Rank (r=64)", "factorized_gated", 1024, 64),
        ("Factorized Low-Rank (r=128)", "factorized_gated", 1024, 128),
        ("Factorized Low-Rank (r=256)", "factorized_gated", 1024, 256),
    ]

    all_results: List[Dict[str, Any]] = []
    all_step_records: List[Dict[str, Any]] = []

    for name, m_type, r_dim, fact_r in specs:
        print(f"\n>>> Running Training: {name} (Seed: 42, Steps: {total_steps})")
        rec, step_data = train_variant(
            model_name=name,
            model_type=m_type,
            r=r_dim,
            fact_r=fact_r,
            total_steps=total_steps,
            eval_interval=eval_interval,
            seed=42,
        )
        all_results.append(rec)
        all_step_records.extend(step_data)

    # Compute baseline reductions
    base_mlp = all_results[0]["mlp_params"]
    base_total = all_results[0]["total_params"]
    base_loss = all_results[0]["best_val_loss"]

    for r in all_results:
        r["mlp_reduction_pct"] = ((base_mlp - r["mlp_params"]) / base_mlp) * 100.0
        r["total_reduction_pct"] = ((base_total - r["total_params"]) / base_total) * 100.0
        r["val_loss_diff_from_baseline"] = r["best_val_loss"] - base_loss

    # Stage 3: Multi-Seed Repeatability for top factorized variants (r=32, r=64) vs baseline & R=256
    multiseed_summary: Dict[str, List[float]] = {}
    if run_multiseed:
        print("\n" + "=" * 90)
        print("          STAGE 3: MULTI-SEED REPEATABILITY CHECK (SEEDS: 1337, 2026)          ")
        print("=" * 90)
        multiseed_specs = [
            ("Dense SwiGLU (R=1024)", "dense_swiglu", 1024, None),
            ("Reduced-Width (R=256)", "lowrank_gated", 256, None),
            ("Factorized Low-Rank (r=32)", "factorized_gated", 1024, 32),
            ("Factorized Low-Rank (r=64)", "factorized_gated", 1024, 64),
        ]
        extra_seeds = [1337, 2026]

        for name, m_type, r_dim, fact_r in multiseed_specs:
            val_losses = [r["best_val_loss"] for r in all_results if r["model_name"] == name]
            for s in extra_seeds:
                print(f"\n>>> Repeatability Run: {name} (Seed: {s})")
                rec, step_data = train_variant(
                    model_name=name,
                    model_type=m_type,
                    r=r_dim,
                    fact_r=fact_r,
                    total_steps=total_steps,
                    eval_interval=eval_interval,
                    seed=s,
                )
                all_results.append(rec)
                all_step_records.extend(step_data)
                val_losses.append(rec["best_val_loss"])
            multiseed_summary[name] = val_losses

    # Print Formatted Results Table
    print("\n" + "=" * 140)
    print("                                              ATLAS-PF PHASE 3: FINAL EXPERIMENTAL RESULTS TABLE                                              ")
    print("=" * 140)
    header = (
        f"{'Model Variant':<30} {'Total Params':>12} {'MLP Params':>11} {'MLP Red%':>9} "
        f"{'Best Val Loss':>13} {'Best PPL':>10} {'Train tok/s':>12} {'Infer tok/s (Mean±Std)':>26} {'RAM MB':>8}"
    )
    print(header)
    print("-" * 140)

    for r in all_results[:7]:  # Primary seed 42 models
        infer_str = f"{r['infer_tok_per_sec_mean']:.1f} ± {r['infer_tok_per_sec_std']:.1f}"
        print(
            f"{r['model_name']:<30} {r['total_params']:>12,} {r['mlp_params']:>11,} "
            f"{r['mlp_reduction_pct']:>8.1f}% {r['best_val_loss']:>13.4f} "
            f"{r['perplexity_at_best_val_loss']:>10.2f} {r['train_tok_per_sec']:>12.1f} "
            f"{infer_str:>26} {r['process_memory_mb']:>7.1f}M"
        )
    print("=" * 140)

    if multiseed_summary:
        print("\nMULTI-SEED REPEATABILITY ANALYSIS (3 SEEDS: 42, 1337, 2026):")
        print("-" * 80)
        print(f"{'Model Variant':<32} {'Best Val Losses':<28} {'Mean ± Std':>18}")
        print("-" * 80)
        for m_name, losses in multiseed_summary.items():
            mean_l = statistics.mean(losses)
            std_l = statistics.stdev(losses) if len(losses) > 1 else 0.0
            losses_str = ", ".join(f"{l:.4f}" for l in losses)
            print(f"{m_name:<32} [{losses_str}] {mean_l:.4f} ± {std_l:.4f}")
        print("=" * 80)

    # Save artifacts
    exp_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "experiments"))
    os.makedirs(exp_dir, exist_ok=True)

    # 1. JSON
    json_path = os.path.join(exp_dir, "results_phase3.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved JSON results to: {json_path}")

    # 2. CSV
    csv_path = os.path.join(exp_dir, "results_phase3.csv")
    if all_results:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_results[0].keys()))
            writer.writeheader()
            writer.writerows(all_results)
        print(f"Saved CSV results to: {csv_path}")

    # 3. Learning curves CSV
    lc_csv_path = os.path.join(exp_dir, "phase3_learning_curves.csv")
    if all_step_records:
        with open(lc_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_step_records[0].keys()))
            writer.writeheader()
            writer.writerows(all_step_records)
        print(f"Saved learning curves CSV to: {lc_csv_path}")

    # 4. Plots
    generate_phase3_plots(all_results, all_step_records, exp_dir)

    return all_results, all_step_records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run ATLAS-PF Phase 3 Factorized Low-Rank Gated MLP experiments."
    )
    parser.add_argument(
        "--rank",
        type=int,
        choices=[32, 64, 128, 256],
        default=64,
        help="Factorization rank r",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1000,
        help="Number of training steps (default: 1000)",
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Run complete Phase 3 experimental suite",
    )
    parser.add_argument(
        "--run-multiseed",
        action="store_true",
        default=True,
        help="Run multi-seed repeatability checks",
    )
    args = parser.parse_args()

    if args.run_all:
        run_phase3_suite(
            total_steps=args.steps,
            run_multiseed=args.run_multiseed,
        )
    else:
        cfg = build_variant_config(model_type="factorized_gated", fact_r=args.rank)
        rec, step_data = train_variant(
            model_name=f"Factorized Low-Rank (r={args.rank})",
            model_type="factorized_gated",
            r=1024,
            fact_r=args.rank,
            total_steps=args.steps,
            seed=42,
        )
        print(json.dumps(rec, indent=2))
