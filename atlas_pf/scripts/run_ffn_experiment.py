"""
Reproducible Experiment Runner for ATLAS-PF Phase 2: Parameter-Efficient SwiGLU.

Runs controlled benchmarks comparing:
  1. Baseline SwiGLU (R=1024)
  2. LowRank Gated (R=256)
  3. LowRank Gated (R=384)
  4. LowRank Gated (R=512)

Measures:
  - Parameter counts & memory footprint
  - Tiny Overfitting Sanity Check (memorization capacity)
  - Controlled Training & Validation (loss, perplexity, token accuracy)
  - Inference Latency and Throughput (CPU tokens/sec)
"""

import argparse
import csv
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

# Ensure atlas_pf root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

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


def build_model_config(
    model_type: str, rank: int = 256, vocab_size: int = 10000
) -> ModelConfig:
    """Build a ModelConfig according to variant specifications."""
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


def run_overfit_test(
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

    # Initial loss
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


def run_controlled_training(
    config: ModelConfig, steps: int = 100, lr: float = 1e-3, seed: int = 42
) -> Dict[str, Any]:
    """Run standardized training & validation experiment."""
    vocab_size = 2000
    seq_len = 64
    batch_size = 4

    exp_cfg = ModelConfig(
        vocab_size=vocab_size,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        num_attention_heads=config.num_attention_heads,
        num_kv_heads=config.num_kv_heads,
        head_dim=config.head_dim,
        ffn_hidden_size=config.ffn_hidden_size,
        mlp_type=config.mlp_type,
        max_sequence_length=config.max_sequence_length,
    )

    train_ds = SyntheticDataset(
        num_samples=64,
        seq_len=seq_len,
        vocab_size=vocab_size,
        pattern="repeat_cycle",
        seed=seed,
    )
    val_ds = SyntheticDataset(
        num_samples=16,
        seq_len=seq_len,
        vocab_size=vocab_size,
        pattern="repeat_cycle",
        seed=seed + 100,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    torch.manual_seed(seed)
    model = TransformerLM(exp_cfg)

    train_cfg = TrainingConfig(
        learning_rate=lr,
        weight_decay=0.01,
        batch_size=batch_size,
        num_epochs=100,
        max_steps=steps,
        grad_clip=1.0,
        device="cpu",
    )

    trainer = Trainer(model=model, train_loader=train_loader, config=train_cfg)

    start_t = time.time()
    for step in range(1, steps + 1):
        for bx, by in train_loader:
            trainer.train_step(bx, by)
            if trainer.step >= steps:
                break
        if trainer.step >= steps:
            break
    train_time = time.time() - start_t

    total_tokens_trained = steps * batch_size * seq_len
    train_tokens_per_sec = total_tokens_trained / max(train_time, 1e-6)

    # Validation evaluation
    val_metrics = evaluate_model(model, val_loader, device="cpu")

    return {
        "val_loss": val_metrics["loss"],
        "perplexity": val_metrics["perplexity"],
        "val_accuracy_pct": val_metrics["accuracy_pct"],
        "train_time_sec": train_time,
        "train_tok_per_sec": train_tokens_per_sec,
    }


def benchmark_inference(
    config: ModelConfig, num_runs: int = 50, seq_len: int = 64
) -> Dict[str, float]:
    """Measure inference latency and throughput on CPU."""
    torch.manual_seed(42)
    model = TransformerLM(config)
    model.eval()

    dummy_input = torch.randint(0, config.vocab_size, (1, seq_len))

    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)

    # Benchmark
    start_t = time.time()
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(dummy_input)
    elapsed = time.time() - start_t

    avg_latency_ms = (elapsed / num_runs) * 1000.0
    tokens_per_sec = (num_runs * seq_len) / elapsed

    return {
        "inference_latency_ms": avg_latency_ms,
        "inference_tok_per_sec": tokens_per_sec,
    }


def run_single_experiment(
    name: str, model_type: str, rank: int = 256
) -> Dict[str, Any]:
    """Run full evaluation suite for one model variant."""
    print(f"\n=======================================================")
    print(f"  RUNNING EXPERIMENT: {name} (type={model_type}, R={rank})")
    print(f"=======================================================")

    config = build_model_config(model_type=model_type, rank=rank)
    model = TransformerLM(config)
    param_bd = model.count_parameters()

    print(f"Total Parameters: {param_bd['total_trainable']:,} | MLP: {param_bd['total_mlp']:,}")

    # 1. Overfitting Sanity Check
    print("\n--- 1. Tiny Overfitting Sanity Check ---")
    overfit_res = run_overfit_test(config, steps=150)
    print(
        f"Overfit: Initial={overfit_res['initial_loss']:.4f} -> Final={overfit_res['final_loss']:.6f} "
        f"({overfit_res['loss_reduction_pct']:.2f}% reduction in {overfit_res['time_sec']:.2f}s) "
        f"[{'PASSED' if overfit_res['succeeded'] else 'FAILED'}]"
    )

    # 2. Controlled Training & Validation
    print("\n--- 2. Controlled Training & Validation ---")
    train_res = run_controlled_training(config, steps=100)
    print(
        f"Validation: Loss={train_res['val_loss']:.4f} | PPL={train_res['perplexity']:.2f} | "
        f"Acc={train_res['val_accuracy_pct']:.2f}% | Train Time={train_res['train_time_sec']:.2f}s "
        f"({train_res['train_tok_per_sec']:.1f} tok/s)"
    )

    # 3. Inference Benchmark
    print("\n--- 3. Inference Benchmark (CPU) ---")
    infer_res = benchmark_inference(config, num_runs=50, seq_len=64)
    print(
        f"Inference: Latency={infer_res['inference_latency_ms']:.2f} ms/batch | "
        f"Throughput={infer_res['inference_tok_per_sec']:.1f} tok/s"
    )

    return {
        "name": name,
        "model_type": model_type,
        "rank": rank,
        "total_params": param_bd["total_trainable"],
        "mlp_params": param_bd["total_mlp"],
        "mlp_pct_total": param_bd["mlp_percentage_total"],
        "mlp_pct_non_emb": param_bd["mlp_percentage_non_embedding"],
        "fp32_mb": param_bd["memory_fp32_mb"],
        "fp16_mb": param_bd["memory_fp16_mb"],
        "overfit_init_loss": overfit_res["initial_loss"],
        "overfit_final_loss": overfit_res["final_loss"],
        "overfit_reduction_pct": overfit_res["loss_reduction_pct"],
        "overfit_time_sec": overfit_res["time_sec"],
        "overfit_succeeded": overfit_res["succeeded"],
        "val_loss": train_res["val_loss"],
        "val_perplexity": train_res["perplexity"],
        "val_accuracy_pct": train_res["val_accuracy_pct"],
        "train_time_sec": train_res["train_time_sec"],
        "train_tok_per_sec": train_res["train_tok_per_sec"],
        "inference_latency_ms": infer_res["inference_latency_ms"],
        "inference_tok_per_sec": infer_res["inference_tok_per_sec"],
    }


def run_all_experiments() -> List[Dict[str, Any]]:
    """Run full controlled Phase 2 experiment suite."""
    specs = [
        ("Baseline SwiGLU (R=1024)", "baseline", 1024),
        ("LowRank Gated (R=256)", "lowrank", 256),
        ("LowRank Gated (R=384)", "lowrank", 384),
        ("LowRank Gated (R=512)", "lowrank", 512),
    ]

    all_results = []
    for name, m_type, rank in specs:
        res = run_single_experiment(name=name, model_type=m_type, rank=rank)
        all_results.append(res)

    # Compute baseline reductions
    base_mlp = all_results[0]["mlp_params"]
    base_total = all_results[0]["total_params"]

    for r in all_results:
        r["mlp_reduction_pct"] = ((base_mlp - r["mlp_params"]) / base_mlp) * 100.0
        r["total_reduction_pct"] = ((base_total - r["total_params"]) / base_total) * 100.0

    # Print summary table
    print("\n" + "=" * 125)
    print("                              ATLAS-PF PHASE 2: FINAL EXPERIMENTAL RESULTS                              ")
    print("=" * 125)
    header = (
        f"{'Model':<25} {'Total Params':>13} {'MLP Params':>11} {'MLP %':>7} {'MLP Reduc %':>12} "
        f"{'FP32 MB':>8} {'Val Loss':>9} {'Perplexity':>11} {'Val Acc %':>10} {'Infer tok/s':>12}"
    )
    print(header)
    print("-" * 125)

    for r in all_results:
        print(
            f"{r['name']:<25} {r['total_params']:>13,} {r['mlp_params']:>11,} {r['mlp_pct_total']:>6.2f}% "
            f"{r['mlp_reduction_pct']:>11.2f}% {r['fp32_mb']:>7.2f}M {r['val_loss']:>9.4f} "
            f"{r['val_perplexity']:>11.2f} {r['val_accuracy_pct']:>9.2f}% {r['inference_tok_per_sec']:>11.1f}"
        )
    print("=" * 125)

    # Save to JSON and CSV
    exp_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "experiments")
    )
    os.makedirs(exp_dir, exist_ok=True)

    json_path = os.path.join(exp_dir, "results_phase2.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved structured experiment results to: {json_path}")

    csv_path = os.path.join(exp_dir, "results_phase2.csv")
    if all_results:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_results[0].keys()))
            writer.writeheader()
            writer.writerows(all_results)
        print(f"Saved CSV experiment results to: {csv_path}")

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run ATLAS-PF Phase 2 FFN experiments."
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["baseline", "lowrank"],
        default="baseline",
        help="Model variant to run",
    )
    parser.add_argument(
        "--rank",
        type=int,
        choices=[256, 384, 512],
        default=256,
        help="Latent rank R for lowrank model",
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Run all 4 model variants in controlled benchmark",
    )
    args = parser.parse_args()

    if args.run_all:
        run_all_experiments()
    else:
        name = (
            "Baseline SwiGLU (R=1024)"
            if args.model == "baseline"
            else f"LowRank Gated (R={args.rank})"
        )
        run_single_experiment(name=name, model_type=args.model, rank=args.rank)
