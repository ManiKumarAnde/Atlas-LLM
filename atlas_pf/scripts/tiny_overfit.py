"""
Tiny Overfitting Sanity Check Script for ATLAS-PF.

Trains the baseline Transformer on a tiny synthetic dataset of repeated sequences
on CPU to verify that gradients, loss, optimizer, and model capacity function correctly.
"""

import argparse
import os
import sys
import time

# Ensure atlas_pf package root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from torch.utils.data import DataLoader

try:
    from data.dataset import SyntheticDataset
    from model.config import ModelConfig
    from model.transformer import TransformerLM
    from training.train import Trainer, TrainingConfig
except ImportError:
    from atlas_pf.data.dataset import SyntheticDataset
    from atlas_pf.model.config import ModelConfig
    from atlas_pf.model.transformer import TransformerLM
    from atlas_pf.training.train import Trainer, TrainingConfig


def run_tiny_overfit(
    num_samples: int = 4,
    seq_len: int = 32,
    steps: int = 150,
    lr: float = 2e-3,
    device: str = "cpu",
) -> dict:
    """Run tiny overfitting sanity check."""
    print("=" * 65)
    print("           ATLAS-PF - TINY OVERFITTING SANITY CHECK               ")
    print("=" * 65)

    # 1. Configuration
    config = ModelConfig(
        vocab_size=1000,  # small vocab for quick overfit
        hidden_size=256,
        num_layers=4,
        num_attention_heads=8,
        num_kv_heads=4,
        head_dim=32,
        ffn_hidden_size=1024,
        max_sequence_length=256,
        norm_eps=1e-5,
    )
    print(f"Model: {config.num_layers} layers, hidden={config.hidden_size}, SwiGLU={config.ffn_hidden_size}")
    print(f"Dataset: {num_samples} sequences, length={seq_len}, vocab={config.vocab_size}")

    # 2. Synthetic tiny dataset
    dataset = SyntheticDataset(
        num_samples=num_samples,
        seq_len=seq_len,
        vocab_size=config.vocab_size,
        pattern="repeat_cycle",
        seed=1337,
    )
    loader = DataLoader(dataset, batch_size=num_samples, shuffle=False)

    # 3. Model & Trainer
    torch.manual_seed(42)
    model = TransformerLM(config)

    train_cfg = TrainingConfig(
        learning_rate=lr,
        weight_decay=0.0,  # no weight decay for pure memorization
        batch_size=num_samples,
        num_epochs=steps,
        max_steps=steps,
        grad_clip=1.0,
        device=device,
        log_interval=max(1, steps // 10),
    )

    trainer = Trainer(model=model, train_loader=loader, config=train_cfg)

    # 4. Record initial loss
    with torch.no_grad():
        for batch_x, batch_y in loader:
            init_out = model(batch_x, batch_y)
            initial_loss = init_out.loss.item()
            break

    print(f"\nInitial Loss (before training): {initial_loss:.4f}")
    print("-" * 65)
    print(f"{'Step':<10} {'Loss':<15} {'Status':<20}")
    print("-" * 65)

    # 5. Run training
    start_time = time.time()
    for step in range(1, steps + 1):
        for batch_x, batch_y in loader:
            loss_val = trainer.train_step(batch_x, batch_y)

        if step % (max(1, steps // 10)) == 0 or step == 1 or step == steps:
            status = "Memorizing..." if loss_val > 0.05 else "Memorized!"
            print(f"{step:<10d} {loss_val:<15.6f} {status:<20}")

    elapsed = time.time() - start_time
    final_loss = loss_val

    # 6. Evaluation check
    overfit_succeeded = final_loss < 0.05
    loss_reduction_pct = ((initial_loss - final_loss) / initial_loss) * 100.0

    print("=" * 65)
    print("OVERFITTING SANITY CHECK RESULTS:")
    print(f"  * Initial Loss        : {initial_loss:.4f}")
    print(f"  * Final Loss          : {final_loss:.6f}")
    print(f"  * Loss Reduction      : {loss_reduction_pct:.2f}%")
    print(f"  * Training Steps      : {steps}")
    print(f"  * Execution Time      : {elapsed:.2f}s ({elapsed/steps*1000:.1f}ms/step)")
    print(f"  * Overfitting Result  : {'PASSED (Converged)' if overfit_succeeded else 'FAILED (Did not converge)'}")
    print("=" * 65)

    return {
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "loss_reduction_pct": loss_reduction_pct,
        "steps": steps,
        "elapsed_seconds": elapsed,
        "succeeded": overfit_succeeded,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run tiny overfitting sanity check for ATLAS-PF."
    )
    parser.add_argument("--steps", type=int, default=150, help="Number of training steps")
    parser.add_argument("--lr", type=float, default=2e-3, help="Learning rate")
    args = parser.parse_args()

    res = run_tiny_overfit(steps=args.steps, lr=args.lr)
    if not res["succeeded"]:
        sys.exit(1)
