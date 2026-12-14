"""
ATLAS-PF Phase 6: Training Harness with Cosine LR Decay and Token Tracking.

Reuses Phase 5 infrastructure (Phase5Dataset, EarlyStopping) by import.
Adds: cosine LR schedule, training-token tracking, checkpoint saving.
"""

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parent.parent.parent.parent
for _p in [str(_ROOT), str(_ROOT / "atlas_pf")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from atlas_pf.evaluation.tokenizer import SimpleTokenizer
    from atlas_pf.model.transformer import TransformerLM
    from atlas_pf.phase5.src.early_stopping import EarlyStopping
    from atlas_pf.phase5.src.trainer import Phase5Dataset
except ImportError:
    from evaluation.tokenizer import SimpleTokenizer
    from model.transformer import TransformerLM
    from phase5.src.early_stopping import EarlyStopping
    from phase5.src.trainer import Phase5Dataset


def _evaluate_val_loss(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> tuple:
    """Compute validation loss, perplexity, and token accuracy."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct_tokens = 0

    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            inputs  = batch[:, :-1]
            targets = batch[:, 1:]
            logits, loss = model(inputs, targets=targets)
            non_pad = (targets != 0)
            preds = logits.argmax(dim=-1)
            correct_tokens += ((preds == targets) & non_pad).sum().item()
            total_tokens   += non_pad.sum().item()
            total_loss     += loss.item() * targets.size(0)

    avg_loss = total_loss / max(1, len(val_loader.dataset))
    ppl = math.exp(min(20.0, avg_loss))
    acc = (correct_tokens / max(1, total_tokens)) * 100.0
    return round(avg_loss, 4), round(ppl, 2), round(acc, 2)


def train_phase6_model(
    model: torch.nn.Module,
    scale_name: str,
    mlp_type: str,
    train_dataset_path: Path,
    val_dataset_path: Path,
    tokenizer: SimpleTokenizer,
    checkpoint_dir: Path,
    max_steps: int = 800,
    lr: float = 5e-4,
    lr_min: float = 1e-5,
    weight_decay: float = 0.01,
    batch_size: int = 4,
    seed: int = 42,
    patience: int = 4,
    eval_interval: int = 100,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Train a Phase 6 model with cosine LR decay and token tracking.

    Args:
        model: Instantiated TransformerLM
        scale_name: e.g. 'Small', 'Medium', 'Large', 'XL'
        mlp_type: e.g. 'dense_swiglu', 'lowrank_gated', 'factorized_gated'
        train_dataset_path: Path to training JSON
        val_dataset_path:   Path to validation JSON
        tokenizer:          Phase 5 SimpleTokenizer
        checkpoint_dir:     Where to save best-val checkpoint
        max_steps:          Training step budget
        lr:                 Initial learning rate (default 5e-4 per Phase 5 best)
        lr_min:             Cosine decay floor
        weight_decay:       AdamW weight decay
        batch_size:         Mini-batch size
        seed:               Random seed
        patience:           Early stopping patience (in eval intervals)
        eval_interval:      Steps between val evaluations
        device:             CPU/CUDA device

    Returns:
        Dict with: best_step, best_val_loss, best_val_ppl, total_steps_trained,
                   early_stopped, training_time_sec, train_throughput_tok_per_sec,
                   total_tokens_trained, step_history
    """
    torch.manual_seed(seed)
    if device is None:
        device = torch.device("cpu")
    model.to(device)

    seq_len = model.config.max_sequence_length
    train_ds = Phase5Dataset(train_dataset_path, tokenizer, max_seq_len=seq_len)
    val_ds   = Phase5Dataset(val_dataset_path,   tokenizer, max_seq_len=seq_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  drop_last=False)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, drop_last=False)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95)
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=max_steps, eta_min=lr_min)
    early_stopper = EarlyStopping(patience=patience, min_delta=0.005)

    step_history: List[Dict[str, Any]] = []

    # Step 0 evaluation
    init_val_loss, init_val_ppl, init_val_acc = _evaluate_val_loss(model, val_loader, device)
    step_history.append({
        "step": 0, "train_loss": None, "val_loss": init_val_loss,
        "val_ppl": init_val_ppl, "val_acc": init_val_acc,
        "lr": lr, "tokens": 0,
    })
    early_stopper.step(init_val_loss, 0, model)
    print(f"  Step     0/{max_steps} | Val Loss: {init_val_loss:.4f} | Val PPL: {init_val_ppl:.2f}", flush=True)

    step = 0
    total_tokens = 0
    train_iter = iter(train_loader)
    start_time = time.time()
    last_train_loss = None

    while step < max_steps and not early_stopper.early_stop:
        model.train()
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        batch = batch.to(device)
        inputs  = batch[:, :-1]
        targets = batch[:, 1:]

        optimizer.zero_grad()
        logits, loss = model(inputs, targets=targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        step += 1
        total_tokens += inputs.numel()
        last_train_loss = round(loss.item(), 4)

        if step % eval_interval == 0 or step == max_steps:
            val_loss, val_ppl, val_acc = _evaluate_val_loss(model, val_loader, device)
            current_lr = round(scheduler.get_last_lr()[0], 7)
            improved = early_stopper.step(val_loss, step, model)

            step_history.append({
                "step": step,
                "train_loss": last_train_loss,
                "val_loss": val_loss,
                "val_ppl": val_ppl,
                "val_acc": val_acc,
                "lr": current_lr,
                "tokens": total_tokens,
            })
            print(
                f"  Step {step:5d}/{max_steps} | Train: {last_train_loss:.4f} | "
                f"Val: {val_loss:.4f} | PPL: {val_ppl:.2f} | "
                f"LR: {current_lr:.2e} | Tokens: {total_tokens:,} | Improved: {improved}",
                flush=True
            )

    elapsed = time.time() - start_time
    throughput = round(total_tokens / max(0.001, elapsed), 1)

    # Restore best model
    if early_stopper.best_state_dict is not None:
        model.load_state_dict(early_stopper.best_state_dict)

    # Save checkpoint
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = f"{scale_name}_{mlp_type}_seed{seed}_best.pt"
    ckpt_path = checkpoint_dir / ckpt_name
    torch.save({
        "scale_name": scale_name,
        "mlp_type": mlp_type,
        "seed": seed,
        "best_step": early_stopper.best_step,
        "best_val_loss": early_stopper.best_loss,
        "state_dict": model.state_dict(),
        "config": model.config.to_dict(),
    }, ckpt_path)

    return {
        "scale_name":              scale_name,
        "mlp_type":                mlp_type,
        "seed":                    seed,
        "best_step":               early_stopper.best_step,
        "best_val_loss":           round(early_stopper.best_loss, 4),
        "best_val_ppl":            round(math.exp(min(20.0, early_stopper.best_loss)), 2),
        "total_steps_trained":     step,
        "total_tokens_trained":    total_tokens,
        "early_stopped":           early_stopper.early_stop,
        "training_time_sec":       round(elapsed, 2),
        "train_throughput_tok_per_sec": throughput,
        "step_history":            step_history,
        "checkpoint_path":         str(ckpt_path),
    }
