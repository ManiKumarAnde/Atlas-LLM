"""
Phase 5 Controlled Training Harness with Early Stopping & Step Checkpointing.
"""

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
ATLAS_PF_ROOT = Path(__file__).resolve().parent.parent.parent
for p in [str(PROJECT_ROOT), str(ATLAS_PF_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from atlas_pf.data.quality_corpus import format_qa_pair
    from atlas_pf.evaluation.tokenizer import SimpleTokenizer
    from atlas_pf.model.config import ModelConfig
    from atlas_pf.model.transformer import TransformerLM
    from atlas_pf.phase5.src.early_stopping import EarlyStopping
except ImportError:
    from data.quality_corpus import format_qa_pair
    from evaluation.tokenizer import SimpleTokenizer
    from model.config import ModelConfig
    from model.transformer import TransformerLM
    from phase5.src.early_stopping import EarlyStopping


class Phase5Dataset(Dataset):
    """PyTorch Dataset for Phase 5 tokenized Q&A sequences."""
    def __init__(self, data_path: Path, tokenizer: SimpleTokenizer, max_seq_len: int = 256):
        with open(data_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
            
        self.examples = []
        for item in raw_data:
            formatted = format_qa_pair(item["question"], item["answer"])
            token_ids = tokenizer.encode(formatted)
            # Pad or truncate to max_seq_len
            if len(token_ids) > max_seq_len:
                token_ids = token_ids[:max_seq_len]
            else:
                token_ids = token_ids + [0] * (max_seq_len - len(token_ids))
            self.examples.append(torch.tensor(token_ids, dtype=torch.long))
            
    def __len__(self) -> int:
        return len(self.examples)
        
    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.examples[idx]


def build_phase5_model_config(
    model_type: str,
    r: int = 1024,
    fact_r: Optional[int] = None,
    dropout: float = 0.0,
    vocab_size: int = 2000
) -> ModelConfig:
    """Build ModelConfig for Phase 5 models."""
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
            dropout=dropout,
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
            dropout=dropout,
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
            factorization_rank=fact_r if fact_r is not None else 32,
            max_sequence_length=256,
            norm_eps=1e-5,
            dropout=dropout,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def evaluate_val_loss(model: torch.nn.Module, val_loader: DataLoader, device: torch.device) -> Tuple[float, float, float]:
    """Compute validation loss, perplexity, and token accuracy."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct_tokens = 0
    
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            # causal targets
            inputs = batch[:, :-1]
            targets = batch[:, 1:]
            logits, loss = model(inputs, targets=targets)
            
            non_pad = (targets != 0)
            preds = logits.argmax(dim=-1)
            correct_tokens += ((preds == targets) & non_pad).sum().item()
            total_tokens += non_pad.sum().item()
            total_loss += loss.item() * targets.size(0)
            
    avg_loss = total_loss / max(1, len(val_loader.dataset))
    ppl = math.exp(min(20.0, avg_loss))
    acc = (correct_tokens / max(1, total_tokens)) * 100.0
    return round(avg_loss, 4), round(ppl, 2), round(acc, 2)


def train_phase5_model(
    model: torch.nn.Module,
    train_dataset_path: Path,
    val_dataset_path: Path,
    tokenizer: SimpleTokenizer,
    max_steps: int = 3000,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    batch_size: int = 4,
    seed: int = 42,
    patience: int = 5,
    eval_interval: int = 500,
    device: Optional[torch.device] = None
) -> Dict[str, Any]:
    """Execute training loop with step checkpointing and early stopping."""
    torch.manual_seed(seed)
    if device is None:
        device = torch.device("cpu")
    model.to(device)
    
    train_ds = Phase5Dataset(train_dataset_path, tokenizer)
    val_ds = Phase5Dataset(val_dataset_path, tokenizer)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
    early_stopper = EarlyStopping(patience=patience, min_delta=0.005)
    
    step_history: List[Dict[str, Any]] = []
    
    # Evaluate at step 0
    init_val_loss, init_val_ppl, init_val_acc = evaluate_val_loss(model, val_loader, device)
    step_history.append({
        "step": 0,
        "train_loss": 8.0,
        "val_loss": init_val_loss,
        "val_ppl": init_val_ppl,
        "val_acc": init_val_acc
    })
    early_stopper.step(init_val_loss, 0, model)
    
    step = 0
    train_iter = iter(train_loader)
    total_tokens_trained = 0
    start_time = time.time()
    
    while step < max_steps and not early_stopper.early_stop:
        model.train()
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
            
        batch = batch.to(device)
        inputs = batch[:, :-1]
        targets = batch[:, 1:]
        
        optimizer.zero_grad()
        logits, loss = model(inputs, targets=targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        step += 1
        total_tokens_trained += inputs.numel()
        
        if step % eval_interval == 0 or step == max_steps:
            val_loss, val_ppl, val_acc = evaluate_val_loss(model, val_loader, device)
            train_loss = round(loss.item(), 4)
            step_history.append({
                "step": step,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_ppl": val_ppl,
                "val_acc": val_acc
            })
            improved = early_stopper.step(val_loss, step, model)
            print(f"  Step {step:4d}/{max_steps} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.2f} | Improved: {improved}")
            
    elapsed = time.time() - start_time
    train_throughput = round(total_tokens_trained / max(0.001, elapsed), 2)
    
    # Restore best model weights
    if early_stopper.best_state_dict is not None:
        model.load_state_dict(early_stopper.best_state_dict)
        
    return {
        "best_step": early_stopper.best_step,
        "best_val_loss": round(early_stopper.best_loss, 4),
        "best_val_ppl": round(math.exp(min(20.0, early_stopper.best_loss)), 2),
        "total_steps_trained": step,
        "early_stopped": early_stopper.early_stop,
        "overfitting_step": early_stopper.overfitting_step,
        "training_time_sec": round(elapsed, 2),
        "train_throughput_tok_per_sec": train_throughput,
        "step_history": step_history
    }
