"""
ATLAS-PF Phase 7: Lightweight Recovery Training via Knowledge Distillation.

Trains the compressed student model to match the probability distribution
and representations of the frozen pretrained dense teacher model.
"""

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import PreTrainedModel, PreTrainedTokenizer


class DistillationDataset(torch.utils.data.Dataset):
    def __init__(self, json_path: Path, tokenizer: PreTrainedTokenizer, max_length: int = 256):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.examples = []
        for item in data:
            text = item.get("text", "")
            if not text and "question" in item and "answer" in item:
                text = f"Question: {item['question']}\nAnswer: {item['answer']}"
            if text:
                enc = tokenizer(text, truncation=True, max_length=max_length, padding="max_length", return_tensors="pt")
                self.examples.append(enc.input_ids[0])

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


def run_distillation_recovery(
    student_model: PreTrainedModel,
    teacher_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    distill_corpus_path: Path,
    max_steps: int = 100,
    batch_size: int = 2,
    lr: float = 2e-4,
    temperature: float = 2.0,
    alpha: float = 0.5,
    seed: int = 42,
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Executes teacher-student distillation recovery on the compressed model.
    """
    torch.manual_seed(seed)

    student_model.train()
    student_model.to(device)

    teacher_model.eval()
    teacher_model.to(device)

    # Freeze teacher weights completely
    for param in teacher_model.parameters():
        param.requires_grad = False

    dataset = DistillationDataset(distill_corpus_path, tokenizer, max_length=128)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = AdamW(student_model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=max_steps, eta_min=1e-6)

    step_history: List[Dict[str, Any]] = []
    step = 0
    total_tokens = 0
    loader_iter = iter(loader)

    start_time = time.time()

    while step < max_steps:
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            batch = next(loader_iter)

        input_ids = batch.to(device)
        labels = input_ids.clone()

        # Teacher forward pass (no grad)
        with torch.no_grad():
            teacher_outputs = teacher_model(input_ids)
            teacher_logits = teacher_outputs.logits

        # Student forward pass
        student_outputs = student_model(input_ids, labels=labels)
        student_logits = student_outputs.logits
        ce_loss = student_outputs.loss

        # Distillation KL Divergence Loss
        # Shift so we compare next-token predictions
        shift_student = student_logits[..., :-1, :].contiguous().view(-1, student_logits.size(-1))
        shift_teacher = teacher_logits[..., :-1, :].contiguous().view(-1, teacher_logits.size(-1))

        kl_loss = F.kl_div(
            F.log_softmax(shift_student / temperature, dim=-1),
            F.softmax(shift_teacher / temperature, dim=-1),
            reduction="batchmean"
        ) * (temperature ** 2)

        total_loss = alpha * ce_loss + (1.0 - alpha) * kl_loss

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(student_model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        step += 1
        num_tokens = input_ids.numel()
        total_tokens += num_tokens

        if step % 20 == 0 or step == max_steps:
            step_history.append({
                "step": step,
                "total_loss": round(total_loss.item(), 4),
                "ce_loss": round(ce_loss.item(), 4),
                "kl_loss": round(kl_loss.item(), 4),
                "lr": round(scheduler.get_last_lr()[0], 7),
                "tokens": total_tokens
            })
            print(f"    Distill Step {step:3d}/{max_steps} | Loss: {total_loss.item():.4f} (CE: {ce_loss.item():.4f}, KL: {kl_loss.item():.4f}) | Tokens: {total_tokens:,}", flush=True)

    elapsed = time.time() - start_time

    return {
        "final_loss": round(total_loss.item(), 4),
        "total_steps": step,
        "total_tokens_trained": total_tokens,
        "training_time_sec": round(elapsed, 2),
        "step_history": step_history
    }
