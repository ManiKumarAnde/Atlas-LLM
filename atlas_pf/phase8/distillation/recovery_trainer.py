"""
ATLAS-PF Phase 8: Teacher-Student Recovery Trainer.

Implements progressive token-budgeted distillation training for compressed 7B LLM students:
- Frozen teacher verification (zero gradients, unchanged weights)
- Trainable student MLP adaptation
- Exact cumulative token accounting
- Progressive token checkpointing (100K, 500K, 1M, 5M, 10M)
- Recovery metric calculation (PPL recovery & benchmark recovery)
- Layer-wise relative L2 representation error tracking (Layer 0, 13, 27)
"""

import copy
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from atlas_pf.phase8.distillation.distillation_loss import DistillationLoss
from atlas_pf.phase8.distillation.dataset_loader import TokenAccountingDataset, collate_pad_batch


def verify_teacher_frozen(teacher: nn.Module) -> bool:
    """Verifies that all teacher parameters have requires_grad=False and zero gradients."""
    for name, param in teacher.named_parameters():
        if param.requires_grad:
            raise ValueError(f"Teacher parameter {name} has requires_grad=True! Teacher must be completely frozen.")
        if param.grad is not None and torch.any(param.grad != 0):
            raise ValueError(f"Teacher parameter {name} has non-zero gradients!")
    return True


def verify_student_trainable(student: nn.Module) -> int:
    """Verifies student has active trainable parameters and returns the trainable count."""
    trainable_count = sum(p.numel() for p in student.parameters() if p.requires_grad)
    if trainable_count == 0:
        raise ValueError("Student has zero trainable parameters!")
    return trainable_count


def compute_normalized_ppl_recovery(
    teacher_ppl: float,
    student_ppl: float,
    zeroshot_ppl: float,
) -> float:
    """
    Computes log-normalized Perplexity Recovery ratio:
        Recovery_PPL = (log(zeroshot_ppl) - log(student_ppl)) / (log(zeroshot_ppl) - log(teacher_ppl))
    
    A value of 1.0 indicates full recovery to teacher perplexity.
    A value of 0.0 indicates no recovery beyond zero-shot baseline.
    """
    if math.isinf(zeroshot_ppl) or zeroshot_ppl > 1e6:
        zeroshot_log = math.log(1e6)
    else:
        zeroshot_log = math.log(max(zeroshot_ppl, 1e-4))

    teacher_log = math.log(max(teacher_ppl, 1e-4))
    student_log = math.log(max(student_ppl, 1e-4))

    denom = zeroshot_log - teacher_log
    if denom <= 1e-6:
        return 0.0

    numer = zeroshot_log - student_log
    recovery = numer / denom
    return float(max(min(recovery, 1.0), 0.0))


def compute_benchmark_recovery(
    teacher_acc: float,
    student_acc: float,
    zeroshot_acc: float,
) -> float:
    """
    Computes accuracy recovery percentage:
        Recovery_Acc = (student_acc - zeroshot_acc) / (teacher_acc - zeroshot_acc)
    """
    denom = teacher_acc - zeroshot_acc
    if denom <= 1e-6:
        return 0.0
    recovery = (student_acc - zeroshot_acc) / denom
    return float(max(min(recovery, 1.0), 0.0))


class RecoveryTrainer:
    """
    Progressive Teacher-Student Recovery Trainer with token milestone checkpointing.
    """

    def __init__(
        self,
        teacher: nn.Module,
        student: nn.Module,
        tokenizer: Any,
        distill_loss: DistillationLoss,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: Optional[Any] = None,
        device: str = "cpu",
        checkpoint_dir: Optional[Path] = None,
        max_grad_norm: float = 1.0,
    ):
        self.teacher = teacher
        self.student = student
        self.tokenizer = tokenizer
        self.distill_loss = distill_loss
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.device = device
        self.checkpoint_dir = checkpoint_dir or Path("checkpoints")
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.max_grad_norm = max_grad_norm

        # Freeze teacher completely
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

        verify_teacher_frozen(self.teacher)
        self.num_trainable_params = verify_student_trainable(self.student)

        self.cumulative_tokens_trained = 0
        self.training_logs: List[Dict[str, Any]] = []
        self.checkpoint_evaluations: List[Dict[str, Any]] = []

    def train_single_step(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, float]:
        """Executes a single distillation step with student backward pass and zero teacher gradient."""
        self.student.train()
        self.optimizer.zero_grad()

        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        labels = batch["labels"].to(self.device)
        batch_tokens = batch.get("batch_tokens", input_ids.numel())

        # 1. Forward pass on frozen teacher (no grad)
        with torch.no_grad():
            teacher_outputs = self.teacher(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            teacher_logits = teacher_outputs.logits

        # 2. Forward pass on student (with grad)
        student_outputs = self.student(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        student_logits = student_outputs.logits

        # 3. Compute Distillation Loss
        total_loss, loss_metrics = self.distill_loss(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            labels=labels,
        )

        # 4. Backward pass on student
        total_loss.backward()

        # 5. Verify teacher remains frozen (0 gradients)
        verify_teacher_frozen(self.teacher)

        # 6. Gradient clipping and optimizer step
        if self.max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.max_grad_norm)

        self.optimizer.step()
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

        self.cumulative_tokens_trained += batch_tokens

        loss_metrics["cumulative_tokens"] = self.cumulative_tokens_trained
        loss_metrics["lr"] = self.optimizer.param_groups[0]["lr"]
        return loss_metrics

    def evaluate_representation_discrepancy(
        self,
        sample_batch: Dict[str, torch.Tensor],
        layers_to_inspect: List[int] = [0, 13, 27],
    ) -> Dict[int, Dict[str, float]]:
        """
        Computes relative L2 representation error between student and teacher MLP outputs
        across designated layers (e.g. 0, 13, 27).
        """
        self.teacher.eval()
        self.student.eval()

        input_ids = sample_batch["input_ids"].to(self.device)
        attention_mask = sample_batch["attention_mask"].to(self.device)

        rep_results: Dict[int, Dict[str, float]] = {}

        with torch.no_grad():
            t_out = self.teacher(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            s_out = self.student(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)

            t_hidden = t_out.hidden_states
            s_hidden = s_out.hidden_states

            for l_idx in layers_to_inspect:
                if l_idx < len(t_hidden) and l_idx < len(s_hidden):
                    h_t = t_hidden[l_idx].float()
                    h_s = s_hidden[l_idx].float()

                    diff_norm = torch.norm(h_s - h_t, p=2, dim=-1)
                    denom_norm = torch.norm(h_t, p=2, dim=-1) + 1e-8
                    rel_err = diff_norm / denom_norm

                    rep_results[l_idx] = {
                        "mean_relative_l2_error": float(rel_err.mean().item()),
                        "median_relative_l2_error": float(rel_err.median().item()),
                        "p90_relative_l2_error": float(torch.quantile(rel_err, 0.90).item()),
                    }

        return rep_results
