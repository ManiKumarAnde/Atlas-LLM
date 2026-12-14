"""
ATLAS-PF Phase 8: Knowledge Distillation Loss Functions.

Implements combined Cross-Entropy and Temperature-Scaled Kullback-Leibler (KL) Divergence:
    L = alpha * CE(student_logits, labels) + beta * (T^2) * KL(student_probs || teacher_probs)

Also supports optional hidden-state / representation alignment loss:
    L_repr = gamma * MSE(student_hidden, teacher_hidden)
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillationLoss(nn.Module):
    """
    Combined Cross-Entropy and Temperature-Scaled KL Divergence Loss for Teacher-Student Distillation.
    
    Supports Top-K Logit Filtering (e.g. Top-512) for high-efficiency CPU computation
    over large vocabularies (>150K tokens).
    """

    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.5,
        temperature: float = 2.0,
        gamma: float = 0.0,
        topk: Optional[int] = 512,
        reduction: str = "batchmean",
    ):
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.temperature = float(temperature)
        self.gamma = float(gamma)
        self.topk = topk
        self.reduction = reduction

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        student_hidden: Optional[torch.Tensor] = None,
        teacher_hidden: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        device = student_logits.device
        vocab_size = student_logits.size(-1)
        metrics: Dict[str, float] = {}

        if student_logits.dim() == 3:
            s_logits_flat = student_logits.view(-1, vocab_size)
        else:
            s_logits_flat = student_logits

        total_loss = torch.tensor(0.0, device=device, dtype=torch.float32)

        # 1. Hard Cross-Entropy Loss
        if labels is not None and self.alpha > 0.0:
            labels_flat = labels.view(-1)
            ce_loss = F.cross_entropy(s_logits_flat.float(), labels_flat, ignore_index=-100)
            total_loss = total_loss + (self.alpha * ce_loss)
            metrics["loss_ce"] = float(ce_loss.detach().item())
        else:
            metrics["loss_ce"] = 0.0

        # 2. Soft KL Divergence Loss
        if teacher_logits is not None and self.beta > 0.0:
            if teacher_logits.dim() == 3:
                t_logits_flat = teacher_logits.view(-1, vocab_size)
            else:
                t_logits_flat = teacher_logits

            T = self.temperature
            t_logits_f = t_logits_flat.float().detach()
            s_logits_f = s_logits_flat.float()

            if self.topk is not None and self.topk < vocab_size:
                # Top-K Logit Selection for memory and speed efficiency
                _, topk_indices = torch.topk(t_logits_f, k=self.topk, dim=-1)
                t_topk = torch.gather(t_logits_f, -1, topk_indices)
                s_topk = torch.gather(s_logits_f, -1, topk_indices)

                log_s_probs = F.log_softmax(s_topk / T, dim=-1)
                t_probs = F.softmax(t_topk / T, dim=-1)
            else:
                log_s_probs = F.log_softmax(s_logits_f / T, dim=-1)
                t_probs = F.softmax(t_logits_f / T, dim=-1)

            kl_loss = F.kl_div(log_s_probs, t_probs, reduction=self.reduction)
            scaled_kl = (T * T) * kl_loss
            total_loss = total_loss + (self.beta * scaled_kl)
            metrics["loss_kl"] = float(kl_loss.detach().item())
            metrics["loss_scaled_kl"] = float(scaled_kl.detach().item())
        else:
            metrics["loss_kl"] = 0.0
            metrics["loss_scaled_kl"] = 0.0

        # 3. Optional Representation MSE
        if self.gamma > 0.0 and student_hidden is not None and teacher_hidden is not None:
            repr_loss = F.mse_loss(student_hidden.float(), teacher_hidden.float().detach())
            total_loss = total_loss + (self.gamma * repr_loss)
            metrics["loss_repr"] = float(repr_loss.detach().item())
        else:
            metrics["loss_repr"] = 0.0

        metrics["loss_total"] = float(total_loss.detach().item())
        return total_loss.to(student_logits.dtype), metrics
