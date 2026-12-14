"""
Unit tests for ATLAS-PF Phase 8 Stage 4 Distillation and Recovery Training.
"""

import math
import pytest
import torch
import torch.nn as nn

from atlas_pf.phase8.distillation.dataset_loader import (
    STAGE4_TRAINING_CORPUS,
    STAGE4_VALIDATION_CORPUS,
    TokenAccountingDataset,
    collate_pad_batch,
    get_dataset_metadata,
)
from atlas_pf.phase8.distillation.distillation_loss import DistillationLoss
from atlas_pf.phase8.distillation.recovery_trainer import (
    compute_benchmark_recovery,
    compute_normalized_ppl_recovery,
    verify_student_trainable,
    verify_teacher_frozen,
)
from atlas_pf.phase8.evaluation.validation_prompts_200 import STAGE4_VALIDATION_PROMPTS_200


def test_validation_prompts_200_integrity():
    assert len(STAGE4_VALIDATION_PROMPTS_200) == 200
    categories = [p["category"] for p in STAGE4_VALIDATION_PROMPTS_200]

    assert categories.count("general_knowledge") == 40
    assert categories.count("logical_reasoning") == 40
    assert categories.count("mathematics") == 40
    assert categories.count("python") == 40
    assert categories.count("instruction_following") == 40


def test_dataset_metadata_and_collation():
    meta = get_dataset_metadata()
    assert meta["train_examples_count"] == len(STAGE4_TRAINING_CORPUS)
    assert meta["val_examples_count"] == len(STAGE4_VALIDATION_CORPUS)
    assert "mathematics" in meta["domains"]

    sample_batch = [
        {"input_ids": torch.tensor([10, 20, 30]), "attention_mask": torch.tensor([1, 1, 1]), "labels": torch.tensor([10, 20, 30])},
        {"input_ids": torch.tensor([40, 50]), "attention_mask": torch.tensor([1, 1]), "labels": torch.tensor([40, 50])},
    ]

    collated = collate_pad_batch(sample_batch, pad_token_id=0)
    assert collated["input_ids"].shape == (2, 3)
    assert collated["labels"].shape == (2, 3)
    assert collated["labels"][1, 2].item() == -100  # ignored index


def test_distillation_loss_ce_and_kl():
    loss_fn = DistillationLoss(alpha=0.5, beta=0.5, temperature=2.0)

    student_logits = torch.randn(2, 4, 100, requires_grad=True)
    teacher_logits = torch.randn(2, 4, 100)
    labels = torch.randint(0, 100, (2, 4))

    total_loss, metrics = loss_fn(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        labels=labels,
    )

    assert total_loss > 0.0
    assert "loss_ce" in metrics
    assert "loss_kl" in metrics
    assert "loss_scaled_kl" in metrics
    assert metrics["loss_total"] > 0.0

    # Test backward pass propagates gradients to student
    total_loss.backward()
    assert student_logits.grad is not None
    assert torch.any(student_logits.grad != 0)


def test_teacher_frozen_verification():
    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(10, 10)

    teacher = DummyModel()
    # By default requires_grad is True
    with pytest.raises(ValueError, match="Teacher parameter .* has requires_grad=True"):
        verify_teacher_frozen(teacher)

    # Freeze teacher
    for p in teacher.parameters():
        p.requires_grad = False
    assert verify_teacher_frozen(teacher) is True


def test_recovery_metric_calculations():
    # 1. PPL Recovery
    teacher_ppl = 3.59
    zeroshot_ppl = 10000.0
    half_recovered_ppl = math.exp((math.log(zeroshot_ppl) + math.log(teacher_ppl)) / 2.0)

    rec_ppl_full = compute_normalized_ppl_recovery(teacher_ppl, teacher_ppl, zeroshot_ppl)
    assert pytest.approx(rec_ppl_full, abs=1e-3) == 1.0

    rec_ppl_zero = compute_normalized_ppl_recovery(teacher_ppl, zeroshot_ppl, zeroshot_ppl)
    assert pytest.approx(rec_ppl_zero, abs=1e-3) == 0.0

    rec_ppl_half = compute_normalized_ppl_recovery(teacher_ppl, half_recovered_ppl, zeroshot_ppl)
    assert pytest.approx(rec_ppl_half, abs=1e-2) == 0.5

    # 2. Benchmark Accuracy Recovery
    teacher_acc = 80.0
    zeroshot_acc = 0.0
    student_acc = 40.0
    rec_acc = compute_benchmark_recovery(teacher_acc, student_acc, zeroshot_acc)
    assert pytest.approx(rec_acc, abs=1e-3) == 0.5
