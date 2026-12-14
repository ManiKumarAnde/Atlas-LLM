"""
Unit tests for gradient flow, optimization, and training utilities.
"""

import pytest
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


@pytest.fixture
def small_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=500,
        hidden_size=64,
        num_layers=2,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=16,
        ffn_hidden_size=256,
        max_sequence_length=64,
    )


def test_gradient_flow(small_config: ModelConfig) -> None:
    """
    Verify that backpropagation produces non-zero gradients on ALL trainable parameters.
    """
    model = TransformerLM(small_config)
    batch_size, seq_len = 2, 16
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    targets = input_ids.clone()

    model.zero_grad()
    output = model(input_ids=input_ids, targets=targets)
    assert output.loss is not None

    output.loss.backward()

    # Verify every parameter has a valid gradient
    for name, param in model.named_parameters():
        assert param.requires_grad, f"Parameter {name} does not require grad!"
        assert param.grad is not None, f"Parameter {name} has None gradient!"
        grad_norm = param.grad.abs().sum().item()
        assert grad_norm > 0.0, f"Parameter {name} has zero gradient!"


def test_single_train_step(small_config: ModelConfig) -> None:
    """Test executing a single training step."""
    model = TransformerLM(small_config)
    dataset = SyntheticDataset(
        num_samples=4,
        seq_len=16,
        vocab_size=small_config.vocab_size,
        seed=42,
    )
    loader = DataLoader(dataset, batch_size=4)

    train_cfg = TrainingConfig(
        learning_rate=1e-2,
        num_epochs=1,
        max_steps=1,
        device="cpu",
    )
    trainer = Trainer(model=model, train_loader=loader, config=train_cfg)

    batch_x, batch_y = next(iter(loader))
    loss_val = trainer.train_step(batch_x, batch_y)

    assert isinstance(loss_val, float)
    assert loss_val > 0.0
    assert trainer.step == 1
    assert len(trainer.loss_history) == 1


def test_trainer_overfit_small_loop(small_config: ModelConfig) -> None:
    """Test trainer running for several steps and decreasing loss."""
    model = TransformerLM(small_config)
    dataset = SyntheticDataset(
        num_samples=2,
        seq_len=16,
        vocab_size=small_config.vocab_size,
        pattern="repeat_cycle",
        seed=42,
    )
    loader = DataLoader(dataset, batch_size=2)

    train_cfg = TrainingConfig(
        learning_rate=5e-3,
        num_epochs=30,
        device="cpu",
        log_interval=100,
    )
    trainer = Trainer(model=model, train_loader=loader, config=train_cfg)

    summary = trainer.train()

    assert summary["final_loss"] < summary["initial_loss"]
    assert summary["total_steps"] == 30
