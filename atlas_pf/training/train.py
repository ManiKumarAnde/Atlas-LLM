"""
Training loop and trainer for ATLAS-PF baseline Transformer.
"""

from dataclasses import dataclass
import os
import time
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

try:
    from model.config import ModelConfig
    from model.transformer import TransformerLM
except ImportError:
    from atlas_pf.model.config import ModelConfig
    from atlas_pf.model.transformer import TransformerLM


@dataclass
class TrainingConfig:
    """Configuration for training run."""

    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    batch_size: int = 4
    num_epochs: int = 10
    max_steps: Optional[int] = None
    grad_clip: float = 1.0
    device: str = "cpu"
    log_interval: int = 10
    checkpoint_dir: Optional[str] = None
    save_every_epochs: Optional[int] = None


class Trainer:
    """
    Lightweight, CPU-friendly trainer for ATLAS-PF models.
    """

    def __init__(
        self,
        model: TransformerLM,
        train_loader: DataLoader,
        config: TrainingConfig,
        val_loader: Optional[DataLoader] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = torch.device(config.device)
        self.model.to(self.device)

        if optimizer is not None:
            self.optimizer = optimizer
        else:
            self.optimizer = AdamW(
                self.model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
            )

        self.step = 0
        self.epoch = 0
        self.loss_history: List[float] = []

    def train_step(self, input_ids: torch.Tensor, targets: torch.Tensor) -> float:
        """Execute a single training step."""
        self.model.train()
        input_ids = input_ids.to(self.device)
        targets = targets.to(self.device)

        self.optimizer.zero_grad()
        output = self.model(input_ids=input_ids, targets=targets)
        loss = output.loss

        if loss is None:
            raise RuntimeError("Model forward pass did not return a loss tensor.")

        loss.backward()

        if self.config.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.grad_clip
            )

        self.optimizer.step()
        self.step += 1

        loss_val = loss.item()
        self.loss_history.append(loss_val)
        return loss_val

    def train(
        self,
        step_callback: Optional[Callable[[int, float], None]] = None,
    ) -> Dict[str, Any]:
        """
        Run the complete training loop.

        Returns training summary dict.
        """
        start_time = time.time()
        initial_loss: Optional[float] = None
        final_loss: Optional[float] = None

        print(f"Starting training on {self.device} for {self.config.num_epochs} epochs...")

        for epoch in range(1, self.config.num_epochs + 1):
            self.epoch = epoch
            epoch_loss = 0.0
            num_batches = 0

            for input_ids, targets in self.train_loader:
                loss_val = self.train_step(input_ids, targets)

                if initial_loss is None:
                    initial_loss = loss_val

                epoch_loss += loss_val
                num_batches += 1

                if self.step % self.config.log_interval == 0:
                    print(
                        f"Epoch {epoch:02d} | Step {self.step:04d} | "
                        f"Loss: {loss_val:.4f}"
                    )

                if step_callback:
                    step_callback(self.step, loss_val)

                if (
                    self.config.max_steps is not None
                    and self.step >= self.config.max_steps
                ):
                    break

            avg_epoch_loss = epoch_loss / max(num_batches, 1)
            final_loss = avg_epoch_loss

            if (
                self.config.checkpoint_dir
                and self.config.save_every_epochs
                and epoch % self.config.save_every_epochs == 0
            ):
                self.save_checkpoint(
                    os.path.join(
                        self.config.checkpoint_dir, f"checkpoint_epoch_{epoch}.pt"
                    )
                )

            if (
                self.config.max_steps is not None
                and self.step >= self.config.max_steps
            ):
                print(f"Reached max_steps ({self.config.max_steps}), stopping training.")
                break

        elapsed = time.time() - start_time
        print(
            f"Training finished in {elapsed:.2f}s | "
            f"Initial Loss: {initial_loss:.4f} | Final Loss: {final_loss:.4f}"
        )

        return {
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "total_steps": self.step,
            "total_epochs": self.epoch,
            "elapsed_seconds": elapsed,
            "loss_history": self.loss_history,
        }

    def save_checkpoint(self, path: str) -> None:
        """Save model and optimizer checkpoint."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(
            {
                "step": self.step,
                "epoch": self.epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "config": self.model.config.to_dict(),
            },
            path,
        )
        print(f"Saved checkpoint to {path}")

    def load_checkpoint(self, path: str) -> None:
        """Load model and optimizer checkpoint."""
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.step = ckpt.get("step", 0)
        self.epoch = ckpt.get("epoch", 0)
        print(f"Loaded checkpoint from {path} at step {self.step}")
