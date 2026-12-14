"""
Early Stopping Manager for ATLAS-PF Phase 5.
Monitors validation loss with configurable patience to prevent model overfitting.
"""

from typing import Any, Dict, Optional
import copy
import torch


class EarlyStopping:
    """Early stopping monitor based on validation loss."""
    def __init__(self, patience: int = 5, min_delta: float = 0.001, mode: str = "min"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score: Optional[float] = None
        self.best_step: int = 0
        self.counter: int = 0
        self.early_stop: bool = False
        self.best_state_dict: Optional[Dict[str, Any]] = None
        self.overfitting_step: Optional[int] = None
        
    def step(self, val_loss: float, current_step: int, model: Optional[torch.nn.Module] = None) -> bool:
        """Update monitor with latest validation loss. Returns True if improved."""
        score = -val_loss if self.mode == "min" else val_loss
        
        if self.best_score is None:
            self.best_score = score
            self.best_step = current_step
            if model is not None:
                self.best_state_dict = copy.deepcopy(model.state_dict())
            return True
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                if self.overfitting_step is None:
                    self.overfitting_step = current_step
            return False
        else:
            self.best_score = score
            self.best_step = current_step
            self.counter = 0
            if model is not None:
                self.best_state_dict = copy.deepcopy(model.state_dict())
            return True

    @property
    def best_loss(self) -> float:
        """Return the best recorded validation loss."""
        if self.best_score is None:
            return float("inf")
        return -self.best_score if self.mode == "min" else self.best_score
