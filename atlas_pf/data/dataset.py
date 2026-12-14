"""
Dataset and data loading utilities for ATLAS-PF.
"""

from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset


class SyntheticDataset(Dataset):
    """
    Synthetic token dataset for testing and overfitting sanity checks.

    Generates deterministic repeated patterns or random token sequences.
    """

    def __init__(
        self,
        num_samples: int = 16,
        seq_len: int = 64,
        vocab_size: int = 10000,
        pattern: str = "repeat_cycle",
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size

        torch.manual_seed(seed)

        if pattern == "repeat_cycle":
            cycle_len = min(8, vocab_size - 1)
            base_patterns = torch.randint(
                1, vocab_size, (num_samples, cycle_len), dtype=torch.long
            )
            tiled = base_patterns.repeat(1, (seq_len + 1) // cycle_len + 1)[
                :, : seq_len + 1
            ]
            self.data = tiled
        elif pattern == "random":
            self.data = torch.randint(
                0, vocab_size, (num_samples, seq_len + 1), dtype=torch.long
            )
        else:
            raise ValueError(f"Unknown pattern type: {pattern}")

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample = self.data[idx]
        input_ids = sample[: self.seq_len]
        targets = sample[: self.seq_len]
        return input_ids, targets


class TokenDataset(Dataset):
    """
    Dataset wrapping flat token sequences into fixed-length windows.
    """

    def __init__(self, tokens: torch.Tensor, seq_len: int = 256) -> None:
        super().__init__()
        if tokens.dim() != 1:
            tokens = tokens.flatten()
        self.seq_len = seq_len
        self.num_chunks = max(0, (len(tokens) - 1) // seq_len)
        self.tokens = tokens

    def __len__(self) -> int:
        return self.num_chunks

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_len
        end = start + self.seq_len
        input_ids = self.tokens[start:end]
        targets = self.tokens[start:end]
        return input_ids, targets


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 4,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Create a standard DataLoader for ATLAS-PF training/evaluation."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )
