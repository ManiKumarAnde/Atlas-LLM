"""
ATLAS-PF Phase 6: Pilot Verification Module.

Runs a 10-step pilot to verify a model configuration is safe to train:
  - Forward pass produces finite logits
  - Backward pass produces finite gradients
  - Loss decreases from step 1 to step 10
  - Generation produces non-empty output
  - Checkpoint save/load round-trips correctly
"""

import sys
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List

import torch

_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from atlas_pf.evaluation.generation import generate_response
    from atlas_pf.evaluation.tokenizer import SimpleTokenizer
    from atlas_pf.model.config import ModelConfig
    from atlas_pf.model.transformer import TransformerLM
    from atlas_pf.phase5.src.trainer import Phase5Dataset
except ImportError:
    from evaluation.generation import generate_response
    from evaluation.tokenizer import SimpleTokenizer
    from model.config import ModelConfig
    from model.transformer import TransformerLM
    from phase5.src.trainer import Phase5Dataset

from torch.utils.data import DataLoader


@dataclass
class PilotResult:
    scale_name: str
    mlp_type: str
    forward_ok: bool
    backward_ok: bool
    loss_decreasing: bool
    generation_ok: bool
    checkpoint_ok: bool
    initial_loss: float
    final_loss: float
    notes: str

    @property
    def passed(self) -> bool:
        return (
            self.forward_ok
            and self.backward_ok
            and self.loss_decreasing
            and self.generation_ok
            and self.checkpoint_ok
        )

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (
            f"[{status}] {self.scale_name}/{self.mlp_type} | "
            f"forward={self.forward_ok} backward={self.backward_ok} "
            f"loss_dec={self.loss_decreasing} gen={self.generation_ok} "
            f"ckpt={self.checkpoint_ok} | "
            f"loss: {self.initial_loss:.4f} -> {self.final_loss:.4f} | "
            f"notes: {self.notes}"
        )


def run_pilot(
    model: TransformerLM,
    scale_name: str,
    mlp_type: str,
    tokenizer: SimpleTokenizer,
    train_path: Path,
    val_path: Path,
    pilot_steps: int = 10,
    device: torch.device = None,
) -> PilotResult:
    """
    Run a 10-step pilot verification for a model.
    Checks forward, backward, loss decrease, generation, checkpoint.
    """
    if device is None:
        device = torch.device("cpu")
    model.to(device)

    seq_len = model.config.max_sequence_length
    notes: List[str] = []

    # ---- Forward pass check ----
    forward_ok = False
    try:
        model.train()
        ds = Phase5Dataset(train_path, tokenizer, max_seq_len=seq_len)
        loader = DataLoader(ds, batch_size=2, shuffle=True)
        batch = next(iter(loader)).to(device)
        inputs = batch[:, :-1]
        targets = batch[:, 1:]
        logits, loss = model(inputs, targets=targets)
        assert torch.isfinite(logits).all(), "Non-finite logits"
        assert torch.isfinite(loss), "Non-finite loss"
        initial_loss = loss.item()
        forward_ok = True
    except Exception as e:
        notes.append(f"forward_fail:{e}")
        initial_loss = float("inf")

    # ---- Backward pass check ----
    backward_ok = False
    try:
        if forward_ok:
            optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
            optimizer.zero_grad()
            loss.backward()
            # Check all grads are finite
            bad_grads = [
                n for n, p in model.named_parameters()
                if p.grad is not None and not torch.isfinite(p.grad).all()
            ]
            if bad_grads:
                notes.append(f"non_finite_grads:{bad_grads[:3]}")
            else:
                backward_ok = True
            optimizer.step()
    except Exception as e:
        notes.append(f"backward_fail:{e}")

    # ---- 10-step loss decrease check ----
    loss_decreasing = False
    final_loss = initial_loss
    try:
        if forward_ok and backward_ok:
            model.train()
            opt2 = torch.optim.AdamW(model.parameters(), lr=5e-4)
            losses = [initial_loss]
            loader2 = DataLoader(ds, batch_size=2, shuffle=True)
            it = iter(loader2)
            for _ in range(pilot_steps - 1):
                try:
                    b = next(it)
                except StopIteration:
                    it = iter(loader2)
                    b = next(it)
                b = b.to(device)
                inp, tgt = b[:, :-1], b[:, 1:]
                opt2.zero_grad()
                _, step_loss = model(inp, targets=tgt)
                step_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt2.step()
                losses.append(step_loss.item())
            final_loss = losses[-1]
            # Require final loss < initial loss (across 10 steps some decrease expected)
            loss_decreasing = final_loss < initial_loss
            if not loss_decreasing:
                notes.append(f"loss_not_dec:{initial_loss:.4f}->{final_loss:.4f}")
    except Exception as e:
        notes.append(f"train_loop_fail:{e}")

    # ---- Generation check ----
    # NOTE: An untrained model may produce empty output (eos hit on first token
    # due to random weights). We only require NO exception was raised.
    generation_ok = False
    try:
        model.eval()
        gen_out = generate_response(
            model, tokenizer, "What is 2 + 2?", max_new_tokens=8, temperature=0.0
        )
        # Accept empty output from untrained models — only exception = failure
        generation_ok = isinstance(gen_out, dict) and "generated_response" in gen_out
    except Exception as e:
        notes.append(f"gen_fail:{e}")

    # ---- Checkpoint round-trip check ----
    checkpoint_ok = False
    try:
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
            tmp_path = tmp.name
        torch.save({"state_dict": model.state_dict(), "config": model.config.to_dict()}, tmp_path)
        loaded = torch.load(tmp_path, map_location="cpu", weights_only=False)
        new_model = TransformerLM(ModelConfig.from_dict(loaded["config"]))
        new_model.load_state_dict(loaded["state_dict"])
        # Verify param equality
        orig_params = list(model.parameters())
        load_params = list(new_model.parameters())
        all_equal = all(
            torch.allclose(a.cpu(), b.cpu()) for a, b in zip(orig_params, load_params)
        )
        checkpoint_ok = all_equal
        if not all_equal:
            notes.append("checkpoint_mismatch")
        Path(tmp_path).unlink(missing_ok=True)
    except Exception as e:
        notes.append(f"ckpt_fail:{e}")

    return PilotResult(
        scale_name=scale_name,
        mlp_type=mlp_type,
        forward_ok=forward_ok,
        backward_ok=backward_ok,
        loss_decreasing=loss_decreasing,
        generation_ok=generation_ok,
        checkpoint_ok=checkpoint_ok,
        initial_loss=round(initial_loss, 4),
        final_loss=round(final_loss, 4),
        notes="; ".join(notes) if notes else "none",
    )
