"""
atlas.model.weight_loader — Checkpoint loading & parameter mapping for Qwen3-4B.

This module provides the official checkpoint ingestion and parameter translation
layer between Hugging Face / Qwen3-4B safetensors checkpoints and the Atlas
``AtlasTransformer`` architecture.

Verified Qwen3-4B Checkpoint Layout
-----------------------------------
Source: official Qwen3-4B safetensors index (retrieved 2026-08-20)
Total checkpoint parameters: 398 (36 layers × 11 layer params + 2 global params).

Mapping Specification:
  Qwen3 Checkpoint Key                     →  Atlas Parameter Name
  -------------------------------------------------------------------------
  model.embed_tokens.weight                 →  embedding._embedding.weight
  model.layers.{i}.input_layernorm.weight   →  layers.{i}.attn_norm.weight
  model.layers.{i}.self_attn.q_proj.weight  →  layers.{i}.attn.q_proj.weight
  model.layers.{i}.self_attn.k_proj.weight  →  layers.{i}.attn.k_proj.weight
  model.layers.{i}.self_attn.v_proj.weight  →  layers.{i}.attn.v_proj.weight
  model.layers.{i}.self_attn.q_norm.weight  →  layers.{i}.attn.q_norm.weight
  model.layers.{i}.self_attn.k_norm.weight  →  layers.{i}.attn.k_norm.weight
  model.layers.{i}.self_attn.o_proj.weight  →  layers.{i}.attn.o_proj.weight
  model.layers.{i}.post_attention_layernorm.weight → layers.{i}.mlp_norm.weight
  model.layers.{i}.mlp.gate_proj.weight     →  layers.{i}.mlp.gate_proj.weight
  model.layers.{i}.mlp.up_proj.weight       →  layers.{i}.mlp.up_proj.weight
  model.layers.{i}.mlp.down_proj.weight     →  layers.{i}.mlp.down_proj.weight
  model.norm.weight                         →  norm.weight
  lm_head.weight (if present)               →  lm_head.weight (tied to embedding)

Weight Tying Handling:
  In Qwen3-4B safetensors, ``lm_head.weight`` is omitted from the file because
  ``tie_word_embeddings = true``. When loading into Atlas (where ``tie_embeddings=True``),
  loading ``model.embed_tokens.weight`` automatically updates the tied ``lm_head.weight``
  parameter since they share the same ``nn.Parameter`` object.
"""

from __future__ import annotations

import gc
import json
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from atlas.core.exceptions import AtlasError

if TYPE_CHECKING:
    from atlas.model.transformer import AtlasTransformer


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class WeightLoadingError(AtlasError):
    """Base exception for weight loading errors."""


class InsufficientMemoryError(WeightLoadingError):
    """Raised when available system RAM is insufficient to safely load checkpoint."""


class ParameterShapeMismatchError(WeightLoadingError):
    """Raised when a checkpoint tensor's shape differs from the model parameter."""

    def __init__(
        self,
        param_name: str,
        checkpoint_shape: tuple[int, ...],
        model_shape: tuple[int, ...],
    ) -> None:
        self.param_name = param_name
        self.checkpoint_shape = checkpoint_shape
        self.model_shape = model_shape
        super().__init__(
            f"Shape mismatch for parameter '{param_name}': "
            f"checkpoint has shape {list(checkpoint_shape)}, "
            f"model expects {list(model_shape)}."
        )


class MissingParameterError(WeightLoadingError):
    """Raised when required model parameters are absent from checkpoint."""


class UnexpectedParameterError(WeightLoadingError):
    """Raised when checkpoint contains unmapped parameters in strict mode."""


# ---------------------------------------------------------------------------
# Compatibility Report
# ---------------------------------------------------------------------------

@dataclass
class CompatibilityReport:
    """Detailed report on checkpoint parameter compatibility."""

    total_checkpoint_params: int = 0
    total_model_params: int = 0
    matched_params: list[str] = field(default_factory=list)
    missing_params: list[str] = field(default_factory=list)
    unexpected_params: list[str] = field(default_factory=list)
    shape_mismatches: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = field(default_factory=list)
    tied_weights_verified: bool = False
    checkpoint_dtypes: dict[str, str] = field(default_factory=dict)

    @property
    def is_compatible(self) -> bool:
        """True if all required parameters match with zero shape discrepancies."""
        return len(self.missing_params) == 0 and len(self.shape_mismatches) == 0

    def summary(self) -> str:
        """Human-readable report summary."""
        lines = [
            "=== Atlas Qwen3-4B Checkpoint Compatibility Report ===",
            f"Total checkpoint parameters: {self.total_checkpoint_params}",
            f"Total model parameters:      {self.total_model_params}",
            f"Matched parameters:          {len(self.matched_params)}",
            f"Missing required parameters: {len(self.missing_params)}",
            f"Unexpected parameters:       {len(self.unexpected_params)}",
            f"Shape mismatches:            {len(self.shape_mismatches)}",
            f"Tied weights verified:       {self.tied_weights_verified}",
            f"Overall status:              {'COMPATIBLE' if self.is_compatible else 'INCOMPATIBLE'}",
        ]
        if self.shape_mismatches:
            lines.append("\nShape Mismatches:")
            for name, ckpt_s, mdl_s in self.shape_mismatches:
                lines.append(f"  - {name}: checkpoint {ckpt_s} vs model {mdl_s}")
        if self.missing_params:
            lines.append(f"\nMissing Parameters ({len(self.missing_params)}):")
            for name in self.missing_params[:10]:
                lines.append(f"  - {name}")
            if len(self.missing_params) > 10:
                lines.append(f"  ... and {len(self.missing_params) - 10} more")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Name Mapping Functions
# ---------------------------------------------------------------------------

_LAYER_MAP = {
    "input_layernorm.weight": "attn_norm.weight",
    "self_attn.q_proj.weight": "attn.q_proj.weight",
    "self_attn.k_proj.weight": "attn.k_proj.weight",
    "self_attn.v_proj.weight": "attn.v_proj.weight",
    "self_attn.q_norm.weight": "attn.q_norm.weight",
    "self_attn.k_norm.weight": "attn.k_norm.weight",
    "self_attn.o_proj.weight": "attn.o_proj.weight",
    "post_attention_layernorm.weight": "mlp_norm.weight",
    "mlp.gate_proj.weight": "mlp.gate_proj.weight",
    "mlp.up_proj.weight": "mlp.up_proj.weight",
    "mlp.down_proj.weight": "mlp.down_proj.weight",
}

_REVERSE_LAYER_MAP = {v: k for k, v in _LAYER_MAP.items()}


def map_qwen_to_atlas_name(qwen_name: str) -> str | None:
    """Map a Hugging Face Qwen3 checkpoint parameter name to an Atlas parameter name."""
    if qwen_name == "model.embed_tokens.weight":
        return "embedding._embedding.weight"
    if qwen_name == "model.norm.weight":
        return "norm.weight"
    if qwen_name == "lm_head.weight":
        return "lm_head.weight"

    m = re.match(r"^model\.layers\.(\d+)\.(.*)$", qwen_name)
    if m:
        layer_idx, comp = m.groups()
        if comp in _LAYER_MAP:
            return f"layers.{layer_idx}.{_LAYER_MAP[comp]}"

    return None


def map_atlas_to_qwen_name(atlas_name: str) -> str | None:
    """Map an Atlas parameter name to a Hugging Face Qwen3 checkpoint parameter name."""
    if atlas_name in ("embedding._embedding.weight", "embedding.weight"):
        return "model.embed_tokens.weight"
    if atlas_name == "norm.weight":
        return "model.norm.weight"
    if atlas_name == "lm_head.weight":
        return "lm_head.weight"

    m = re.match(r"^layers\.(\d+)\.(.*)$", atlas_name)
    if m:
        layer_idx, comp = m.groups()
        if comp in _REVERSE_LAYER_MAP:
            return f"model.layers.{layer_idx}.{_REVERSE_LAYER_MAP[comp]}"

    return None


# ---------------------------------------------------------------------------
# Safetensors Header Parser (Zero RAM Allocation)
# ---------------------------------------------------------------------------

def read_safetensors_header(file_path: str | Path) -> dict[str, Any]:
    """Read the JSON header from a local safetensors file without loading tensor data."""
    with open(file_path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header_bytes = f.read(header_len)
        return json.loads(header_bytes.decode("utf-8"))


# ---------------------------------------------------------------------------
# Checkpoint Compatibility Validator
# ---------------------------------------------------------------------------

def validate_checkpoint_compatibility(
    checkpoint_shapes: dict[str, tuple[tuple[int, ...], str | torch.dtype]],
    model: "AtlasTransformer" | dict[str, tuple[int, ...]],
) -> CompatibilityReport:
    """Validate parameter name and shape compatibility without loading full weights into RAM."""
    if isinstance(model, dict):
        model_shapes = model
        is_tied = True
    else:
        model_shapes = {name: tuple(param.shape) for name, param in model.named_parameters()}
        is_tied = model.config.tie_embeddings

    report = CompatibilityReport()
    report.total_checkpoint_params = len(checkpoint_shapes)
    report.total_model_params = len(model_shapes)

    model_matched = set()

    for qwen_name, (ckpt_shape, ckpt_dtype) in checkpoint_shapes.items():
        report.checkpoint_dtypes[qwen_name] = str(ckpt_dtype)
        atlas_name = map_qwen_to_atlas_name(qwen_name)
        if atlas_name is None:
            report.unexpected_params.append(qwen_name)
            continue

        actual_model_name = atlas_name
        if actual_model_name not in model_shapes and atlas_name == "embedding._embedding.weight":
            if "embedding.weight" in model_shapes:
                actual_model_name = "embedding.weight"

        if actual_model_name not in model_shapes:
            report.unexpected_params.append(qwen_name)
            continue

        model_shape = model_shapes[actual_model_name]
        if tuple(ckpt_shape) != tuple(model_shape):
            report.shape_mismatches.append((atlas_name, tuple(ckpt_shape), tuple(model_shape)))
        else:
            report.matched_params.append(atlas_name)
            model_matched.add(actual_model_name)

    for model_name, shape in model_shapes.items():
        if model_name in model_matched:
            continue
        if is_tied and model_name == "lm_head.weight":
            continue
        report.missing_params.append(model_name)

    report.tied_weights_verified = is_tied
    return report


# ---------------------------------------------------------------------------
# Weight Loader
# ---------------------------------------------------------------------------

def _load_from_dict(
    model: "AtlasTransformer",
    state_dict: dict[str, torch.Tensor],
    strict: bool = True,
    target_dtype: torch.dtype | None = None,
) -> CompatibilityReport:
    """Load weights directly from an in-memory state dictionary."""
    model_params = dict(model.named_parameters())
    checkpoint_shapes = {k: (tuple(v.shape), v.dtype) for k, v in state_dict.items()}

    report = validate_checkpoint_compatibility(checkpoint_shapes, model)

    if strict and report.shape_mismatches:
        name, ckpt_s, mdl_s = report.shape_mismatches[0]
        raise ParameterShapeMismatchError(name, ckpt_s, mdl_s)

    if strict and report.missing_params:
        raise MissingParameterError(
            f"Missing {len(report.missing_params)} required parameters: {report.missing_params[:5]}"
        )

    if strict and report.unexpected_params:
        raise UnexpectedParameterError(
            f"Found {len(report.unexpected_params)} unexpected parameters: {report.unexpected_params[:5]}"
        )

    with torch.no_grad():
        for qwen_name, tensor in state_dict.items():
            atlas_name = map_qwen_to_atlas_name(qwen_name)
            if atlas_name is None:
                continue

            target_param_name = atlas_name
            if target_param_name not in model_params and atlas_name == "embedding._embedding.weight":
                if "embedding.weight" in model_params:
                    target_param_name = "embedding.weight"

            if target_param_name in model_params:
                param = model_params[target_param_name]
                if param.shape != tensor.shape:
                    raise ParameterShapeMismatchError(target_param_name, tuple(tensor.shape), tuple(param.shape))

                data = tensor.to(dtype=target_dtype) if target_dtype is not None else tensor
                param.copy_(data)

    if model.config.tie_embeddings:
        assert model.lm_head.weight is model.embedding.weight, (
            "Weight tying invariant violated: lm_head.weight is not embedding.weight!"
        )
        report.tied_weights_verified = True

    return report


def _load_from_safetensors_shards(
    model: "AtlasTransformer",
    shard_paths: list[Path],
    strict: bool = True,
    target_dtype: torch.dtype | None = None,
) -> CompatibilityReport:
    """Load weights shard-by-shard from local safetensors files to minimize peak RAM."""
    import safetensors.torch

    model_params = dict(model.named_parameters())

    # 1. Header validation across all shards first
    all_shapes: dict[str, tuple[tuple[int, ...], str]] = {}
    for p in shard_paths:
        hdr = read_safetensors_header(p)
        for k, v in hdr.items():
            if k != "__metadata__":
                all_shapes[k] = (tuple(v["shape"]), v["dtype"])

    report = validate_checkpoint_compatibility(all_shapes, model)
    if strict and report.shape_mismatches:
        name, ckpt_s, mdl_s = report.shape_mismatches[0]
        raise ParameterShapeMismatchError(name, ckpt_s, mdl_s)
    if strict and report.missing_params:
        raise MissingParameterError(
            f"Missing {len(report.missing_params)} required parameters: {report.missing_params[:5]}"
        )
    if strict and report.unexpected_params:
        raise UnexpectedParameterError(
            f"Found {len(report.unexpected_params)} unexpected parameters: {report.unexpected_params[:5]}"
        )

    # 2. Sequential shard loading
    with torch.no_grad():
        for shard_file in shard_paths:
            shard_dict = safetensors.torch.load_file(str(shard_file))
            for qwen_name, tensor in shard_dict.items():
                atlas_name = map_qwen_to_atlas_name(qwen_name)
                if atlas_name is None:
                    continue

                target_name = atlas_name
                if target_name not in model_params and atlas_name == "embedding._embedding.weight":
                    if "embedding.weight" in model_params:
                        target_name = "embedding.weight"

                if target_name in model_params:
                    param = model_params[target_name]
                    data = tensor.to(dtype=target_dtype) if target_dtype is not None else tensor
                    param.copy_(data)

            del shard_dict
            gc.collect()

    if model.config.tie_embeddings:
        assert model.lm_head.weight is model.embedding.weight
        report.tied_weights_verified = True

    return report


def load_qwen3_weights(
    model: "AtlasTransformer",
    checkpoint_or_state_dict: dict[str, torch.Tensor] | str | Path,
    strict: bool = True,
    target_dtype: torch.dtype | None = None,
) -> CompatibilityReport:
    """Load Qwen3 weights into an AtlasTransformer instance from state dict, local dir, or HF repo.

    Parameters
    ----------
    model:
        Target ``AtlasTransformer`` model.
    checkpoint_or_state_dict:
        State dictionary, path to local checkpoint folder with safetensors, or HF repo ID.
    strict:
        If True, raises on missing/unexpected parameters or shape mismatches.
    target_dtype:
        Optional dtype to cast weights (e.g. torch.float32 or torch.bfloat16).

    Returns
    -------
    CompatibilityReport:
        Detailed result report.
    """
    # Case A: In-memory state dict
    if isinstance(checkpoint_or_state_dict, dict):
        return _load_from_dict(
            model=model,
            state_dict=checkpoint_or_state_dict,
            strict=strict,
            target_dtype=target_dtype,
        )

    # Case B: Local directory path
    path = Path(checkpoint_or_state_dict)
    if path.is_dir():
        safetensors_files = sorted(list(path.glob("*.safetensors")))
        if safetensors_files:
            return _load_from_safetensors_shards(
                model=model,
                shard_paths=safetensors_files,
                strict=strict,
                target_dtype=target_dtype,
            )
        bin_files = sorted(list(path.glob("*.bin"))) + sorted(list(path.glob("*.pt")))
        if bin_files:
            combined_sd = {}
            for bf in bin_files:
                combined_sd.update(torch.load(bf, map_location="cpu"))
            return _load_from_dict(model, combined_sd, strict=strict, target_dtype=target_dtype)

    if path.is_file() and path.suffix == ".safetensors":
        return _load_from_safetensors_shards(
            model=model,
            shard_paths=[path],
            strict=strict,
            target_dtype=target_dtype,
        )

    # Case C: Hugging Face repository ID (e.g. "Qwen/Qwen3-4B")
    repo_id = str(checkpoint_or_state_dict)
    try:
        from huggingface_hub import snapshot_download

        local_dir = snapshot_download(
            repo_id=repo_id,
            allow_patterns=["*.safetensors", "model.safetensors.index.json", "config.json"],
        )
        return load_qwen3_weights(
            model=model,
            checkpoint_or_state_dict=Path(local_dir),
            strict=strict,
            target_dtype=target_dtype,
        )
    except Exception as e:
        raise WeightLoadingError(f"Failed to fetch or load weights from '{repo_id}': {e}") from e
