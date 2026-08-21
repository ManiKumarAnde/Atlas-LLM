"""
atlas.config.architecture_config — Intermediate configuration layer for
neural network architecture.

This class sits between ``BaseConfig`` (generic serialisation infrastructure)
and concrete architecture configs like ``ModelConfig`` (transformer fields).

Purpose
-------
The separation enforces a hard conceptual boundary:

    BaseConfig            — serialisation, versioning, registry protocol
    ArchitectureConfig    — "what the model IS" (pure architecture)
    ModelConfig           — concrete transformer hyperparameters

    RuntimeConfig         — "how the model RUNS" (device, threads, memory)
    TrainingConfig        — "how the model is TRAINED" (lr, batch, optimizer)

Without this layer, ModelConfig would be a sibling of RuntimeConfig,
implying they are equivalent in kind. They are not: architecture configs
describe the neural network structure; runtime configs describe execution
behavior. A model has one architecture but can be run under many runtime
configs.

Future use
----------
If Atlas gains support for multiple architecture families (e.g., encoder-only
or encoder-decoder models), ``ArchitectureConfig`` is the natural base for
all of them. Fields shared across all architecture types (e.g., a
``architecture_family`` discriminator) belong here.

Phase 0 status
--------------
No new fields are added at this level. The class is intentionally lean —
it exists to establish the hierarchy, not to carry data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from atlas.config.base import BaseConfig


@dataclass(frozen=True)
class ArchitectureConfig(BaseConfig):
    """Intermediate configuration base for all neural network architectures.

    Subclass this (not ``BaseConfig`` directly) when defining a config
    that describes a model's structure. This keeps architecture configs
    cleanly separated from runtime and training configs in the hierarchy.

    See the module docstring for the full rationale.
    """

    CONFIG_TYPE: ClassVar[str] = "architecture"

    # No new fields in Phase 0.
    # Future fields shared across all architectures go here.
