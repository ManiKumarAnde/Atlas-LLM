"""
atlas.config.training_config — Training pipeline configuration (Phase 2).

This module is a stub. Instantiation raises ``PhaseNotImplementedError``.
Implementation begins in Phase 2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from atlas.config.base import BaseConfig
from atlas.core.exceptions import PhaseNotImplementedError


@dataclass(frozen=True)
class TrainingConfig(BaseConfig):
    """Configuration for the Atlas training pipeline.

    .. note::
        Not implemented in Phase 0. Available in Phase 2.
    """

    CONFIG_TYPE: ClassVar[str] = "training"

    def __post_init__(self) -> None:
        raise PhaseNotImplementedError("TrainingConfig", target_phase=2)
