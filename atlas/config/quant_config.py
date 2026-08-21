"""
atlas.config.quant_config — Quantization configuration (Phase 5).

This module is a stub. Instantiation raises ``PhaseNotImplementedError``.
Implementation begins in Phase 5.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from atlas.config.base import BaseConfig
from atlas.core.exceptions import PhaseNotImplementedError


@dataclass(frozen=True)
class QuantConfig(BaseConfig):
    """Configuration for quantization.

    .. note::
        Not implemented in Phase 0. Available in Phase 5.
    """

    CONFIG_TYPE: ClassVar[str] = "quant"

    def __post_init__(self) -> None:
        raise PhaseNotImplementedError("QuantConfig", target_phase=5)
