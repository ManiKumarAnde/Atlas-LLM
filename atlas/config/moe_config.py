"""
atlas.config.moe_config — Mixture of Experts configuration (Phase 4).

This module is a stub. Instantiation raises ``PhaseNotImplementedError``.
Implementation begins in Phase 4.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from atlas.config.base import BaseConfig
from atlas.core.exceptions import PhaseNotImplementedError


@dataclass(frozen=True)
class MoEConfig(BaseConfig):
    """Configuration for Sparse Mixture of Experts layers.

    .. note::
        Not implemented in Phase 0. Available in Phase 4.
    """

    CONFIG_TYPE: ClassVar[str] = "moe"

    def __post_init__(self) -> None:
        raise PhaseNotImplementedError("MoEConfig", target_phase=4)
