"""
atlas.config.runtime_config — CPU inference runtime configuration (Phase 3).

This module is a stub. Instantiation raises ``PhaseNotImplementedError``.
Implementation begins in Phase 3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from atlas.config.base import BaseConfig
from atlas.core.exceptions import PhaseNotImplementedError


@dataclass(frozen=True)
class RuntimeConfig(BaseConfig):
    """Configuration for the Atlas CPU inference runtime.

    .. note::
        Not implemented in Phase 0. Available in Phase 3.
    """

    CONFIG_TYPE: ClassVar[str] = "runtime"

    def __post_init__(self) -> None:
        raise PhaseNotImplementedError("RuntimeConfig", target_phase=3)
