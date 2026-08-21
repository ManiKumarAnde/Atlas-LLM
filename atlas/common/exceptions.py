"""
atlas.common.exceptions — DEPRECATED. Use ``atlas.core.exceptions`` instead.
"""
from atlas.core.exceptions import (  # noqa: F401
    AtlasError,
    ConfigValidationError,
    PhaseNotImplementedError,
    TensorShapeError,
)

__all__ = [
    "AtlasError",
    "ConfigValidationError",
    "PhaseNotImplementedError",
    "TensorShapeError",
]
