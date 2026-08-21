"""
atlas.common.tensor_spec — DEPRECATED. Use ``atlas.core.tensor_spec`` instead.
"""
from atlas.core.tensor_spec import (  # noqa: F401
    TensorSpec,
    validate_tensor_shape,
    _TensorInfo,
    _ALL_SPECS,
    _SPEC_BY_NAME,
)

__all__ = [
    "TensorSpec",
    "validate_tensor_shape",
]
