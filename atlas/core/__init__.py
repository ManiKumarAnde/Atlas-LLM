"""
atlas.core — Shared infrastructure for the entire Atlas framework.

Contains:
  - exceptions:   Project-wide exception hierarchy (Phase 0)
  - tensor_spec:  Frozen tensor layout conventions (Phase 0)
  - types:        Project-wide type aliases and enums (Phase 0)

Import from here (not ``atlas.common``) in all code:

    from atlas.core.exceptions import AtlasError, TensorShapeError
    from atlas.core.tensor_spec import TensorSpec, validate_tensor_shape
    from atlas.core.types import ...  # (available from Phase 1)
"""
