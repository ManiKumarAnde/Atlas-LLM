"""
atlas.common — DEPRECATED. Use ``atlas.core`` instead.

This package is retained as a compatibility shim only.
All canonical content has moved to ``atlas.core``.

    atlas.common.exceptions   →  atlas.core.exceptions
    atlas.common.tensor_spec  →  atlas.core.tensor_spec
    atlas.common.types        →  atlas.core.types

Do NOT import from ``atlas.common`` in new code.
"""

import warnings

warnings.warn(
    "atlas.common is deprecated and will be removed in a future version. "
    "Import from atlas.core instead.",
    DeprecationWarning,
    stacklevel=2,
)
