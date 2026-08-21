"""
atlas.core.types — Project-wide type aliases, enums, and typing utilities.

This module is the single canonical location for shared type definitions
used across the Atlas framework. Centralising them here prevents circular
imports and makes the type vocabulary of the project easy to discover.

Current status (Phase 0)
------------------------
The module is intentionally minimal. Its primary purpose in Phase 0 is to
freeze the *location* of these definitions so future phases can import from
a stable, well-known path without refactoring.

Planned additions (future phases)
----------------------------------
Phase 1:
    - ``DtypeLiteral`` moved here from ``atlas.config.model_config``
    - Tensor shape type aliases (e.g. ``BatchSize``, ``SeqLen``, ``HiddenSize``)

Phase 2:
    - Training step / epoch type aliases

Phase 3:
    - Device-related enums (``DeviceType``, ``PrecisionMode``)

Phase 4:
    - Expert routing type aliases

Phase 5:
    - Quantization scheme enums

Usage
-----
Import from this module whenever you need a shared type:

    from atlas.core.types import DtypeLiteral  # (available from Phase 1)
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Phase 0: no type definitions yet.
# ---------------------------------------------------------------------------
# This file intentionally left without definitions until Phase 1 consolidates
# DtypeLiteral and shape aliases here.
#
# Do NOT add ad-hoc type aliases directly inside feature modules.
# Add them here so all phases share a single vocabulary.
# ---------------------------------------------------------------------------

__all__: list[str] = []
