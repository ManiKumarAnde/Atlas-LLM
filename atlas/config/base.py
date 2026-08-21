"""
atlas.config.base — Base configuration dataclass for Atlas.

``BaseConfig`` is the root of the Atlas configuration hierarchy.
All concrete configs inherit from it and receive serialisation,
deserialisation, versioning, and a validation hook for free.

Design notes
------------
- ``frozen=True`` is intentional: configs are value objects.
  Mutating a config mid-run is an error we want to catch at the class level.
- Subclasses add fields via normal ``@dataclass`` inheritance.
- ``__post_init__`` calls ``_validate()`` so subclass validation is
  automatic and centralised.
- JSON and YAML round-trips are symmetric: ``save → load → original``.

Config versioning
-----------------
Every config carries an integer ``version`` field (default: 1).
This field is always serialised to disk so that future loaders can detect
schema changes and apply migration logic before construction.

Convention:
  - Increment ``version`` in a subclass when a breaking field change is made.
  - ``from_dict`` strips both ``config_type`` and ``version`` before passing
    kwargs to the constructor, so configs without a ``version`` key (written
    before this field existed) still load cleanly with the default of 1.
  - Future migration logic should live in ``registry.py``, not here.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, ClassVar

import yaml

from atlas.core.exceptions import ConfigValidationError


@dataclass(frozen=True)
class BaseConfig:
    """Root configuration dataclass for all Atlas config objects.

    Subclasses should:
      1. Add fields with type hints and ``field(default=...)`` defaults.
      2. Override ``_validate()`` to add field-level constraints.

    Serialisation methods (``to_dict``, ``from_dict``, ``save_json``,
    ``load_json``, ``save_yaml``, ``load_yaml``) are inherited for free.

    Class variable ``CONFIG_TYPE`` must be overridden in each subclass
    to a unique string identifier used by the config registry.

    Attributes
    ----------
    version:
        Schema version for this config. Stored in every serialised file.
        Increment in a subclass when a breaking field change is made.
        Defaults to 1 for all Phase 0 configs.
    """

    # Subclasses override this to register themselves with the config
    # registry.  It is a ClassVar so it is not treated as a dataclass field.
    CONFIG_TYPE: ClassVar[str] = "base"

    # Schema version — first stored field so it appears first in output.
    version: int = 1

    def __post_init__(self) -> None:
        # ``frozen=True`` prevents ``self.x = y``, so validation must
        # only *read* fields, never write them.
        self._validate()

    # ------------------------------------------------------------------
    # Validation hook — override in subclasses
    # ------------------------------------------------------------------

    def _validate(self) -> None:
        """Validate field values after construction.

        Subclasses should raise ``ConfigValidationError`` for any invalid
        field value. The base implementation is a no-op.
        """

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Return a plain ``dict`` representation of this config.

        Both ``config_type`` and ``version`` are present in the output.
        ``config_type`` is injected from the ``ClassVar``; ``version``
        is a regular field and already included via ``asdict``.
        """
        data = asdict(self)
        data["config_type"] = self.CONFIG_TYPE
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BaseConfig":
        """Construct a config from a plain ``dict``.

        ``config_type`` is stripped (it is a ClassVar, not a field).
        ``version`` is also stripped so that configs serialised before
        this field was introduced (which lack the key entirely) load
        cleanly using the constructor default of 1.
        """
        filtered = {
            k: v for k, v in data.items()
            if k not in ("config_type", "version")
        }
        return cls(**filtered)

    def save_json(self, path: str | Path) -> None:
        """Serialise this config to a JSON file at *path*."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load_json(cls, path: str | Path) -> "BaseConfig":
        """Load a config from a JSON file at *path*."""
        with Path(path).open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_dict(data)

    def save_yaml(self, path: str | Path) -> None:
        """Serialise this config to a YAML file at *path*."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            yaml.dump(self.to_dict(), fh, default_flow_style=False, sort_keys=False)

    @classmethod
    def load_yaml(cls, path: str | Path) -> "BaseConfig":
        """Load a config from a YAML file at *path*."""
        with Path(path).open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        return cls.from_dict(data)

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:  # pragma: no cover
        fields_str = ", ".join(
            f"{k}={v!r}" for k, v in asdict(self).items()
        )
        return f"{self.__class__.__name__}({fields_str})"
