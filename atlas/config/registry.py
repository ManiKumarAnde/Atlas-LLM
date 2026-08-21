"""
atlas.config.registry — Config loader and dispatcher.

``load_config`` reads a YAML or JSON file and constructs the correct
``BaseConfig`` subclass based on the ``config_type`` key present in
the file.

Adding a new config type requires only two steps:
  1. Create a new ``BaseConfig`` subclass with a unique ``CONFIG_TYPE``.
  2. Add it to the ``_REGISTRY`` dict below.

No other code needs to change.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from atlas.config.architecture_config import ArchitectureConfig
from atlas.config.base import BaseConfig
from atlas.config.model_config import ModelConfig
from atlas.config.moe_config import MoEConfig
from atlas.config.quant_config import QuantConfig
from atlas.config.runtime_config import RuntimeConfig
from atlas.config.training_config import TrainingConfig

# ---------------------------------------------------------------------------
# Registry — maps config_type string → BaseConfig subclass
# ---------------------------------------------------------------------------
# To add a new config: import it above and add an entry here.

_REGISTRY: dict[str, type[BaseConfig]] = {
    ArchitectureConfig.CONFIG_TYPE: ArchitectureConfig,
    ModelConfig.CONFIG_TYPE:        ModelConfig,
    TrainingConfig.CONFIG_TYPE:     TrainingConfig,
    RuntimeConfig.CONFIG_TYPE:      RuntimeConfig,
    MoEConfig.CONFIG_TYPE:          MoEConfig,
    QuantConfig.CONFIG_TYPE:        QuantConfig,
}


def load_config(path: str | Path) -> BaseConfig:
    """Load a config from a YAML or JSON file and return the correct subclass.

    The file must contain a ``config_type`` key whose value matches one of
    the registered config types. The file extension determines the parser:
    ``.yaml`` / ``.yml`` → YAML, ``.json`` → JSON.

    Parameters
    ----------
    path:
        Path to the config file.

    Returns
    -------
    BaseConfig:
        A fully constructed and validated config instance.

    Raises
    ------
    ValueError:
        If the file extension is not recognised, or if ``config_type``
        is missing or unknown.
    FileNotFoundError:
        If *path* does not exist.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    # Parse the raw file.
    suffix = path.suffix.lower()
    if suffix in (".yaml", ".yml"):
        with path.open("r", encoding="utf-8") as fh:
            data: dict[str, Any] = yaml.safe_load(fh)
    elif suffix == ".json":
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    else:
        raise ValueError(
            f"Unsupported config file extension '{suffix}'. "
            f"Expected .yaml, .yml, or .json."
        )

    # Dispatch to the correct subclass.
    config_type = data.get("config_type")
    if config_type is None:
        raise ValueError(
            f"Config file '{path}' is missing the required 'config_type' key."
        )

    cls = _REGISTRY.get(config_type)
    if cls is None:
        known = ", ".join(f'"{k}"' for k in _REGISTRY)
        raise ValueError(
            f"Unknown config_type '{config_type}'. Known types: {known}."
        )

    return cls.from_dict(data)


def list_registered_types() -> list[str]:
    """Return the list of all registered ``config_type`` strings."""
    return list(_REGISTRY.keys())
