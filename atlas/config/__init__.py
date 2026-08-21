"""
atlas.config — Configuration system for the Atlas framework.

The config system is layered:

    BaseConfig (frozen dataclass, serialization)
        ├── ModelConfig      (Phase 0 — fully implemented)
        ├── TrainingConfig   (Phase 2 — stub)
        ├── RuntimeConfig    (Phase 3 — stub)
        ├── MoEConfig        (Phase 4 — stub)
        └── QuantConfig      (Phase 5 — stub)

Usage
-----
    from atlas.config import ModelConfig
    cfg = ModelConfig()

    from atlas.config.registry import load_config
    cfg = load_config("configs/examples/model_config.yaml")
"""

from atlas.config.model_config import ModelConfig

__all__ = ["ModelConfig"]
