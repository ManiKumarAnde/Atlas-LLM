"""
atlas.cache.config — Configuration for the Redis-backed Semantic Cache.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class SemanticCacheConfig:
    """Configuration options for semantic caching."""

    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    similarity_threshold: float = 0.90
    ttl_seconds: int = 3600
    redis_host: str = field(default_factory=lambda: os.getenv("ATLAS_REDIS_HOST", "localhost"))
    redis_port: int = field(default_factory=lambda: int(os.getenv("ATLAS_REDIS_PORT", "6379")))
    redis_db: int = field(default_factory=lambda: int(os.getenv("ATLAS_REDIS_DB", "0")))
    redis_password: str | None = field(default_factory=lambda: os.getenv("ATLAS_REDIS_PASSWORD", None))
    redis_timeout_seconds: float = 1.0
    key_prefix: str = "atlas:semantic_cache"
    max_entries: int = 10000

    def __post_init__(self) -> None:
        if not (0.0 <= self.similarity_threshold <= 1.0):
            raise ValueError(f"similarity_threshold must be between 0.0 and 1.0, got {self.similarity_threshold}")
        if self.ttl_seconds < 0:
            raise ValueError(f"ttl_seconds must be non-negative, got {self.ttl_seconds}")
