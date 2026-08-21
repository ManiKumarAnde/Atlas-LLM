"""
atlas.cache — Redis-backed semantic caching subsystem for ATLAS LLM.
"""

from atlas.cache.config import SemanticCacheConfig
from atlas.cache.embedding import EmbeddingModel, cosine_similarity
from atlas.cache.semantic_cache import CacheResult, SemanticCache

__all__ = [
    "SemanticCache",
    "SemanticCacheConfig",
    "CacheResult",
    "EmbeddingModel",
    "cosine_similarity",
]
