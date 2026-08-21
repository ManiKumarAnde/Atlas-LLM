"""
atlas.cache.semantic_cache — Production-oriented Redis-backed semantic caching layer.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from atlas.cache.config import SemanticCacheConfig
from atlas.cache.embedding import EmbeddingModel, cosine_similarity

logger = logging.getLogger("atlas.cache")


@dataclass
class CacheResult:
    """Outcome of a semantic cache lookup."""

    hit: bool
    response: str | None = None
    similarity: float = 0.0
    entry_id: str | None = None
    query: str | None = None
    lookup_time_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class SemanticCache:
    """Application-level semantic cache powered by Redis and lightweight sentence embeddings.

    Graceful degradation: If Redis is unavailable or fails at runtime, operations
    fail open (bypassing the cache and returning cache misses) without crashing ATLAS.
    """

    def __init__(
        self,
        config: SemanticCacheConfig | None = None,
        embedding_model: EmbeddingModel | None = None,
        redis_client: Any | None = None,
    ) -> None:
        self.config = config or SemanticCacheConfig()
        self.embedding_model = embedding_model or EmbeddingModel(self.config.embedding_model_name)
        self._redis = redis_client
        self._hits = 0
        self._misses = 0

    def _get_redis_client(self) -> Any | None:
        """Lazily initialize and return Redis client, or None if unavailable."""
        if self._redis is not None:
            return self._redis

        try:
            import redis

            client = redis.Redis(
                host=self.config.redis_host,
                port=self.config.redis_port,
                db=self.config.redis_db,
                password=self.config.redis_password,
                socket_connect_timeout=self.config.redis_timeout_seconds,
                socket_timeout=self.config.redis_timeout_seconds,
                decode_responses=True,
            )
            # Connectivity check
            client.ping()
            self._redis = client
            return self._redis
        except Exception as err:
            logger.debug(f"Redis unavailable at {self.config.redis_host}:{self.config.redis_port}: {err}")
            return None

    def is_available(self) -> bool:
        """Check if Redis backend is currently reachable."""
        try:
            client = self._get_redis_client()
            if client is None:
                return False
            return bool(client.ping())
        except Exception:
            return False

    def get(
        self,
        query: str,
        generation_config: dict[str, Any] | None = None,
    ) -> CacheResult:
        """Search Redis for semantically similar cached responses.

        Parameters
        ----------
        query:
            User prompt text.
        generation_config:
            Optional generation settings (model name, sampling hyperparameters).

        Returns
        -------
        CacheResult:
            Result indicating hit/miss, response content, similarity score, and lookup latency.
        """
        t0 = time.perf_counter()

        if not query or not query.strip():
            return CacheResult(hit=False, similarity=0.0, lookup_time_ms=0.0)

        client = self._get_redis_client()
        if client is None:
            t_elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return CacheResult(
                hit=False,
                similarity=0.0,
                lookup_time_ms=t_elapsed_ms,
                metadata={"status": "redis_unavailable"},
            )

        try:
            # 1. Embed current query
            query_vec = self.embedding_model.encode(query)

            # 2. Retrieve all active cache keys under namespace
            pattern = f"{self.config.key_prefix}:*"
            keys = client.keys(pattern)

            if not keys:
                self._misses += 1
                t_elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return CacheResult(hit=False, similarity=0.0, lookup_time_ms=t_elapsed_ms)

            best_sim = -1.0
            best_entry: dict[str, Any] | None = None

            # 3. Scan entries and compute cosine similarity
            for key in keys:
                try:
                    raw_data = client.get(key)
                    if not raw_data:
                        continue

                    entry = json.loads(raw_data)
                    cached_embedding = entry.get("embedding")
                    if not cached_embedding or not isinstance(cached_embedding, list):
                        continue

                    # Validate generation config compatibility if applicable
                    if generation_config and "generation_config" in entry:
                        cached_gc = entry["generation_config"]
                        # Ensure model preset matches if specified
                        if (
                            "model" in generation_config
                            and "model" in cached_gc
                            and str(generation_config["model"]).lower() != str(cached_gc["model"]).lower()
                        ):
                            continue

                    sim = cosine_similarity(query_vec, cached_embedding)
                    if sim > best_sim:
                        best_sim = sim
                        best_entry = entry
                except Exception as entry_err:
                    logger.debug(f"Error parsing cache entry {key}: {entry_err}")
                    continue

            t_elapsed_ms = (time.perf_counter() - t0) * 1000.0
            best_sim_clamped = max(0.0, best_sim)

            # 4. Determine Cache Hit vs Miss
            if best_entry is not None and best_sim >= self.config.similarity_threshold:
                self._hits += 1
                return CacheResult(
                    hit=True,
                    response=best_entry.get("response"),
                    similarity=round(best_sim_clamped, 4),
                    entry_id=best_entry.get("id"),
                    query=best_entry.get("query"),
                    lookup_time_ms=round(t_elapsed_ms, 2),
                    metadata=best_entry.get("generation_config", {}),
                )
            else:
                self._misses += 1
                return CacheResult(
                    hit=False,
                    similarity=round(best_sim_clamped, 4),
                    lookup_time_ms=round(t_elapsed_ms, 2),
                )

        except Exception as err:
            logger.warning(f"SemanticCache lookup failed: {err}")
            t_elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return CacheResult(
                hit=False,
                similarity=0.0,
                lookup_time_ms=round(t_elapsed_ms, 2),
                metadata={"error": str(err)},
            )

    def set(
        self,
        query: str,
        response: str,
        generation_config: dict[str, Any] | None = None,
    ) -> bool:
        """Store a query, embedding, and response in the semantic cache.

        Parameters
        ----------
        query:
            Original user query.
        response:
            Model-generated response text.
        generation_config:
            Optional generation configuration metadata.

        Returns
        -------
        bool:
            True if stored successfully in Redis, False otherwise.
        """
        if not query or not response or not query.strip() or not response.strip():
            return False

        client = self._get_redis_client()
        if client is None:
            return False

        try:
            query_vec = self.embedding_model.encode(query)
            entry_id = hashlib.sha256(f"{query}:{time.time()}".encode("utf-8")).hexdigest()[:16]

            payload = {
                "id": entry_id,
                "query": query.strip(),
                "embedding": query_vec,
                "response": response.strip(),
                "created_at": time.time(),
                "ttl_seconds": self.config.ttl_seconds,
                "generation_config": generation_config or {},
            }

            key = f"{self.config.key_prefix}:{entry_id}"
            json_str = json.dumps(payload)

            if self.config.ttl_seconds > 0:
                client.set(key, json_str, ex=self.config.ttl_seconds)
            else:
                client.set(key, json_str)

            return True
        except Exception as err:
            logger.warning(f"Failed to store semantic cache entry in Redis: {err}")
            return False

    def clear(self) -> int:
        """Delete all semantic cache entries from Redis.

        Returns
        -------
        int:
            Number of deleted keys.
        """
        client = self._get_redis_client()
        if client is None:
            return 0

        try:
            pattern = f"{self.config.key_prefix}:*"
            keys = client.keys(pattern)
            if keys:
                deleted = client.delete(*keys)
                return int(deleted)
            return 0
        except Exception as err:
            logger.warning(f"Failed to clear semantic cache in Redis: {err}")
            return 0

    def stats(self) -> dict[str, Any]:
        """Return cache health, size, and hit/miss statistics."""
        available = self.is_available()
        total_entries = 0
        if available:
            try:
                client = self._get_redis_client()
                if client:
                    pattern = f"{self.config.key_prefix}:*"
                    total_entries = len(client.keys(pattern))
            except Exception:
                total_entries = 0

        total_lookups = self._hits + self._misses
        hit_rate = (self._hits / total_lookups) if total_lookups > 0 else 0.0

        return {
            "status": "connected" if available else "unavailable",
            "total_entries": total_entries,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(hit_rate, 4),
            "similarity_threshold": self.config.similarity_threshold,
            "ttl_seconds": self.config.ttl_seconds,
            "embedding_model": self.config.embedding_model_name,
        }
