"""
tests/unit/cache/test_semantic_cache.py — Unit tests for the Redis-backed Semantic Cache.
"""

import json
import time
from unittest.mock import MagicMock, patch

import fakeredis
import pytest

from atlas.cache.config import SemanticCacheConfig
from atlas.cache.embedding import EmbeddingModel, cosine_similarity
from atlas.cache.semantic_cache import CacheResult, SemanticCache


@pytest.fixture
def fake_redis_client():
    """Return an isolated in-memory fakeredis client."""
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture
def semantic_cache(fake_redis_client):
    """Return a SemanticCache instance backed by fakeredis."""
    config = SemanticCacheConfig(
        similarity_threshold=0.90,
        ttl_seconds=3600,
        key_prefix="atlas:semantic_cache_test",
    )
    return SemanticCache(config=config, redis_client=fake_redis_client)


# ---------------------------------------------------------------------------
# 1. Embedding Model & Cosine Similarity Tests
# ---------------------------------------------------------------------------

def test_cosine_similarity_exact_and_orthogonal():
    vec_a = [1.0, 0.0, 0.0]
    vec_b = [1.0, 0.0, 0.0]
    vec_c = [0.0, 1.0, 0.0]
    vec_d = [-1.0, 0.0, 0.0]
    vec_zero = [0.0, 0.0, 0.0]

    assert pytest.approx(cosine_similarity(vec_a, vec_b), 1e-5) == 1.0
    assert pytest.approx(cosine_similarity(vec_a, vec_c), 1e-5) == 0.0
    assert pytest.approx(cosine_similarity(vec_a, vec_d), 1e-5) == -1.0
    assert cosine_similarity(vec_a, vec_zero) == 0.0


def test_embedding_generation_and_dimensions():
    model = EmbeddingModel("sentence-transformers/all-MiniLM-L6-v2")
    vec = model.encode("Hello world")

    assert isinstance(vec, list)
    assert len(vec) == 384
    assert all(isinstance(x, float) for x in vec)


# ---------------------------------------------------------------------------
# 2. Semantic Cache Hit / Miss / Similarity Tests
# ---------------------------------------------------------------------------

def test_cache_miss_on_empty_cache(semantic_cache):
    result = semantic_cache.get("What is machine learning?")
    assert not result.hit
    assert result.response is None
    assert result.similarity == 0.0


def test_cache_hit_on_exact_query(semantic_cache):
    query = "What is machine learning?"
    response = "Machine learning is a subset of artificial intelligence."
    gen_config = {"model": "qwen3-4b", "temperature": 0.7}

    success = semantic_cache.set(query, response, gen_config)
    assert success is True

    result = semantic_cache.get(query, gen_config)
    assert result.hit is True
    assert result.response == response
    assert result.similarity >= 0.99
    assert result.entry_id is not None
    assert result.query == query


def test_cache_hit_on_semantically_similar_query(semantic_cache):
    query_1 = "What is machine learning?"
    response_1 = "Machine learning is a field of study in artificial intelligence."
    semantic_cache.set(query_1, response_1)

    # Semantically equivalent phrasing (>0.90 similarity)
    query_2 = "Explain what machine learning is."
    result = semantic_cache.get(query_2)

    assert result.hit is True
    assert result.response == response_1
    assert result.similarity >= 0.90


def test_cache_hit_with_custom_lower_threshold(fake_redis_client):
    config = SemanticCacheConfig(similarity_threshold=0.80, key_prefix="atlas:custom_thresh")
    cache = SemanticCache(config=config, redis_client=fake_redis_client)

    cache.set("What is machine learning?", "ML is AI.")
    result = cache.get("Explain machine learning")

    assert result.hit is True
    assert result.similarity >= 0.80


def test_cache_miss_on_unrelated_query(semantic_cache):
    query_1 = "What is machine learning?"
    response_1 = "Machine learning is a field of AI."
    semantic_cache.set(query_1, response_1)

    # Completely unrelated query
    query_2 = "Write a recipe for chocolate chip cookies"
    result = semantic_cache.get(query_2)

    assert not result.hit
    assert result.response is None
    assert result.similarity < 0.50


def test_similarity_threshold_boundary(fake_redis_client):
    # Strict threshold 0.95 vs lenient threshold 0.70
    strict_config = SemanticCacheConfig(similarity_threshold=0.98, key_prefix="atlas:strict")
    strict_cache = SemanticCache(config=strict_config, redis_client=fake_redis_client)

    strict_cache.set("What is Python?", "Python is a programming language.")

    # Similar but not 98% identical
    result = strict_cache.get("Tell me about Python programming language")
    # If below 0.98, it should be a miss
    if result.similarity < 0.98:
        assert not result.hit
    else:
        assert result.hit


# ---------------------------------------------------------------------------
# 3. TTL, Expiration & Clearing Tests
# ---------------------------------------------------------------------------

def test_cache_ttl_configuration(fake_redis_client):
    config = SemanticCacheConfig(ttl_seconds=10, key_prefix="atlas:ttl_test")
    cache = SemanticCache(config=config, redis_client=fake_redis_client)

    cache.set("Test query", "Test response")

    keys = fake_redis_client.keys("atlas:ttl_test:*")
    assert len(keys) == 1
    ttl = fake_redis_client.ttl(keys[0])
    assert 0 < ttl <= 10


def test_clear_semantic_cache_isolates_namespace(fake_redis_client):
    cache = SemanticCache(
        config=SemanticCacheConfig(key_prefix="atlas:clear_test"),
        redis_client=fake_redis_client,
    )

    cache.set("Query 1", "Response 1")
    cache.set("Query 2", "Response 2")

    # Set another unrelated key outside the semantic cache namespace
    fake_redis_client.set("unrelated:data", "important_state")

    deleted = cache.clear()
    assert deleted == 2
    assert len(fake_redis_client.keys("atlas:clear_test:*")) == 0
    # Verify unrelated key is still preserved
    assert fake_redis_client.get("unrelated:data") == "important_state"


# ---------------------------------------------------------------------------
# 4. Error Handling, Corrupted Data & Redis Down Safeguards
# ---------------------------------------------------------------------------

def test_corrupted_cache_entry_recovery(semantic_cache, fake_redis_client):
    # Inject corrupted non-JSON and invalid embedding data
    fake_redis_client.set("atlas:semantic_cache_test:corrupted1", "not a valid json")
    fake_redis_client.set(
        "atlas:semantic_cache_test:corrupted2",
        json.dumps({"query": "q", "embedding": "not a list", "response": "r"}),
    )

    # Valid entry
    semantic_cache.set("What is PyTorch?", "PyTorch is a deep learning framework.")

    # Looking up should safely bypass corrupted keys without raising exceptions
    result = semantic_cache.get("What is PyTorch?")
    assert result.hit is True
    assert result.response == "PyTorch is a deep learning framework."


def test_redis_unavailable_graceful_degradation():
    # Configure unreachable host and port
    config = SemanticCacheConfig(
        redis_host="192.0.2.1",  # Non-routable IP
        redis_port=9999,
        redis_timeout_seconds=0.1,
    )
    cache = SemanticCache(config=config)

    assert cache.is_available() is False

    # Get should return miss without raising
    result = cache.get("What is AI?")
    assert not result.hit
    assert result.similarity == 0.0

    # Set should return False without raising
    success = cache.set("What is AI?", "AI is artificial intelligence")
    assert success is False

    # Stats should indicate unavailable
    stats = cache.stats()
    assert stats["status"] == "unavailable"


# ---------------------------------------------------------------------------
# 5. Generation Config Mismatch & Multi-Turn Isolation
# ---------------------------------------------------------------------------

def test_generation_config_model_mismatch(semantic_cache):
    semantic_cache.set(
        "Generate a hello world script",
        "print('hello world')",
        generation_config={"model": "qwen3-4b"},
    )

    # Request with different model preset should not reuse the cache
    result_different_model = semantic_cache.get(
        "Generate a hello world script",
        generation_config={"model": "atlas-debug"},
    )
    assert not result_different_model.hit

    # Request with matching model preset should hit
    result_same_model = semantic_cache.get(
        "Generate a hello world script",
        generation_config={"model": "qwen3-4b"},
    )
    assert result_same_model.hit is True


def test_stats_tracking(semantic_cache):
    semantic_cache.set("Alpha", "Beta")
    semantic_cache.get("Alpha")  # Hit
    semantic_cache.get("Gamma")  # Miss

    stats = semantic_cache.stats()
    assert stats["status"] == "connected"
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    assert stats["total_entries"] == 1
    assert stats["hit_rate"] == 0.5
