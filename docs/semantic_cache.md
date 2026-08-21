# Redis-Backed Semantic Cache

An application-level optimization layer for ATLAS that avoids redundant Transformer forward passes for semantically equivalent queries using lightweight sentence embeddings, cosine similarity, and Redis.

---

## 1. Overview & Motivation

Large Language Model inference on CPU is compute- and bandwidth-intensive. While autoregressive generation takes seconds to minutes for complex prompts, users frequently submit questions that are semantically identical or near-paraphrases of previously answered queries (e.g., *"What is machine learning?"* vs *"Explain what machine learning is."*).

Traditional key-value caches require exact string matches (`hash(query)`), which fail on even minor punctuation, casing, or phrasing differences. The **ATLAS Semantic Cache** maps user queries into a continuous semantic vector space and computes cosine similarity against previously cached queries stored in Redis.

```mermaid
flowchart TD
    UQ["User Query"] --> ST["Streamlit Chat UI"]
    ST --> SC["SemanticCache.get()"]
    SC --> EMB["Embed Query via all-MiniLM-L6-v2 on CPU"]
    EMB --> RCK["Scan Redis Namespace atlas:semantic_cache:*"]
    RCK --> SIM{"Cosine Similarity >= Threshold?"}
    
    SIM -->|YES (>= 0.90)| HIT["CACHE HIT"]
    HIT --> RET["Return Cached Response & Lookup Latency"]
    RET --> ST
    
    SIM -->|NO (< 0.90) / Redis Down| MISS["CACHE MISS"]
    MISS --> QWEN["Run Qwen3-4B / AtlasTransformer Inference"]
    QWEN --> GEN["Autoregressive Decode with KV Cache"]
    GEN --> STORE["Write Query + Embedding + Response to Redis with TTL"]
    STORE --> ST
```

---

## 2. Semantic Cache vs. KV Cache

It is critical to distinguish between ATLAS's two caching layers:

| Dimension | **Qwen3-4B KV Cache** (`KVCache`) | **Semantic Cache** (`SemanticCache`) |
| :--- | :--- | :--- |
| **Layer** | Model Architecture / PyTorch Neural Network | Application / Service Level |
| **Data Stored** | Key & Value projection tensors `[B, 8, seq_len, 128]` | Query text, 384-dim embedding vector, response string, metadata |
| **Storage Backend** | RAM / PyTorch Tensor Memory | Redis Key-Value Store (`atlas:semantic_cache:*`) |
| **Purpose** | Prevents $\mathcal{O}(N^2)$ recomputation of past tokens *during* sequence generation | Avoids invoking the Transformer entirely for repeated/similar questions |
| **Scope** | Single generation turn | Across turns, sessions, and multiple users |
| **Lifecycle** | Cleared per prompt/generation turn | Persisted across turns according to TTL (default: 1 hour) |

---

## 3. Core Architecture & Components

### A. Embedding Generator (`atlas/cache/embedding.py`)
- **Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Footprint**: ~80 MB RAM, 22.7M parameters, 384-dimensional output vector.
- **Execution**: Pure CPU-first. Cached as a thread-safe singleton in memory.
- **Metric**: Cosine Similarity:
  $$\text{sim}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \|\mathbf{v}\|}$$

### B. Redis Namespace & Storage Strategy (`atlas/cache/semantic_cache.py`)
- Key pattern: `atlas:semantic_cache:<entry_id>`
- Value: JSON payload:
  ```json
  {
    "id": "a1f9e8d3b7c21045",
    "query": "What is machine learning?",
    "embedding": [0.0421, -0.0189, ...],
    "response": "Machine learning is a field of artificial intelligence...",
    "created_at": 1755768000.0,
    "ttl_seconds": 3600,
    "generation_config": {
      "model": "qwen3-4b",
      "temperature": 0.7,
      "max_new_tokens": 200
    }
  }
  ```
- **Expiration**: Standard Redis native TTL via `SET key value EX ttl_seconds`.

### C. Graceful Degradation & Fault Tolerance
Semantic caching is strictly an optional acceleration layer:
- If Redis is stopped, unreachable, or fails mid-request, `SemanticCache` catches the error, logs a diagnostic notice, and returns a **Cache MISS**.
- ATLAS continues running standard Qwen3-4B inference without crashing.

---

## 4. Local Redis Setup Guide

### Option A: Using Docker (Recommended)
```bash
docker run -d --name atlas-redis -p 6379:6379 redis:alpine
```

### Option B: Windows Native / WSL
```bash
# In Ubuntu/WSL:
sudo apt update && sudo apt install -y redis-server
sudo service redis-server start

# Check status:
redis-cli ping
# Response -> PONG
```

---

## 5. Configuration & Environment Variables

| Variable / Parameter | Default | Description |
| :--- | :--- | :--- |
| `ATLAS_REDIS_HOST` | `localhost` | Redis server hostname or IP address |
| `ATLAS_REDIS_PORT` | `6379` | Redis TCP port |
| `ATLAS_REDIS_DB` | `0` | Redis logical database index (0–15) |
| `ATLAS_REDIS_PASSWORD` | `None` | Optional authentication password |
| `similarity_threshold` | `0.90` | Minimum cosine similarity required to trigger a cache hit (0.50 – 1.00) |
| `ttl_seconds` | `3600` | Expiration time-to-live in seconds (e.g. 3600 = 1 hour) |
| `embedding_model_name` | `all-MiniLM-L6-v2` | Hugging Face sentence transformer model identifier |

---

## 6. Streamlit User Interface Controls

In the Streamlit chat app (`apps/streamlit_app.py`):
1. **Enable Semantic Cache**: Toggle semantic caching on or off dynamically.
2. **Similarity Threshold Slider**: Fine-tune precision vs recall for cache hits (default: `0.90`).
3. **Cache TTL Slider**: Adjust time-to-live from 60 seconds to 24 hours.
4. **Status Badge**: Displays live connection health (`🟢 Connected`, `⚪ Disabled`, or `🔴 Redis Unavailable`).
5. **Clear Semantic Cache**: Atomically flushes all keys under `atlas:semantic_cache:*` without resetting conversation history, tokenizer, or model weights.
6. **Telemetry Expander**: Shows hit/miss status, similarity score, lookup latency (in milliseconds), and inference time.

---

## 7. Running Tests & Benchmarks

```bash
# Run unit tests (utilizes isolated fakeredis backend, zero dependencies on live Redis)
pytest tests/unit/cache/test_semantic_cache.py -v

# Run full project test suite (all 390+ tests)
pytest tests/ -q

# Run the performance benchmark
python scripts/benchmark_semantic_cache.py
```
