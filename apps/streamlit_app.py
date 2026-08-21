"""
apps/streamlit_app.py — Atlas Qwen3-4B Local Chat Interface.

A lightweight Streamlit chat frontend built entirely on top of the Atlas core inference engine.
"""

from __future__ import annotations

import os
import time
import psutil
import streamlit as st
import torch

from atlas.cache import SemanticCache, SemanticCacheConfig
from atlas.config.model_config import ModelConfig
from atlas.model.generation import generate
from atlas.model.input_prep import InputBatch
from atlas.model.kv_cache import KVCache
from atlas.model.tokenizer import AtlasTokenizer
from atlas.model.transformer import AtlasTransformer
from atlas.model.weight_loader import load_qwen3_weights


# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Atlas — Qwen3-4B Local",
    page_icon="⚡",
    layout="wide",
)


def get_memory_stats() -> dict[str, float]:
    """Return process and system memory metrics in MB and GB."""
    proc = psutil.Process(os.getpid())
    vm = psutil.virtual_memory()
    return {
        "process_ram_mb": proc.memory_info().rss / (1024 * 1024),
        "available_system_ram_gb": vm.available / (1024 * 1024 * 1024),
        "total_system_ram_gb": vm.total / (1024 * 1024 * 1024),
    }


# ---------------------------------------------------------------------------
# Resource Loaders (Cached globally across user sessions)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading Atlas Tokenizer...")
def get_tokenizer(model_type: str) -> AtlasTokenizer:
    """Load and cache the official Qwen3 tokenizer."""
    if model_type == "qwen3-4b":
        cfg = ModelConfig.from_preset("qwen3-4b")
        return AtlasTokenizer.from_pretrained_with_config(cfg)
    else:
        cfg = ModelConfig.from_preset("debug")
        # Use full Qwen tokenizer for rich vocabulary support
        return AtlasTokenizer.from_pretrained_with_config(cfg)


@st.cache_resource(show_spinner="Initializing AtlasTransformer model...")
def get_model(use_debug: bool) -> tuple[AtlasTransformer | None, str | None]:
    """Initialize AtlasTransformer and load weights if feasible.

    Returns (model, error_message).
    """
    if use_debug:
        cfg = ModelConfig.from_preset("debug")
        model = AtlasTransformer.from_config(cfg)
        model.eval()
        return model, None

    # Real Qwen3-4B Configuration
    cfg = ModelConfig.from_preset("qwen3-4b")
    vm = psutil.virtual_memory()
    available_gb = vm.available / (1024**3)

    try:
        # Construct model directly in bfloat16 to optimize RAM footprint on CPU
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = AtlasTransformer.from_config(cfg)
        finally:
            torch.set_default_dtype(torch.float32)

        model.eval()

        # Attempt to load pretrained weights if available
        try:
            load_qwen3_weights(model, "Qwen/Qwen3-4B", strict=True, target_dtype=torch.bfloat16)
        except Exception:
            # Checkpoint might not be locally cached or network rate limited
            pass

        return model, None
    except Exception as err:
        error_details = (
            f"Failed to instantiate Qwen3-4B ({cfg.num_layers} layers, hidden_size={cfg.hidden_size}): {err}\n"
            f"Available RAM: {available_gb:.2f} GB (Required for 4B unquantized: ~8-16 GB)."
        )
        return None, error_details


@st.cache_resource(show_spinner="Initializing Semantic Cache...")
def get_semantic_cache(threshold: float, ttl: int) -> SemanticCache:
    """Initialize and cache the Redis semantic cache backend."""
    cfg = SemanticCacheConfig(
        similarity_threshold=threshold,
        ttl_seconds=ttl,
    )
    return SemanticCache(config=cfg)


# ---------------------------------------------------------------------------
# Sidebar & Configuration
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Inference Settings")

use_debug_mode = st.sidebar.checkbox(
    "Enable Debug Mode (atlas-debug)",
    value=False,
    help="Use a lightweight 2-layer debug model for development and instant CPU execution.",
)

if use_debug_mode:
    st.sidebar.warning("⚠️ DEBUG MODEL ACTIVE — NOT QWEN3-4B\nUsing 2-layer test configuration.")

max_new_tokens = st.sidebar.slider(
    "Max New Tokens",
    min_value=1,
    max_value=30000,
    value=200,
    step=1,
    help="Maximum number of tokens to generate per response (up to 30,000).",
)

temperature = st.sidebar.slider(
    "Temperature",
    min_value=0.0,
    max_value=1.5,
    value=0.0,
    step=0.1,
    help="0.0 = Deterministic greedy decoding. > 0.0 = Stochastic sampling.",
)

if temperature > 0.0:
    top_k = st.sidebar.slider("Top-K", min_value=1, max_value=100, value=20, step=1)
    top_p = st.sidebar.slider("Top-P (Nucleus)", min_value=0.05, max_value=1.0, value=0.9, step=0.05)
else:
    top_k = None
    top_p = None

st.sidebar.divider()

# ---------------------------------------------------------------------------
# Semantic Cache Sidebar Section
# ---------------------------------------------------------------------------
st.sidebar.subheader("🧠 Semantic Cache")

enable_cache = st.sidebar.checkbox(
    "Enable Semantic Cache",
    value=True,
    help="Avoid recomputing responses for semantically similar questions using Redis and sentence embeddings.",
)

cache_threshold = st.sidebar.slider(
    "Similarity Threshold",
    min_value=0.50,
    max_value=1.00,
    value=0.90,
    step=0.01,
    help="Minimum cosine similarity required to trigger a cache hit (Default: 0.90).",
)

cache_ttl = st.sidebar.slider(
    "Cache TTL (seconds)",
    min_value=60,
    max_value=86400,
    value=3600,
    step=300,
    help="Time-to-live for cached query-response pairs (Default: 3600s / 1 hour).",
)

semantic_cache = get_semantic_cache(cache_threshold, cache_ttl)
# Ensure runtime updates to slider reflect in active config
semantic_cache.config.similarity_threshold = cache_threshold
semantic_cache.config.ttl_seconds = cache_ttl

if not enable_cache:
    st.sidebar.caption("⚪ **Status**: Disabled")
else:
    if semantic_cache.is_available():
        st.sidebar.success("🟢 **Status**: Connected (Redis Active)")
    else:
        st.sidebar.warning("🔴 **Status**: Redis Unavailable (Inference Continues)")

if st.sidebar.button("🗑️ Clear Semantic Cache", use_container_width=True):
    if semantic_cache.is_available():
        deleted_count = semantic_cache.clear()
        st.sidebar.success(f"Cleared {deleted_count} semantic cache entries.")
    else:
        st.sidebar.info("Semantic cache is empty or Redis is unavailable.")

st.sidebar.divider()

if st.sidebar.button("🗑️ Clear Conversation", use_container_width=True):
    st.session_state.messages = []
    st.session_state.last_metrics = None
    st.rerun()

# System Hardware Monitor
mem_info = get_memory_stats()
st.sidebar.caption(
    f"🖥️ **System RAM**: {mem_info['available_system_ram_gb']:.1f} GB available / {mem_info['total_system_ram_gb']:.1f} GB total\n\n"
    f"📦 **Process Memory**: {mem_info['process_ram_mb']:.1f} MB"
)


# ---------------------------------------------------------------------------
# Header & Status Badges
# ---------------------------------------------------------------------------
st.title("⚡ Atlas — Qwen3-4B Local")

col1, col2, col3, col4 = st.columns(4)
with col1:
    if use_debug_mode:
        st.info("🤖 **Model**: `atlas-debug` (2-Layer Test)")
    else:
        st.info("🤖 **Model**: `Qwen3-4B`")
with col2:
    st.info("💻 **Device**: CPU (Float/BFloat16)")
with col3:
    st.info("⚡ **KV Cache**: Enabled (O(1) Decode)")
with col4:
    if enable_cache and semantic_cache.is_available():
        st.info("🧠 **Semantic Cache**: Active")
    else:
        st.info("🧠 **Semantic Cache**: Off / Standby")


# ---------------------------------------------------------------------------
# Model & Tokenizer Loading
# ---------------------------------------------------------------------------
model_key = "debug" if use_debug_mode else "qwen3-4b"
tokenizer = get_tokenizer(model_key)
model, load_error = get_model(use_debug=use_debug_mode)

if model is None:
    st.error("🔴 **Model Unavailable**: Qwen3-4B could not be loaded on this machine.")
    with st.expander("🔍 Diagnostic Details & Memory Analysis"):
        st.code(load_error or "Unknown allocation failure.", language="text")
        st.write(
            "**Recommendation**: The target machine has 16 GB RAM. Loading a full unquantized 4B model "
            "requires at least 8 GB of contiguous free RAM. To test the interface, toggle "
            "**'Enable Debug Mode'** in the sidebar."
        )
    st.stop()


# ---------------------------------------------------------------------------
# Chat History Management
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_metrics" not in st.session_state:
    st.session_state.last_metrics = None

# Display existing messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Display latest generation metrics if available
if st.session_state.last_metrics:
    m = st.session_state.last_metrics
    with st.expander("📊 Generation Details & Cache Telemetry", expanded=False):
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            cache_status_text = m.get("cache_status", "BYPASSED")
            if cache_status_text == "HIT":
                st.metric("Semantic Cache", "HIT (Inference Skipped)")
            elif cache_status_text == "MISS":
                st.metric("Semantic Cache", "MISS (Qwen3 Executed)")
            else:
                st.metric("Semantic Cache", "Disabled / Unavailable")

            st.metric("Semantic Similarity", f"{m.get('similarity', 0.0):.4f}")
            st.metric("Cache Lookup Time", f"{m.get('cache_lookup_ms', 0.0):.2f} ms")
            st.metric("Total Turn Tokens", f"{m.get('query_tokens', 'N/A')}")
        with col_m2:
            st.metric("Generation Time", f"{m['time']:.2f} s")
            st.metric("Generated Tokens", f"{m['gen_tokens']}")
            st.metric("Generation Speed", f"{m['speed']:.2f} tok/s")
            st.metric("Final KV Cache Length", f"{m['kv_cache_length']} tokens")


# ---------------------------------------------------------------------------
# User Input & Generation Execution
# ---------------------------------------------------------------------------
if user_prompt := st.chat_input("Ask Atlas a question..."):
    # 1. Append & render user message
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    # Measure raw query tokens
    raw_query_encoded = tokenizer.encode(user_prompt)
    raw_query_toks = raw_query_encoded if isinstance(raw_query_encoded, list) else raw_query_encoded.token_ids
    single_turn_tokens = len(raw_query_toks)

    # 2. Format chat prompt using official ChatML template
    chat_messages = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    try:
        formatted_prompt = tokenizer.apply_chat_template(chat_messages, add_generation_prompt=True)
    except Exception:
        # Fallback to plain prompt formatting
        formatted_prompt = f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"

    encoded = tokenizer.encode(formatted_prompt)
    token_list = encoded if isinstance(encoded, list) else encoded.token_ids
    input_ids = torch.tensor([token_list], dtype=torch.long)
    if use_debug_mode:
        input_ids = input_ids % model.config.vocab_size
    prompt_len = input_ids.shape[1]

    # Context window safety check
    supported_context = model.config.max_seq_len
    if prompt_len >= supported_context:
        st.error(
            f"⚠️ Prompt length ({prompt_len} tokens) exceeds or equals the model's supported context window "
            f"({supported_context} tokens). Please shorten your message or start a new conversation."
        )
        st.stop()

    remaining_capacity = supported_context - prompt_len
    effective_max_tokens = min(max_new_tokens, remaining_capacity)
    if effective_max_tokens < max_new_tokens:
        st.warning(
            f"ℹ️ Requested {max_new_tokens} new tokens exceeds remaining context capacity ({remaining_capacity} tokens). "
            f"Capping generation to {effective_max_tokens} tokens."
        )

    # 3. Check Semantic Cache First
    gen_config = {
        "model": model_key,
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "max_new_tokens": max_new_tokens,
    }

    cache_hit = False
    cached_response: str | None = None
    similarity_score = 0.0
    lookup_time_ms = 0.0

    if enable_cache and semantic_cache.is_available():
        t_c_start = time.perf_counter()
        cache_res = semantic_cache.get(user_prompt, gen_config)
        lookup_time_ms = (time.perf_counter() - t_c_start) * 1000.0
        similarity_score = cache_res.similarity
        if cache_res.hit and cache_res.response:
            cache_hit = True
            cached_response = cache_res.response

    # 4. Generate or Return Cached Response
    if cache_hit and cached_response is not None:
        # Cache HIT: Return immediately without running Qwen3-4B
        with st.chat_message("assistant"):
            st.markdown(cached_response)
            st.caption(
                f"⚡ **Semantic Cache HIT** (Similarity: `{similarity_score:.4f}` | "
                f"Lookup: `{lookup_time_ms:.1f} ms` | Qwen3 Inference Skipped)"
            )

        decoded_response = cached_response
        t_elapsed = lookup_ms_sec = lookup_time_ms / 1000.0
        gen_count = 0
        tok_speed = 0.0

    else:
        # Cache MISS: Run Atlas Transformer Inference
        with st.chat_message("assistant"):
            with st.spinner("Generating response with Atlas Transformer..."):
                t_start = time.perf_counter()
                with torch.no_grad():
                    output_ids = generate(
                        model=model,
                        input_ids=input_ids,
                        max_new_tokens=effective_max_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.pad_token_id,
                        use_cache=True,
                    )
                t_elapsed = time.perf_counter() - t_start

                new_tokens = output_ids[0, prompt_len:].tolist()
                decoded_response = tokenizer.decode(new_tokens, skip_special_tokens=True)

                if not decoded_response.strip():
                    decoded_response = "*(Empty response generated)*"

                st.markdown(decoded_response)

                if enable_cache:
                    st.caption(
                        f"ℹ️ **Semantic Cache MISS** (Best Similarity: `{similarity_score:.4f}` | "
                        f"Lookup: `{lookup_time_ms:.1f} ms` | Qwen3 Executed)"
                    )

        gen_count = len(new_tokens)
        tok_speed = gen_count / t_elapsed if t_elapsed > 0 else 0.0

        # Store newly generated response into Redis Semantic Cache
        if enable_cache and semantic_cache.is_available():
            semantic_cache.set(user_prompt, decoded_response, gen_config)

    # 5. Save metrics & response to session state
    st.session_state.messages.append({"role": "assistant", "content": decoded_response})
    st.session_state.last_metrics = {
        "cache_status": "HIT" if cache_hit else ("MISS" if enable_cache else "DISABLED"),
        "similarity": similarity_score,
        "cache_lookup_ms": lookup_time_ms,
        "time": t_elapsed,
        "gen_tokens": gen_count,
        "speed": tok_speed,
        "prompt_tokens": prompt_len,
        "query_tokens": single_turn_tokens,
        "kv_cache_length": prompt_len + gen_count if not cache_hit else 0,
        "inference_skipped": cache_hit,
    }
    st.rerun()

