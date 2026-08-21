"""
atlas.model — Core transformer implementation (Phase 1).

Phase 1, Run 1: Tokenization + Input Preparation
-------------------------------------------------
    AtlasTokenizer      — HF Qwen3 tokenizer wrapper
    EncodedBatch        — result of tokenize/encode
    InputBatch          — model-ready tensor container [B, S]
    prepare_inputs      — EncodedBatch → InputBatch
    prepare_inputs_from_texts  — raw text → InputBatch (one call)

Phase 1, Run 2A: Representation + Position Components
------------------------------------------------------
    TokenEmbedding      — token ID → dense vector [B,S] → [B,S,H]
    RMSNorm             — Root Mean Square Layer Norm [B,S,H] → [B,S,H]
    RotaryEmbedding     — RoPE cos/sin tables (verified against Qwen3-4B)
    apply_rope          — apply cos/sin rotation to Q and K tensors
    rotate_half         — RoPE rotate-half primitive

Phase 1, Run 2B: Attention + MLP Components
--------------------------------------------
    GroupedQueryAttention — GQA with Q/K norm and RoPE [B,S,H] → [B,S,H]
    SwiGLUMLP             — SwiGLU feed-forward [B,S,H] → [B,S,H]

Phase 1, Run 2C: Complete Decoder & Transformer Assembly
---------------------------------------------------------
    DecoderBlock        — Pre-norm decoder layer with residuals
    AtlasTransformer    — Full decoder-only Transformer model

Phase 1, Run 3: Weight Loading & Compatibility Validation
---------------------------------------------------------
    load_qwen3_weights  — Load and map official Qwen3 checkpoint weights
    map_qwen_to_atlas_name — Translate HF checkpoint key to Atlas name
    map_atlas_to_qwen_name — Translate Atlas name to HF checkpoint key
    validate_checkpoint_compatibility — Structural verification
    CompatibilityReport — Result report container

Phase 1, Run 4A: KV Cache & Incremental Forward
------------------------------------------------
    KVCache             — Multi-layer Key-Value activation cache

Phase 1, Run 4B: Autoregressive Generation
-------------------------------------------
    generate            — Autoregressive token generation
    generate_chat       — Conversational generation with chat template
    sample_next_token   — Greedy & stochastic sampling (temp/top-k/top-p)
    filter_top_k        — Top-K logit filtering
    filter_top_p        — Nucleus (Top-P) logit filtering
"""

from atlas.model.tokenizer import (
    AtlasTokenizer,
    EncodedBatch,
    TokenizerVocabMismatchError,
)
from atlas.model.input_prep import (
    InputBatch,
    SequenceLengthError,
    prepare_inputs,
    prepare_inputs_from_texts,
)
from atlas.model.embeddings import TokenEmbedding
from atlas.model.rms_norm import RMSNorm
from atlas.model.rope import RotaryEmbedding, apply_rope, rotate_half
from atlas.model.attention import GroupedQueryAttention
from atlas.model.mlp import SwiGLUMLP
from atlas.model.decoder_block import DecoderBlock
from atlas.model.transformer import AtlasTransformer
from atlas.model.weight_loader import (
    CompatibilityReport,
    MissingParameterError,
    ParameterShapeMismatchError,
    UnexpectedParameterError,
    WeightLoadingError,
    load_qwen3_weights,
    map_atlas_to_qwen_name,
    map_qwen_to_atlas_name,
    validate_checkpoint_compatibility,
)
from atlas.model.kv_cache import KVCache
from atlas.model.generation import (
    GenerationError,
    filter_top_k,
    filter_top_p,
    generate,
    generate_chat,
    sample_next_token,
)

__all__ = [
    # Tokenizer
    "AtlasTokenizer",
    "EncodedBatch",
    "TokenizerVocabMismatchError",
    # Input preparation
    "InputBatch",
    "SequenceLengthError",
    "prepare_inputs",
    "prepare_inputs_from_texts",
    # Phase 1 Run 2A — representation + position
    "TokenEmbedding",
    "RMSNorm",
    "RotaryEmbedding",
    "apply_rope",
    "rotate_half",
    # Phase 1 Run 2B — attention + MLP
    "GroupedQueryAttention",
    "SwiGLUMLP",
    # Phase 1 Run 2C — decoder block + full transformer
    "DecoderBlock",
    "AtlasTransformer",
    # Phase 1 Run 3 — weight loader & compatibility
    "load_qwen3_weights",
    "map_qwen_to_atlas_name",
    "map_atlas_to_qwen_name",
    "validate_checkpoint_compatibility",
    "CompatibilityReport",
    "WeightLoadingError",
    "ParameterShapeMismatchError",
    "MissingParameterError",
    "UnexpectedParameterError",
    # Phase 1 Run 4A — KV Cache
    "KVCache",
    # Phase 1 Run 4B — Generation
    "generate",
    "generate_chat",
    "sample_next_token",
    "filter_top_k",
    "filter_top_p",
    "GenerationError",
]
