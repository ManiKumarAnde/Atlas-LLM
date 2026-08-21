"""
scripts/verify_run4a.py — Validation script for Phase 1 Run 4A.
"""

from __future__ import annotations

import torch
from atlas.config.model_config import ModelConfig
from atlas.model.input_prep import prepare_inputs_from_texts
from atlas.model.kv_cache import KVCache
from atlas.model.tokenizer import AtlasTokenizer
from atlas.model.transformer import AtlasTransformer


def main() -> None:
    print("=== 1. Tokenizer & InputBatch Pipeline ===")
    qwen_cfg = ModelConfig.from_preset("qwen3-4b")
    tok = AtlasTokenizer.from_pretrained_with_config(qwen_cfg)
    prompt = "What is artificial intelligence?"
    batch = prepare_inputs_from_texts([prompt], tok, qwen_cfg)
    print(f"Prompt: {prompt!r}")
    print(f"Token IDs: {batch.input_ids.tolist()}")
    print(
        f"Input shapes: ids={list(batch.input_ids.shape)}, "
        f"mask={list(batch.attention_mask.shape)}, "
        f"pos={list(batch.position_ids.shape)}"
    )

    print("\n=== 2. Full vs Incremental Forward Pass Equivalence ===")
    debug_cfg = ModelConfig.from_preset("debug")
    model = AtlasTransformer.from_config(debug_cfg)
    model.eval()

    # Full sequence (using first 4 tokens)
    input_ids = (batch.input_ids[:, :4] % debug_cfg.vocab_size)
    with torch.no_grad():
        logits_full = model(input_ids)
    print(f"Full forward logits shape: {list(logits_full.shape)}")

    # Incremental step-by-step with KV cache
    cache = KVCache.from_config(debug_cfg)
    step_logits = []
    with torch.no_grad():
        for i in range(4):
            tok_i = input_ids[:, i : i + 1]
            pos_i = torch.tensor([[i]], dtype=torch.long)
            out_i = model(tok_i, position_ids=pos_i, kv_cache=cache)
            step_logits.append(out_i)

    logits_incremental = torch.cat(step_logits, dim=1)
    print(f"Incremental forward logits shape: {list(logits_incremental.shape)}")
    print(f"Cached sequence length: {len(cache)}")

    diff = (logits_full - logits_incremental).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    print(f"Max absolute difference:  {max_diff:.8e}")
    print(f"Mean absolute difference: {mean_diff:.8e}")
    assert max_diff < 1e-4, f"Discrepancy: {max_diff}"
    print("Equivalence status: NUMERICAL MATCH (within float32 SDPA precision)")

    print("\n=== 3. Qwen3-4B KV Cache Shape Verification ===")
    qwen_cache = KVCache.from_config(qwen_cfg)
    dummy_k = torch.randn(1, qwen_cfg.num_kv_heads, 5, qwen_cfg.head_dim)
    dummy_v = torch.randn(1, qwen_cfg.num_kv_heads, 5, qwen_cfg.head_dim)
    k_c, v_c = qwen_cache.update(0, dummy_k, dummy_v)
    print(f"Qwen3-4B Layer 0 Key Cache shape:   {list(k_c.shape)} (Expected: [1, 8, 5, 128])")
    print(f"Qwen3-4B Layer 0 Value Cache shape: {list(v_c.shape)} (Expected: [1, 8, 5, 128])")
    assert k_c.shape == (1, 8, 5, 128)
    assert v_c.shape == (1, 8, 5, 128)
    print("GQA KV cache shape contract: VERIFIED")


if __name__ == "__main__":
    main()
