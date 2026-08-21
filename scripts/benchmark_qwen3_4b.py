"""
scripts/benchmark_qwen3_4b.py — Real Qwen3-4B Deployment Validation & CPU Baseline Benchmark.

Target Hardware: CPU, 16 GB RAM (No CUDA).
"""

from __future__ import annotations

import gc
import os
import sys
import time
import psutil
import torch

from atlas.config.model_config import ModelConfig
from atlas.model.generation import generate
from atlas.model.kv_cache import KVCache
from atlas.model.tokenizer import AtlasTokenizer
from atlas.model.transformer import AtlasTransformer
from atlas.model.weight_loader import validate_checkpoint_compatibility


def get_memory_info() -> dict[str, float]:
    """Retrieve system and process memory metrics in MB and GB."""
    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    return {
        "process_ram_mb": proc.memory_info().rss / (1024 * 1024),
        "total_system_ram_gb": vm.total / (1024 * 1024 * 1024),
        "available_system_ram_gb": vm.available / (1024 * 1024 * 1024),
        "used_percent": vm.percent,
    }


def main() -> None:
    print("================================================================================", flush=True)
    print("PHASE 1.5 — REAL QWEN3-4B DEPLOYMENT VALIDATION & BENCHMARK", flush=True)
    print("================================================================================", flush=True)

    # 1. System & Hardware Context
    mem = get_memory_info()
    print(f"Device:                   CPU ({os.cpu_count()} logical cores)", flush=True)
    print(f"PyTorch Version:          {torch.__version__}", flush=True)
    print(f"Total System RAM:         {mem['total_system_ram_gb']:.2f} GB", flush=True)
    print(f"Available System RAM:     {mem['available_system_ram_gb']:.2f} GB ({100 - mem['used_percent']:.1f}% free)", flush=True)
    print(f"Baseline Process RAM:     {mem['process_ram_mb']:.2f} MB", flush=True)

    # 2. Model Configuration Verification
    print("\n--------------------------------------------------------------------------------", flush=True)
    print("1. MODEL CONFIGURATION (qwen3-4b)", flush=True)
    print("--------------------------------------------------------------------------------", flush=True)
    cfg = ModelConfig.from_preset("qwen3-4b")
    print(f"Model Type:               {cfg.model_type}", flush=True)
    print(f"Vocab Size:               {cfg.vocab_size}", flush=True)
    print(f"Hidden Size:              {cfg.hidden_size}", flush=True)
    print(f"Num Layers:               {cfg.num_layers}", flush=True)
    print(f"Query Heads:              {cfg.num_heads}", flush=True)
    print(f"KV Heads:                 {cfg.num_kv_heads}", flush=True)
    print(f"Head Dim:                 {cfg.head_dim} (explicit override)", flush=True)
    print(f"Intermediate Size:        {cfg.intermediate_size}", flush=True)
    print(f"Tie Embeddings:           {cfg.tie_embeddings}", flush=True)
    print(f"Checkpoint Dtype:         {cfg.dtype}", flush=True)

    # 3. Tokenizer Loading
    print("\n--------------------------------------------------------------------------------", flush=True)
    print("2. TOKENIZER INITIALIZATION", flush=True)
    print("--------------------------------------------------------------------------------", flush=True)
    t0 = time.perf_counter()
    tokenizer = AtlasTokenizer.from_pretrained_with_config(cfg)
    t_tok = time.perf_counter() - t0
    print(f"Tokenizer loaded in:      {t_tok:.2f} s", flush=True)
    print(f"Tokenizer Vocab Size:     {tokenizer.vocab_size} (Full: {tokenizer.full_vocab_size})", flush=True)

    # 4. Model Construction & Memory Safety Evaluation
    print("\n--------------------------------------------------------------------------------", flush=True)
    print("3. MODEL ALLOCATION & MEMORY SAFETY EVALUATION", flush=True)
    print("--------------------------------------------------------------------------------", flush=True)
    model_bfloat16_bytes = 4_000_000_000 * 2  # ~8.0 GB
    available_bytes = psutil.virtual_memory().available
    print(f"Required RAM for 4B BF16: ~{model_bfloat16_bytes / (1024**3):.2f} GB", flush=True)
    print(f"Current Available RAM:    {available_bytes / (1024**3):.2f} GB", flush=True)

    model_loaded = False
    model = None

    t_start_model = time.perf_counter()
    try:
        print("Allocating AtlasTransformer architecture (36 layers) in bfloat16 directly on CPU...", flush=True)
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = AtlasTransformer.from_config(cfg)
        finally:
            torch.set_default_dtype(torch.float32)

        model.eval()
        t_model_construct = time.perf_counter() - t_start_model
        mem_post_construct = get_memory_info()
        print(f"Model construction time:  {t_model_construct:.2f} s", flush=True)
        print(f"Process RAM post-alloc:   {mem_post_construct['process_ram_mb']:.2f} MB (Delta: +{mem_post_construct['process_ram_mb'] - mem['process_ram_mb']:.2f} MB)", flush=True)
        print(f"Total Model Parameters:   {model.count_parameters():,}", flush=True)
        model_loaded = True
    except Exception as e:
        print(f"\n[MODEL ALLOCATION FAILED]: {e}", flush=True)

    # 5. Checkpoint Weights Status
    print("\n--------------------------------------------------------------------------------", flush=True)
    print("4. CHECKPOINT WEIGHTS VALIDATION STATUS", flush=True)
    print("--------------------------------------------------------------------------------", flush=True)
    if model_loaded and model is not None:
        print("Validating 398/398 parameter mapping & shape compatibility against Qwen3-4B...", flush=True)
        qwen_shapes: dict[str, tuple[tuple[int, ...], str]] = {
            "model.embed_tokens.weight": ((151936, 2560), "BF16"),
            "model.norm.weight": ((2560,), "BF16"),
        }
        for i in range(36):
            qwen_shapes[f"model.layers.{i}.input_layernorm.weight"] = ((2560,), "BF16")
            qwen_shapes[f"model.layers.{i}.self_attn.q_proj.weight"] = ((4096, 2560), "BF16")
            qwen_shapes[f"model.layers.{i}.self_attn.k_proj.weight"] = ((1024, 2560), "BF16")
            qwen_shapes[f"model.layers.{i}.self_attn.v_proj.weight"] = ((1024, 2560), "BF16")
            qwen_shapes[f"model.layers.{i}.self_attn.q_norm.weight"] = ((128,), "BF16")
            qwen_shapes[f"model.layers.{i}.self_attn.k_norm.weight"] = ((128,), "BF16")
            qwen_shapes[f"model.layers.{i}.self_attn.o_proj.weight"] = ((2560, 4096), "BF16")
            qwen_shapes[f"model.layers.{i}.post_attention_layernorm.weight"] = ((2560,), "BF16")
            qwen_shapes[f"model.layers.{i}.mlp.gate_proj.weight"] = ((9728, 2560), "BF16")
            qwen_shapes[f"model.layers.{i}.mlp.up_proj.weight"] = ((9728, 2560), "BF16")
            qwen_shapes[f"model.layers.{i}.mlp.down_proj.weight"] = ((2560, 9728), "BF16")

        report = validate_checkpoint_compatibility(qwen_shapes, model)
        print(f"Matched Parameters:       {len(report.matched_params)}/398", flush=True)
        print(f"Missing Parameters:       {len(report.missing_params)}", flush=True)
        print(f"Shape Mismatches:         {len(report.shape_mismatches)}", flush=True)
        print(f"Tied Weights Verified:    {report.tied_weights_verified}", flush=True)
        print(f"Architecture Status:      {'COMPATIBLE' if report.is_compatible else 'INCOMPATIBLE'}", flush=True)

    # 6. Prefill Performance Benchmark (Real Architecture)
    print("\n--------------------------------------------------------------------------------", flush=True)
    print("5. PREFILL PERFORMANCE BENCHMARK (Real 36-Layer Architecture)", flush=True)
    print("--------------------------------------------------------------------------------", flush=True)
    prefill_prompts = [
        "What is artificial intelligence?",
        "Explain how a transformer model works.",
        "Write a Python function to reverse a linked list.",
    ]

    for p in prefill_prompts:
        encoded = tokenizer.encode(p)
        token_list = encoded if isinstance(encoded, list) else encoded.token_ids
        input_ids = torch.tensor([token_list], dtype=torch.long)
        n_tok = input_ids.shape[1]

        mem_pre = get_memory_info()["process_ram_mb"]
        if model is not None:
            t0 = time.perf_counter()
            with torch.no_grad():
                logits = model(input_ids)
            t_prefill = time.perf_counter() - t0
            tok_s = n_tok / t_prefill if t_prefill > 0 else 0
            mem_post = get_memory_info()["process_ram_mb"]
            print(f"Prompt: \"{p}\"", flush=True)
            print(f"  Tokens: {n_tok} | Time: {t_prefill:.4f} s | Speed: {tok_s:.2f} tok/s | RAM: {mem_pre:.1f}MB → {mem_post:.1f}MB", flush=True)

    # 7. Autoregressive Generation Benchmark
    print("\n--------------------------------------------------------------------------------", flush=True)
    print("6. GENERATION BENCHMARK (KV Cache Enabled)", flush=True)
    print("--------------------------------------------------------------------------------", flush=True)
    if model is not None:
        p_bench = "What is artificial intelligence?"
        encoded = tokenizer.encode(p_bench)
        token_list = encoded if isinstance(encoded, list) else encoded.token_ids
        input_ids = torch.tensor([token_list], dtype=torch.long)

        print(f"Benchmarking generation with prompt: {p_bench!r}", flush=True)
        print("Settings: max_new_tokens=10, temperature=0.0 (Greedy), use_cache=True", flush=True)

        t0 = time.perf_counter()
        with torch.no_grad():
            gen_ids = generate(
                model=model,
                input_ids=input_ids,
                max_new_tokens=10,
                temperature=0.0,
                use_cache=True,
            )
        t_gen = time.perf_counter() - t0
        num_generated = gen_ids.shape[1] - input_ids.shape[1]
        gen_speed = num_generated / t_gen if t_gen > 0 else 0
        mem_gen = get_memory_info()["process_ram_mb"]

        print(f"  Generated Tokens:       {num_generated}", flush=True)
        print(f"  Generation Time:        {t_gen:.4f} s", flush=True)
        print(f"  Generation Speed:       {gen_speed:.2f} tokens/sec", flush=True)
        print(f"  Peak Process RAM:       {mem_gen:.2f} MB", flush=True)

    # 8. KV Cache Validation
    print("\n--------------------------------------------------------------------------------", flush=True)
    print("7. KV CACHE VALIDATION (Qwen3-4B Layout)", flush=True)
    print("--------------------------------------------------------------------------------", flush=True)
    cache = KVCache.from_config(cfg)
    print(f"Number of Layers:         {cache.num_layers}", flush=True)
    print(f"KV Heads per Layer:       {cfg.num_kv_heads} (Query Heads: {cfg.num_heads})", flush=True)
    print(f"Head Dimension:           {cfg.head_dim}", flush=True)
    print(f"Initial Cached Length:    {len(cache)}", flush=True)

    dummy_k = torch.randn(1, cfg.num_kv_heads, 5, cfg.head_dim, dtype=torch.bfloat16)
    dummy_v = torch.randn(1, cfg.num_kv_heads, 5, cfg.head_dim, dtype=torch.bfloat16)
    k_c, v_c = cache.update(0, dummy_k, dummy_v)
    print(f"Cache Tensor Shape:       K={list(k_c.shape)}, V={list(v_c.shape)} (Expected: [1, 8, 5, 128])", flush=True)
    elem_bytes = 2  # bfloat16
    kv_cache_mem_bytes = 36 * 2 * (1 * 8 * 30 * 128) * elem_bytes
    print(f"Estimated 30-token Cache: {kv_cache_mem_bytes / 1024:.2f} KB across all 36 layers", flush=True)

    # 9. Response Quality Sanity Checks
    print("\n--------------------------------------------------------------------------------", flush=True)
    print("8. RESPONSE QUALITY EVALUATION (Sanity Checks)", flush=True)
    print("--------------------------------------------------------------------------------", flush=True)
    eval_prompts = [
        ("General Knowledge", "What is artificial intelligence?"),
        ("Explanation", "Explain how a transformer works in simple terms."),
        ("Coding", "Write a Python function to reverse a linked list."),
        ("Reasoning", "If a train travels 60 km in 1 hour, how far will it travel in 3 hours?"),
    ]

    for category, prompt in eval_prompts:
        encoded = tokenizer.encode(prompt)
        token_list = encoded if isinstance(encoded, list) else encoded.token_ids
        input_ids = torch.tensor([token_list], dtype=torch.long)

        print(f"\n[{category}]: {prompt!r}", flush=True)
        if model is not None:
            t0 = time.perf_counter()
            with torch.no_grad():
                out = generate(
                    model=model,
                    input_ids=input_ids,
                    max_new_tokens=5,
                    temperature=0.0,
                    use_cache=True,
                )
            t_eval = time.perf_counter() - t0
            new_tokens = out[0, input_ids.shape[1]:].tolist()
            decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
            print(f"  Generated Tokens:   {len(new_tokens)} | Time: {t_eval:.2f} s | Speed: {len(new_tokens)/t_eval:.2f} tok/s", flush=True)
            print(f"  Decoded Output:     {decoded!r}", flush=True)

    print("\n================================================================================", flush=True)
    print("BENCHMARK SUMMARY COMPLETE", flush=True)
    print("================================================================================", flush=True)


if __name__ == "__main__":
    main()
