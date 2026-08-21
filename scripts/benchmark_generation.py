"""
scripts/benchmark_generation.py — Autoregressive Generation Validation & CPU Baseline Benchmark.
"""

from __future__ import annotations

import os
import time
import torch
import psutil

from atlas.config.model_config import ModelConfig
from atlas.model.generation import generate, sample_next_token
from atlas.model.tokenizer import AtlasTokenizer
from atlas.model.transformer import AtlasTransformer


def measure_memory_mb() -> float:
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def main() -> None:
    print("============================================================")
    print("PHASE 1 — RUN 4B: GENERATION & PERFORMANCE BENCHMARK")
    print("============================================================")

    initial_ram = measure_memory_mb()
    print(f"Initial Process RAM: {initial_ram:.2f} MB")

    # 1. Load Tokenizer & Prompt
    qwen_cfg = ModelConfig.from_preset("qwen3-4b")
    tok = AtlasTokenizer.from_pretrained_with_config(qwen_cfg)
    prompt_text = "What is artificial intelligence?"
    encoded_prompt = tok.encode(prompt_text)
    token_list = encoded_prompt if isinstance(encoded_prompt, list) else encoded_prompt.token_ids
    input_ids = torch.tensor([token_list], dtype=torch.long)
    prompt_len = input_ids.shape[1]

    print(f"\n1. Prompt: {prompt_text!r}")
    print(f"   Token IDs: {input_ids.tolist()} (length: {prompt_len})")

    # 2. Benchmark Model (Debug Configuration)
    cfg = ModelConfig.from_preset("debug")
    torch.manual_seed(42)
    model = AtlasTransformer.from_config(cfg)
    model.eval()

    num_params = model.count_parameters()
    print(f"\n2. Model Architecture: {cfg.model_type} (Layers={cfg.num_layers}, H={cfg.hidden_size}, V={cfg.vocab_size})")
    print(f"   Total Parameters: {num_params:,}")

    # 3. Prefill & First-Token Logits Inspection
    with torch.no_grad():
        prefill_logits = model(input_ids[:, :4] % cfg.vocab_size)  # fit into debug vocab
        last_logits = prefill_logits[:, -1, :]
        top5_values, top5_indices = torch.topk(last_logits, k=5, dim=-1)

    print(f"\n3. Prefill Logits Analysis (Last Prompt Token):")
    print(f"   Shape: {list(last_logits.shape)}")
    print(f"   Top-5 Token IDs: {top5_indices[0].tolist()}")
    print(f"   Top-5 Logit Values: {[round(v, 4) for v in top5_values[0].tolist()]}")

    # 4. Greedy Generation Benchmark
    max_new_tokens = 30
    print(f"\n4. Generating {max_new_tokens} new tokens (Greedy mode, use_cache=True)...")

    start_time = time.perf_counter()
    with torch.no_grad():
        output_ids = generate(
            model=model,
            input_ids=input_ids[:, :4] % cfg.vocab_size,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            use_cache=True,
        )
    end_time = time.perf_counter()

    elapsed = end_time - start_time
    total_tokens = output_ids.shape[1]
    gen_tokens = total_tokens - 4
    tok_per_sec = gen_tokens / elapsed if elapsed > 0 else 0.0

    print(f"   Generated Sequence Length: {total_tokens} (Prompt=4, New={gen_tokens})")
    print(f"   Total Generation Time:     {elapsed:.4f} s")
    print(f"   Generation Throughput:     {tok_per_sec:.2f} tokens/sec")

    # 5. Stochastic Sampling Benchmark (Temperature + Top-P + Top-K)
    print(f"\n5. Generating {max_new_tokens} new tokens (Sampling: temp=0.8, top_k=20, top_p=0.9)...")
    torch.manual_seed(42)
    with torch.no_grad():
        sampled_ids = generate(
            model=model,
            input_ids=input_ids[:, :4] % cfg.vocab_size,
            max_new_tokens=max_new_tokens,
            temperature=0.8,
            top_k=20,
            top_p=0.9,
            use_cache=True,
        )
    print(f"   Sampled Token IDs: {sampled_ids[0].tolist()}")

    # 6. Memory Measurement
    final_ram = measure_memory_mb()
    print(f"\n6. Memory Consumption:")
    print(f"   Peak RAM: {final_ram:.2f} MB (Delta: {final_ram - initial_ram:+.2f} MB)")
    print("\n============================================================")
    print("BENCHMARK COMPLETED SUCCESSFULLY")
    print("============================================================")


if __name__ == "__main__":
    main()
