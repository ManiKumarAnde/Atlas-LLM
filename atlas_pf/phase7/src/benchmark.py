"""
ATLAS-PF Phase 7: Inference Speed, Latency, and Memory Benchmarking.

Performs robust statistical measurement across multiple warmup and timed iterations.
"""

import time
import psutil
import torch
from typing import Any, Dict, List
import numpy as np
from transformers import PreTrainedModel, PreTrainedTokenizer


def benchmark_model_inference(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    prompt: str = "Explain the fundamental principles of machine learning and neural networks.",
    warmup_runs: int = 2,
    benchmark_runs: int = 5,
    new_tokens: int = 32,
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Measures inference throughput (tok/s), per-token latency (ms/tok),
    first-token latency (ms), and peak memory usage.
    """
    model.eval()
    model.to(device)

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    # 1. Warm-up runs
    for _ in range(warmup_runs):
        with torch.no_grad():
            _ = model.generate(
                **inputs,
                max_new_tokens=new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

    # 2. Benchmark runs
    throughputs: List[float] = []
    latencies: List[float] = []
    first_token_latencies: List[float] = []

    for _ in range(benchmark_runs):
        # Time first token
        t0 = time.perf_counter()
        with torch.no_grad():
            out_1 = model.generate(
                **inputs,
                max_new_tokens=1,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
        t_first = (time.perf_counter() - t0) * 1000.0
        first_token_latencies.append(t_first)

        # Time full generation
        t_start = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
        elapsed = time.perf_counter() - t_start

        actual_gen_tokens = outputs.shape[1] - inputs.input_ids.shape[1]
        if actual_gen_tokens > 0 and elapsed > 0:
            tok_s = actual_gen_tokens / elapsed
            ms_tok = (elapsed / actual_gen_tokens) * 1000.0
            throughputs.append(tok_s)
            latencies.append(ms_tok)

    # Memory calculations
    total_params = sum(p.numel() for p in model.parameters())
    weight_memory_fp32_mb = round(total_params * 4 / (1024 * 1024), 2)
    weight_memory_fp16_mb = round(total_params * 2 / (1024 * 1024), 2)

    process = psutil.Process()
    rss_mb = round(process.memory_info().rss / (1024 * 1024), 2)

    return {
        "tokens_per_sec_mean": round(float(np.mean(throughputs)), 2),
        "tokens_per_sec_median": round(float(np.median(throughputs)), 2),
        "tokens_per_sec_std": round(float(np.std(throughputs)), 2),
        "latency_ms_per_token_mean": round(float(np.mean(latencies)), 2),
        "first_token_latency_ms_mean": round(float(np.mean(first_token_latencies)), 2),
        "weight_memory_fp32_mb": weight_memory_fp32_mb,
        "weight_memory_fp16_mb": weight_memory_fp16_mb,
        "runtime_rss_mb": rss_mb,
        "total_parameters": total_params
    }
