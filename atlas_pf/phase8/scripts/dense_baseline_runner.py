"""
ATLAS-PF Phase 8: Dense Pretrained Baseline Benchmarker & Generation Evaluator.

Executes:
1. Inference benchmark across sequence lengths (latency, tokens/sec, peak memory) using KV caching
2. Deterministic generation across the 20-prompt validation suite
3. Saves dense_baseline_benchmark.json and dense_baseline_generations.json
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import psutil
import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from transformers import AutoModelForCausalLM, AutoTokenizer

from atlas_pf.phase8.evaluation.validation_prompts import STAGE2_VALIDATION_PROMPTS


def benchmark_dense_model(
    model: nn.Module,
    tokenizer: Any,
    device: str = "cpu",
    seq_lengths: List[int] = [128, 512],
) -> Dict[str, Any]:
    print("Running Dense Baseline Inference Benchmark...", flush=True)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    weight_mem_mb = (total_params * (2 if next(model.parameters()).dtype == torch.float16 else 4)) / (1024**2)

    seq_results = []
    for seq_len in seq_lengths:
        print(f"  Testing sequence length {seq_len}...", flush=True)
        dummy_input = torch.randint(100, 1000, (1, seq_len), device=device)
        attention_mask = torch.ones_like(dummy_input)

        gen_tokens = 8
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model.generate(
                input_ids=dummy_input,
                attention_mask=attention_mask,
                max_new_tokens=gen_tokens,
                min_new_tokens=gen_tokens,
                use_cache=True,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        t1 = time.perf_counter()

        elapsed = t1 - t0
        tok_per_sec = gen_tokens / elapsed
        latency_ms_per_tok = (elapsed / gen_tokens) * 1000.0

        seq_results.append({
            "prompt_length": seq_len,
            "generated_tokens": gen_tokens,
            "elapsed_seconds": round(elapsed, 4),
            "tokens_per_second": round(tok_per_sec, 2),
            "latency_ms_per_token": round(latency_ms_per_tok, 2),
        })
        print(f"    -> Done {seq_len}: {tok_per_sec:.2f} tok/s ({latency_ms_per_tok:.1f} ms/tok)", flush=True)

    # System Memory Snapshot
    vmem = psutil.virtual_memory()

    benchmark_data = {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "dtype": str(next(model.parameters()).dtype),
        "device": device,
        "total_parameters": total_params,
        "weight_memory_mb": round(weight_mem_mb, 2),
        "system_ram_used_gb": round(vmem.used / (1024**3), 2),
        "system_ram_available_gb": round(vmem.available / (1024**3), 2),
        "sequence_benchmarks": seq_results,
    }

    return benchmark_data


def run_dense_baseline_generations(
    model: nn.Module,
    tokenizer: Any,
    device: str = "cpu",
    max_new_tokens: int = 8,
) -> List[Dict[str, Any]]:
    print(f"Running deterministic generation on {len(STAGE2_VALIDATION_PROMPTS)} validation prompts (max_new_tokens={max_new_tokens})...", flush=True)
    model.eval()

    generations = []
    for idx, p_item in enumerate(STAGE2_VALIDATION_PROMPTS):
        pid = p_item["id"]
        cat = p_item["category"]
        prompt_text = p_item["prompt"]

        messages = [{"role": "user", "content": prompt_text}]
        if hasattr(tokenizer, "apply_chat_template"):
            formatted_input = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            formatted_input = prompt_text

        inputs = tokenizer(formatted_input, return_tensors="pt").to(device)

        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                use_cache=True,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        t1 = time.perf_counter()

        gen_text = tokenizer.decode(output_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        gen_tokens_count = len(output_ids[0]) - inputs.input_ids.shape[1]
        elapsed = t1 - t0
        tps = gen_tokens_count / max(elapsed, 1e-4)

        print(f"  [{idx+1}/{len(STAGE2_VALIDATION_PROMPTS)}] Prompt {pid} ({cat}): {gen_tokens_count} tokens in {elapsed:.2f}s ({tps:.2f} tok/s)", flush=True)

        generations.append({
            "prompt_id": pid,
            "category": cat,
            "prompt": prompt_text,
            "response": gen_text.strip(),
            "generated_tokens": gen_tokens_count,
            "latency_seconds": round(elapsed, 4),
            "tokens_per_second": round(tps, 2),
        })

    return generations


def save_dense_baseline_results(
    benchmark_data: Dict[str, Any],
    generations: List[Dict[str, Any]],
    results_dir: Path,
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save benchmark
    bench_path = results_dir / "dense_baseline_benchmark.json"
    with open(bench_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_data, f, indent=4)
    print(f"  Saved: {bench_path}")

    # Save generations
    gen_path = results_dir / "dense_baseline_generations.json"
    with open(gen_path, "w", encoding="utf-8") as f:
        json.dump(generations, f, indent=4)
    print(f"  Saved: {gen_path}")
