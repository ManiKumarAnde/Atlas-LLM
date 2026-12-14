"""
ATLAS-PF Phase 8: Master Stage 2 Execution Runner.

Coordinates:
1. Model loading & memory telemetry
2. Instantiated parameter & module audit
3. Dense baseline latency, throughput, and memory benchmark
4. 20-prompt validation generation
5. Single-layer SVD factorization and reconstruction benchmark
6. Result serialization and markdown reporting
"""

import gc
import json
import sys
import time
from pathlib import Path
import psutil
import torch

_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from transformers import AutoModelForCausalLM, AutoTokenizer

from atlas_pf.phase8.scripts.dense_baseline_runner import (
    benchmark_dense_model,
    run_dense_baseline_generations,
    save_dense_baseline_results,
)
from atlas_pf.phase8.scripts.instantiated_model_audit import (
    audit_instantiated_model,
    save_instantiated_audit_reports,
)
from atlas_pf.phase8.scripts.single_layer_experiment import (
    run_single_layer_experiment,
    save_single_layer_results,
)

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def run_stage2_pipeline() -> None:
    print("=" * 80)
    print("   ATLAS-PF PHASE 8: STAGE 2 — PRETRAINED 7B BASELINE & ARCHITECTURE SETUP")
    print("=" * 80)

    # Telemetry before load
    vmem_before = psutil.virtual_memory()
    print(f"Initial System Memory: {vmem_before.available / (1024**3):.2f} GB available (Total: {vmem_before.total / (1024**3):.2f} GB)")

    # 1. Load Tokenizer & Model
    print("\n>>> STEP 1: Loading Tokenizer & Model...")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    t1 = time.perf_counter()
    load_time = t1 - t0

    vmem_after = psutil.virtual_memory()
    print(f"Model loaded successfully in {load_time:.2f}s!")
    print(f"Memory after loading: {vmem_after.available / (1024**3):.2f} GB available")

    # 2. Instantiated Model Audit
    print("\n>>> STEP 2: Instantiated Model Audit...")
    audit_data = audit_instantiated_model(model, MODEL_ID)
    audit_data["loading_telemetry"] = {
        "load_time_seconds": round(load_time, 2),
        "dtype": str(next(model.parameters()).dtype),
        "device": str(next(model.parameters()).device),
        "ram_before_gb": round(vmem_before.available / (1024**3), 2),
        "ram_after_gb": round(vmem_after.available / (1024**3), 2),
    }
    save_instantiated_audit_reports(audit_data, RESULTS_DIR)

    # 3. Dense Baseline Benchmark
    print("\n>>> STEP 3: Dense Baseline Inference Benchmark...")
    bench_data = benchmark_dense_model(model, tokenizer, device="cpu", seq_lengths=[128, 512])
    bench_data["model_loading_time_seconds"] = round(load_time, 2)

    # 4. Dense Baseline 20-Prompt Generations
    print("\n>>> STEP 4: Dense Baseline 20-Prompt Generation...")
    generations = run_dense_baseline_generations(model, tokenizer, device="cpu", max_new_tokens=8)
    save_dense_baseline_results(bench_data, generations, RESULTS_DIR)

    # 5. Single-Layer SVD & Energy Reconstruction Benchmark
    print("\n>>> STEP 5: Single-Layer SVD & Energy Reconstruction Benchmark...")
    layer0_mlp = model.model.layers[0].mlp
    single_layer_res = run_single_layer_experiment(layer0_mlp, layer_idx=0)
    save_single_layer_results(single_layer_res, RESULTS_DIR)

    print("\n" + "=" * 80)
    print("   STAGE 2 COMPLETED SUCCESSFULLY.")
    print(f"   Results saved to: {RESULTS_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    run_stage2_pipeline()
