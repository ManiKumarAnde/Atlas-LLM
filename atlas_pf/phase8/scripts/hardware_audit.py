"""
ATLAS-PF Phase 8: Hardware Feasibility and System Telemetry Audit.

Inspects CPU, RAM, GPU/VRAM, CUDA, PyTorch, disk space, and computes exact
memory and compute feasibility estimates for 7B-scale models.
"""

import json
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, Dict

import psutil
import torch


def run_hardware_audit() -> Dict[str, Any]:
    # CPU info
    cpu_count_logical = os.cpu_count() or 1
    cpu_count_physical = psutil.cpu_count(logical=False) or cpu_count_logical
    cpu_arch = platform.machine()
    cpu_processor = platform.processor()

    # System Memory
    vmem = psutil.virtual_memory()
    total_ram_gb = vmem.total / (1024**3)
    available_ram_gb = vmem.available / (1024**3)
    used_ram_gb = vmem.used / (1024**3)

    # Disk Space
    disk = shutil.disk_usage(Path.cwd())
    total_disk_gb = disk.total / (1024**3)
    free_disk_gb = disk.free / (1024**3)
    used_disk_gb = disk.used / (1024**3)

    # GPU / CUDA Info
    cuda_available = torch.cuda.is_available()
    gpu_count = torch.cuda.device_count() if cuda_available else 0
    gpus = []
    total_vram_gb = 0.0
    if cuda_available:
        for i in range(gpu_count):
            name = torch.cuda.get_device_name(i)
            props = torch.cuda.get_device_properties(i)
            vram_gb = props.total_memory / (1024**3)
            total_vram_gb += vram_gb
            gpus.append({
                "device_id": i,
                "name": name,
                "vram_gb": round(vram_gb, 2),
                "cuda_capability": f"{props.major}.{props.minor}"
            })

    # PyTorch & Software
    py_version = platform.python_version()
    torch_version = torch.__version__
    cuda_version = torch.version.cuda if cuda_available else "N/A (CPU PyTorch)"

    # 7B Model Memory Estimation
    # Assume typical 7B model has ~7.6 Billion parameters (e.g. Qwen2.5-7B)
    P_7b = 7_615_616_000
    fp32_weights_gb = (P_7b * 4) / (1024**3)      # ~28.37 GB
    fp16_weights_gb = (P_7b * 2) / (1024**3)      # ~14.18 GB
    int8_weights_gb = (P_7b * 1) / (1024**3)      # ~7.09 GB
    int4_weights_gb = (P_7b * 0.5) / (1024**3)    # ~3.55 GB

    # Training / Distillation memory estimation
    # Full precision training: Weights (4B) + Gradients (4B) + AdamW States (8B) + Activations = ~16-20 bytes / param (~115-140 GB RAM)
    # LoRA / Adapter / FFN-only training (only FFN params active):
    # If only MLP is trained (e.g., Reduced MLP = ~1.8B params), memory for student gradients/optimizer is substantially reduced.

    feasibility = {
        "fp32_full_weights_fit_in_ram": available_ram_gb > (fp32_weights_gb + 2.0),
        "fp16_full_weights_fit_in_ram": available_ram_gb > (fp16_weights_gb + 2.0),
        "total_ram_sufficient_for_fp16_cpu_inference": total_ram_gb >= 15.0,
        "available_ram_sufficient_for_fp16_cpu_inference": available_ram_gb >= 14.0,
        "gpu_vram_sufficient_for_fp16_inference": total_vram_gb >= 16.0 if cuda_available else False,
        "disk_sufficient_for_7b_weights": free_disk_gb >= 30.0,
    }

    audit_data = {
        "os": platform.system(),
        "os_release": platform.release(),
        "python_version": py_version,
        "pytorch_version": torch_version,
        "cuda_available": cuda_available,
        "cuda_version": cuda_version,
        "cpu": {
            "processor": cpu_processor,
            "architecture": cpu_arch,
            "physical_cores": cpu_count_physical,
            "logical_cores": cpu_count_logical,
        },
        "memory_ram_gb": {
            "total": round(total_ram_gb, 2),
            "used": round(used_ram_gb, 2),
            "available": round(available_ram_gb, 2),
        },
        "disk_gb": {
            "total": round(total_disk_gb, 2),
            "used": round(used_disk_gb, 2),
            "free": round(free_disk_gb, 2),
        },
        "gpu": {
            "count": gpu_count,
            "total_vram_gb": round(total_vram_gb, 2),
            "devices": gpus,
        },
        "7b_model_memory_estimates_gb": {
            "fp32_weights": round(fp32_weights_gb, 2),
            "fp16_bf16_weights": round(fp16_weights_gb, 2),
            "int8_weights": round(int8_weights_gb, 2),
            "int4_weights": round(int4_weights_gb, 2),
            "full_precision_adamw_training_estimate": round(fp32_weights_gb * 4, 2),
        },
        "feasibility": feasibility,
    }

    return audit_data


if __name__ == "__main__":
    data = run_hardware_audit()
    print("=" * 80)
    print("   ATLAS-PF PHASE 8: HARDWARE & SYSTEM FEASIBILITY AUDIT")
    print("=" * 80)
    print(f"  CPU Cores:        {data['cpu']['physical_cores']} physical / {data['cpu']['logical_cores']} logical ({data['cpu']['architecture']})")
    print(f"  Total RAM:        {data['memory_ram_gb']['total']} GB (Available: {data['memory_ram_gb']['available']} GB)")
    print(f"  GPU / CUDA:       {data['cuda_available']} ({data['cuda_version']}) | GPU Count: {data['gpu']['count']} (VRAM: {data['gpu']['total_vram_gb']} GB)")
    print(f"  Free Disk Space:  {data['disk_gb']['free']} GB")
    print(f"  PyTorch Version:  {data['pytorch_version']}")
    print("-" * 80)
    print("  7B Model Memory Estimates:")
    print(f"    - FP32 Weights:      {data['7b_model_memory_estimates_gb']['fp32_weights']} GB")
    print(f"    - FP16/BF16 Weights: {data['7b_model_memory_estimates_gb']['fp16_bf16_weights']} GB")
    print(f"    - INT8 Weights:      {data['7b_model_memory_estimates_gb']['int8_weights']} GB")
    print(f"    - INT4 Weights:      {data['7b_model_memory_estimates_gb']['int4_weights']} GB")
    print("-" * 80)
    print(f"  Feasibility Summary: {json.dumps(data['feasibility'], indent=4)}")
    print("=" * 80)
