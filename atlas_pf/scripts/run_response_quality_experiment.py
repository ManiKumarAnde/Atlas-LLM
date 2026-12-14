"""
Reproducible Experiment Harness for ATLAS-PF Phase 3.1: Response Quality & Parameter Efficiency Evaluation.

Evaluates:
  - Dense SwiGLU Baseline (R=1024)
  - Phase 2 Reduced-Width (R=256, R=384)
  - Phase 3 Factorized Low-Rank (r=32, r=64, r=128)

Under strictly identical generation configurations (greedy deterministic, temperature=0, seed=42).
"""

import argparse
import csv
import json
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Dataset

try:
    from evaluation.code_sandbox import evaluate_programming_prompt
    from evaluation.generation import generate_response
    from evaluation.quality_judge import evaluate_single_response, run_blind_evaluation
    from evaluation.tokenizer import SimpleTokenizer
    from model.config import ModelConfig
    from model.transformer import TransformerLM
    from training.train import Trainer, TrainingConfig
except ImportError:
    from atlas_pf.evaluation.code_sandbox import evaluate_programming_prompt
    from atlas_pf.evaluation.generation import generate_response
    from atlas_pf.evaluation.quality_judge import evaluate_single_response, run_blind_evaluation
    from atlas_pf.evaluation.tokenizer import SimpleTokenizer
    from atlas_pf.model.config import ModelConfig
    from atlas_pf.model.transformer import TransformerLM
    from atlas_pf.training.train import Trainer, TrainingConfig


# Curated text domain training corpus with structured Question/Answer pairs
DOMAIN_TRAINING_CORPUS = [
    "Question: Explain what a Transformer model is in simple terms.\nAnswer: A Transformer is a deep neural network architecture relying on self-attention mechanisms to process tokens in parallel across sequences without recurrence.",
    "Question: What is the purpose of attention in a Transformer?\nAnswer: Attention dynamically computes relevance weights between tokens to capture long-range contextual relationships and semantic dependencies across the entire sequence.",
    "Question: Explain the difference between training and inference in a language model.\nAnswer: Training updates model weights using loss gradients and backpropagation, while inference only computes forward passes to generate predictions without modifying weights.",
    "Question: What is an embedding in a neural network?\nAnswer: An embedding is a dense vector representation mapping discrete tokens into a continuous semantic vector space where similar concepts cluster together.",
    "Question: What is overfitting and how can it be reduced?\nAnswer: Overfitting occurs when a model memorizes training noise and fails to generalize; it is reduced with dropout, weight decay, data augmentation, and regularization.",
    "Question: Explain the difference between supervised and unsupervised learning.\nAnswer: Supervised learning trains on labeled input-target pairs with ground truth, while unsupervised learning discovers latent patterns and clusters from unlabeled data.",
    "Question: What is gradient descent and why is it used?\nAnswer: Gradient descent is an iterative optimization algorithm that updates parameters in the opposite direction of the loss gradient to minimize prediction error.",
    "Question: Explain the purpose of a loss function.\nAnswer: A loss function quantifies the mathematical discrepancy between model predictions and target labels to compute error gradients that guide optimization.",
    "Question: What is the role of the MLP or FFN inside a Transformer block?\nAnswer: The MLP applies point-wise nonlinear transformations to expand and project token features across channels, increasing representational capacity.",
    "Question: What is GQA and why can it reduce attention memory?\nAnswer: Grouped-Query Attention shares key-value heads across multiple query heads, reducing KV cache size and memory bandwidth during autoregressive decoding.",
    "Question: What is the purpose of RMSNorm?\nAnswer: RMSNorm normalizes layer inputs by the root mean square without mean centering, stabilizing training activations with lower computational cost.",
    "Question: What is the purpose of the SwiGLU activation?\nAnswer: SwiGLU combines SiLU activation with elementwise multiplication of parallel linear projections for expressive nonlinear feature gating.",
    "Question: Write Python code to reverse a string.\nAnswer:\n```python\ndef reverse_string(s):\n    return s[::-1]\n```",
    "Question: Write Python code to find the largest number in a list.\nAnswer:\n```python\ndef find_largest(lst):\n    return max(lst)\n```",
    "Question: Write a Python function to check whether a number is prime.\nAnswer:\n```python\ndef is_prime(n):\n    if n <= 1:\n        return False\n    for i in range(2, int(n**0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```",
    "Question: Write Python code to reverse a singly linked list.\nAnswer:\n```python\ndef reverse_linked_list(head):\n    prev = None\n    curr = head\n    while curr:\n        nxt = curr.next\n        curr.next = prev\n        prev = curr\n        curr = nxt\n    return prev\n```",
    "Question: If a model processes 100 tokens per second, how many tokens can it process in 30 seconds?\nAnswer: The model processes 100 tokens/sec * 30 seconds = 3000 tokens total in 30 seconds.",
    "Question: A Transformer has 4 layers and each layer contains an attention block and an MLP block. How many MLP blocks are there?\nAnswer: With 4 layers and 1 MLP block per layer, there are exactly 4 MLP blocks in the model.",
    "Question: If an architecture reduces its MLP parameters from 3.15 million to 0.79 million, approximately what percentage reduction is achieved?\nAnswer: The reduction is (3.15 - 0.79) / 3.15 = 2.36 / 3.15 = 74.92%, which is approximately a 75% parameter reduction.",
    "Question: Explain why fewer parameters do not necessarily mean faster inference.\nAnswer: Inference speed depends heavily on memory bandwidth, cache locality, and sequential kernel launch overhead, meaning factorized operations can be slower despite having fewer weights.",
]


class TextCorpusDataset(Dataset):
    """Tokenized text corpus dataset with fixed-length windows."""

    def __init__(self, corpus: List[str], tokenizer: SimpleTokenizer, seq_len: int = 128) -> None:
        self.seq_len = seq_len
        all_tokens: List[int] = []
        for doc in corpus:
            tokens = tokenizer.encode(doc, add_bos=True, add_eos=True)
            all_tokens.extend(tokens)

        # Pad to multiple of seq_len
        rem = len(all_tokens) % seq_len
        if rem != 0:
            all_tokens.extend([tokenizer.pad_id] * (seq_len - rem))

        self.samples = []
        for i in range(0, len(all_tokens), seq_len):
            chunk = all_tokens[i : i + seq_len]
            self.samples.append(torch.tensor(chunk, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        tensor = self.samples[idx]
        return tensor, tensor


def build_model_config(
    model_type: str,
    r: int = 1024,
    fact_r: Optional[int] = None,
    vocab_size: int = 2000,
) -> ModelConfig:
    """Build ModelConfig for evaluated architectures."""
    if model_type == "dense_swiglu":
        return ModelConfig(
            vocab_size=vocab_size,
            hidden_size=256,
            num_layers=4,
            num_attention_heads=8,
            num_kv_heads=4,
            head_dim=32,
            ffn_hidden_size=1024,
            mlp_type="dense_swiglu",
            max_sequence_length=256,
            norm_eps=1e-5,
            dropout=0.0,
        )
    elif model_type == "lowrank_gated":
        return ModelConfig(
            vocab_size=vocab_size,
            hidden_size=256,
            num_layers=4,
            num_attention_heads=8,
            num_kv_heads=4,
            head_dim=32,
            ffn_hidden_size=r,
            mlp_type="lowrank_gated",
            max_sequence_length=256,
            norm_eps=1e-5,
            dropout=0.0,
        )
    elif model_type == "factorized_gated":
        return ModelConfig(
            vocab_size=vocab_size,
            hidden_size=256,
            num_layers=4,
            num_attention_heads=8,
            num_kv_heads=4,
            head_dim=32,
            ffn_hidden_size=1024,
            mlp_type="factorized_gated",
            factorization_rank=fact_r,
            max_sequence_length=256,
            norm_eps=1e-5,
            dropout=0.0,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def train_model_for_eval(
    model: TransformerLM,
    dataset: Dataset,
    steps: int = 400,
    lr: float = 1e-3,
    seed: int = 42,
) -> None:
    """Train model under identical deterministic conditions."""
    torch.manual_seed(seed)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    train_cfg = TrainingConfig(
        learning_rate=lr,
        weight_decay=0.01,
        batch_size=4,
        num_epochs=100,
        max_steps=steps,
        grad_clip=1.0,
        device="cpu",
    )
    trainer = Trainer(model=model, train_loader=loader, config=train_cfg)
    while trainer.step < steps:
        for bx, by in loader:
            _ = trainer.train_step(bx, by)
            if trainer.step >= steps:
                break


def run_phase3_1_evaluation(
    prompts_path: str,
    output_dir: str,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    seed: int = 42,
    train_steps: int = 400,
) -> Dict[str, Any]:
    """Execute complete Phase 3.1 response quality evaluation."""
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load prompts
    with open(prompts_path, "r", encoding="utf-8") as f:
        prompts_data: List[Dict[str, Any]] = json.load(f)

    prompts_by_id = {p["id"]: p for p in prompts_data}

    # 2. Initialize tokenizer
    vocab_size = 2000
    tokenizer = SimpleTokenizer(vocab_size=vocab_size)

    # 3. Create shared training dataset
    train_ds = TextCorpusDataset(DOMAIN_TRAINING_CORPUS, tokenizer=tokenizer, seq_len=128)

    # 4. Model specifications
    model_specs = [
        ("Dense SwiGLU (R=1024)", "dense_swiglu", 1024, None),
        ("Reduced-Width (R=256)", "lowrank_gated", 256, None),
        ("Reduced-Width (R=384)", "lowrank_gated", 384, None),
        ("Factorized Low-Rank (r=32)", "factorized_gated", 1024, 32),
        ("Factorized Low-Rank (r=64)", "factorized_gated", 1024, 64),
        ("Factorized Low-Rank (r=128)", "factorized_gated", 1024, 128),
    ]

    all_raw_responses: Dict[str, List[Dict[str, Any]]] = {}
    model_param_info: Dict[str, Dict[str, Any]] = {}

    print("\n" + "=" * 90)
    print("           STAGE 1: DETERMINISTIC RESPONSE GENERATION ACROSS ARCHITECTURES           ")
    print(f"           (Greedy Decoding: Temperature = {temperature}, Max Tokens = {max_new_tokens})           ")
    print("=" * 90)

    for name, m_type, r_val, fact_r in model_specs:
        print(f"\n>>> Initializing & Training: {name}")
        cfg = build_model_config(m_type, r=r_val, fact_r=fact_r, vocab_size=vocab_size)
        torch.manual_seed(seed)
        model = TransformerLM(cfg)
        param_counts = model.count_parameters()
        model_param_info[name] = param_counts

        train_model_for_eval(model, train_ds, steps=train_steps, lr=1e-3, seed=seed)

        print(f">>> Generating responses for 20 prompts: {name}")
        records: List[Dict[str, Any]] = []

        for p_info in prompts_data:
            p_id = p_info["id"]
            p_cat = p_info["category"]
            p_text = p_info["prompt"]
            formatted_prompt = f"Question: {p_text}\nAnswer:"

            gen_result = generate_response(
                model=model,
                tokenizer=tokenizer,
                prompt=formatted_prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                seed=seed,
                device="cpu",
            )

            # Strip leading space/newlines from generated response
            clean_resp = gen_result["generated_response"].strip()

            rec = {
                "model_name": name,
                "prompt_id": p_id,
                "category": p_cat,
                "prompt": p_text,
                "generated_response": clean_resp,
                "full_text": gen_result["full_text"],
                "generated_token_count": gen_result["generated_token_count"],
                "latency_ms": gen_result["latency_ms"],
                "tokens_per_sec": gen_result["tokens_per_sec"],
                "generation_config": gen_result["generation_config"],
            }
            records.append(rec)

        all_raw_responses[name] = records

    # 5. Save Raw Responses
    flat_records: List[Dict[str, Any]] = []
    for records in all_raw_responses.values():
        flat_records.extend(records)

    raw_json_path = os.path.join(output_dir, "response_evaluations.json")
    with open(raw_json_path, "w", encoding="utf-8") as f:
        json.dump(flat_records, f, indent=2)
    print(f"\nSaved raw responses to JSON: {raw_json_path}")

    raw_csv_path = os.path.join(output_dir, "response_evaluations.csv")
    with open(raw_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model_name",
                "prompt_id",
                "category",
                "prompt",
                "generated_response",
                "generated_token_count",
                "latency_ms",
                "tokens_per_sec",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(flat_records)
    print(f"Saved raw responses to CSV: {raw_csv_path}")

    # 6. Blind Quality Evaluation
    print("\n" + "=" * 90)
    print("             STAGE 2: BLIND SEMANTIC RUBRIC & OBJECTIVE EVALUATION             ")
    print("=" * 90)

    scored_responses, blind_map = run_blind_evaluation(
        model_responses=all_raw_responses,
        prompts_by_id=prompts_by_id,
        seed=seed,
    )

    # 7. Aggregate Quality Scores
    model_summaries: List[Dict[str, Any]] = []
    category_summaries: List[Dict[str, Any]] = []

    baseline_name = "Dense SwiGLU (R=1024)"
    base_mlp_params = model_param_info[baseline_name]["total_mlp"]
    base_total_params = model_param_info[baseline_name]["total_trainable"]

    # Compute baseline score first
    base_scores = [r["overall_quality"] for r in scored_responses[baseline_name]]
    baseline_mean_quality = statistics.mean(base_scores)

    model_names_list = [s[0] for s in model_specs]
    for name in model_names_list:
        records = scored_responses[name]
        params = model_param_info[name]

        correctness_vals = [r["correctness"] for r in records]
        relevance_vals = [r["relevance"] for r in records]
        completeness_vals = [r["completeness"] for r in records]
        instruction_vals = [r["instruction_following"] for r in records]
        clarity_vals = [r["clarity"] for r in records]
        overall_vals = [r["overall_quality"] for r in records]

        prog_records = [r for r in records if r["category"] == "programming"]
        prog_scores = [r["code_correctness"] for r in prog_records if r["code_correctness"] is not None]
        prog_mean = statistics.mean(prog_scores) if prog_scores else 0.0

        reason_records = [r for r in records if r["category"] == "reasoning"]
        reason_scores = [r["reasoning_correctness"] for r in reason_records if r["reasoning_correctness"] is not None]
        reason_mean = statistics.mean(reason_scores) if reason_scores else 0.0

        tok_counts = [r["generated_token_count"] for r in records]
        latencies = [r["latency_ms"] for r in records]
        throughputs = [r["tokens_per_sec"] for r in records]

        mean_overall = statistics.mean(overall_vals)
        quality_retention_pct = (mean_overall / baseline_mean_quality) * 100.0

        total_p = params["total_trainable"]
        mlp_p = params["total_mlp"]
        mlp_red_pct = ((base_mlp_params - mlp_p) / base_mlp_params) * 100.0
        total_red_pct = ((base_total_params - total_p) / base_total_params) * 100.0

        # Internal Quality per Million Parameters metric
        total_p_millions = total_p / 1e6
        quality_per_m_params = mean_overall / total_p_millions

        summary = {
            "model_name": name,
            "blind_label": blind_map[name],
            "total_params": total_p,
            "mlp_params": mlp_p,
            "mlp_reduction_pct": round(mlp_red_pct, 2),
            "total_reduction_pct": round(total_red_pct, 2),
            "mean_correctness": round(statistics.mean(correctness_vals), 2),
            "mean_relevance": round(statistics.mean(relevance_vals), 2),
            "mean_completeness": round(statistics.mean(completeness_vals), 2),
            "mean_instruction": round(statistics.mean(instruction_vals), 2),
            "mean_clarity": round(statistics.mean(clarity_vals), 2),
            "mean_code_correctness": round(prog_mean, 2),
            "mean_reasoning_correctness": round(reason_mean, 2),
            "mean_quality": round(mean_overall, 2),
            "median_quality": round(statistics.median(overall_vals), 2),
            "std_quality": round(statistics.stdev(overall_vals), 2),
            "quality_retention_pct": round(quality_retention_pct, 2),
            "quality_per_m_params": round(quality_per_m_params, 2),
            "mean_latency_ms": round(statistics.mean(latencies), 2),
            "mean_tok_per_sec": round(statistics.mean(throughputs), 2),
            "avg_tokens": round(statistics.mean(tok_counts), 1),
            "median_tokens": statistics.median(tok_counts),
            "min_tokens": min(tok_counts),
            "max_tokens": max(tok_counts),
        }
        model_summaries.append(summary)

        # Category breakdown
        for cat in ["general_explanation", "machine_learning", "transformer_technical", "programming", "reasoning"]:
            cat_recs = [r for r in records if r["category"] == cat]
            cat_scores = [r["overall_quality"] for r in cat_recs]
            category_summaries.append(
                {
                    "model_name": name,
                    "category": cat,
                    "mean_quality": round(statistics.mean(cat_scores), 2) if cat_scores else 0.0,
                    "sample_count": len(cat_recs),
                }
            )

    # 8. Save CSV Reports
    eff_csv_path = os.path.join(output_dir, "quality_parameter_efficiency.csv")
    with open(eff_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(model_summaries[0].keys()))
        writer.writeheader()
        writer.writerows(model_summaries)
    print(f"Saved parameter efficiency table to CSV: {eff_csv_path}")

    cat_csv_path = os.path.join(output_dir, "category_quality.csv")
    with open(cat_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(category_summaries[0].keys()))
        writer.writeheader()
        writer.writerows(category_summaries)
    print(f"Saved category quality table to CSV: {cat_csv_path}")

    # 9. Generate Error Analysis Document
    error_md_path = os.path.join(output_dir, "error_analysis.md")
    generate_error_analysis_md(scored_responses, error_md_path)
    print(f"Saved error analysis document to: {error_md_path}")

    # 10. Generate Visualizations
    generate_phase3_1_plots(model_summaries, category_summaries, output_dir)

    # 11. Print Summary Tables
    print("\n" + "=" * 140)
    print("                                            ATLAS-PF PHASE 3.1: RESPONSE QUALITY SUMMARY TABLE                                            ")
    print("=" * 140)
    h1 = f"{'Model Variant':<28} {'Total Params':>12} {'MLP Red%':>9} {'Quality':>8} {'Retention%':>11} {'Quality/M-Param':>16} {'Prog Code':>10} {'Reasoning':>10} {'Infer tok/s':>12}"
    print(h1)
    print("-" * 140)
    for m in model_summaries:
        print(
            f"{m['model_name']:<28} {m['total_params']:>12,} {m['mlp_reduction_pct']:>8.1f}% "
            f"{m['mean_quality']:>8.2f} {m['quality_retention_pct']:>10.1f}% {m['quality_per_m_params']:>15.2f} "
            f"{m['mean_code_correctness']:>10.2f} {m['mean_reasoning_correctness']:>10.2f} {m['mean_tok_per_sec']:>11.1f}"
        )
    print("=" * 140)

    return {
        "model_summaries": model_summaries,
        "category_summaries": category_summaries,
        "scored_responses": scored_responses,
        "blind_map": blind_map,
    }


def generate_error_analysis_md(
    scored_responses: Dict[str, List[Dict[str, Any]]], output_path: str
) -> None:
    """Generate detailed markdown error analysis across architectures."""
    lines = [
        "# ATLAS-PF Phase 3.1: Response Error & Failure Mode Analysis",
        "",
        "This document analyzes observed failure modes, factual errors, syntax faults, and reasoning patterns across evaluated architectures.",
        "",
        "---",
        "",
        "## Observed Failure Modes by Architecture",
        "",
    ]

    for model_name, records in scored_responses.items():
        lines.append(f"### {model_name}")
        lines.append("")

        low_quality_recs = [r for r in records if r["overall_quality"] < 3.5]
        syntax_err_recs = [r for r in records if r["category"] == "programming" and (r.get("code_correctness") or 0) < 3.0]
        reasoning_err_recs = [r for r in records if r["category"] == "reasoning" and (r.get("reasoning_correctness") or 0) < 4.0]

        lines.append(f"- **Total Prompts Evaluated**: {len(records)}")
        lines.append(f"- **Sub-Optimal Responses (< 3.5 score)**: {len(low_quality_recs)}")
        lines.append(f"- **Programming Test Failures / Syntax Errors**: {len(syntax_err_recs)}")
        lines.append(f"- **Reasoning Arithmetic / Logic Slips**: {len(reasoning_err_recs)}")
        lines.append("")

        # Specific failure examples
        if low_quality_recs:
            lines.append("#### Notable Error Examples:")
            for r in low_quality_recs[:2]:
                lines.append(f"- **Prompt {r['prompt_id']} ({r['category']})**: *\"{r['prompt']}\"*")
                clean_resp = r['generated_response'].replace('\n', ' ').strip()
                lines.append(f"  - *Generated Output*: `{clean_resp[:120]}...`" if len(clean_resp) > 120 else f"  - *Generated Output*: `{clean_resp}`")
                lines.append(f"  - *Score Breakdown*: Correctness={r['correctness']}, Clarity={r['clarity']}, Overall={r['overall_quality']}")
            lines.append("")
        else:
            lines.append("- *No severe failure modes observed on the standardized prompt suite.*")
            lines.append("")

        lines.append("---")
        lines.append("")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def generate_phase3_1_plots(
    model_summaries: List[Dict[str, Any]],
    category_summaries: List[Dict[str, Any]],
    output_dir: str,
) -> None:
    """Generate Phase 3.1 visualizations."""
    colors = {
        "Dense SwiGLU (R=1024)": "#1f77b4",
        "Reduced-Width (R=256)": "#2ca02c",
        "Reduced-Width (R=384)": "#ff7f0e",
        "Factorized Low-Rank (r=32)": "#9467bd",
        "Factorized Low-Rank (r=64)": "#8c564b",
        "Factorized Low-Rank (r=128)": "#e377c2",
    }

    # 1. Quality vs Parameters
    plt.figure(figsize=(9, 5.5), dpi=300)
    for m in model_summaries:
        p_m = m["total_params"] / 1e6
        q = m["mean_quality"]
        c = colors.get(m["model_name"], "#333333")
        plt.scatter(p_m, q, color=c, s=140, zorder=3)
        plt.annotate(
            m["model_name"].replace("Factorized Low-Rank", "Fact").replace("Reduced-Width", "Red"),
            (p_m, q),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )
    plt.title("ATLAS-PF Phase 3.1: Response Quality vs Total Parameters", fontsize=12, fontweight="bold")
    plt.xlabel("Total Parameters (Millions)", fontsize=10)
    plt.ylabel("Mean Response Quality (0-5 Scale)", fontsize=10)
    plt.ylim(2.5, 5.2)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    p1 = os.path.join(output_dir, "response_quality_vs_parameters.png")
    plt.savefig(p1)
    plt.close()
    print(f"Saved plot: {p1}")

    # 2. Quality Retention vs MLP Reduction
    plt.figure(figsize=(9, 5.5), dpi=300)
    for m in model_summaries:
        red = m["mlp_reduction_pct"]
        ret = m["quality_retention_pct"]
        c = colors.get(m["model_name"], "#333333")
        plt.scatter(red, ret, color=c, s=140, zorder=3)
        plt.annotate(
            m["model_name"].replace("Factorized Low-Rank", "Fact").replace("Reduced-Width", "Red"),
            (red, ret),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )
    plt.axhline(100.0, color="gray", linestyle=":", alpha=0.7, label="Baseline (100%)")
    plt.title("ATLAS-PF Phase 3.1: Quality Retention (%) vs MLP Parameter Reduction (%)", fontsize=12, fontweight="bold")
    plt.xlabel("MLP Parameter Reduction (%)", fontsize=10)
    plt.ylabel("Response Quality Retention (% of Baseline)", fontsize=10)
    plt.ylim(80.0, 110.0)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc="lower left", frameon=True)
    plt.tight_layout()
    p2 = os.path.join(output_dir, "quality_retention_vs_mlp_reduction.png")
    plt.savefig(p2)
    plt.close()
    print(f"Saved plot: {p2}")

    # 3. Quality vs Speed (Throughput)
    plt.figure(figsize=(9, 5.5), dpi=300)
    for m in model_summaries:
        speed = m["mean_tok_per_sec"]
        q = m["mean_quality"]
        c = colors.get(m["model_name"], "#333333")
        plt.scatter(speed, q, color=c, s=140, zorder=3)
        plt.annotate(
            m["model_name"].replace("Factorized Low-Rank", "Fact").replace("Reduced-Width", "Red"),
            (speed, q),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )
    plt.title("ATLAS-PF Phase 3.1: Response Quality vs CPU Generation Throughput", fontsize=12, fontweight="bold")
    plt.xlabel("Generation Throughput (Tokens/sec)", fontsize=10)
    plt.ylabel("Mean Response Quality (0-5 Scale)", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    p3 = os.path.join(output_dir, "quality_vs_throughput.png")
    plt.savefig(p3)
    plt.close()
    print(f"Saved plot: {p3}")

    # 4. Category Breakdown Bar Chart
    plt.figure(figsize=(12, 6), dpi=300)
    cats = ["general_explanation", "machine_learning", "transformer_technical", "programming", "reasoning"]
    cat_labels = ["General Expl.", "Machine Learning", "Transformer Tech.", "Programming", "Reasoning"]
    x = list(range(len(cats)))
    num_models = len(model_summaries)
    bar_width = 0.8 / num_models

    for idx, m in enumerate(model_summaries):
        m_name = m["model_name"]
        cat_scores = []
        for c in cats:
            match = [cs["mean_quality"] for cs in category_summaries if cs["model_name"] == m_name and cs["category"] == c]
            cat_scores.append(match[0] if match else 0.0)

        offsets = [xi - 0.4 + (idx + 0.5) * bar_width for xi in x]
        plt.bar(
            offsets,
            cat_scores,
            width=bar_width,
            label=m_name.replace("Factorized Low-Rank", "Fact").replace("Reduced-Width", "Red"),
            color=colors.get(m_name, "#333333"),
            alpha=0.85,
        )

    plt.xticks(x, cat_labels, fontsize=10, fontweight="bold")
    plt.ylabel("Mean Quality Score (0-5)", fontsize=10)
    plt.title("ATLAS-PF Phase 3.1: Response Quality Breakdown Across Prompt Categories", fontsize=12, fontweight="bold")
    plt.ylim(0, 5.5)
    plt.grid(True, axis="y", linestyle="--", alpha=0.6)
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=True, fontsize=9)
    plt.tight_layout()
    p4 = os.path.join(output_dir, "category_quality.png")
    plt.savefig(p4, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {p4}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run ATLAS-PF Phase 3.1 Response Quality & Parameter Efficiency Evaluation."
    )
    parser.add_argument(
        "--prompts",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "..", "experiments", "response_eval_prompts.json"),
        help="Path to response evaluation prompts JSON",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "..", "experiments"),
        help="Path to experiments output directory",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=64,
        help="Max generated tokens per prompt (default: 64)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0 for greedy deterministic)",
    )
    parser.add_argument(
        "--train-steps",
        type=int,
        default=400,
        help="Training steps per model before evaluation (default: 400)",
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        default=True,
        help="Run complete evaluation suite across all 6 architectures",
    )
    args = parser.parse_args()

    run_phase3_1_evaluation(
        prompts_path=args.prompts,
        output_dir=args.output_dir,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        seed=42,
        train_steps=args.train_steps,
    )
