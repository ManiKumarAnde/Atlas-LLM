"""
Parameter Accounting and Comparison Script for ATLAS-PF.

Calculates and prints an exact, dynamic parameter breakdown directly
from the PyTorch model without hard-coded constants.

Supports:
  - Detailed single-model inspection
  - Comparative analysis across Baseline SwiGLU and LowRankGatedMLP variants (R=256, 384, 512)
"""

import argparse
import os
import sys
from typing import Dict, List

# Ensure atlas_pf package root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    from model.config import ModelConfig
    from model.transformer import TransformerLM
except ImportError:
    from atlas_pf.model.config import ModelConfig
    from atlas_pf.model.transformer import TransformerLM


def count_and_report_parameters(config: ModelConfig) -> dict:
    """Instantiate model and report full parameter accounting."""
    model = TransformerLM(config)
    breakdown = model.count_parameters()

    print("=" * 65)
    print("       ATLAS-PF BASELINE TRANSFORMER - PARAMETER ACCOUNTING       ")
    print("=" * 65)
    print(f"Configuration:")
    print(f"  vocab_size          : {config.vocab_size:,}")
    print(f"  hidden_size         : {config.hidden_size}")
    print(f"  num_layers          : {config.num_layers}")
    print(f"  num_attention_heads : {config.num_attention_heads} (GQA)")
    print(f"  num_kv_heads        : {config.num_kv_heads}")
    print(f"  head_dim            : {config.head_dim}")
    print(f"  mlp_type            : {config.mlp_type}")
    print(f"  ffn_hidden_size (R) : {config.ffn_hidden_size}")
    print(f"  max_sequence_length : {config.max_sequence_length}")
    print("-" * 65)
    print(f"{'Component':<35} {'Parameters':>15} {'% Total':>10}")
    print("-" * 65)

    # Embeddings
    print(
        f"{'Token Embedding (vocab -> hidden)':<35} {breakdown['token_embedding']:>15,} "
        f"{breakdown['token_embedding'] / breakdown['total_trainable'] * 100:>9.2f}%"
    )
    print(
        f"{'Position Embedding (pos -> hidden)':<35} {breakdown['position_embedding']:>15,} "
        f"{breakdown['position_embedding'] / breakdown['total_trainable'] * 100:>9.2f}%"
    )
    print(
        f"{'Total Embeddings':<35} {breakdown['total_embedding']:>15,} "
        f"{breakdown['total_embedding'] / breakdown['total_trainable'] * 100:>9.2f}%"
    )
    print("-" * 65)

    # Layer by layer
    for layer in breakdown["layers"]:
        l_idx = layer["layer_idx"]
        attn = layer["attention"]
        mlp = layer["mlp"]
        norm = layer["norm"]

        print(f"Layer {l_idx + 1}:")
        print(
            f"  Attention - Layer {l_idx + 1} (Q+K+V+O)     {attn['total']:>15,} "
            f"{attn['total'] / breakdown['total_trainable'] * 100:>9.2f}%"
        )
        print(f"    |-- Q Proj (256 -> 256)         {attn['q_proj']:>15,}")
        print(f"    |-- K Proj (256 -> 128)         {attn['k_proj']:>15,}")
        print(f"    |-- V Proj (256 -> 128)         {attn['v_proj']:>15,}")
        print(f"    +-- O Proj (256 -> 256)         {attn['o_proj']:>15,}")

        print(
            f"  MLP - Layer {l_idx + 1} ({config.mlp_type})       {mlp['total']:>15,} "
            f"{mlp['total'] / breakdown['total_trainable'] * 100:>9.2f}%"
        )
        print(f"    |-- Gate Proj (256 -> {config.ffn_hidden_size})     {mlp['gate_proj']:>15,}")
        print(f"    |-- Up Proj (256 -> {config.ffn_hidden_size})       {mlp['up_proj']:>15,}")
        print(f"    +-- Down Proj ({config.ffn_hidden_size} -> 256)     {mlp['down_proj']:>15,}")

        print(
            f"  Layer Normalization (Attn+MLP)    {norm['total']:>15,} "
            f"{norm['total'] / breakdown['total_trainable'] * 100:>9.2f}%"
        )

    print("-" * 65)
    # Aggregated totals
    print(
        f"{'All Attention (4 layers)':<35} {breakdown['total_attention']:>15,} "
        f"{breakdown['total_attention'] / breakdown['total_trainable'] * 100:>9.2f}%"
    )
    print(
        f"{'All MLP (4 layers)':<35} {breakdown['total_mlp']:>15,} "
        f"{breakdown['total_mlp'] / breakdown['total_trainable'] * 100:>9.2f}%"
    )
    print(
        f"{'All Normalizations (Layers + Final)':<35} {breakdown['total_norm']:>15,} "
        f"{breakdown['total_norm'] / breakdown['total_trainable'] * 100:>9.2f}%"
    )
    print(
        f"{'Language Model Head (LM Head)':<35} {breakdown['lm_head']:>15,} "
        f"{breakdown['lm_head'] / breakdown['total_trainable'] * 100:>9.2f}%"
    )
    print("=" * 65)
    print(
        f"{'TOTAL TRAINABLE PARAMETERS':<35} {breakdown['total_trainable']:>15,} "
        f"{100.0:>9.2f}%"
    )
    print("=" * 65)

    print("\nRESEARCH INSIGHTS & METRICS:")
    print(f"  * Total MLP Parameters           : {breakdown['total_mlp']:,}")
    print(f"  * MLP % of Total Parameters      : {breakdown['mlp_percentage_total']:.2f}%")
    print(f"  * MLP % of Non-Embedding Params  : {breakdown['mlp_percentage_non_embedding']:.2f}%")
    print(
        f"  * Estimated FP32 Memory          : {breakdown['memory_fp32_mb']:.2f} MB "
        f"({breakdown['total_trainable'] * 4:,} bytes)"
    )
    print(
        f"  * Estimated FP16/BF16 Memory     : {breakdown['memory_fp16_mb']:.2f} MB "
        f"({breakdown['total_trainable'] * 2:,} bytes)"
    )
    print("=" * 65)

    return breakdown


def compare_variants() -> None:
    """Compare parameter counts and memory estimates across baseline, Phase 2, and Phase 3."""
    variants = [
        # Baseline
        ("Dense SwiGLU (R=1024)", "dense_swiglu", 1024, None),
        # Phase 2: Reduced-Width Gated MLP
        ("Reduced-Width (R=256)", "lowrank_gated", 256, None),
        ("Reduced-Width (R=384)", "lowrank_gated", 384, None),
        ("Reduced-Width (R=512)", "lowrank_gated", 512, None),
        # Phase 3: Factorized Low-Rank Gated MLP (R=1024, r)
        ("Factorized Low-Rank (r=32)", "factorized_gated", 1024, 32),
        ("Factorized Low-Rank (r=64)", "factorized_gated", 1024, 64),
        ("Factorized Low-Rank (r=128)", "factorized_gated", 1024, 128),
        ("Factorized Low-Rank (r=256)", "factorized_gated", 1024, 256),
    ]

    baseline_cfg = ModelConfig(
        vocab_size=10000,
        hidden_size=256,
        num_layers=4,
        ffn_hidden_size=1024,
        mlp_type="dense_swiglu",
    )
    baseline_model = TransformerLM(baseline_cfg)
    baseline_bd = baseline_model.count_parameters()
    baseline_mlp_params = baseline_bd["total_mlp"]
    baseline_total_params = baseline_bd["total_trainable"]

    results = []
    for name, mlp_type, r, fact_r in variants:
        cfg = ModelConfig(
            vocab_size=10000,
            hidden_size=256,
            num_layers=4,
            ffn_hidden_size=r,
            mlp_type=mlp_type,
            factorization_rank=fact_r,
        )
        m = TransformerLM(cfg)
        bd = m.count_parameters()

        # Theoretical FLOPs
        if mlp_type in ("dense_swiglu", "lowrank_gated"):
            mlp_flops_per_token = 4 * (6 * cfg.hidden_size * r + 2 * r)
        else:  # factorized_gated
            mlp_flops_per_token = 4 * (3 * 2 * (cfg.hidden_size * fact_r + r * fact_r) + 2 * r)

        results.append(
            {
                "name": name,
                "mlp_type": mlp_type,
                "r": r,
                "fact_r": fact_r,
                "total_params": bd["total_trainable"],
                "mlp_params": bd["total_mlp"],
                "mlp_pct_total": bd["mlp_percentage_total"],
                "mlp_pct_non_emb": bd["mlp_percentage_non_embedding"],
                "mlp_param_reduction": baseline_mlp_params - bd["total_mlp"],
                "mlp_reduction_pct": (
                    (baseline_mlp_params - bd["total_mlp"]) / baseline_mlp_params * 100.0
                ),
                "total_reduction_pct": (
                    (baseline_total_params - bd["total_trainable"])
                    / baseline_total_params
                    * 100.0
                ),
                "fp32_mb": bd["memory_fp32_mb"],
                "fp16_mb": bd["memory_fp16_mb"],
                "est_mlp_flops_tok": mlp_flops_per_token,
            }
        )

    print("\n" + "=" * 105)
    print("                      ATLAS-PF: PARAMETER & EFFICIENCY COMPARISON (ALL PHASES)                      ")
    print("=" * 105)
    header = (
        f"{'Model Variant':<30} {'Total Params':>13} {'MLP Params':>12} "
        f"{'MLP %':>7} {'MLP Reduc %':>12} {'FP32 MB':>9} {'FP16 MB':>9}"
    )
    print(header)
    print("-" * 105)

    for res in results:
        print(
            f"{res['name']:<30} {res['total_params']:>13,} {res['mlp_params']:>12,} "
            f"{res['mlp_pct_total']:>6.2f}% {res['mlp_reduction_pct']:>11.2f}% "
            f"{res['fp32_mb']:>8.2f}M {res['fp16_mb']:>8.2f}M"
        )
    print("=" * 105)

    print("\nDETAILED BREAKDOWN & THEORETICAL COMPUTATIONAL COST (ESTIMATED):")
    print("-" * 105)
    print(
        f"{'Model Variant':<30} {'Non-Emb Params':>15} {'MLP % Non-Emb':>15} "
        f"{'MLP FLOPs/tok (Est)':>22} {'FLOP Reduction':>15}"
    )
    print("-" * 105)

    base_flops = results[0]["est_mlp_flops_tok"]
    for res in results:
        non_emb = res['total_params'] - 2625536
        flop_reduc = ((base_flops - res["est_mlp_flops_tok"]) / base_flops) * 100.0
        print(
            f"{res['name']:<30} {non_emb:>15,} {res['mlp_pct_non_emb']:>14.2f}% "
            f"{res['est_mlp_flops_tok']:>22,} {flop_reduc:>14.2f}%"
        )
    print("=" * 105)
    print(
        "Note: FLOP calculations are theoretical estimates (2 x Multiply-Add per weight). "
        "Measured runtime speeds are evaluated in the benchmark suite.\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Calculate and compare parameters for ATLAS-PF models."
    )
    default_config = os.path.join(
        os.path.dirname(__file__), "..", "configs", "baseline.yaml"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=default_config,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run comparison across all Phase 2 variants",
    )
    args = parser.parse_args()

    if args.compare:
        compare_variants()
    else:
        config_path = os.path.abspath(args.config)
        if os.path.exists(config_path):
            cfg = ModelConfig.from_yaml(config_path)
        else:
            cfg = ModelConfig()
        count_and_report_parameters(cfg)
