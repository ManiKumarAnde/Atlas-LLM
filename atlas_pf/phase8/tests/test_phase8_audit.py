"""
Unit tests for ATLAS-PF Phase 8: 7B-Scale Architecture, Parameter Accounting, and Mathematical Derivations.
"""

import math
import sys
from pathlib import Path
import pytest
from transformers import AutoConfig

_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas_pf.phase8.scripts.hardware_audit import run_hardware_audit
from atlas_pf.phase8.scripts.model_audit import audit_qwen_architecture, derive_factorized_rank


def test_hardware_audit_fields():
    hw = run_hardware_audit()
    assert "cpu" in hw
    assert "memory_ram_gb" in hw
    assert "disk_gb" in hw
    assert "gpu" in hw
    assert "7b_model_memory_estimates_gb" in hw
    assert "feasibility" in hw

    assert hw["cpu"]["physical_cores"] >= 1
    assert hw["cpu"]["logical_cores"] >= 1
    assert hw["memory_ram_gb"]["total"] > 0
    assert hw["disk_gb"]["free"] > 0
    assert hw["7b_model_memory_estimates_gb"]["fp16_bf16_weights"] > 10.0


def test_qwen_architecture_specs_from_config():
    audit = audit_qwen_architecture("Qwen/Qwen2.5-7B-Instruct")
    specs = audit["exact_specifications"]

    # Qwen2.5-7B exact specifications:
    assert specs["hidden_size"] == 3584
    assert specs["intermediate_size"] == 18944
    assert specs["num_hidden_layers"] == 28
    assert specs["num_attention_heads"] == 28
    assert specs["num_key_value_heads"] == 4
    assert specs["vocab_size"] == 152064
    assert specs["hidden_act"] == "silu"

    # GQA ratio: 28 / 4 = 7x
    assert specs["num_attention_heads"] % specs["num_key_value_heads"] == 0
    gqa_ratio = specs["num_attention_heads"] // specs["num_key_value_heads"]
    assert gqa_ratio == 7


def test_exact_parameter_accounting_and_sum_verification():
    audit = audit_qwen_architecture("Qwen/Qwen2.5-7B-Instruct")
    comp = audit["exact_component_parameters"]
    specs = audit["exact_specifications"]

    d = specs["hidden_size"]            # 3584
    I = specs["intermediate_size"]      # 18944
    L = specs["num_hidden_layers"]       # 28
    V = specs["vocab_size"]             # 152064
    H_q = specs["num_attention_heads"]   # 28
    H_kv = specs["num_key_value_heads"] # 4
    head_dim = specs["head_dim"]        # 128

    # 1. SwiGLU MLP: 3 * d * I per layer
    per_layer_mlp = 3 * d * I
    expected_total_mlp = per_layer_mlp * L
    assert expected_total_mlp == 5_703_204_864
    assert comp["dense_mlp_parameters"] == expected_total_mlp

    # 2. Attention: Q (d * (H_q * head_dim)), K (d * (H_kv * head_dim)), V (d * (H_kv * head_dim)), O ((H_q * head_dim) * d)
    q = d * (H_q * head_dim)
    k = d * (H_kv * head_dim)
    v = d * (H_kv * head_dim)
    o = (H_q * head_dim) * d
    expected_attn = (q + k + v + o) * L
    assert comp["attention_parameters"] == expected_attn

    # 3. Normalization: 2 * d per layer + d final
    expected_norm = (2 * d * L) + d
    assert comp["normalization_parameters"] == expected_norm

    # 4. Embeddings & LM Head (untied)
    assert comp["embedding_parameters"] == V * d
    assert comp["lm_head_parameters"] == V * d

    # 5. Exact Sum Verification
    recomputed_sum = (
        comp["attention_parameters"]
        + comp["normalization_parameters"]
        + comp["embedding_parameters"]
        + comp["lm_head_parameters"]
        + comp["dense_mlp_parameters"]
    )
    assert recomputed_sum == comp["total_model_parameters"]
    assert comp["component_sum_verified"] is True
    assert comp["total_model_parameters"] == 7_615_487_488

    # MLP percentage should be 74.89%
    mlp_pct = (comp["dense_mlp_parameters"] / comp["total_model_parameters"]) * 100.0
    assert abs(mlp_pct - 74.889) < 0.01


def test_reduced_width_parameter_derivations():
    audit = audit_qwen_architecture("Qwen/Qwen2.5-7B-Instruct")
    red = audit["reduced_width_variant"]
    specs = audit["exact_specifications"]

    d = specs["hidden_size"]            # 3584
    I = specs["intermediate_size"]      # 18944
    L = specs["num_hidden_layers"]       # 28

    R_expected = int(round(0.375 * I)) # 7104
    assert red["reduced_intermediate_size"] == R_expected
    assert R_expected == 7104

    expected_mlp_params = 3 * d * R_expected * L
    assert red["total_mlp_params"] == expected_mlp_params

    # MLP reduction should be exactly (18944 - 7104) / 18944 = 62.5%
    assert abs(red["actual_mlp_reduction_pct"] - 62.5) < 0.001
    # Total model parameter reduction should be around 46.81%
    assert abs(red["actual_total_reduction_pct"] - 46.806) < 0.01


def test_factorized_rank_solver_optimality():
    d = 3584
    I = 18944

    for target_fraction in [0.50, 0.70, 0.84]:
        r, actual_red = derive_factorized_rank(d, I, target_fraction)

        # 1. Must meet or exceed target reduction
        assert actual_red >= target_fraction

        # 2. Must be the LARGEST integer rank satisfying the target
        p_dense = 3 * d * I
        p_fact_next = 3 * (r + 1) * (d + I)
        next_red = (p_dense - p_fact_next) / p_dense
        assert next_red < target_fraction, f"Rank {r} is not maximal; r+1={r+1} also achieves {next_red} >= {target_fraction}"


def test_factorized_variants_parameter_derivations():
    audit = audit_qwen_architecture("Qwen/Qwen2.5-7B-Instruct")
    facts = audit["factorized_variants"]
    specs = audit["exact_specifications"]

    assert len(facts) == 3
    d = specs["hidden_size"]
    I = specs["intermediate_size"]
    L = specs["num_hidden_layers"]

    expected_ranks = {
        "Factorized-50%": 1506,
        "Factorized-70%": 904,
        "Factorized-84%": 482,
    }

    for f_var in facts:
        label = f_var["name"].split(" ")[0]
        expected_r = expected_ranks[label]
        assert f_var["selected_rank"] == expected_r

        expected_layer_mlp = 3 * expected_r * (d + I)
        expected_total_mlp = expected_layer_mlp * L
        assert f_var["mlp_params_per_layer"] == expected_layer_mlp
        assert f_var["total_mlp_params"] == expected_total_mlp
        assert f_var["actual_mlp_reduction_pct"] >= f_var["target_mlp_reduction_pct"]
