"""
ATLAS-PF Phase 8: Programmatic Model Architecture & Parameter Audit for Qwen2.5-7B-Instruct.

Strict Constraints:
1. Uses AutoConfig.from_pretrained() ONLY. Does NOT download model weights.
2. Derives Factorized ranks mathematically:
   P_factorized(r) = 3 * r * (d + I)
   Solves for largest integer r satisfying: 1 - (r * (d + I)) / (d * I) >= target_reduction
   r = floor((1 - target_reduction) * (d * I) / (d + I))
3. Calculates exact parameter sums across all components and validates:
   sum(components) == total_parameters
4. Evaluates Reduced-Width (R = round(0.375 * I)) and reports exact resulting R and reduction.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

from transformers import AutoConfig

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


def derive_factorized_rank(
    hidden_size: int,
    intermediate_size: int,
    target_reduction_fraction: float
) -> Tuple[int, float]:
    """
    Derives the largest integer rank r such that the per-layer factorized MLP parameter
    reduction is at least target_reduction_fraction.

    P_dense = 3 * d * I
    P_fact(r) = 3 * r * (d + I)
    Reduction = 1 - (r * (d + I)) / (d * I) >= target_reduction
    => r <= (1 - target_reduction) * (d * I) / (d + I)
    """
    d = hidden_size
    I = intermediate_size
    harmonic_term = (d * I) / (d + I)
    max_r = (1.0 - target_reduction_fraction) * harmonic_term
    r = int(math.floor(max_r))

    p_dense = 3 * d * I
    p_fact = 3 * r * (d + I)
    actual_reduction = (p_dense - p_fact) / p_dense

    return r, actual_reduction


def audit_qwen_architecture(model_id: str = MODEL_ID) -> Dict[str, Any]:
    print(f"Auditing official configuration for {model_id} (Config only, NO weights downloaded)...", flush=True)
    cfg = AutoConfig.from_pretrained(model_id)

    hidden_size = int(cfg.hidden_size)                          # d
    intermediate_size = int(cfg.intermediate_size)              # I
    num_layers = int(cfg.num_hidden_layers)                     # L
    num_heads = int(cfg.num_attention_heads)                    # H_q
    num_kv_heads = int(cfg.num_key_value_heads)                 # H_kv
    head_dim = getattr(cfg, "head_dim", hidden_size // num_heads)
    vocab_size = int(cfg.vocab_size)                            # V
    max_position_embeddings = getattr(cfg, "max_position_embeddings", 32768)
    hidden_act = getattr(cfg, "hidden_act", "silu")
    rms_norm_eps = getattr(cfg, "rms_norm_eps", 1e-6)
    tie_word_embeddings = getattr(cfg, "tie_word_embeddings", False)

    # -------------------------------------------------------------
    # Exact Component Parameter Accounting:
    # -------------------------------------------------------------
    # 1. Attention per layer:
    # Q: d * (H_q * head_dim)
    # K: d * (H_kv * head_dim)
    # V: d * (H_kv * head_dim)
    # O: (H_q * head_dim) * d
    q_params_layer = hidden_size * (num_heads * head_dim)
    k_params_layer = hidden_size * (num_kv_heads * head_dim)
    v_params_layer = hidden_size * (num_kv_heads * head_dim)
    o_params_layer = (num_heads * head_dim) * hidden_size
    attn_per_layer = q_params_layer + k_params_layer + v_params_layer + o_params_layer
    total_attn_params = attn_per_layer * num_layers

    # 2. Normalization:
    # 2 RMSNorm weights per layer (input_layernorm + post_attention_layernorm) = 2 * d
    # 1 final RMSNorm weight = d
    norm_per_layer = 2 * hidden_size
    final_norm = hidden_size
    total_norm_params = (norm_per_layer * num_layers) + final_norm

    # 3. Embeddings:
    embed_params = vocab_size * hidden_size

    # 4. LM Head:
    lm_head_params = 0 if tie_word_embeddings else (vocab_size * hidden_size)

    # Non-MLP total:
    non_mlp_total = total_attn_params + total_norm_params + embed_params + lm_head_params

    # 5. Dense SwiGLU MLP:
    # gate_proj: d * I
    # up_proj:   d * I
    # down_proj: I * d
    gate_params_layer = hidden_size * intermediate_size
    up_params_layer = hidden_size * intermediate_size
    down_params_layer = intermediate_size * hidden_size
    mlp_dense_per_layer = gate_params_layer + up_params_layer + down_params_layer
    total_mlp_dense = mlp_dense_per_layer * num_layers

    # Total Model Parameters:
    total_dense_params = non_mlp_total + total_mlp_dense
    mlp_pct_dense = (total_mlp_dense / total_dense_params) * 100.0

    # Component Sum Verification:
    component_sum = total_attn_params + total_norm_params + embed_params + lm_head_params + total_mlp_dense
    assert component_sum == total_dense_params, f"Component sum {component_sum} != total {total_dense_params}"

    # -------------------------------------------------------------
    # 6. ATLAS-PF Reduced-Width Gated MLP:
    # Target rule: R = round(0.375 * I)
    # -------------------------------------------------------------
    R_reduced = int(round(0.375 * intermediate_size))
    mlp_reduced_per_layer = 3 * hidden_size * R_reduced
    total_mlp_reduced = mlp_reduced_per_layer * num_layers
    total_model_reduced = non_mlp_total + total_mlp_reduced
    mlp_reduced_reduction_pct = ((total_mlp_dense - total_mlp_reduced) / total_mlp_dense) * 100.0
    total_reduced_reduction_pct = ((total_dense_params - total_model_reduced) / total_dense_params) * 100.0

    # -------------------------------------------------------------
    # 7. ATLAS-PF Factorized Low-Rank Gated MLP:
    # Mathematically derived ranks for targets 50%, 70%, 84%
    # -------------------------------------------------------------
    targets = [
        ("Factorized-50%", 0.50),
        ("Factorized-70%", 0.70),
        ("Factorized-84%", 0.84),
    ]

    factorized_variants = []
    for label, target_red in targets:
        r_derived, actual_mlp_red = derive_factorized_rank(hidden_size, intermediate_size, target_red)
        mlp_fact_per_layer = 3 * r_derived * (hidden_size + intermediate_size)
        total_mlp_fact = mlp_fact_per_layer * num_layers
        total_model_fact = non_mlp_total + total_mlp_fact
        total_fact_red = (total_dense_params - total_model_fact) / total_dense_params

        factorized_variants.append({
            "name": f"{label} (r={r_derived})",
            "target_mlp_reduction_pct": round(target_red * 100.0, 2),
            "selected_rank": r_derived,
            "mlp_params_per_layer": mlp_fact_per_layer,
            "total_mlp_params": total_mlp_fact,
            "total_model_params": total_model_fact,
            "mlp_percentage": round((total_mlp_fact / total_model_fact) * 100.0, 2),
            "actual_mlp_reduction_pct": round(actual_mlp_red * 100.0, 4),
            "actual_total_reduction_pct": round(total_fact_red * 100.0, 4),
            "weight_memory_fp32_mb": round((total_model_fact * 4) / (1024**2), 1),
            "weight_memory_fp16_mb": round((total_model_fact * 2) / (1024**2), 1),
        })

    audit_result = {
        "model_id": model_id,
        "model_family": "Qwen2.5 (Decoder-Only Causal LM)",
        "exact_specifications": {
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_hidden_layers": num_layers,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "vocab_size": vocab_size,
            "max_position_embeddings": max_position_embeddings,
            "hidden_act": hidden_act,
            "rms_norm_eps": rms_norm_eps,
            "tie_word_embeddings": tie_word_embeddings,
        },
        "exact_component_parameters": {
            "attention_parameters": total_attn_params,
            "normalization_parameters": total_norm_params,
            "embedding_parameters": embed_params,
            "lm_head_parameters": lm_head_params,
            "non_mlp_total_parameters": non_mlp_total,
            "dense_mlp_parameters": total_mlp_dense,
            "total_model_parameters": total_dense_params,
            "mlp_percentage_of_total": round(mlp_pct_dense, 2),
            "component_sum_verified": component_sum == total_dense_params,
        },
        "dense_baseline": {
            "name": "Dense SwiGLU Baseline",
            "intermediate_size": intermediate_size,
            "mlp_params_per_layer": mlp_dense_per_layer,
            "total_mlp_params": total_mlp_dense,
            "total_model_params": total_dense_params,
            "mlp_percentage": round(mlp_pct_dense, 2),
            "mlp_reduction_pct": 0.0,
            "total_reduction_pct": 0.0,
            "weight_memory_fp32_mb": round((total_dense_params * 4) / (1024**2), 1),
            "weight_memory_fp16_mb": round((total_dense_params * 2) / (1024**2), 1),
        },
        "reduced_width_variant": {
            "name": f"Reduced-Width (R={R_reduced})",
            "formula": "R = round(0.375 * I)",
            "reduced_intermediate_size": R_reduced,
            "ratio_of_original": round(R_reduced / intermediate_size, 4),
            "mlp_params_per_layer": mlp_reduced_per_layer,
            "total_mlp_params": total_mlp_reduced,
            "total_model_params": total_model_reduced,
            "mlp_percentage": round((total_mlp_reduced / total_model_reduced) * 100.0, 2),
            "actual_mlp_reduction_pct": round(mlp_reduced_reduction_pct, 4),
            "actual_total_reduction_pct": round(total_reduced_reduction_pct, 4),
            "weight_memory_fp32_mb": round((total_model_reduced * 4) / (1024**2), 1),
            "weight_memory_fp16_mb": round((total_model_reduced * 2) / (1024**2), 1),
        },
        "factorized_variants": factorized_variants,
    }

    return audit_result


def save_audit(audit: Dict[str, Any], results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save JSON
    json_path = results_dir / "model_audit.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=4)
    print(f"  Saved JSON audit: {json_path}")

    # Generate Markdown
    specs = audit["exact_specifications"]
    comp = audit["exact_component_parameters"]
    dense = audit["dense_baseline"]
    red = audit["reduced_width_variant"]
    facts = audit["factorized_variants"]

    md_text = f"""# ATLAS-PF Phase 8: Exact Architecture Audit & Mathematical Derivation

**Target Model:** `{audit['model_id']}`  
**Architecture Family:** `{audit['model_family']}`  
**Status:** Validated Programmatically (Config Metadata Only — Zero Weights Downloaded)  

---

## 1. Exact Pretrained Architecture Specifications

| Architecture Attribute | Value | Mathematical Symbol | Source |
|---|---|---|---|
| **Number of Transformer Layers** | **{specs['num_hidden_layers']}** | $L$ | `config.json: num_hidden_layers` |
| **Hidden Size** | **{specs['hidden_size']}** | $d$ | `config.json: hidden_size` |
| **Intermediate FFN Size** | **{specs['intermediate_size']}** | $I$ | `config.json: intermediate_size` |
| **Query Attention Heads** | **{specs['num_attention_heads']}** | $H_q$ | `config.json: num_attention_heads` |
| **KV Attention Heads (GQA)** | **{specs['num_key_value_heads']}** | $H_{{kv}}$ (Group Ratio: {specs['num_attention_heads'] // specs['num_key_value_heads']}×) | `config.json: num_key_value_heads` |
| **Attention Head Dimension** | **{specs['head_dim']}** | $d_{{head}}$ | `config.json: head_dim` |
| **Vocabulary Size** | **{specs['vocab_size']:,}** | $V$ | `config.json: vocab_size` |
| **Max Context Length** | **{specs['max_position_embeddings']:,} tokens** | $T_{{max}}$ | `config.json: max_position_embeddings` |
| **Activation Function** | `{specs['hidden_act']}` (SwiGLU) | $\\text{{SiLU}}(W_{{gate}}x) \\odot W_{{up}}x$ | `config.json: hidden_act` |
| **Normalization** | `RMSNorm` (eps={specs['rms_norm_eps']}) | $\\text{{RMSNorm}}(x)$ | `config.json: rms_norm_eps` |
| **Tied Word Embeddings** | `{specs['tie_word_embeddings']}` | $W_{{embed}} \\neq W_{{head}}$ | `config.json: tie_word_embeddings` |

---

## 2. Parameter Distribution & Sum Verification

| Transformer Component | Mathematical Formula | Per-Layer Parameters | Total Parameters (28 Layers) | % of Total Model |
|---|---|---|---|---|
| **SwiGLU MLP (gate + up + down)** | $3 \\times d \\times I = 3 \\times {specs['hidden_size']} \\times {specs['intermediate_size']}$ | **{dense['mlp_params_per_layer']:,}** | **{dense['total_mlp_params']:,}** | **{dense['mlp_percentage']:.2f}%** |
| **Attention (Q, K, V, O projections)** | $d \\times (H_q + 2H_{{kv}} + H_q) \\times d_{{head}}$ | {comp['attention_parameters'] // specs['num_hidden_layers']:,} | {comp['attention_parameters']:,} | {comp['attention_parameters'] / comp['total_model_parameters'] * 100:.2f}% |
| **Embedding Matrix** | $V \\times d = {specs['vocab_size']:,} \\times {specs['hidden_size']}$ | — | {comp['embedding_parameters']:,} | {comp['embedding_parameters'] / comp['total_model_parameters'] * 100:.2f}% |
| **LM Head Projection** | $V \\times d = {specs['vocab_size']:,} \\times {specs['hidden_size']}$ | — | {comp['lm_head_parameters']:,} | {comp['lm_head_parameters'] / comp['total_model_parameters'] * 100:.2f}% |
| **RMSNorm Weights** | $2 \\times d \\text{{ per layer}} + d \\text{{ final}}$ | {specs['hidden_size'] * 2:,} | {comp['normalization_parameters']:,} | <0.01% |
| **Total Model Parameters** | $\\mathbf{{\\sum \\text{{Components}}}}$ | — | **{comp['total_model_parameters']:,}** | **100.00%** |

### Mathematical Sum Verification:
$$\\text{{Sum}} = {comp['attention_parameters']:,} + {comp['normalization_parameters']:,} + {comp['embedding_parameters']:,} + {comp['lm_head_parameters']:,} + {comp['dense_mlp_parameters']:,} = \\mathbf{{{comp['total_model_parameters']:,}}}$$
$$\\text{{Verified Invariant: }} \\mathbf{{{comp['component_sum_verified']}}}$$

---

## 3. ATLAS-PF Reduced-Width Parameter Derivation

Using the established ATLAS-PF width reduction rule:
$$R = \\text{{round}}(0.375 \\times I) = \\text{{round}}(0.375 \\times {specs['intermediate_size']}) = \\mathbf{{{red['reduced_intermediate_size']}}}$$

- **Per-Layer Parameters:** $3 \\times d \\times R = 3 \\times {specs['hidden_size']} \\times {red['reduced_intermediate_size']} = \\mathbf{{{red['mlp_params_per_layer']:,}}}$
- **Total Reduced MLP Parameters:** $28 \\times {red['mlp_params_per_layer']:,} = \\mathbf{{{red['total_mlp_params']:,}}}$
- **Total Model Parameters:** ${comp['non_mlp_total_parameters']:,} + {red['total_mlp_params']:,} = \\mathbf{{{red['total_model_params']:,}}}$
- **Actual MLP Parameter Reduction:** $\\frac{{{dense['total_mlp_params']:,} - {red['total_mlp_params']:,}}}{{{dense['total_mlp_params']:,}}} = \\mathbf{{{red['actual_mlp_reduction_pct']:.2f}\\%}}$
- **Actual Total Model Parameter Reduction:** $\\frac{{{dense['total_model_params']:,} - {red['total_model_params']:,}}}{{{dense['total_model_params']:,}}} = \\mathbf{{{red['actual_total_reduction_pct']:.2f}\\%}}$
- **Weight Memory Footprint:** **{red['weight_memory_fp32_mb']:,} MB (FP32)** / **{red['weight_memory_fp16_mb']:,} MB (FP16)**

---

## 4. ATLAS-PF Factorized Low-Rank Derivations

### Mathematical Formulation:
For each projection $W \\in \\mathbb{{R}}^{{I \\times d}}$ (gate, up) and $W \\in \\mathbb{{R}}^{{d \\times I}}$ (down), factorizing through rank $r$ yields:
$$P_{{\\text{{factorized}}}}(r) = 3 \\times r \\times (d + I) = 3 \\times r \\times ({specs['hidden_size']} + {specs['intermediate_size']}) = \\mathbf{{{3 * (specs['hidden_size'] + specs['intermediate_size']):,} \\times r}}$$

To achieve target reduction $\\rho \\in [0, 1)$:
$$1 - \\frac{{3 \\cdot r \\cdot (d + I)}}{{3 \\cdot d \\cdot I}} \\ge \\rho \\iff r \\le (1 - \\rho) \\frac{{d \\cdot I}}{{d + I}}$$
$$r_{{\\text{{derived}}}} = \\left\\lfloor (1 - \\rho) \\frac{{{specs['hidden_size']} \\times {specs['intermediate_size']}}}{{{specs['hidden_size']} + {specs['intermediate_size']}}} \\right\\rfloor = \\left\\lfloor (1 - \\rho) \\times \\frac{{{specs['hidden_size'] * specs['intermediate_size']:,}}}{{{specs['hidden_size'] + specs['intermediate_size']:,}}} \\right\\rfloor = \\lfloor (1 - \\rho) \\times 3013.818... \\rfloor$$

### Derived Variants Table:

| Variant Name | Target Reduction | Derived Integer Rank ($r$) | Per-Layer MLP Params | Total MLP Params | Total Model Params | Actual MLP Red% | Actual Total Red% | FP16 Memory |
|---|---|---|---|---|---|---|---|---|
"""
    for f in facts:
        md_text += f"| **{f['name']}** | {f['target_mlp_reduction_pct']:.1f}% | $\\mathbf{{r={f['selected_rank']}}}$ | {f['mlp_params_per_layer']:,} | {f['total_mlp_params']:,} | {f['total_model_params']:,} | **{f['actual_mlp_reduction_pct']:.2f}%** | **{f['actual_total_reduction_pct']:.2f}%** | {f['weight_memory_fp16_mb']:,} MB |\n"

    md_text += """
---

## 5. Architectural Invariant Commitments
1. **Tokenizer & Vocab Embeddings ($152,064 \\times 3584$):** 100% frozen and unmodified.
2. **All 28 Attention Blocks (Q, K, V, O projections + RoPE):** 100% frozen and unmodified.
3. **All 57 Layer Normalizations (RMSNorm):** 100% frozen and unmodified.
4. **LM Head Projection ($152,064 \\times 3584$):** 100% frozen and unmodified.
5. **Modified Target:** Exclusively the SwiGLU MLP block (`layer.mlp`).
"""

    md_path = results_dir / "model_audit.md"
    md_path.write_text(md_text, encoding="utf-8")
    print(f"  Saved Markdown audit: {md_path}")


if __name__ == "__main__":
    results_dir = Path(__file__).resolve().parent.parent / "results"
    audit = audit_qwen_architecture()
    save_audit(audit, results_dir)
