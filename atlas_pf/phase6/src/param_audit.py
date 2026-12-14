"""
ATLAS-PF Phase 6: Parameter Audit Module.

Computes exact parameter breakdowns for all scale × MLP-type combinations
and writes results to CSV and Markdown.
"""

import csv
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from atlas_pf.model.transformer import TransformerLM
    from atlas_pf.phase6.src.scale_config import (
        SCALE_ORDER, build_model_config, get_scale_spec,
    )
except ImportError:
    from model.transformer import TransformerLM
    from phase6.src.scale_config import (
        SCALE_ORDER, build_model_config, get_scale_spec,
    )


MLP_TYPES = [
    ("dense_swiglu", "Dense SwiGLU"),
    ("lowrank_gated", "Reduced-Width"),
    ("factorized_gated", "Factorized"),
]


def compute_param_breakdown(model: TransformerLM) -> Dict[str, Any]:
    """Return exact parameter breakdown dict from a live model."""
    return model.count_parameters()


def audit_scale(
    scale_name: str,
    vocab_size: int = 2000,
    max_seq_len: int = 256,
) -> List[Dict[str, Any]]:
    """
    Instantiate Dense, Reduced, Factorized models at this scale
    and return exact parameter breakdown rows.
    """
    spec = get_scale_spec(scale_name)
    rows = []
    dense_total = None
    dense_mlp = None

    for mlp_type, mlp_label in MLP_TYPES:
        cfg = build_model_config(scale_name, mlp_type, vocab_size, max_seq_len)
        model = TransformerLM(cfg)
        bd = compute_param_breakdown(model)

        total = bd["total_trainable"]
        mlp   = bd["total_mlp"]
        emb   = bd["total_embedding"]
        attn  = bd["total_attention"]
        norm  = bd["total_norm"]
        lmh   = bd["lm_head"]

        if mlp_type == "dense_swiglu":
            dense_total = total
            dense_mlp   = mlp

        mlp_red_pct   = round((dense_mlp - mlp) / dense_mlp * 100, 2) if dense_mlp else 0.0
        total_red_pct = round((dense_total - total) / dense_total * 100, 2) if dense_total else 0.0
        mlp_pct_total = round(mlp / total * 100, 2)

        rows.append({
            "scale":               scale_name,
            "mlp_type":            mlp_type,
            "mlp_label":           mlp_label,
            "hidden_size":         spec.hidden_size,
            "num_layers":          spec.num_layers,
            "num_q_heads":         spec.num_attention_heads,
            "num_kv_heads":        spec.num_kv_heads,
            "head_dim":            spec.head_dim,
            "ffn_dense":           spec.ffn_dense,
            "ffn_actual":          cfg.ffn_hidden_size,
            "factorized_rank":     cfg.factorization_rank or 0,
            "token_embedding":     bd["token_embedding"],
            "position_embedding":  bd["position_embedding"],
            "total_embedding":     emb,
            "total_attention":     attn,
            "total_mlp":           mlp,
            "total_norm":          norm,
            "lm_head":             lmh,
            "total_parameters":    total,
            "mlp_pct_total":       mlp_pct_total,
            "mlp_reduction_pct":   mlp_red_pct,
            "total_reduction_pct": total_red_pct,
            "memory_fp32_mb":      round(total * 4 / 1024 / 1024, 2),
        })

    return rows


def audit_all_scales(
    results_dir: Path,
    reports_dir: Path,
    vocab_size: int = 2000,
    max_seq_len: int = 256,
) -> List[Dict[str, Any]]:
    """
    Run parameter audit for all scales and write CSV + Markdown report.
    Returns the full list of row dicts.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict[str, Any]] = []
    for scale_name in SCALE_ORDER:
        print(f"  Auditing {scale_name}...", flush=True)
        rows = audit_scale(scale_name, vocab_size, max_seq_len)
        all_rows.extend(rows)

    # Write CSV
    csv_path = results_dir / "parameter_scaling.csv"
    fieldnames = list(all_rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_rows:
            writer.writerow(row)
    print(f"  Saved: {csv_path}", flush=True)

    # Write Markdown
    md_path = reports_dir / "parameter_scaling.md"
    _write_md_report(all_rows, md_path)
    print(f"  Saved: {md_path}", flush=True)

    return all_rows


def _write_md_report(rows: List[Dict[str, Any]], path: Path) -> None:
    lines = [
        "# ATLAS-PF Phase 6: Parameter Count Audit\n",
        "Scaling rules:\n",
        "- **Dense FFN**: `ffn_hidden_size = hidden_size × 4`\n",
        "- **Reduced-Width**: `R = FFN_dense × 0.375` (62.5% MLP reduction)\n",
        "- **Factorized rank**: `r = FFN_dense ÷ 32` (84.4% MLP reduction)\n\n",
        "| Scale | MLP Type | Total Params | MLP Params | Emb | Attn | Norm | LMHead | MLP% | MLP Reduction | Total Reduction | Mem (MB) |\n",
        "|---|---|---|---|---|---|---|---|---|---|---|---|\n",
    ]
    for r in rows:
        lines.append(
            f"| {r['scale']} | {r['mlp_label']} "
            f"| {r['total_parameters']:,} "
            f"| {r['total_mlp']:,} "
            f"| {r['total_embedding']:,} "
            f"| {r['total_attention']:,} "
            f"| {r['total_norm']:,} "
            f"| {r['lm_head']:,} "
            f"| {r['mlp_pct_total']:.1f}% "
            f"| {r['mlp_reduction_pct']:.1f}% "
            f"| {r['total_reduction_pct']:.1f}% "
            f"| {r['memory_fp32_mb']:.1f} |\n"
        )
    path.write_text("".join(lines), encoding="utf-8")


if __name__ == "__main__":
    phase6_dir = Path(__file__).resolve().parent.parent
    rows = audit_all_scales(
        results_dir=phase6_dir / "results",
        reports_dir=phase6_dir / "reports",
    )
    print("\nParameter Audit Complete.")
    for r in rows:
        print(
            f"  {r['scale']:8s} {r['mlp_label']:18s} "
            f"Total={r['total_parameters']:>12,}  MLP={r['total_mlp']:>10,}  "
            f"MLP_red={r['mlp_reduction_pct']:5.1f}%  Mem={r['memory_fp32_mb']:6.1f}MB"
        )
