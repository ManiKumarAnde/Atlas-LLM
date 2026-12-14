"""
ATLAS-PF Phase 6 Tests: Scalable Configuration & Architecture Validation.

Tests:
  - Scale config: hidden/heads/head_dim, GQA, FFN scaling
  - MLP scaling rules (Reduced-Width, Factorized)
  - Exact parameter counts (Small scale, verified analytically)
  - Forward + backward pass at all scales
  - Checkpoint round-trip
  - Generation at all scales
"""

import math
import tempfile
from pathlib import Path
import sys

import pytest
import torch

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas_pf.model.config import ModelConfig
from atlas_pf.model.transformer import TransformerLM
from atlas_pf.phase6.src.scale_config import (
    SCALE_ORDER, SCALE_SPECS, build_model_config, build_scale_triple,
    get_scale_spec, REDUCED_RATIO, FACTORIZED_DIVISOR, validate_all_specs,
)


# ---------------------------------------------------------------------------
# Scale config structure tests
# ---------------------------------------------------------------------------

def test_all_specs_validated():
    """validate_all_specs() must pass without error at import."""
    validate_all_specs()  # Would raise AssertionError if any spec is broken


@pytest.mark.parametrize("scale", SCALE_ORDER)
def test_hidden_size_equals_heads_times_head_dim(scale):
    spec = get_scale_spec(scale)
    assert spec.hidden_size == spec.num_attention_heads * spec.head_dim, (
        f"[{scale}] hidden_size {spec.hidden_size} != "
        f"{spec.num_attention_heads}*{spec.head_dim}"
    )


@pytest.mark.parametrize("scale", SCALE_ORDER)
def test_gqa_divisibility(scale):
    spec = get_scale_spec(scale)
    assert spec.num_attention_heads % spec.num_kv_heads == 0, (
        f"[{scale}] Q-heads {spec.num_attention_heads} not divisible by "
        f"KV-heads {spec.num_kv_heads}"
    )


@pytest.mark.parametrize("scale", SCALE_ORDER)
def test_ffn_dense_is_4x_hidden(scale):
    spec = get_scale_spec(scale)
    assert spec.ffn_dense == spec.hidden_size * 4, (
        f"[{scale}] ffn_dense {spec.ffn_dense} != hidden_size*4 {spec.hidden_size*4}"
    )


@pytest.mark.parametrize("scale", SCALE_ORDER)
def test_reduced_mlp_scaling_rule(scale):
    """R = round(FFN_dense * 0.375) — preserves 62.5% MLP reduction at all scales."""
    spec = get_scale_spec(scale)
    expected_r = round(spec.ffn_dense * REDUCED_RATIO)
    assert spec.r_reduced == expected_r, (
        f"[{scale}] r_reduced={spec.r_reduced}, expected {expected_r}"
    )


@pytest.mark.parametrize("scale", SCALE_ORDER)
def test_factorized_rank_scaling_rule(scale):
    """r = FFN_dense // 32 — preserves 84.4% MLP reduction at all scales."""
    spec = get_scale_spec(scale)
    expected_r = spec.ffn_dense // FACTORIZED_DIVISOR
    assert spec.r_factorized == expected_r, (
        f"[{scale}] r_factorized={spec.r_factorized}, expected {expected_r}"
    )


# ---------------------------------------------------------------------------
# Exact parameter count tests (Small scale — verified analytically)
# ---------------------------------------------------------------------------

def _count(model): return sum(p.numel() for p in model.parameters())
def _count_mlp(model): return sum(sum(p.numel() for p in l.mlp.parameters()) for l in model.layers)


def test_param_count_small_dense():
    cfg = build_model_config("Small", "dense_swiglu")
    m = TransformerLM(cfg)
    assert _count(m) == 5_024_000, f"Dense Small: got {_count(m):,}"


def test_param_count_small_reduced():
    cfg = build_model_config("Small", "lowrank_gated")
    m = TransformerLM(cfg)
    assert _count(m) == 3_057_920, f"Reduced Small: got {_count(m):,}"


def test_param_count_small_factorized():
    cfg = build_model_config("Small", "factorized_gated")
    m = TransformerLM(cfg)
    assert _count(m) == 2_369_792, f"Factorized Small: got {_count(m):,}"


def test_mlp_reduction_small_reduced():
    """Reduced-Width must achieve exactly 62.5% MLP reduction vs Dense at Small scale."""
    dense_cfg  = build_model_config("Small", "dense_swiglu")
    red_cfg    = build_model_config("Small", "lowrank_gated")
    dense = TransformerLM(dense_cfg)
    red   = TransformerLM(red_cfg)
    d_mlp = _count_mlp(dense)
    r_mlp = _count_mlp(red)
    reduction = (d_mlp - r_mlp) / d_mlp * 100
    assert abs(reduction - 62.5) < 0.1, f"MLP reduction {reduction:.2f}% != 62.5%"


def test_mlp_reduction_small_factorized():
    """Factorized must achieve ~84.4% MLP reduction vs Dense at Small scale."""
    dense_cfg = build_model_config("Small", "dense_swiglu")
    fact_cfg  = build_model_config("Small", "factorized_gated")
    dense = TransformerLM(dense_cfg)
    fact  = TransformerLM(fact_cfg)
    d_mlp = _count_mlp(dense)
    f_mlp = _count_mlp(fact)
    reduction = (d_mlp - f_mlp) / d_mlp * 100
    assert abs(reduction - 84.375) < 0.5, f"MLP reduction {reduction:.3f}% != ~84.4%"


# ---------------------------------------------------------------------------
# Forward pass tests (all scales, all MLP types)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scale,mlp_type", [
    (s, m) for s in SCALE_ORDER for m in ["dense_swiglu", "lowrank_gated", "factorized_gated"]
])
def test_forward_pass(scale, mlp_type):
    cfg = build_model_config(scale, mlp_type, vocab_size=512, max_sequence_length=32)
    model = TransformerLM(cfg)
    model.eval()
    x = torch.randint(0, 512, (1, 16))  # batch=1, seq=16
    with torch.no_grad():
        logits, loss = model(x, targets=x)
    assert logits.shape == (1, 16, 512), f"Wrong logits shape: {logits.shape}"
    assert torch.isfinite(logits).all(), "Non-finite logits"
    assert loss is not None
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"


# ---------------------------------------------------------------------------
# Backward pass tests (all scales)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scale,mlp_type", [
    (s, m) for s in SCALE_ORDER for m in ["dense_swiglu", "lowrank_gated", "factorized_gated"]
])
def test_backward_pass(scale, mlp_type):
    cfg = build_model_config(scale, mlp_type, vocab_size=512, max_sequence_length=32)
    model = TransformerLM(cfg)
    model.train()
    x = torch.randint(0, 512, (1, 16))
    logits, loss = model(x, targets=x)
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"


# ---------------------------------------------------------------------------
# Checkpoint round-trip (Small only — representative)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mlp_type", ["dense_swiglu", "lowrank_gated", "factorized_gated"])
def test_checkpoint_roundtrip(mlp_type):
    cfg = build_model_config("Small", mlp_type, vocab_size=512)
    model = TransformerLM(cfg)
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        tmp = f.name
    torch.save({"state_dict": model.state_dict(), "config": model.config.to_dict()}, tmp)
    ld = torch.load(tmp, map_location="cpu", weights_only=False)
    m2 = TransformerLM(ModelConfig.from_dict(ld["config"]))
    m2.load_state_dict(ld["state_dict"])
    for p1, p2 in zip(model.parameters(), m2.parameters()):
        assert torch.allclose(p1, p2), "Checkpoint round-trip failed: param mismatch"
    Path(tmp).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Generation test (all scales)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scale", SCALE_ORDER)
def test_generation(scale):
    """Model forward/generation should not raise an exception at any scale.
    An untrained model may produce empty output (eos hit on first token) — this is expected.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    try:
        from atlas_pf.evaluation.generation import generate_response
        from atlas_pf.evaluation.tokenizer import SimpleTokenizer
    except ImportError:
        from evaluation.generation import generate_response
        from evaluation.tokenizer import SimpleTokenizer

    cfg = build_model_config(scale, "dense_swiglu", vocab_size=512, max_sequence_length=32)
    model = TransformerLM(cfg)
    model.eval()
    tok = SimpleTokenizer(vocab_size=512)
    out = generate_response(model, tok, "What is 2+2?", max_new_tokens=5, temperature=0.0)
    assert isinstance(out, dict), "generate_response must return dict"
    assert "generated_response" in out, "Missing 'generated_response' key"
    # Empty generation is acceptable for untrained models (eos hit immediately from random weights)
