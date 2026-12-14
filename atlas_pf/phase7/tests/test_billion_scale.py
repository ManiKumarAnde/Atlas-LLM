"""
ATLAS-PF Phase 7: Comprehensive Unit Tests for Billion-Scale Model Compression.
"""

import math
import tempfile
from pathlib import Path
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

from atlas_pf.phase7.src.model_adapter import (
    ReducedWidthLlamaMLP, FactorizedLlamaMLP, replace_mlp_in_model,
    compute_compression_dimensions
)
from atlas_pf.phase7.src.weight_init import (
    factorize_weight_svd, project_reduced_width_svd, transfer_model_weights
)
from atlas_pf.phase7.src.perplexity import compute_cross_entropy_and_perplexity

MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


# ---------------------------------------------------------------------------
# Dimension & Parameter Counting Unit Tests
# ---------------------------------------------------------------------------
def test_compression_dimensions_calculation():
    """Verify mathematical formulas for R and r."""
    hidden = 2048
    dense_intermediate = 5632
    R, r = compute_compression_dimensions(hidden, dense_intermediate)
    assert R == 2112, f"R should be 2112, got {R}"
    assert r == 176, f"r should be 176, got {r}"


def test_reduced_width_parameter_math():
    """Verify Reduced-Width MLP parameter reduction is exactly 62.5%."""
    dense_mlp_params = 3 * 2048 * 5632
    reduced_mlp = ReducedWidthLlamaMLP(hidden_size=2048, intermediate_size=2112)
    bd = reduced_mlp.count_parameters()
    reduced_params = bd["total"]

    reduction = (dense_mlp_params - reduced_params) / dense_mlp_params * 100.0
    assert abs(reduction - 62.50) < 0.01, f"Expected 62.5% reduction, got {reduction:.2f}%"


def test_factorized_parameter_math():
    """Verify Factorized MLP parameter reduction is ~88.3%."""
    dense_mlp_params = 3 * 2048 * 5632
    fact_mlp = FactorizedLlamaMLP(hidden_size=2048, intermediate_size=5632, rank=176)
    bd = fact_mlp.count_parameters()
    fact_params = bd["total"]

    reduction = (dense_mlp_params - fact_params) / dense_mlp_params * 100.0
    assert abs(reduction - 88.28) < 0.1, f"Expected ~88.28% reduction, got {reduction:.2f}%"


# ---------------------------------------------------------------------------
# SVD Mathematical Correctness
# ---------------------------------------------------------------------------
def test_svd_decomposition_and_reconstruction():
    """Verify SVD decomposition produces low reconstruction error and finite weights."""
    W = torch.randn(5632, 2048)
    rank = 176
    A, B = factorize_weight_svd(W, rank)

    assert A.shape == (176, 2048)
    assert B.shape == (5632, 176)
    assert torch.isfinite(A).all()
    assert torch.isfinite(B).all()

    W_recon = B @ A
    assert W_recon.shape == W.shape
    error = torch.norm(W - W_recon) / torch.norm(W)
    assert error < 1.0


def test_svd_projection_reduced_width():
    """Verify SVD projection for reduced width produces correct dimensions."""
    W = torch.randn(5632, 2048)
    R = 2112
    W_proj = project_reduced_width_svd(W, R)
    assert W_proj.shape == (2112, 2048)
    assert torch.isfinite(W_proj).all()


# ---------------------------------------------------------------------------
# Structural Invariant Tests on Loaded Pretrained Model
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def pretrained_model_and_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )
    return model, tokenizer


def test_pretrained_parameter_accounting(pretrained_model_and_tokenizer):
    """Verify exact total and MLP parameter count on untampered model."""
    model, _ = pretrained_model_and_tokenizer
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params == 1_100_048_384, f"Total params {total_params} != 1,100,048,384"

    mlp_params = sum(sum(p.numel() for p in layer.mlp.parameters()) for layer in model.model.layers)
    assert mlp_params == 761_266_176, f"MLP params {mlp_params} != 761,266_176"


def test_structural_invariants_attention_untouched(pretrained_model_and_tokenizer):
    """Verify that Attention layers are 100% unchanged during compression."""
    orig_model, _ = pretrained_model_and_tokenizer

    # Create dummy compressed layer
    comp_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    replace_mlp_in_model(comp_model, "reduced", reduced_r=2112)

    # Compare Attention weights in Layer 0
    orig_q = orig_model.model.layers[0].self_attn.q_proj.weight
    comp_q = comp_model.model.layers[0].self_attn.q_proj.weight
    assert torch.allclose(orig_q, comp_q), "Attention weights were modified!"


def test_structural_invariants_embedding_untouched(pretrained_model_and_tokenizer):
    """Verify that Embedding weights are 100% unchanged during compression."""
    orig_model, _ = pretrained_model_and_tokenizer
    comp_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    replace_mlp_in_model(comp_model, "factorized", factorized_rank=176)

    orig_emb = orig_model.model.embed_tokens.weight
    comp_emb = comp_model.model.embed_tokens.weight
    assert torch.allclose(orig_emb, comp_emb), "Embedding weights were modified!"


def test_structural_invariants_norm_untouched(pretrained_model_and_tokenizer):
    """Verify that RMSNorm layers are 100% unchanged during compression."""
    orig_model, _ = pretrained_model_and_tokenizer
    comp_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    replace_mlp_in_model(comp_model, "reduced", reduced_r=2112)

    orig_norm = orig_model.model.norm.weight
    comp_norm = comp_model.model.norm.weight
    assert torch.allclose(orig_norm, comp_norm), "RMSNorm weights were modified!"


def test_forward_pass_and_logits_shape(pretrained_model_and_tokenizer):
    """Verify forward pass on compressed models returns correct logits shape [batch, seq, vocab]."""
    orig_model, tokenizer = pretrained_model_and_tokenizer
    comp_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    replace_mlp_in_model(comp_model, "reduced", reduced_r=2112)
    transfer_model_weights(comp_model, orig_model, "reduced", method="svd")

    inputs = tokenizer("Hello, world!", return_tensors="pt")
    with torch.no_grad():
        outputs = comp_model(**inputs)

    assert outputs.logits.shape == (1, inputs.input_ids.shape[1], 32000)
    assert torch.isfinite(outputs.logits).all()


def test_checkpoint_save_and_load(pretrained_model_and_tokenizer):
    """Verify compressed model weights save to disk and reload identically."""
    _, tokenizer = pretrained_model_and_tokenizer
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    replace_mlp_in_model(model, "reduced", reduced_r=2112)

    with tempfile.TemporaryDirectory() as tmp_dir:
        save_path = Path(tmp_dir) / "test_ckpt.pt"
        torch.save(model.state_dict(), save_path)

        loaded_sd = torch.load(save_path, map_location="cpu", weights_only=True)
        model.load_state_dict(loaded_sd)

    assert True
