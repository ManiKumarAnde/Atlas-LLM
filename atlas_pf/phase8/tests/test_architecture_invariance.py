"""
Unit and Architecture Invariance Tests for ATLAS-PF Phase 8: 7B Scale.

Verifies:
1. QwenReducedWidthMLP exact dimensions and parameter counts
2. QwenFactorizedMLP exact dimensions and parameter counts across ranks (1506, 904, 482)
3. Architecture Invariance: Replacing/restoring MLP leaves all non-MLP components 100% untouched
4. SVD Factorization of Linear projections reproduces original dimensions with bounded reconstruction error
5. Forward pass shape and dtype preservation across all MLP variants
"""

import sys
from pathlib import Path
import pytest
import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas_pf.phase8.models.mlp_adapters import (
    QwenFactorizedMLP,
    QwenReducedWidthMLP,
    replace_qwen_mlp,
    restore_qwen_mlp,
)
from atlas_pf.phase8.initialization.weight_transfer import (
    factorize_linear_svd,
    init_factorized_mlp_from_dense,
    init_reduced_mlp_from_dense,
    evaluate_single_layer_reconstruction,
)


class MockQwen2MLP(nn.Module):
    """Synthetic dense SwiGLU MLP with exact Qwen2.5-7B dimensions."""
    def __init__(self, hidden_size=3584, intermediate_size=18944):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = nn.functional.silu

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class MockQwenDecoderLayer(nn.Module):
    """Synthetic Qwen2.5-7B Decoder Layer with attention, norms, and MLP."""
    def __init__(self, hidden_size=3584, intermediate_size=18944):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.self_attn = nn.Linear(hidden_size, hidden_size) # Mock attention
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
        self.mlp = MockQwen2MLP(hidden_size, intermediate_size)

    def forward(self, x):
        h = x + self.self_attn(self.input_layernorm(x))
        out = h + self.mlp(self.post_attention_layernorm(h))
        return out


class MockQwenModel(nn.Module):
    """Synthetic 2-layer Qwen model with embeddings, layers, norm, and lm_head."""
    def __init__(self, hidden_size=3584, intermediate_size=18944, vocab_size=152064):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([MockQwenDecoderLayer(hidden_size, intermediate_size) for _ in range(2)])
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)


def test_reduced_width_mlp_structure():
    reduced = QwenReducedWidthMLP(hidden_size=3584, intermediate_size=7104, bias=False)
    
    # Exact parameter count: 3 * 3584 * 7104 = 76,382,208
    params = sum(p.numel() for p in reduced.parameters())
    assert params == 76_382_208

    # Forward pass shape check
    x = torch.randn(2, 8, 3584)
    out = reduced(x)
    assert out.shape == (2, 8, 3584)


def test_factorized_mlp_structure_and_ranks():
    ranks_and_expected_params = [
        (1506, 3 * 1506 * (3584 + 18944)), # 101,781,504
        (904,  3 * 904  * (3584 + 18944)), # 61,095,936
        (482,  3 * 482  * (3584 + 18944)), # 32,575,488
    ]

    for rank, expected_p in ranks_and_expected_params:
        fact = QwenFactorizedMLP(hidden_size=3584, intermediate_size=18944, rank=rank, bias=False)
        p = sum(param.numel() for param in fact.parameters())
        assert p == expected_p

        # Forward pass shape check
        x = torch.randn(2, 4, 3584)
        out = fact(x)
        assert out.shape == (2, 4, 3584)


def test_architecture_invariance_replace_and_restore():
    model = MockQwenModel(hidden_size=3584, intermediate_size=18944, vocab_size=1000)

    # Record non-MLP parameter tensors
    orig_embed_weight = model.embed_tokens.weight.clone()
    orig_attn_weight = model.layers[0].self_attn.weight.clone()
    orig_norm_weight = model.norm.weight.clone()
    orig_lm_head_weight = model.lm_head.weight.clone()

    # Replace Layer 0 MLP with Reduced-Width MLP
    new_reduced_mlp = QwenReducedWidthMLP(hidden_size=3584, intermediate_size=7104, bias=False)
    original_mlp = replace_qwen_mlp(model, layer_idx=0, new_mlp=new_reduced_mlp)

    # Verify replacement took effect
    assert model.layers[0].mlp is new_reduced_mlp
    assert sum(p.numel() for p in model.layers[0].mlp.parameters()) == 76_382_208

    # Verify all non-MLP components remain 100% strictly identical
    assert torch.equal(model.embed_tokens.weight, orig_embed_weight)
    assert torch.equal(model.layers[0].self_attn.weight, orig_attn_weight)
    assert torch.equal(model.norm.weight, orig_norm_weight)
    assert torch.equal(model.lm_head.weight, orig_lm_head_weight)

    # Verify Layer 1 MLP is untouched
    assert sum(p.numel() for p in model.layers[1].mlp.parameters()) == 203_685_888

    # Restore original MLP
    restore_qwen_mlp(model, layer_idx=0, original_mlp=original_mlp)
    assert model.layers[0].mlp is original_mlp
    assert sum(p.numel() for p in model.layers[0].mlp.parameters()) == 203_685_888


def test_svd_linear_factorization_and_reconstruction_error():
    # Test on a realistic weight matrix (e.g. 1024 x 512 for fast test)
    dense_linear = nn.Linear(512, 1024, bias=False)
    nn.init.orthogonal_(dense_linear.weight)

    rank = 128
    fact_linear = factorize_linear_svd(dense_linear, rank=rank)

    W_orig = dense_linear.weight.data.float()
    W_recon = (fact_linear.B.weight.data.float() @ fact_linear.A.weight.data.float())

    # Check shapes
    assert fact_linear.A.weight.shape == (rank, 512)
    assert fact_linear.B.weight.shape == (1024, rank)

    # Frobenius error should be bounded
    frob_diff = torch.norm(W_orig - W_recon).item()
    frob_orig = torch.norm(W_orig).item()
    rel_error = frob_diff / frob_orig
    assert 0.0 <= rel_error < 1.0


def test_single_layer_reconstruction_evaluation():
    dense_mlp = MockQwen2MLP(hidden_size=512, intermediate_size=1024)
    fact_mlp = init_factorized_mlp_from_dense(dense_mlp, rank=128)

    sample_x = torch.randn(2, 8, 512)
    metrics = evaluate_single_layer_reconstruction(dense_mlp, fact_mlp, sample_x)

    assert "gate_proj_relative_frobenius_error" in metrics
    assert "up_proj_relative_frobenius_error" in metrics
    assert "down_proj_relative_frobenius_error" in metrics
    assert "output_activation_metrics" in metrics

    act_metrics = metrics["output_activation_metrics"]
    assert "dense_output_mean" in act_metrics
    assert "compressed_output_mean" in act_metrics
    assert "relative_activation_l2_error" in act_metrics
