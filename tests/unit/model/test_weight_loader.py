"""
tests/unit/model/test_weight_loader.py

Unit tests for atlas.model.weight_loader.

All tests are FULLY OFFLINE — no network, no HuggingFace downloads.

Covers:
  - Exact parameter-name mapping (Qwen3 -> Atlas and Atlas -> Qwen3)
  - Shape mismatch detection and error reporting
  - Missing and unexpected parameter handling in strict vs non-strict mode
  - Synthetic checkpoint loading into AtlasTransformer
  - Weight tying verification (lm_head.weight is embedding.weight)
  - Dtype conversion during loading
  - Full 36-layer Qwen3-4B architectural compatibility validation (zero-memory meta device)
"""

from __future__ import annotations

import pytest
import torch

from atlas.config.model_config import ModelConfig
from atlas.model.transformer import AtlasTransformer
from atlas.model.weight_loader import (
    CompatibilityReport,
    MissingParameterError,
    ParameterShapeMismatchError,
    UnexpectedParameterError,
    load_qwen3_weights,
    map_atlas_to_qwen_name,
    map_qwen_to_atlas_name,
    validate_checkpoint_compatibility,
)


def _debug_cfg() -> ModelConfig:
    return ModelConfig.from_preset("debug")


def _make_synthetic_qwen_state_dict(config: ModelConfig) -> dict[str, torch.Tensor]:
    """Generate a synthetic Qwen3-format state dict for testing."""
    sd: dict[str, torch.Tensor] = {}

    # Global embedding
    sd["model.embed_tokens.weight"] = torch.randn(config.vocab_size, config.hidden_size)

    # Layers
    q_out = config.num_heads * config.head_dim
    kv_out = config.num_kv_heads * config.head_dim

    for i in range(config.num_layers):
        sd[f"model.layers.{i}.input_layernorm.weight"] = torch.ones(config.hidden_size)
        sd[f"model.layers.{i}.self_attn.q_proj.weight"] = torch.randn(q_out, config.hidden_size)
        sd[f"model.layers.{i}.self_attn.k_proj.weight"] = torch.randn(kv_out, config.hidden_size)
        sd[f"model.layers.{i}.self_attn.v_proj.weight"] = torch.randn(kv_out, config.hidden_size)
        sd[f"model.layers.{i}.self_attn.q_norm.weight"] = torch.ones(config.head_dim)
        sd[f"model.layers.{i}.self_attn.k_norm.weight"] = torch.ones(config.head_dim)
        sd[f"model.layers.{i}.self_attn.o_proj.weight"] = torch.randn(config.hidden_size, q_out)
        sd[f"model.layers.{i}.post_attention_layernorm.weight"] = torch.ones(config.hidden_size)
        sd[f"model.layers.{i}.mlp.gate_proj.weight"] = torch.randn(config.intermediate_size, config.hidden_size)
        sd[f"model.layers.{i}.mlp.up_proj.weight"] = torch.randn(config.intermediate_size, config.hidden_size)
        sd[f"model.layers.{i}.mlp.down_proj.weight"] = torch.randn(config.hidden_size, config.intermediate_size)

    # Final norm
    sd["model.norm.weight"] = torch.ones(config.hidden_size)

    return sd


class TestParameterNameMapping:
    def test_global_mappings(self) -> None:
        assert map_qwen_to_atlas_name("model.embed_tokens.weight") == "embedding._embedding.weight"
        assert map_qwen_to_atlas_name("model.norm.weight") == "norm.weight"
        assert map_qwen_to_atlas_name("lm_head.weight") == "lm_head.weight"

    def test_layer_mappings(self) -> None:
        layer = 0
        expected = {
            f"model.layers.{layer}.input_layernorm.weight": f"layers.{layer}.attn_norm.weight",
            f"model.layers.{layer}.self_attn.q_proj.weight": f"layers.{layer}.attn.q_proj.weight",
            f"model.layers.{layer}.self_attn.k_proj.weight": f"layers.{layer}.attn.k_proj.weight",
            f"model.layers.{layer}.self_attn.v_proj.weight": f"layers.{layer}.attn.v_proj.weight",
            f"model.layers.{layer}.self_attn.q_norm.weight": f"layers.{layer}.attn.q_norm.weight",
            f"model.layers.{layer}.self_attn.k_norm.weight": f"layers.{layer}.attn.k_norm.weight",
            f"model.layers.{layer}.self_attn.o_proj.weight": f"layers.{layer}.attn.o_proj.weight",
            f"model.layers.{layer}.post_attention_layernorm.weight": f"layers.{layer}.mlp_norm.weight",
            f"model.layers.{layer}.mlp.gate_proj.weight": f"layers.{layer}.mlp.gate_proj.weight",
            f"model.layers.{layer}.mlp.up_proj.weight": f"layers.{layer}.mlp.up_proj.weight",
            f"model.layers.{layer}.mlp.down_proj.weight": f"layers.{layer}.mlp.down_proj.weight",
        }
        for qwen_k, atlas_k in expected.items():
            assert map_qwen_to_atlas_name(qwen_k) == atlas_k

    def test_reverse_mappings(self) -> None:
        assert map_atlas_to_qwen_name("embedding.weight") == "model.embed_tokens.weight"
        assert map_atlas_to_qwen_name("norm.weight") == "model.norm.weight"
        assert map_atlas_to_qwen_name("layers.2.attn.q_norm.weight") == "model.layers.2.self_attn.q_norm.weight"

    def test_unknown_name(self) -> None:
        assert map_qwen_to_atlas_name("unknown.layer.weight") is None


class TestShapeValidation:
    def test_shape_mismatch_raises(self) -> None:
        cfg = _debug_cfg()
        model = AtlasTransformer.from_config(cfg)
        sd = _make_synthetic_qwen_state_dict(cfg)
        # Corrupt one shape
        sd["model.layers.0.input_layernorm.weight"] = torch.ones(cfg.hidden_size + 16)

        with pytest.raises(ParameterShapeMismatchError) as exc_info:
            load_qwen3_weights(model, sd, strict=True)
        assert "layers.0.attn_norm.weight" in str(exc_info.value)


class TestMissingAndUnexpectedParameters:
    def test_missing_parameter_raises_strict(self) -> None:
        cfg = _debug_cfg()
        model = AtlasTransformer.from_config(cfg)
        sd = _make_synthetic_qwen_state_dict(cfg)
        del sd["model.norm.weight"]

        with pytest.raises(MissingParameterError):
            load_qwen3_weights(model, sd, strict=True)

    def test_unexpected_parameter_raises_strict(self) -> None:
        cfg = _debug_cfg()
        model = AtlasTransformer.from_config(cfg)
        sd = _make_synthetic_qwen_state_dict(cfg)
        sd["model.extra_bias.weight"] = torch.randn(10)

        with pytest.raises(UnexpectedParameterError):
            load_qwen3_weights(model, sd, strict=True)

    def test_non_strict_reports_without_raising(self) -> None:
        cfg = _debug_cfg()
        model = AtlasTransformer.from_config(cfg)
        sd = _make_synthetic_qwen_state_dict(cfg)
        del sd["model.norm.weight"]
        sd["model.extra_bias.weight"] = torch.randn(10)

        report = load_qwen3_weights(model, sd, strict=False)
        assert not report.is_compatible
        assert "norm.weight" in report.missing_params
        assert "model.extra_bias.weight" in report.unexpected_params


class TestSyntheticWeightLoading:
    def test_successful_loading(self) -> None:
        cfg = _debug_cfg()
        model = AtlasTransformer.from_config(cfg)
        sd = _make_synthetic_qwen_state_dict(cfg)

        report = load_qwen3_weights(model, sd, strict=True)
        assert report.is_compatible
        assert len(report.missing_params) == 0
        assert len(report.unexpected_params) == 0
        assert len(report.shape_mismatches) == 0

        # Verify numerical copy
        assert torch.allclose(model.embedding.weight, sd["model.embed_tokens.weight"])
        assert torch.allclose(model.norm.weight, sd["model.norm.weight"])
        assert torch.allclose(model.layers[0].attn.q_proj.weight, sd["model.layers.0.self_attn.q_proj.weight"])

    def test_weight_tying_preserved(self) -> None:
        cfg = _debug_cfg()
        model = AtlasTransformer.from_config(cfg)
        sd = _make_synthetic_qwen_state_dict(cfg)

        load_qwen3_weights(model, sd, strict=True)
        assert model.lm_head.weight is model.embedding.weight
        assert torch.allclose(model.lm_head.weight, sd["model.embed_tokens.weight"])

    def test_dtype_conversion(self) -> None:
        cfg = _debug_cfg()
        model = AtlasTransformer.from_config(cfg)
        sd = _make_synthetic_qwen_state_dict(cfg)
        # Put bfloat16 tensors in state dict
        bf16_sd = {k: v.to(torch.bfloat16) for k, v in sd.items()}

        load_qwen3_weights(model, bf16_sd, strict=True, target_dtype=torch.float32)
        assert model.embedding.weight.dtype == torch.float32
        # Exact match with the bf16 data promoted to fp32
        assert torch.allclose(model.embedding.weight, bf16_sd["model.embed_tokens.weight"].float())


class TestQwen34BFullArchitectureCompatibility:
    def test_qwen3_4b_all_398_parameters_match(self) -> None:
        """Validate full 36-layer Qwen3-4B parameter shapes against official safetensors layout."""
        cfg = ModelConfig.from_preset("qwen3-4b")
        with torch.device("meta"):
            model = AtlasTransformer.from_config(cfg)

        # Build official Qwen3-4B shape dictionary
        qwen_shapes: dict[str, tuple[tuple[int, ...], str]] = {
            "model.embed_tokens.weight": ((151936, 2560), "BF16"),
            "model.norm.weight": ((2560,), "BF16"),
        }

        for i in range(36):
            qwen_shapes[f"model.layers.{i}.input_layernorm.weight"] = ((2560,), "BF16")
            qwen_shapes[f"model.layers.{i}.self_attn.q_proj.weight"] = ((4096, 2560), "BF16")
            qwen_shapes[f"model.layers.{i}.self_attn.k_proj.weight"] = ((1024, 2560), "BF16")
            qwen_shapes[f"model.layers.{i}.self_attn.v_proj.weight"] = ((1024, 2560), "BF16")
            qwen_shapes[f"model.layers.{i}.self_attn.q_norm.weight"] = ((128,), "BF16")
            qwen_shapes[f"model.layers.{i}.self_attn.k_norm.weight"] = ((128,), "BF16")
            qwen_shapes[f"model.layers.{i}.self_attn.o_proj.weight"] = ((2560, 4096), "BF16")
            qwen_shapes[f"model.layers.{i}.post_attention_layernorm.weight"] = ((2560,), "BF16")
            qwen_shapes[f"model.layers.{i}.mlp.gate_proj.weight"] = ((9728, 2560), "BF16")
            qwen_shapes[f"model.layers.{i}.mlp.up_proj.weight"] = ((9728, 2560), "BF16")
            qwen_shapes[f"model.layers.{i}.mlp.down_proj.weight"] = ((2560, 9728), "BF16")

        assert len(qwen_shapes) == 398

        report = validate_checkpoint_compatibility(qwen_shapes, model)
        assert report.is_compatible, f"Report indicated incompatibility:\n{report.summary()}"
        assert len(report.missing_params) == 0
        assert len(report.unexpected_params) == 0
        assert len(report.shape_mismatches) == 0
        assert len(report.matched_params) == 398
        assert report.tied_weights_verified is True
