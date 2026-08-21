"""
tests/unit/core/test_config.py

Unit tests for the Atlas configuration system.

Covers:
  - ModelConfig default construction (float32, version=1)
  - ModelConfig field validation (constraint violations)
  - ModelConfig computed properties (head_dim, gqa_groups, torch_dtype)
  - ModelConfig from_preset() with new preset names (debug/tiny/small/base)
  - BaseConfig versioning (version field present, serialised, round-trips)
  - Backward-compatible load of configs without version key
  - ArchitectureConfig in the inheritance chain
  - BaseConfig serialisation round-trips (JSON and YAML)
  - BaseConfig to_dict() injects config_type
  - Stub configs raise PhaseNotImplementedError
  - registry.load_config() dispatches correctly (including ArchitectureConfig)
  - registry.load_config() raises on bad input
"""

import json
from pathlib import Path

import pytest
import torch
import yaml

from atlas.core.exceptions import ConfigValidationError, PhaseNotImplementedError
from atlas.config.architecture_config import ArchitectureConfig
from atlas.config.base import BaseConfig
from atlas.config.model_config import ModelConfig
from atlas.config.moe_config import MoEConfig
from atlas.config.quant_config import QuantConfig
from atlas.config.registry import load_config, list_registered_types
from atlas.config.runtime_config import RuntimeConfig
from atlas.config.training_config import TrainingConfig


# ---------------------------------------------------------------------------
# ModelConfig — construction and new defaults
# ---------------------------------------------------------------------------

class TestModelConfigDefaults:
    def test_default_construction(self) -> None:
        cfg = ModelConfig()
        assert cfg.vocab_size == 32_000
        assert cfg.hidden_size == 768
        assert cfg.num_layers == 12

    def test_default_dtype_is_float32(self) -> None:
        """CPU-first default: float32 for maximum compatibility."""
        cfg = ModelConfig()
        assert cfg.dtype == "float32"

    def test_default_version_is_one(self) -> None:
        cfg = ModelConfig()
        assert cfg.version == 1

    def test_is_frozen(self) -> None:
        cfg = ModelConfig()
        with pytest.raises((AttributeError, TypeError)):
            cfg.hidden_size = 999  # type: ignore[misc]

    def test_is_architecture_config(self) -> None:
        """ModelConfig must be a subclass of ArchitectureConfig."""
        cfg = ModelConfig()
        assert isinstance(cfg, ArchitectureConfig)

    def test_is_base_config(self) -> None:
        cfg = ModelConfig()
        assert isinstance(cfg, BaseConfig)


# ---------------------------------------------------------------------------
# ModelConfig — computed properties
# ---------------------------------------------------------------------------

class TestModelConfigProperties:
    def test_head_dim(self) -> None:
        cfg = ModelConfig(hidden_size=768, num_heads=12, num_kv_heads=12)
        assert cfg.head_dim == 64

    def test_gqa_groups_mha(self) -> None:
        cfg = ModelConfig(hidden_size=768, num_heads=12, num_kv_heads=12)
        assert cfg.gqa_groups == 1  # pure MHA

    def test_gqa_groups_gqa(self) -> None:
        cfg = ModelConfig(hidden_size=512, num_heads=8, num_kv_heads=4)
        assert cfg.gqa_groups == 2

    def test_torch_dtype_float32(self) -> None:
        cfg = ModelConfig(dtype="float32")
        assert cfg.torch_dtype == torch.float32

    def test_torch_dtype_bfloat16(self) -> None:
        cfg = ModelConfig(dtype="bfloat16")
        assert cfg.torch_dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# ModelConfig — validation
# ---------------------------------------------------------------------------

class TestModelConfigValidation:
    def test_hidden_size_not_divisible_by_num_heads(self) -> None:
        with pytest.raises(ConfigValidationError, match="hidden_size"):
            ModelConfig(hidden_size=100, num_heads=12, num_kv_heads=12)

    def test_num_heads_not_divisible_by_num_kv_heads(self) -> None:
        with pytest.raises(ConfigValidationError, match="num_kv_heads"):
            ModelConfig(hidden_size=128, num_heads=4, num_kv_heads=3)

    def test_num_kv_heads_greater_than_num_heads(self) -> None:
        with pytest.raises(ConfigValidationError, match="num_kv_heads"):
            ModelConfig(hidden_size=128, num_heads=4, num_kv_heads=8)

    def test_zero_vocab_size(self) -> None:
        with pytest.raises(ConfigValidationError, match="vocab_size"):
            ModelConfig(vocab_size=0)

    def test_zero_num_layers(self) -> None:
        with pytest.raises(ConfigValidationError, match="num_layers"):
            ModelConfig(num_layers=0)

    def test_invalid_dtype(self) -> None:
        with pytest.raises(ConfigValidationError, match="dtype"):
            ModelConfig(dtype="float8")  # type: ignore[arg-type]

    def test_negative_rms_norm_eps(self) -> None:
        with pytest.raises(ConfigValidationError, match="rms_norm_eps"):
            ModelConfig(rms_norm_eps=-1e-5)

    def test_zero_rope_theta(self) -> None:
        with pytest.raises(ConfigValidationError, match="rope_theta"):
            ModelConfig(rope_theta=0.0)


# ---------------------------------------------------------------------------
# ModelConfig — from_preset (new preset names)
# ---------------------------------------------------------------------------

class TestModelConfigPresets:
    def test_debug_preset(self) -> None:
        cfg = ModelConfig.from_preset("debug")
        assert cfg.hidden_size == 128
        assert cfg.num_layers == 2
        assert cfg.dtype == "float32"

    def test_tiny_preset(self) -> None:
        cfg = ModelConfig.from_preset("tiny")
        assert cfg.hidden_size == 256
        assert cfg.num_layers == 4
        assert cfg.dtype == "float32"

    def test_small_preset(self) -> None:
        cfg = ModelConfig.from_preset("small")
        assert cfg.hidden_size == 512
        assert cfg.num_layers == 6

    def test_base_preset(self) -> None:
        cfg = ModelConfig.from_preset("base")
        assert cfg.hidden_size == 768
        assert cfg.num_layers == 12
        assert cfg.gqa_groups == 1  # pure MHA

    def test_all_presets_use_float32(self) -> None:
        for name in ("debug", "tiny", "small", "base"):
            cfg = ModelConfig.from_preset(name)
            assert cfg.dtype == "float32", f"Preset '{name}' should use float32"

    def test_all_presets_pass_validation(self) -> None:
        for name in ("debug", "tiny", "small", "base"):
            cfg = ModelConfig.from_preset(name)
            assert cfg.version == 1

    def test_unknown_preset_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown preset"):
            ModelConfig.from_preset("atlas-7b")  # old name — must not exist


# ---------------------------------------------------------------------------
# Versioning — version field behaviour
# ---------------------------------------------------------------------------

class TestConfigVersioning:
    def test_version_is_in_to_dict(self) -> None:
        cfg = ModelConfig()
        d = cfg.to_dict()
        assert "version" in d
        assert d["version"] == 1

    def test_version_survives_json_round_trip(self, tmp_path: Path) -> None:
        cfg = ModelConfig.from_preset("debug")
        p = tmp_path / "cfg.json"
        cfg.save_json(p)
        raw = json.loads(p.read_text())
        assert raw["version"] == 1
        loaded = ModelConfig.load_json(p)
        assert loaded.version == 1

    def test_version_survives_yaml_round_trip(self, tmp_path: Path) -> None:
        cfg = ModelConfig.from_preset("debug")
        p = tmp_path / "cfg.yaml"
        cfg.save_yaml(p)
        raw_text = p.read_text()
        assert "version" in raw_text
        loaded = ModelConfig.load_yaml(p)
        assert loaded.version == 1

    def test_load_without_version_key_uses_default(self, tmp_path: Path) -> None:
        """Configs written before versioning was introduced must load cleanly."""
        data = ModelConfig.from_preset("debug").to_dict()
        del data["version"]  # simulate pre-versioning config file
        p = tmp_path / "old.json"
        p.write_text(json.dumps(data))
        loaded = ModelConfig.load_json(p)
        assert loaded.version == 1  # default applied

    def test_custom_version_roundtrips(self, tmp_path: Path) -> None:
        cfg = ModelConfig.from_preset("debug")
        # Manually patch for round-trip test (simulating a v2 config file)
        data = cfg.to_dict()
        data["version"] = 2
        p = tmp_path / "v2.json"
        p.write_text(json.dumps(data))
        # version is stripped in from_dict; loaded config gets default=1
        # This confirms from_dict is forward-compatible (version field is
        # dropped before construction so future fields don't break old code).
        loaded = ModelConfig.load_json(p)
        assert loaded.version == 1  # default always wins on load


# ---------------------------------------------------------------------------
# Serialisation — JSON round-trip
# ---------------------------------------------------------------------------

class TestJsonRoundTrip:
    def test_save_and_load_json(self, tmp_path: Path) -> None:
        original = ModelConfig.from_preset("debug")
        p = tmp_path / "model.json"
        original.save_json(p)
        loaded = ModelConfig.load_json(p)
        assert original == loaded

    def test_to_dict_contains_config_type(self) -> None:
        cfg = ModelConfig()
        d = cfg.to_dict()
        assert d["config_type"] == "model"

    def test_json_file_contains_config_type(self, tmp_path: Path) -> None:
        cfg = ModelConfig()
        p = tmp_path / "cfg.json"
        cfg.save_json(p)
        raw = json.loads(p.read_text())
        assert raw["config_type"] == "model"


# ---------------------------------------------------------------------------
# Serialisation — YAML round-trip
# ---------------------------------------------------------------------------

class TestYamlRoundTrip:
    def test_save_and_load_yaml(self, tmp_path: Path) -> None:
        original = ModelConfig.from_preset("debug")
        p = tmp_path / "model.yaml"
        original.save_yaml(p)
        loaded = ModelConfig.load_yaml(p)
        assert original == loaded

    def test_yaml_file_is_human_readable(self, tmp_path: Path) -> None:
        cfg = ModelConfig.from_preset("debug")
        p = tmp_path / "cfg.yaml"
        cfg.save_yaml(p)
        raw = p.read_text()
        assert "hidden_size" in raw
        assert "config_type" in raw
        assert "version" in raw


# ---------------------------------------------------------------------------
# Stub configs — guard behaviour
# ---------------------------------------------------------------------------

class TestStubConfigs:
    @pytest.mark.parametrize("cls, phase", [
        (TrainingConfig, 2),
        (RuntimeConfig,  3),
        (MoEConfig,      4),
        (QuantConfig,    5),
    ])
    def test_stub_raises_phase_not_implemented(
        self, cls: type[BaseConfig], phase: int
    ) -> None:
        with pytest.raises(PhaseNotImplementedError) as exc_info:
            cls()
        assert str(phase) in str(exc_info.value)


# ---------------------------------------------------------------------------
# Registry — load_config
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_load_model_config_from_yaml(self, tmp_path: Path) -> None:
        cfg = ModelConfig.from_preset("debug")
        p = tmp_path / "cfg.yaml"
        cfg.save_yaml(p)
        loaded = load_config(p)
        assert isinstance(loaded, ModelConfig)
        assert loaded == cfg

    def test_load_model_config_from_json(self, tmp_path: Path) -> None:
        cfg = ModelConfig.from_preset("debug")
        p = tmp_path / "cfg.json"
        cfg.save_json(p)
        loaded = load_config(p)
        assert isinstance(loaded, ModelConfig)
        assert loaded == cfg

    def test_missing_config_type_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.json"
        p.write_text(json.dumps({"hidden_size": 128}))
        with pytest.raises(ValueError, match="missing the required 'config_type'"):
            load_config(p)

    def test_unknown_config_type_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.json"
        p.write_text(json.dumps({"config_type": "nonexistent"}))
        with pytest.raises(ValueError, match="Unknown config_type"):
            load_config(p)

    def test_unsupported_extension_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "cfg.toml"
        p.write_text("config_type = 'model'")
        with pytest.raises(ValueError, match="Unsupported config file extension"):
            load_config(p)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "nonexistent.yaml")

    def test_list_registered_types_includes_architecture(self) -> None:
        types = list_registered_types()
        assert "architecture" in types
        assert "model" in types
        assert "training" in types
        assert "runtime" in types
        assert "moe" in types
        assert "quant" in types


# ---------------------------------------------------------------------------
# Qwen3-4B preset — architecture values
# ---------------------------------------------------------------------------

class TestQwen3Preset:
    """Verify the qwen3-4b preset has the correct reference architecture values."""

    def test_qwen3_4b_preset_exists(self) -> None:
        cfg = ModelConfig.from_preset("qwen3-4b")
        assert cfg is not None

    def test_qwen3_4b_vocab_size(self) -> None:
        cfg = ModelConfig.from_preset("qwen3-4b")
        assert cfg.vocab_size == 151_936

    def test_qwen3_4b_hidden_size(self) -> None:
        cfg = ModelConfig.from_preset("qwen3-4b")
        assert cfg.hidden_size == 2_560

    def test_qwen3_4b_num_layers(self) -> None:
        cfg = ModelConfig.from_preset("qwen3-4b")
        assert cfg.num_layers == 36

    def test_qwen3_4b_num_heads(self) -> None:
        cfg = ModelConfig.from_preset("qwen3-4b")
        assert cfg.num_heads == 32

    def test_qwen3_4b_num_kv_heads(self) -> None:
        """Qwen3-4B uses GQA: 32 Q-heads, 8 KV-heads."""
        cfg = ModelConfig.from_preset("qwen3-4b")
        assert cfg.num_kv_heads == 8

    def test_qwen3_4b_head_dim_is_128(self) -> None:
        """Qwen3-4B has explicit head_dim=128, not hidden_size//num_heads=80."""
        cfg = ModelConfig.from_preset("qwen3-4b")
        assert cfg.head_dim == 128
        assert cfg.head_dim_override == 128

    def test_qwen3_4b_head_dim_not_from_division(self) -> None:
        """Confirm that 2560 // 32 = 80 (wrong) is NOT what we report."""
        cfg = ModelConfig.from_preset("qwen3-4b")
        assert cfg.hidden_size // cfg.num_heads == 80   # what the formula gives
        assert cfg.head_dim == 128                      # what we actually use

    def test_qwen3_4b_intermediate_size(self) -> None:
        cfg = ModelConfig.from_preset("qwen3-4b")
        assert cfg.intermediate_size == 9_728

    def test_qwen3_4b_rms_norm_eps(self) -> None:
        cfg = ModelConfig.from_preset("qwen3-4b")
        assert cfg.rms_norm_eps == pytest.approx(1e-6)

    def test_qwen3_4b_rope_theta(self) -> None:
        cfg = ModelConfig.from_preset("qwen3-4b")
        assert cfg.rope_theta == pytest.approx(1_000_000.0)

    def test_qwen3_4b_dtype(self) -> None:
        """Qwen3-4B uses bfloat16 checkpoint weights."""
        cfg = ModelConfig.from_preset("qwen3-4b")
        assert cfg.dtype == "bfloat16"
        assert cfg.torch_dtype == torch.bfloat16

    def test_qwen3_4b_tie_embeddings_true(self) -> None:
        """Verified from official config.json: tie_word_embeddings = true."""
        cfg = ModelConfig.from_preset("qwen3-4b")
        assert cfg.tie_embeddings is True

    def test_qwen3_4b_gqa_groups(self) -> None:
        """GQA groups = num_heads // num_kv_heads = 32 // 8 = 4."""
        cfg = ModelConfig.from_preset("qwen3-4b")
        assert cfg.gqa_groups == 4

    def test_qwen3_4b_passes_validation(self) -> None:
        """The preset must construct without raising any exception."""
        cfg = ModelConfig.from_preset("qwen3-4b")
        assert cfg.version == 1

    def test_qwen3_4b_model_type(self) -> None:
        cfg = ModelConfig.from_preset("qwen3-4b")
        assert cfg.model_type == "qwen3-4b"


# ---------------------------------------------------------------------------
# head_dim_override field — explicit head dimension
# ---------------------------------------------------------------------------

class TestModelConfigHeadDim:
    """Verify head_dim_override field behaviour."""

    def test_default_head_dim_computed(self) -> None:
        """Without override, head_dim = hidden_size // num_heads."""
        cfg = ModelConfig(hidden_size=768, num_heads=12, num_kv_heads=12)
        assert cfg.head_dim_override is None
        assert cfg.head_dim == 64  # 768 // 12

    def test_explicit_head_dim_override(self) -> None:
        """With override, head_dim returns the override value."""
        cfg = ModelConfig(
            hidden_size=768, num_heads=12, num_kv_heads=12,
            head_dim_override=128,
        )
        assert cfg.head_dim == 128

    def test_head_dim_override_zero_raises(self) -> None:
        """head_dim_override=0 must raise ConfigValidationError."""
        with pytest.raises(ConfigValidationError, match="head_dim_override"):
            ModelConfig(
                hidden_size=768, num_heads=12, num_kv_heads=12,
                head_dim_override=0,
            )

    def test_head_dim_override_negative_raises(self) -> None:
        """head_dim_override < 0 must raise ConfigValidationError."""
        with pytest.raises(ConfigValidationError, match="head_dim_override"):
            ModelConfig(
                hidden_size=768, num_heads=12, num_kv_heads=12,
                head_dim_override=-1,
            )

    def test_head_dim_override_serialises(self, tmp_path: Path) -> None:
        """head_dim_override must survive a JSON round-trip."""
        cfg = ModelConfig(
            hidden_size=768, num_heads=12, num_kv_heads=12,
            head_dim_override=128,
        )
        p = tmp_path / "cfg.json"
        cfg.save_json(p)
        loaded = ModelConfig.load_json(p)
        assert loaded.head_dim_override == 128
        assert loaded.head_dim == 128


# ---------------------------------------------------------------------------
# Qwen3-4B YAML config round-trip
# ---------------------------------------------------------------------------

class TestQwen3YamlConfig:
    """Verify the qwen3_4b.yaml example config loads correctly via registry."""

    def test_qwen3_yaml_loads(self) -> None:
        """configs/examples/qwen3_4b.yaml must load without error."""
        from pathlib import Path
        from atlas.config.registry import load_config
        yaml_path = Path(__file__).parents[3] / "configs" / "examples" / "qwen3_4b.yaml"
        cfg = load_config(yaml_path)
        assert isinstance(cfg, ModelConfig)
        assert cfg.model_type == "qwen3-4b"
        assert cfg.head_dim == 128
        assert cfg.num_kv_heads == 8
