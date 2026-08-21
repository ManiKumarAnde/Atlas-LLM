"""
tests/unit/core/test_tensor_spec.py

Unit tests for atlas.core.tensor_spec.

Verifies:
  - All canonical tensor descriptions exist on TensorSpec.
  - Each TensorInfo has a non-empty description (semantic doc).
  - validate_tensor_shape() accepts correctly ranked tensors.
  - validate_tensor_shape() rejects wrong-rank tensors with TensorShapeError.
  - validate_tensor_shape() raises ValueError for unknown tensor names.
  - strict=True catches zero-sized dimensions.
  - describe_all() runs without error (smoke test).
"""

import pytest
import torch

from atlas.core.exceptions import TensorShapeError
from atlas.core.tensor_spec import TensorSpec, validate_tensor_shape


# ---------------------------------------------------------------------------
# TensorSpec attribute existence
# ---------------------------------------------------------------------------

class TestTensorSpecAttributes:
    """All canonical tensors must be declared on TensorSpec."""

    @pytest.mark.parametrize("attr", [
        "INPUT_IDS",
        "ATTENTION_MASK",
        "POSITION_IDS",
        "EMBEDDINGS",
        "HIDDEN_STATES",
        "ATTN_OUTPUT",
        "LOGITS",
        "KV_CACHE_K",
        "KV_CACHE_V",
    ])
    def test_attribute_exists(self, attr: str) -> None:
        assert hasattr(TensorSpec, attr)

    @pytest.mark.parametrize("attr, expected_ndim", [
        ("INPUT_IDS",      2),
        ("ATTENTION_MASK", 2),
        ("POSITION_IDS",   2),
        ("EMBEDDINGS",     3),
        ("HIDDEN_STATES",  3),
        ("ATTN_OUTPUT",    3),
        ("LOGITS",         3),
        ("KV_CACHE_K",     4),
        ("KV_CACHE_V",     4),
    ])
    def test_ndim_is_correct(self, attr: str, expected_ndim: int) -> None:
        info = getattr(TensorSpec, attr)
        assert info.ndim == expected_ndim

    @pytest.mark.parametrize("attr", [
        "INPUT_IDS",
        "ATTENTION_MASK",
        "POSITION_IDS",
        "EMBEDDINGS",
        "HIDDEN_STATES",
        "ATTN_OUTPUT",
        "LOGITS",
        "KV_CACHE_K",
        "KV_CACHE_V",
    ])
    def test_description_is_non_empty(self, attr: str) -> None:
        """Every TensorInfo must carry a semantic description."""
        info = getattr(TensorSpec, attr)
        assert info.description, f"{attr}.description must not be empty"

    def test_info_str_contains_name(self) -> None:
        s = str(TensorSpec.HIDDEN_STATES)
        assert "hidden_states" in s

    def test_description_field_exists(self) -> None:
        """TensorInfo uses 'description', not the old 'notes' field name."""
        info = TensorSpec.HIDDEN_STATES
        assert hasattr(info, "description")
        assert not hasattr(info, "notes")


# ---------------------------------------------------------------------------
# validate_tensor_shape — correct rank → no error
# ---------------------------------------------------------------------------

class TestValidateTensorShapeAccept:
    """Correctly ranked tensors must pass without raising."""

    def test_input_ids(self) -> None:
        t = torch.zeros(2, 16, dtype=torch.long)
        validate_tensor_shape(t, "input_ids")

    def test_attention_mask(self) -> None:
        t = torch.ones(2, 16, dtype=torch.long)
        validate_tensor_shape(t, "attention_mask")

    def test_position_ids(self) -> None:
        t = torch.arange(16).unsqueeze(0).expand(2, -1)
        validate_tensor_shape(t, "position_ids")

    def test_embeddings(self) -> None:
        t = torch.zeros(2, 16, 128)
        validate_tensor_shape(t, "embeddings")

    def test_hidden_states(self) -> None:
        t = torch.zeros(1, 32, 768)
        validate_tensor_shape(t, "hidden_states")

    def test_attn_output(self) -> None:
        t = torch.zeros(1, 32, 768)
        validate_tensor_shape(t, "attn_output")

    def test_logits(self) -> None:
        t = torch.zeros(1, 10, 32000)
        validate_tensor_shape(t, "logits")

    def test_kv_cache_k(self) -> None:
        t = torch.zeros(1, 8, 64, 64)
        validate_tensor_shape(t, "kv_cache_k")

    def test_kv_cache_v(self) -> None:
        t = torch.zeros(1, 8, 64, 64)
        validate_tensor_shape(t, "kv_cache_v")


# ---------------------------------------------------------------------------
# validate_tensor_shape — wrong rank → TensorShapeError
# ---------------------------------------------------------------------------

class TestValidateTensorShapeReject:
    """Wrong rank must raise TensorShapeError."""

    def test_3d_input_ids_raises(self) -> None:
        t = torch.zeros(2, 16, 1)  # 3D instead of 2D
        with pytest.raises(TensorShapeError) as exc_info:
            validate_tensor_shape(t, "input_ids")
        assert "input_ids" in str(exc_info.value)

    def test_2d_hidden_states_raises(self) -> None:
        t = torch.zeros(2, 128)  # 2D instead of 3D
        with pytest.raises(TensorShapeError):
            validate_tensor_shape(t, "hidden_states")

    def test_3d_kv_cache_raises(self) -> None:
        t = torch.zeros(1, 8, 64)  # 3D instead of 4D
        with pytest.raises(TensorShapeError):
            validate_tensor_shape(t, "kv_cache_k")


# ---------------------------------------------------------------------------
# validate_tensor_shape — unknown name → ValueError
# ---------------------------------------------------------------------------

class TestValidateTensorShapeUnknownName:
    def test_unknown_name_raises_value_error(self) -> None:
        t = torch.zeros(2, 16)
        with pytest.raises(ValueError, match="Unknown tensor name"):
            validate_tensor_shape(t, "completely_unknown_tensor")


# ---------------------------------------------------------------------------
# validate_tensor_shape — strict mode
# ---------------------------------------------------------------------------

class TestValidateTensorShapeStrict:
    def test_strict_rejects_zero_dim(self) -> None:
        t = torch.zeros(0, 16)  # batch=0 is often an error
        with pytest.raises(TensorShapeError):
            validate_tensor_shape(t, "input_ids", strict=True)

    def test_strict_accepts_nonzero(self) -> None:
        t = torch.zeros(2, 16)
        validate_tensor_shape(t, "input_ids", strict=True)


# ---------------------------------------------------------------------------
# describe_all — smoke test
# ---------------------------------------------------------------------------

class TestDescribeAll:
    def test_describe_all_runs(self, capsys: pytest.CaptureFixture) -> None:
        TensorSpec.describe_all()
        captured = capsys.readouterr()
        assert "Atlas" in captured.out
        assert "hidden_states" in captured.out
