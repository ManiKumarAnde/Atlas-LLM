"""
tests/unit/model/test_input_prep.py

Unit tests for atlas.model.input_prep.

All tests in this file are FULLY OFFLINE — no network, no HuggingFace
downloads. They stub or construct their own EncodedBatch objects.

Covers:
  - InputBatch construction and properties
  - prepare_inputs: tensor shapes and dtypes
  - prepare_inputs: position ID computation (fresh prompt)
  - prepare_inputs: position ID computation with past_length
  - prepare_inputs: padding mask applied to position_ids
  - prepare_inputs: TensorSpec validation
  - prepare_inputs: SequenceLengthError on overflow
  - prepare_inputs: batch of size 1 and size > 1
  - prepare_inputs_from_texts: type validation (wrong tokenizer type)
"""

from __future__ import annotations

import pytest
import torch

from atlas.config.model_config import ModelConfig
from atlas.core.exceptions import AtlasError
from atlas.core.tensor_spec import TensorSpec
from atlas.model.input_prep import (
    InputBatch,
    SequenceLengthError,
    prepare_inputs,
)
from atlas.model.tokenizer import EncodedBatch


# ---------------------------------------------------------------------------
# Helpers — build synthetic EncodedBatch without a real tokenizer
# ---------------------------------------------------------------------------

def _make_encoded(
    input_ids: list[list[int]],
    attention_mask: list[list[int]] | None = None,
    pad_token_id: int = 0,
) -> EncodedBatch:
    """Build an EncodedBatch from raw lists, no tokenizer required."""
    if attention_mask is None:
        # All-ones mask: no padding
        attention_mask = [[1] * len(row) for row in input_ids]
    texts = [f"dummy_text_{i}" for i in range(len(input_ids))]
    return EncodedBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        texts=texts,
        pad_token_id=pad_token_id,
    )


def _debug_config() -> ModelConfig:
    """Return the 'debug' preset ModelConfig for offline tests."""
    return ModelConfig.from_preset("debug")


# ---------------------------------------------------------------------------
# EncodedBatch — properties
# ---------------------------------------------------------------------------

class TestEncodedBatch:
    def test_batch_size_single(self) -> None:
        enc = _make_encoded([[1, 2, 3]])
        assert enc.batch_size == 1

    def test_batch_size_multiple(self) -> None:
        enc = _make_encoded([[1, 2, 3], [4, 5, 6]])
        assert enc.batch_size == 2

    def test_seq_len(self) -> None:
        enc = _make_encoded([[10, 20, 30, 40]])
        assert enc.seq_len == 4

    def test_seq_len_empty(self) -> None:
        enc = EncodedBatch([], [], [], pad_token_id=0)
        assert enc.seq_len == 0

    def test_frozen(self) -> None:
        enc = _make_encoded([[1, 2]])
        with pytest.raises((AttributeError, TypeError)):
            enc.input_ids = [[9, 9]]  # type: ignore[misc]


# ---------------------------------------------------------------------------
# InputBatch — construction and properties
# ---------------------------------------------------------------------------

class TestInputBatch:
    def _make_batch(self, B: int = 2, S: int = 8) -> InputBatch:
        ids = torch.zeros(B, S, dtype=torch.long)
        mask = torch.ones(B, S, dtype=torch.long)
        pos = torch.arange(S, dtype=torch.long).unsqueeze(0).expand(B, -1)
        return InputBatch(input_ids=ids, attention_mask=mask, position_ids=pos)

    def test_batch_size(self) -> None:
        batch = self._make_batch(B=3, S=5)
        assert batch.batch_size == 3

    def test_seq_len(self) -> None:
        batch = self._make_batch(B=2, S=10)
        assert batch.seq_len == 10

    def test_device_is_cpu(self) -> None:
        batch = self._make_batch()
        assert batch.device == torch.device("cpu")

    def test_frozen(self) -> None:
        batch = self._make_batch()
        with pytest.raises((AttributeError, TypeError)):
            batch.input_ids = torch.zeros(1, 1, dtype=torch.long)  # type: ignore[misc]

    def test_repr(self) -> None:
        batch = self._make_batch(B=2, S=4)
        r = repr(batch)
        assert "batch_size=2" in r
        assert "seq_len=4" in r


# ---------------------------------------------------------------------------
# prepare_inputs — tensor shapes
# ---------------------------------------------------------------------------

class TestPrepareInputsShapes:
    def test_single_item_shapes(self) -> None:
        enc = _make_encoded([[1, 2, 3, 4]])  # B=1, S=4
        cfg = _debug_config()
        batch = prepare_inputs(enc, cfg)
        assert batch.input_ids.shape == (1, 4)
        assert batch.attention_mask.shape == (1, 4)
        assert batch.position_ids.shape == (1, 4)

    def test_batch_shapes(self) -> None:
        enc = _make_encoded([[1, 2, 3], [4, 5, 6]])  # B=2, S=3
        cfg = _debug_config()
        batch = prepare_inputs(enc, cfg)
        assert batch.input_ids.shape == (2, 3)
        assert batch.attention_mask.shape == (2, 3)
        assert batch.position_ids.shape == (2, 3)

    def test_batch_size_four(self) -> None:
        ids = [[i * 10 + j for j in range(5)] for i in range(4)]
        enc = _make_encoded(ids)
        cfg = _debug_config()
        batch = prepare_inputs(enc, cfg)
        assert batch.batch_size == 4
        assert batch.seq_len == 5


# ---------------------------------------------------------------------------
# prepare_inputs — tensor dtypes
# ---------------------------------------------------------------------------

class TestPrepareInputsDtypes:
    def test_input_ids_dtype(self) -> None:
        enc = _make_encoded([[1, 2, 3]])
        cfg = _debug_config()
        batch = prepare_inputs(enc, cfg)
        assert batch.input_ids.dtype == torch.long

    def test_attention_mask_dtype(self) -> None:
        enc = _make_encoded([[1, 2, 3]])
        cfg = _debug_config()
        batch = prepare_inputs(enc, cfg)
        assert batch.attention_mask.dtype == torch.long

    def test_position_ids_dtype(self) -> None:
        enc = _make_encoded([[1, 2, 3]])
        cfg = _debug_config()
        batch = prepare_inputs(enc, cfg)
        assert batch.position_ids.dtype == torch.long


# ---------------------------------------------------------------------------
# prepare_inputs — position ID correctness
# ---------------------------------------------------------------------------

class TestPrepareInputsPositionIds:
    def test_fresh_prompt_positions(self) -> None:
        """Position IDs for a fresh prompt: 0, 1, 2, ..., S-1."""
        enc = _make_encoded([[10, 20, 30, 40]])  # S=4, no padding
        cfg = _debug_config()
        batch = prepare_inputs(enc, cfg, past_length=0)
        expected = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
        assert torch.equal(batch.position_ids, expected)

    def test_past_length_shifts_positions(self) -> None:
        """With past_length=5, positions start at 5."""
        enc = _make_encoded([[10, 20, 30]])  # S=3
        cfg = _debug_config()
        batch = prepare_inputs(enc, cfg, past_length=5)
        expected = torch.tensor([[5, 6, 7]], dtype=torch.long)
        assert torch.equal(batch.position_ids, expected)

    def test_padding_positions_get_zero(self) -> None:
        """Padding positions (mask=0) must receive position_id=0."""
        # Two tokens real, two tokens padding
        enc = _make_encoded(
            input_ids=[[1, 2, 0, 0]],
            attention_mask=[[1, 1, 0, 0]],
        )
        cfg = _debug_config()
        batch = prepare_inputs(enc, cfg)
        # Real: 0, 1. Padding: 0, 0 (mask=0 zeroes them out)
        expected = torch.tensor([[0, 1, 0, 0]], dtype=torch.long)
        assert torch.equal(batch.position_ids, expected)

    def test_batch_positions_broadcast(self) -> None:
        """All rows in a batch should have the same position sequence."""
        enc = _make_encoded([[1, 2, 3], [4, 5, 6]])
        cfg = _debug_config()
        batch = prepare_inputs(enc, cfg)
        assert torch.equal(batch.position_ids[0], batch.position_ids[1])
        expected_row = torch.tensor([0, 1, 2], dtype=torch.long)
        assert torch.equal(batch.position_ids[0], expected_row)

    def test_single_token_position(self) -> None:
        """Single-token input has position_id = 0."""
        enc = _make_encoded([[42]])
        cfg = _debug_config()
        batch = prepare_inputs(enc, cfg)
        assert torch.equal(batch.position_ids, torch.tensor([[0]], dtype=torch.long))


# ---------------------------------------------------------------------------
# prepare_inputs — TensorSpec validation is applied
# ---------------------------------------------------------------------------

class TestPrepareInputsTensorSpec:
    def test_tensorspec_ndim_input_ids(self) -> None:
        """input_ids must be 2D after prepare_inputs."""
        enc = _make_encoded([[1, 2, 3]])
        cfg = _debug_config()
        batch = prepare_inputs(enc, cfg)
        assert batch.input_ids.ndim == TensorSpec.INPUT_IDS.ndim

    def test_tensorspec_ndim_attention_mask(self) -> None:
        assert TensorSpec.ATTENTION_MASK.ndim == 2
        enc = _make_encoded([[1, 2]])
        cfg = _debug_config()
        batch = prepare_inputs(enc, cfg)
        assert batch.attention_mask.ndim == 2

    def test_tensorspec_ndim_position_ids(self) -> None:
        assert TensorSpec.POSITION_IDS.ndim == 2
        enc = _make_encoded([[1, 2]])
        cfg = _debug_config()
        batch = prepare_inputs(enc, cfg)
        assert batch.position_ids.ndim == 2


# ---------------------------------------------------------------------------
# prepare_inputs — SequenceLengthError
# ---------------------------------------------------------------------------

class TestPrepareInputsSequenceLength:
    def test_exceeds_max_seq_len_raises(self) -> None:
        """Sequences longer than config.max_seq_len must raise."""
        cfg = ModelConfig.from_preset("debug")  # max_seq_len=256
        too_long = [list(range(257))]  # 257 tokens
        enc = _make_encoded(too_long)
        with pytest.raises(SequenceLengthError) as exc_info:
            prepare_inputs(enc, cfg)
        assert exc_info.value.seq_len == 257
        assert exc_info.value.max_seq_len == 256

    def test_exactly_max_seq_len_is_ok(self) -> None:
        """Exactly max_seq_len tokens should succeed."""
        cfg = ModelConfig.from_preset("debug")  # max_seq_len=256
        exact = [list(range(256))]
        enc = _make_encoded(exact)
        batch = prepare_inputs(enc, cfg)
        assert batch.seq_len == 256

    def test_past_length_contributes_to_limit(self) -> None:
        """past_length + seq_len together must not exceed max_seq_len."""
        cfg = ModelConfig.from_preset("debug")  # max_seq_len=256
        ids = [list(range(10))]  # S=10
        enc = _make_encoded(ids)
        with pytest.raises(SequenceLengthError):
            prepare_inputs(enc, cfg, past_length=250)  # 10+250=260 > 256

    def test_sequence_length_error_is_atlas_error(self) -> None:
        cfg = ModelConfig.from_preset("debug")
        enc = _make_encoded([list(range(300))])
        with pytest.raises(AtlasError):
            prepare_inputs(enc, cfg)


# ---------------------------------------------------------------------------
# prepare_inputs — device placement
# ---------------------------------------------------------------------------

class TestPrepareInputsDevice:
    def test_default_device_is_cpu(self) -> None:
        enc = _make_encoded([[1, 2, 3]])
        cfg = _debug_config()
        batch = prepare_inputs(enc, cfg)
        assert batch.device == torch.device("cpu")

    def test_explicit_cpu_device(self) -> None:
        enc = _make_encoded([[1, 2, 3]])
        cfg = _debug_config()
        batch = prepare_inputs(enc, cfg, device="cpu")
        assert batch.device == torch.device("cpu")

    def test_all_tensors_on_same_device(self) -> None:
        enc = _make_encoded([[1, 2, 3]])
        cfg = _debug_config()
        batch = prepare_inputs(enc, cfg)
        assert batch.input_ids.device == batch.attention_mask.device
        assert batch.input_ids.device == batch.position_ids.device


# ---------------------------------------------------------------------------
# prepare_inputs_from_texts — type guard
# ---------------------------------------------------------------------------

class TestPrepareInputsFromTextsTypeGuard:
    def test_wrong_tokenizer_type_raises(self) -> None:
        from atlas.model.input_prep import prepare_inputs_from_texts
        cfg = _debug_config()
        with pytest.raises(TypeError, match="AtlasTokenizer"):
            prepare_inputs_from_texts(["hello"], tokenizer="not_a_tokenizer", config=cfg)
