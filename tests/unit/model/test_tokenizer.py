"""
tests/unit/model/test_tokenizer.py

Tests for atlas.model.tokenizer (AtlasTokenizer).

This file is split into two sections:

1. OFFLINE TESTS (no network)
   - Tests against the already-cached Qwen3-4B tokenizer files.
   - If the tokenizer is not yet cached, they are automatically skipped.
   - These cover all structural and behavioural properties.

2. NETWORK-DEPENDENT TESTS
   - Marked with ``@pytest.mark.network``.
   - Require internet access and a HuggingFace Hub connection.
   - Skipped unless the ``--run-network`` pytest flag is passed.

Run ALL tests (network included):
    pytest tests/unit/model/test_tokenizer.py --run-network

Run offline only (default):
    pytest tests/unit/model/test_tokenizer.py
"""

from __future__ import annotations

import pytest
import torch

from atlas.config.model_config import ModelConfig
from atlas.core.exceptions import AtlasError
from atlas.model.tokenizer import (
    AtlasTokenizer,
    EncodedBatch,
    TokenizerVocabMismatchError,
)


# ---------------------------------------------------------------------------
# Pytest configuration — network marker
# ---------------------------------------------------------------------------

def pytest_configure(config: pytest.Config) -> None:  # noqa: ARG001
    config.addinivalue_line(
        "markers", "network: marks tests that require internet access"
    )


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-network",
        action="store_true",
        default=False,
        help="Run tests that require internet/HuggingFace Hub access.",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if not config.getoption("--run-network"):
        skip_network = pytest.mark.skip(reason="Pass --run-network to run network tests")
        for item in items:
            if "network" in item.keywords:
                item.add_marker(skip_network)


# ---------------------------------------------------------------------------
# Shared fixture: load the Qwen3-4B tokenizer once per test session.
# Skips automatically if the tokenizer is not cached locally.
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def qwen3_tokenizer() -> AtlasTokenizer:
    """Load AtlasTokenizer from cache or skip if not available."""
    try:
        tok = AtlasTokenizer.from_pretrained("Qwen/Qwen3-4B")
        return tok
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Qwen3-4B tokenizer unavailable: {exc}")


# ---------------------------------------------------------------------------
# 1. OFFLINE / CACHED TESTS
# ---------------------------------------------------------------------------

class TestAtlasTokenizerVocabSizes:
    """Vocabulary size properties."""

    def test_base_vocab_size(self, qwen3_tokenizer: AtlasTokenizer) -> None:
        """Base BPE vocab size for Qwen3-4B."""
        assert qwen3_tokenizer.vocab_size == 151_643

    def test_full_vocab_size_gte_base(self, qwen3_tokenizer: AtlasTokenizer) -> None:
        """Full vocab (with special tokens) >= base vocab."""
        assert qwen3_tokenizer.full_vocab_size >= qwen3_tokenizer.vocab_size

    def test_full_vocab_size_within_model_config(
        self, qwen3_tokenizer: AtlasTokenizer
    ) -> None:
        """Full vocab must fit within ModelConfig.vocab_size (151,936)."""
        cfg = ModelConfig.from_preset("qwen3-4b")
        assert qwen3_tokenizer.full_vocab_size <= cfg.vocab_size

    def test_full_vocab_size_value(self, qwen3_tokenizer: AtlasTokenizer) -> None:
        """Known Qwen3-4B full vocab size = 151,669."""
        assert qwen3_tokenizer.full_vocab_size == 151_669


class TestAtlasTokenizerSpecialTokens:
    """Special token IDs and strings."""

    def test_eos_token_string(self, qwen3_tokenizer: AtlasTokenizer) -> None:
        """Qwen3-4B EOS token is <|im_end|>."""
        assert qwen3_tokenizer.eos_token == "<|im_end|>"

    def test_eos_token_id_is_int(self, qwen3_tokenizer: AtlasTokenizer) -> None:
        """EOS token ID must be a valid integer."""
        assert isinstance(qwen3_tokenizer.eos_token_id, int)
        assert qwen3_tokenizer.eos_token_id > 0

    def test_bos_token_id_is_none(self, qwen3_tokenizer: AtlasTokenizer) -> None:
        """Qwen3-4B has no BOS token."""
        assert qwen3_tokenizer.bos_token_id is None

    def test_pad_token_id_is_int(self, qwen3_tokenizer: AtlasTokenizer) -> None:
        """Pad token ID must be a valid integer."""
        assert isinstance(qwen3_tokenizer.pad_token_id, int)

    def test_all_special_token_ids_nonempty(
        self, qwen3_tokenizer: AtlasTokenizer
    ) -> None:
        """There must be at least some special tokens."""
        assert len(qwen3_tokenizer.all_special_token_ids) > 0

    def test_eos_id_in_special_tokens(self, qwen3_tokenizer: AtlasTokenizer) -> None:
        """EOS token ID must appear in all_special_token_ids."""
        assert qwen3_tokenizer.eos_token_id in qwen3_tokenizer.all_special_token_ids


class TestAtlasTokenizerEncode:
    """Single-sequence encoding."""

    def test_encode_returns_list(self, qwen3_tokenizer: AtlasTokenizer) -> None:
        ids = qwen3_tokenizer.encode("hello")
        assert isinstance(ids, list)
        assert all(isinstance(x, int) for x in ids)

    def test_encode_nonempty(self, qwen3_tokenizer: AtlasTokenizer) -> None:
        ids = qwen3_tokenizer.encode("hello world")
        assert len(ids) > 0

    def test_encode_known_text(self, qwen3_tokenizer: AtlasTokenizer) -> None:
        """Encode 'What is artificial intelligence?' → 5 known tokens."""
        ids = qwen3_tokenizer.encode(
            "What is artificial intelligence?",
            add_special_tokens=False,
        )
        assert ids == [3838, 374, 20443, 11229, 30]

    def test_encode_empty_string(self, qwen3_tokenizer: AtlasTokenizer) -> None:
        """Empty string produces empty list (no special tokens requested)."""
        ids = qwen3_tokenizer.encode("", add_special_tokens=False)
        assert isinstance(ids, list)

    def test_token_ids_within_vocab(self, qwen3_tokenizer: AtlasTokenizer) -> None:
        """All token IDs must be valid vocab indices."""
        ids = qwen3_tokenizer.encode("The quick brown fox jumps over the lazy dog")
        assert all(0 <= idx < qwen3_tokenizer.full_vocab_size for idx in ids)


class TestAtlasTokenizerDecode:
    """Single-sequence decoding."""

    def test_decode_roundtrip(self, qwen3_tokenizer: AtlasTokenizer) -> None:
        """encode then decode should recover the original text."""
        text = "What is artificial intelligence?"
        ids = qwen3_tokenizer.encode(text, add_special_tokens=False)
        recovered = qwen3_tokenizer.decode(ids)
        assert recovered == text

    def test_decode_returns_string(self, qwen3_tokenizer: AtlasTokenizer) -> None:
        ids = qwen3_tokenizer.encode("hello")
        assert isinstance(qwen3_tokenizer.decode(ids), str)

    def test_decode_skips_special_tokens(self, qwen3_tokenizer: AtlasTokenizer) -> None:
        ids = qwen3_tokenizer.encode("hello", add_special_tokens=True)
        decoded = qwen3_tokenizer.decode(ids, skip_special_tokens=True)
        assert "<|" not in decoded


class TestAtlasTokenizerEncodeBatch:
    """Batch encoding (encode_batch)."""

    def test_batch_returns_encoded_batch(
        self, qwen3_tokenizer: AtlasTokenizer
    ) -> None:
        enc = qwen3_tokenizer.encode_batch(["hello", "world"])
        assert isinstance(enc, EncodedBatch)

    def test_batch_size(self, qwen3_tokenizer: AtlasTokenizer) -> None:
        enc = qwen3_tokenizer.encode_batch(["a", "b", "c"])
        assert enc.batch_size == 3

    def test_batch_padded_same_length(self, qwen3_tokenizer: AtlasTokenizer) -> None:
        """All rows must have the same length after padding."""
        texts = [
            "Hi",
            "What is artificial intelligence?",
        ]
        enc = qwen3_tokenizer.encode_batch(texts)
        lengths = [len(row) for row in enc.input_ids]
        assert len(set(lengths)) == 1, f"Not all same length: {lengths}"

    def test_attention_mask_ones_for_real_tokens(
        self, qwen3_tokenizer: AtlasTokenizer
    ) -> None:
        """The shorter sequence must have trailing zeros in the attention mask."""
        texts = ["Hi", "What is artificial intelligence?"]
        enc = qwen3_tokenizer.encode_batch(texts)
        # Shorter sequence must have at least one 0 in the mask
        shorter_mask = enc.attention_mask[0]
        assert 0 in shorter_mask

    def test_attention_mask_all_ones_for_longest(
        self, qwen3_tokenizer: AtlasTokenizer
    ) -> None:
        """The longest sequence should have all 1s in its attention mask."""
        texts = ["Hi", "What is artificial intelligence?"]
        enc = qwen3_tokenizer.encode_batch(texts)
        longer_mask = enc.attention_mask[1]
        assert all(m == 1 for m in longer_mask)

    def test_batch_empty_raises(self, qwen3_tokenizer: AtlasTokenizer) -> None:
        with pytest.raises(ValueError, match="at least one"):
            qwen3_tokenizer.encode_batch([])

    def test_max_length_truncation(self, qwen3_tokenizer: AtlasTokenizer) -> None:
        """Sequences must be truncated to max_length."""
        long_text = "word " * 100  # many tokens
        enc = qwen3_tokenizer.encode_batch([long_text], max_length=10, truncation=True)
        assert enc.seq_len <= 10

    def test_decode_batch_roundtrip(self, qwen3_tokenizer: AtlasTokenizer) -> None:
        """decode_batch should recover texts encoded without special tokens."""
        texts = ["hello world", "artificial intelligence"]
        enc = qwen3_tokenizer.encode_batch(texts, padding=False, truncation=False)
        recovered = qwen3_tokenizer.decode_batch(
            enc.input_ids, skip_special_tokens=True
        )
        # decoded strings may have leading/trailing whitespace; strip to compare
        for original, decoded in zip(texts, recovered):
            assert original.strip() in decoded.strip() or decoded.strip() == original


class TestAtlasTokenizerValidateConfig:
    """Vocabulary size validation against ModelConfig."""

    def test_qwen3_config_passes_validation(
        self, qwen3_tokenizer: AtlasTokenizer
    ) -> None:
        """Qwen3-4B tokenizer must pass against qwen3-4b ModelConfig."""
        cfg = ModelConfig.from_preset("qwen3-4b")
        qwen3_tokenizer.validate_against_config(cfg)  # Must not raise

    def test_from_pretrained_with_config_passes(self) -> None:
        """from_pretrained_with_config must succeed for qwen3-4b preset."""
        cfg = ModelConfig.from_preset("qwen3-4b")
        tok = AtlasTokenizer.from_pretrained_with_config(cfg)
        assert tok is not None

    def test_small_vocab_config_raises(
        self, qwen3_tokenizer: AtlasTokenizer
    ) -> None:
        """Tokenizer against a config with tiny vocab_size must fail."""
        tiny_cfg = ModelConfig(vocab_size=1_000, hidden_size=128, num_heads=4, num_kv_heads=4)
        with pytest.raises(TokenizerVocabMismatchError) as exc_info:
            qwen3_tokenizer.validate_against_config(tiny_cfg)
        assert exc_info.value.tokenizer_vocab_size == qwen3_tokenizer.full_vocab_size

    def test_mismatch_error_is_atlas_error(
        self, qwen3_tokenizer: AtlasTokenizer
    ) -> None:
        tiny_cfg = ModelConfig(vocab_size=100, hidden_size=128, num_heads=4, num_kv_heads=4)
        with pytest.raises(AtlasError):
            qwen3_tokenizer.validate_against_config(tiny_cfg)


class TestAtlasTokenizerRepr:
    def test_repr_contains_vocab_size(self, qwen3_tokenizer: AtlasTokenizer) -> None:
        r = repr(qwen3_tokenizer)
        assert "AtlasTokenizer" in r
        assert "vocab_size" in r


# ---------------------------------------------------------------------------
# Full input pipeline: tokenizer → prepare_inputs
# ---------------------------------------------------------------------------

class TestFullInputPipeline:
    """End-to-end: text → EncodedBatch → InputBatch."""

    def test_question_input_ids_shape(
        self, qwen3_tokenizer: AtlasTokenizer
    ) -> None:
        from atlas.model.input_prep import prepare_inputs

        text = "What is artificial intelligence?"
        enc = qwen3_tokenizer.encode_batch([text])
        cfg = ModelConfig.from_preset("qwen3-4b")
        batch = prepare_inputs(enc, cfg)

        # [1, S]
        assert batch.input_ids.shape[0] == 1
        assert batch.input_ids.shape[1] > 0

    def test_question_attention_mask_shape(
        self, qwen3_tokenizer: AtlasTokenizer
    ) -> None:
        from atlas.model.input_prep import prepare_inputs

        enc = qwen3_tokenizer.encode_batch(["What is artificial intelligence?"])
        cfg = ModelConfig.from_preset("qwen3-4b")
        batch = prepare_inputs(enc, cfg)

        assert batch.attention_mask.shape == batch.input_ids.shape

    def test_question_position_ids_shape(
        self, qwen3_tokenizer: AtlasTokenizer
    ) -> None:
        from atlas.model.input_prep import prepare_inputs

        enc = qwen3_tokenizer.encode_batch(["What is artificial intelligence?"])
        cfg = ModelConfig.from_preset("qwen3-4b")
        batch = prepare_inputs(enc, cfg)

        assert batch.position_ids.shape == batch.input_ids.shape

    def test_question_all_dtypes_long(
        self, qwen3_tokenizer: AtlasTokenizer
    ) -> None:
        from atlas.model.input_prep import prepare_inputs

        enc = qwen3_tokenizer.encode_batch(["What is artificial intelligence?"])
        cfg = ModelConfig.from_preset("qwen3-4b")
        batch = prepare_inputs(enc, cfg)

        assert batch.input_ids.dtype == torch.long
        assert batch.attention_mask.dtype == torch.long
        assert batch.position_ids.dtype == torch.long

    def test_question_position_ids_are_sequential(
        self, qwen3_tokenizer: AtlasTokenizer
    ) -> None:
        """For a single-item non-padded batch: positions = [0, 1, 2, ...]."""
        from atlas.model.input_prep import prepare_inputs

        enc = qwen3_tokenizer.encode_batch(["What is artificial intelligence?"])
        cfg = ModelConfig.from_preset("qwen3-4b")
        batch = prepare_inputs(enc, cfg)

        S = batch.seq_len
        expected = torch.arange(S, dtype=torch.long).unsqueeze(0)
        assert torch.equal(batch.position_ids, expected)

    def test_batch_pipeline_two_texts(
        self, qwen3_tokenizer: AtlasTokenizer
    ) -> None:
        from atlas.model.input_prep import prepare_inputs

        texts = [
            "What is artificial intelligence?",
            "Hello",
        ]
        enc = qwen3_tokenizer.encode_batch(texts)
        cfg = ModelConfig.from_preset("qwen3-4b")
        batch = prepare_inputs(enc, cfg)

        # B=2, S=padded length
        assert batch.batch_size == 2
        assert batch.input_ids.shape[1] == enc.seq_len

    def test_prepare_inputs_from_texts_convenience(
        self, qwen3_tokenizer: AtlasTokenizer
    ) -> None:
        from atlas.model.input_prep import prepare_inputs_from_texts

        cfg = ModelConfig.from_preset("qwen3-4b")
        batch = prepare_inputs_from_texts(
            ["What is artificial intelligence?"],
            tokenizer=qwen3_tokenizer,
            config=cfg,
        )
        assert batch.batch_size == 1
        assert batch.seq_len > 0
        assert batch.input_ids.dtype == torch.long


# ---------------------------------------------------------------------------
# 2. NETWORK TESTS (skipped by default)
# ---------------------------------------------------------------------------

@pytest.mark.network
class TestAtlasTokenizerNetworkLoad:
    """Tests that require downloading the tokenizer from HuggingFace Hub."""

    def test_from_pretrained_loads(self) -> None:
        """Download and load the Qwen3-4B tokenizer."""
        tok = AtlasTokenizer.from_pretrained("Qwen/Qwen3-4B")
        assert tok is not None
        assert tok.vocab_size > 0

    def test_from_pretrained_default_name(self) -> None:
        """Default model name is Qwen/Qwen3-4B."""
        assert AtlasTokenizer.DEFAULT_MODEL_NAME == "Qwen/Qwen3-4B"

    def test_from_pretrained_with_config_network(self) -> None:
        """from_pretrained_with_config works end-to-end."""
        cfg = ModelConfig.from_preset("qwen3-4b")
        tok = AtlasTokenizer.from_pretrained_with_config(cfg)
        assert tok.full_vocab_size <= cfg.vocab_size
