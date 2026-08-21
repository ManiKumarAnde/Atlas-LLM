"""
atlas.model.tokenizer — Atlas tokenizer wrapper for Qwen3-4B.

This module wraps the HuggingFace Qwen3 tokenizer into a clean Atlas
interface. It does NOT reimplement BPE or any tokenization algorithm —
it delegates entirely to the official HF tokenizer.

Design
------
``AtlasTokenizer`` is a thin, opinionated wrapper that:

  1. Loads the HF tokenizer from a model name or local path.
  2. Validates the tokenizer's vocabulary size against a ``ModelConfig``.
  3. Exposes Atlas-idiomatic encode/decode methods that return plain types.
  4. Handles padding and attention masks for batch inputs.

The tokenizer is deliberately separate from the transformer model.
It is pure Python with no PyTorch tensors — tensor construction lives in
``atlas.model.input_prep``.

Vocabulary size note
--------------------
The Qwen3-4B model config declares ``vocab_size = 151_936``.
The HF tokenizer's ``tok.vocab_size`` property returns the *base BPE*
vocabulary size (151,643 for Qwen3-4B), which does NOT include dynamically
added special tokens.

``AtlasTokenizer.full_vocab_size`` returns ``len(self._hf_tokenizer)``,
which includes all added special tokens. Validation compares this against
``ModelConfig.vocab_size`` (151,936). If the model config is set to a larger
value to accommodate future special tokens, this comparison uses a ≤ check:
the tokenizer's full vocab must not exceed the model's embedding table size.

Special tokens (Qwen3-4B)
--------------------------
  <|im_start|>   — turn delimiter (start)
  <|im_end|>     — turn delimiter (end) / EOS
  <|endoftext|>  — document boundary
  <|think|>      — thinking mode start
  </think>       — thinking mode end

Chat template
-------------
``AtlasTokenizer.apply_chat_template()`` uses the Qwen3 HF chat template
to format a conversation for instruction-tuned variants.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from atlas.config.model_config import ModelConfig

from atlas.core.exceptions import AtlasError, ConfigValidationError


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------

class TokenizerVocabMismatchError(AtlasError):
    """Raised when the tokenizer vocabulary size exceeds ModelConfig.vocab_size.

    Parameters
    ----------
    tokenizer_vocab_size:
        Number of tokens in the loaded tokenizer (including special tokens).
    config_vocab_size:
        ``ModelConfig.vocab_size`` — the embedding table dimension.
    """

    def __init__(self, tokenizer_vocab_size: int, config_vocab_size: int) -> None:
        self.tokenizer_vocab_size = tokenizer_vocab_size
        self.config_vocab_size = config_vocab_size
        super().__init__(
            f"Tokenizer full vocabulary size ({tokenizer_vocab_size}) exceeds "
            f"ModelConfig.vocab_size ({config_vocab_size}). "
            f"The embedding table cannot accommodate all token IDs. "
            f"Update ModelConfig.vocab_size or use a matching tokenizer."
        )


# ---------------------------------------------------------------------------
# Encoded result type
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EncodedBatch:
    """Result of tokenizing one or more text inputs.

    All sequences are padded to the same length (``max_length``).
    Token IDs and attention masks are stored as plain Python lists so this
    type has no PyTorch dependency. Conversion to tensors is done by
    ``atlas.model.input_prep.prepare_inputs``.

    Attributes
    ----------
    input_ids:
        ``[batch, seq]`` list of token ID lists. Padding uses ``pad_token_id``.
    attention_mask:
        ``[batch, seq]`` list of mask lists. 1 = real token, 0 = padding.
    texts:
        The original input texts (for debugging / round-trip verification).
    pad_token_id:
        The token ID used for padding positions.
    """

    input_ids: list[list[int]]
    attention_mask: list[list[int]]
    texts: list[str]
    pad_token_id: int

    @property
    def batch_size(self) -> int:
        """Number of sequences in this batch."""
        return len(self.input_ids)

    @property
    def seq_len(self) -> int:
        """Padded sequence length (same for all items in the batch)."""
        return len(self.input_ids[0]) if self.input_ids else 0


# ---------------------------------------------------------------------------
# AtlasTokenizer
# ---------------------------------------------------------------------------

class AtlasTokenizer:
    """Atlas wrapper around the HuggingFace Qwen3-4B tokenizer.

    Do not instantiate directly. Use the ``from_pretrained`` or
    ``from_pretrained_with_config`` class methods.

    Parameters
    ----------
    hf_tokenizer:
        A loaded HuggingFace ``PreTrainedTokenizerBase`` instance.
        The tokenizer must already be fully initialised (special tokens
        set, chat template loaded, etc.).

    Attributes
    ----------
    DEFAULT_MODEL_NAME:
        Default HuggingFace model ID for the Qwen3-4B tokenizer.
    """

    DEFAULT_MODEL_NAME: str = "Qwen/Qwen3-4B"

    def __init__(self, hf_tokenizer: object) -> None:
        self._hf = hf_tokenizer  # type: ignore[assignment]
        # Ensure pad token is set (Qwen3 sets pad = eos by default)
        if self._hf.pad_token_id is None:
            self._hf.pad_token_id = self._hf.eos_token_id

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str = DEFAULT_MODEL_NAME,
    ) -> "AtlasTokenizer":
        """Load the Qwen3-4B tokenizer from HuggingFace Hub or a local path.

        Parameters
        ----------
        model_name_or_path:
            HuggingFace model ID (e.g. ``"Qwen/Qwen3-4B"``) or absolute
            path to a local directory containing tokenizer files.

        Returns
        -------
        AtlasTokenizer:
            A fully initialised Atlas tokenizer.

        Raises
        ------
        OSError / EnvironmentError:
            If the tokenizer cannot be downloaded or found locally.
        """
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "The 'transformers' package is required for AtlasTokenizer. "
                "Install it with: pip install transformers"
            ) from exc

        hf_tok = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=False,
        )
        return cls(hf_tok)

    @classmethod
    def from_pretrained_with_config(
        cls,
        config: "ModelConfig",
        model_name_or_path: str = DEFAULT_MODEL_NAME,
    ) -> "AtlasTokenizer":
        """Load the tokenizer and validate it against a ``ModelConfig``.

        Parameters
        ----------
        config:
            An ``atlas.config.ModelConfig`` instance. The tokenizer's full
            vocabulary size must not exceed ``config.vocab_size``.
        model_name_or_path:
            HuggingFace model ID or local path.

        Returns
        -------
        AtlasTokenizer

        Raises
        ------
        TokenizerVocabMismatchError:
            If the tokenizer's vocabulary is larger than the model config's
            embedding table (``config.vocab_size``).
        """
        tok = cls.from_pretrained(model_name_or_path)
        tok.validate_against_config(config)
        return tok

    # ------------------------------------------------------------------
    # Vocabulary info
    # ------------------------------------------------------------------

    @property
    def vocab_size(self) -> int:
        """Base BPE vocabulary size (excludes added special tokens)."""
        return self._hf.vocab_size  # type: ignore[return-value]

    @property
    def full_vocab_size(self) -> int:
        """Full vocabulary size including all added special tokens.

        This is the value to compare against ``ModelConfig.vocab_size``.
        """
        return len(self._hf)  # type: ignore[arg-type]

    def validate_against_config(self, config: "ModelConfig") -> None:
        """Assert that this tokenizer is compatible with *config*.

        Raises ``TokenizerVocabMismatchError`` if the tokenizer's full
        vocabulary exceeds ``config.vocab_size``.

        Parameters
        ----------
        config:
            The ``ModelConfig`` to validate against.
        """
        if self.full_vocab_size > config.vocab_size:
            raise TokenizerVocabMismatchError(
                tokenizer_vocab_size=self.full_vocab_size,
                config_vocab_size=config.vocab_size,
            )

    # ------------------------------------------------------------------
    # Special token IDs
    # ------------------------------------------------------------------

    @property
    def eos_token_id(self) -> int | None:
        """End-of-sequence token ID (``<|im_end|>`` for Qwen3)."""
        return self._hf.eos_token_id  # type: ignore[return-value]

    @property
    def bos_token_id(self) -> int | None:
        """Beginning-of-sequence token ID (``None`` for Qwen3 — no BOS)."""
        return self._hf.bos_token_id  # type: ignore[return-value]

    @property
    def pad_token_id(self) -> int:
        """Padding token ID used for batch alignment."""
        return self._hf.pad_token_id  # type: ignore[return-value]

    @property
    def eos_token(self) -> str | None:
        """EOS token string (e.g. ``'<|im_end|>'``)."""
        return self._hf.eos_token  # type: ignore[return-value]

    @property
    def all_special_token_ids(self) -> list[int]:
        """All special token IDs (EOS, PAD, IM_START, etc.)."""
        return self._hf.all_special_ids  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Encode
    # ------------------------------------------------------------------

    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
    ) -> list[int]:
        """Encode a single string to a list of token IDs.

        Parameters
        ----------
        text:
            Input string.
        add_special_tokens:
            Whether to prepend/append special tokens per the tokenizer's
            default behaviour.

        Returns
        -------
        list[int]:
            Token IDs. No padding — use ``encode_batch`` for padded batches.
        """
        return self._hf.encode(  # type: ignore[return-value]
            text,
            add_special_tokens=add_special_tokens,
        )

    def encode_batch(
        self,
        texts: list[str],
        *,
        max_length: int | None = None,
        padding: bool = True,
        truncation: bool = True,
        add_special_tokens: bool = True,
    ) -> "EncodedBatch":
        """Encode a list of strings into a padded batch.

        Parameters
        ----------
        texts:
            List of input strings. Must be non-empty.
        max_length:
            Maximum token length. Sequences longer than this are truncated.
            If ``None``, uses the longest sequence in the batch (no truncation).
        padding:
            Whether to pad all sequences to the same length.
        truncation:
            Whether to truncate sequences to ``max_length``.
        add_special_tokens:
            Whether to add model-specific special tokens.

        Returns
        -------
        EncodedBatch:
            Padded token IDs and attention masks.

        Raises
        ------
        ValueError:
            If ``texts`` is empty.
        """
        if not texts:
            raise ValueError("encode_batch requires at least one input text.")

        kwargs: dict = dict(
            padding=padding,
            truncation=truncation,
            add_special_tokens=add_special_tokens,
            return_attention_mask=True,
        )
        if max_length is not None:
            kwargs["max_length"] = max_length
        elif padding:
            # Pad to longest in batch
            kwargs["padding"] = "longest"

        encoded = self._hf(texts, **kwargs)  # type: ignore[call-overload]

        return EncodedBatch(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            texts=list(texts),
            pad_token_id=self.pad_token_id,
        )

    # ------------------------------------------------------------------
    # Decode
    # ------------------------------------------------------------------

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode a list of token IDs back to a string.

        Parameters
        ----------
        token_ids:
            Token IDs to decode. May contain padding — will be decoded as-is
            unless ``skip_special_tokens=True`` (default).
        skip_special_tokens:
            If ``True``, special tokens (PAD, EOS, etc.) are stripped from
            the output string.

        Returns
        -------
        str:
            Decoded text.
        """
        return self._hf.decode(  # type: ignore[return-value]
            token_ids,
            skip_special_tokens=skip_special_tokens,
        )

    def decode_batch(
        self,
        batch_token_ids: list[list[int]],
        *,
        skip_special_tokens: bool = True,
    ) -> list[str]:
        """Decode a batch of token ID sequences.

        Parameters
        ----------
        batch_token_ids:
            List of token ID lists.
        skip_special_tokens:
            If ``True``, strips special tokens from all outputs.

        Returns
        -------
        list[str]:
            Decoded strings, one per input sequence.
        """
        return self._hf.batch_decode(  # type: ignore[return-value]
            batch_token_ids,
            skip_special_tokens=skip_special_tokens,
        )

    # ------------------------------------------------------------------
    # Chat template (for instruct variants)
    # ------------------------------------------------------------------

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        """Apply the Qwen3 chat template to a conversation.

        Formats a list of messages into the Qwen3 prompt format used by
        instruction-tuned models (Qwen3-4B-Instruct or Qwen3-4B-Instruct-2507).

        Parameters
        ----------
        messages:
            List of ``{"role": str, "content": str}`` dicts.
            Roles: ``"system"``, ``"user"``, ``"assistant"``.
        add_generation_prompt:
            If ``True``, appends the prompt token that cues the model to
            start generating.
        enable_thinking:
            If ``True``, sets ``enable_thinking=True`` in the template,
            which activates Qwen3's chain-of-thought ``<think>`` blocks.

        Returns
        -------
        str:
            Formatted prompt string ready for encoding.

        Raises
        ------
        ValueError:
            If the loaded tokenizer does not have a chat template.
        """
        if self._hf.chat_template is None:
            raise ValueError(
                "This tokenizer does not have a chat template. "
                "Load an instruct-tuned variant to use apply_chat_template()."
            )
        return self._hf.apply_chat_template(  # type: ignore[return-value]
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"AtlasTokenizer("
            f"vocab_size={self.vocab_size}, "
            f"full_vocab_size={self.full_vocab_size}, "
            f"eos_token={self.eos_token!r}"
            f")"
        )
