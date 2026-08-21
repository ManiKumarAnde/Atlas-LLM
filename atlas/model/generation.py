"""
atlas.model.generation — Autoregressive Generation Engine for Atlas.

This module implements the autoregressive generation pipeline for Atlas, supporting:
  - KV-cached incremental decoding (O(1) computation per generated token)
  - Full-sequence recomputation fallback (use_cache=False)
  - Greedy decoding (temperature=0)
  - Temperature scaling (temperature > 0)
  - Top-k truncation (top_k >= 1)
  - Top-p (Nucleus) sampling (0.0 < top_p <= 1.0)
  - Early stopping on EOS token(s)
  - Chat template generation via official tokenizer chat templates

Sampling Order
--------------
    1. Raw Logits [B, V] (torch.float32)
    2. Greedy bypass (if temperature == 0) -> argmax
    3. Temperature scaling: scaled_logits = logits / temperature
    4. Top-K filtering: keep only the k highest logits; set rest to -inf
    5. Top-P (Nucleus) filtering: keep minimum set of tokens whose cumulative
       probability >= top_p; set rest to -inf
    6. Softmax probability distribution
    7. Multinomial sampling: torch.multinomial(probs, num_samples=1)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from atlas.core.exceptions import AtlasError
from atlas.model.kv_cache import KVCache

if TYPE_CHECKING:
    from atlas.model.tokenizer import AtlasTokenizer
    from atlas.model.transformer import AtlasTransformer


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class GenerationError(AtlasError):
    """Base exception for generation errors."""


# ---------------------------------------------------------------------------
# Sampling Primitives
# ---------------------------------------------------------------------------

def filter_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Filter logits to retain only the top-k highest scoring tokens.

    Parameters
    ----------
    logits:
        Logits tensor of shape ``[B, V]``.
    top_k:
        Number of highest probability vocabulary tokens to keep (>= 1).

    Returns
    -------
    torch.Tensor:
        Filtered logits with non-top-k entries set to ``-inf``.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}.")

    V = logits.shape[-1]
    k = min(top_k, V)

    # Find the threshold value for top-k
    top_values, _ = torch.topk(logits, k, dim=-1)
    kth_value = top_values[:, -1].unsqueeze(-1)  # [B, 1]

    # Mask out logits below the kth value
    filtered = torch.where(
        logits < kth_value,
        torch.tensor(float("-inf"), dtype=logits.dtype, device=logits.device),
        logits,
    )
    return filtered


def filter_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Filter logits using Nucleus (Top-P) sampling.

    Keeps the smallest set of tokens whose cumulative probability exceeds ``top_p``.

    Parameters
    ----------
    logits:
        Logits tensor of shape ``[B, V]``.
    top_p:
        Cumulative probability threshold in ``(0.0, 1.0]``.

    Returns
    -------
    torch.Tensor:
        Filtered logits with tokens outside the nucleus set to ``-inf``.
    """
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p}.")

    if top_p >= 1.0:
        return logits

    # Sort logits in descending order
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    sorted_probs = F.softmax(sorted_logits, dim=-1)

    # Compute cumulative probabilities
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    # Shift cumulative probabilities to the right so the first token is never removed
    # sorted_indices_to_remove: True for tokens above top_p threshold
    sorted_indices_to_remove = cumulative_probs > top_p
    # Always keep at least the top token: shift right by 1
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = False

    # Scatter back to original index ordering
    indices_to_remove = sorted_indices_to_remove.scatter(
        dim=-1,
        index=sorted_indices,
        src=sorted_indices_to_remove,
    )

    filtered = logits.masked_fill(
        indices_to_remove,
        float("-inf"),
    )
    return filtered


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Select the next token ID from raw logits using greedy or stochastic sampling.

    Parameters
    ----------
    logits:
        Unnormalized vocabulary scores. Shape ``[B, V]``.
    temperature:
        Sampling temperature. 0.0 indicates deterministic greedy decoding (argmax).
        Values > 0.0 scale the logits before softmax.
    top_k:
        Optional top-k truncation threshold (>= 1).
    top_p:
        Optional top-p nucleus threshold in (0.0, 1.0].

    Returns
    -------
    torch.Tensor:
        Selected token IDs of shape ``[B, 1]`` and dtype ``torch.long``.
    """
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}.")

    # 1. Greedy decoding mode (bypasses sampling)
    if temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    # 2. Temperature scaling
    scaled_logits = logits / temperature

    # 3. Top-K filtering
    if top_k is not None:
        scaled_logits = filter_top_k(scaled_logits, top_k)

    # 4. Top-P (Nucleus) filtering
    if top_p is not None:
        scaled_logits = filter_top_p(scaled_logits, top_p)

    # 5. Softmax to probability distribution
    probs = F.softmax(scaled_logits, dim=-1)

    # 6. Multinomial sampling
    return torch.multinomial(probs, num_samples=1)


# ---------------------------------------------------------------------------
# Autoregressive Generation Loop
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate(
    model: "AtlasTransformer",
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    max_new_tokens: int = 32,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    eos_token_id: int | list[int] | None = None,
    pad_token_id: int | None = None,
    use_cache: bool = True,
) -> torch.Tensor:
    """Generate tokens autoregressively from a prompt.

    Parameters
    ----------
    model:
        ``AtlasTransformer`` model.
    input_ids:
        Prompt token IDs. Shape ``[B, S_prompt]``, dtype ``torch.long``.
    attention_mask:
        Optional padding mask ``[B, S_prompt]``.
    max_new_tokens:
        Maximum number of new tokens to generate (excluding prompt).
    temperature:
        Sampling temperature (0.0 = greedy decoding).
    top_k:
        Optional top-k filtering.
    top_p:
        Optional nucleus sampling threshold.
    eos_token_id:
        Token ID or list of token IDs that signal the end of generation.
    pad_token_id:
        Padding token ID.
    use_cache:
        If True, maintains an incremental ``KVCache`` across decode steps (O(1) per token).
        If False, re-evaluates the full token sequence at every step.

    Returns
    -------
    torch.Tensor:
        Complete sequence of token IDs (prompt + generated tokens).
        Shape ``[B, S_prompt + num_generated]``.
    """
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}.")

    if max_new_tokens == 0:
        return input_ids

    # Normalize eos_token_id to a set
    if eos_token_id is None:
        eos_set: set[int] = set()
    elif isinstance(eos_token_id, int):
        eos_set = {eos_token_id}
    else:
        eos_set = set(eos_token_id)

    B, S_prompt = input_ids.shape
    device = input_ids.device

    # Initialize KV cache if enabled
    cache = KVCache.from_config(model.config) if use_cache else None

    # Track sequence of generated token tensors
    generated_tokens: list[torch.Tensor] = [input_ids]

    # Track per-batch completion status
    is_finished = torch.zeros(B, dtype=torch.bool, device=device)

    # ------------------------------------------------------------------
    # Step 1: Prefill stage (process prompt)
    # ------------------------------------------------------------------
    pos_ids = torch.arange(S_prompt, dtype=torch.long, device=device).unsqueeze(0).expand(B, -1)
    logits = model(
        input_ids,
        attention_mask=attention_mask,
        position_ids=pos_ids,
        kv_cache=cache,
    )  # [B, S_prompt, V]

    # Get logits for the last prompt token
    last_logits = logits[:, -1, :]  # [B, V]
    next_token = sample_next_token(
        last_logits,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )  # [B, 1]

    # Check EOS on first generated token
    for b in range(B):
        if next_token[b, 0].item() in eos_set:
            is_finished[b] = True

    generated_tokens.append(next_token)

    if is_finished.all():
        return torch.cat(generated_tokens, dim=1)

    # ------------------------------------------------------------------
    # Step 2: Autoregressive decode loop
    # ------------------------------------------------------------------
    for step in range(1, max_new_tokens):
        current_seq_len = S_prompt + step

        if use_cache:
            # Incremental pass: pass ONLY the latest token [B, 1]
            token_to_feed = next_token
            pos_to_feed = torch.full((B, 1), current_seq_len - 1, dtype=torch.long, device=device)
            # Attention mask for new token (attend to all history)
            mask_to_feed = None
            if attention_mask is not None:
                mask_to_feed = torch.ones((B, 1), dtype=attention_mask.dtype, device=device)

            logits = model(
                token_to_feed,
                attention_mask=mask_to_feed,
                position_ids=pos_to_feed,
                kv_cache=cache,
            )  # [B, 1, V]
            last_logits = logits[:, -1, :]
        else:
            # Full sequence recomputation fallback
            current_all_tokens = torch.cat(generated_tokens, dim=1)
            pos_to_feed = torch.arange(current_seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(B, -1)
            logits = model(
                current_all_tokens,
                position_ids=pos_to_feed,
            )
            last_logits = logits[:, -1, :]

        # Sample next token
        next_token = sample_next_token(
            last_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

        # Update finished mask
        for b in range(B):
            if not is_finished[b]:
                if next_token[b, 0].item() in eos_set:
                    is_finished[b] = True

        generated_tokens.append(next_token)

        if is_finished.all():
            break

    return torch.cat(generated_tokens, dim=1)


# ---------------------------------------------------------------------------
# Chat Generation Helper
# ---------------------------------------------------------------------------

def generate_chat(
    model: "AtlasTransformer",
    messages: list[dict[str, str]],
    tokenizer: "AtlasTokenizer",
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    use_cache: bool = True,
) -> str:
    """Generate a conversational response from message history using official chat template.

    Parameters
    ----------
    model:
        ``AtlasTransformer`` model.
    messages:
        List of message dicts (e.g. ``[{"role": "user", "content": "Hello"}]``).
    tokenizer:
        ``AtlasTokenizer`` instance.
    max_new_tokens:
        Maximum new tokens to generate.
    temperature:
        Sampling temperature (0.0 = greedy).
    top_k:
        Optional top-k filtering.
    top_p:
        Optional top-p filtering.
    use_cache:
        Whether to use KV cache.

    Returns
    -------
    str:
        Decoded text response.
    """
    formatted_prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    encoded = tokenizer.encode(formatted_prompt)
    input_ids = torch.tensor([encoded.token_ids], dtype=torch.long)

    output_ids = generate(
        model=model,
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=use_cache,
    )

    # Slice out newly generated tokens
    new_token_ids = output_ids[0, input_ids.shape[1]:].tolist()
    return tokenizer.decode(new_token_ids, skip_special_tokens=True)
