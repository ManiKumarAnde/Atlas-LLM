"""
Autoregressive generation utilities for ATLAS-PF models.

Provides deterministic, reproducible text generation with precise latency and throughput measurement.
"""

import time
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F

try:
    from evaluation.tokenizer import SimpleTokenizer
    from model.transformer import TransformerLM
except ImportError:
    from atlas_pf.evaluation.tokenizer import SimpleTokenizer
    from atlas_pf.model.transformer import TransformerLM


def generate_response(
    model: TransformerLM,
    tokenizer: SimpleTokenizer,
    prompt: str,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    seed: int = 42,
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """
    Generate an autoregressive text response for a given prompt.

    Args:
        model: TransformerLM model
        tokenizer: Tokenizer instance
        prompt: Input text prompt
        max_new_tokens: Maximum number of new tokens to generate
        temperature: Sampling temperature (0.0 = greedy deterministic)
        top_k: Optional Top-K sampling cutoff
        top_p: Optional Top-P (nucleus) sampling cutoff
        seed: Random seed for generation reproducibility
        device: Execution device (cpu or cuda)

    Returns:
        Dictionary with prompt, generated_response, full_text, latency_ms, token_count, tok_per_sec, config
    """
    device = torch.device(device)
    model.eval()
    model.to(device)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    prompt_tokens = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    input_ids = torch.tensor([prompt_tokens], dtype=torch.long, device=device)

    generated_tokens: List[int] = []

    t0 = time.perf_counter()

    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Check context length limit
            if input_ids.shape[1] >= model.config.max_sequence_length:
                break

            outputs = model(input_ids)
            logits = outputs.logits[:, -1, :]  # (1, vocab_size)

            if temperature == 0.0 or temperature < 1e-6:
                # Greedy decoding (argmax)
                next_token = torch.argmax(logits, dim=-1, keepdim=True)  # (1, 1)
            else:
                # Scaled temperature sampling
                scaled_logits = logits / temperature

                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(scaled_logits, min(top_k, scaled_logits.size(-1)))
                    scaled_logits[scaled_logits < v[:, [-1]]] = -float("Inf")

                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(
                        dim=1, index=sorted_indices, src=sorted_indices_to_remove
                    )
                    scaled_logits[indices_to_remove] = -float("Inf")

                probs = F.softmax(scaled_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            token_id = next_token.item()
            if token_id == tokenizer.eos_id:
                break

            generated_tokens.append(token_id)
            input_ids = torch.cat([input_ids, next_token], dim=1)

    t1 = time.perf_counter()
    latency_sec = max(t1 - t0, 1e-6)
    latency_ms = latency_sec * 1000.0
    generated_count = len(generated_tokens)
    tok_per_sec = generated_count / latency_sec if generated_count > 0 else 0.0

    generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    full_text = prompt + generated_text

    return {
        "prompt": prompt,
        "generated_response": generated_text,
        "full_text": full_text,
        "prompt_token_count": len(prompt_tokens),
        "generated_token_count": generated_count,
        "total_token_count": len(prompt_tokens) + generated_count,
        "latency_ms": latency_ms,
        "tokens_per_sec": tok_per_sec,
        "generation_config": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "seed": seed,
            "device": str(device),
        },
    }
