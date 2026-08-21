"""
scripts/diagnose_prompt_tokens.py — Diagnostic trace of prompt token counts and multi-turn accumulation.
"""

from __future__ import annotations

import time
import torch

from atlas.config.model_config import ModelConfig
from atlas.model.generation import generate
from atlas.model.tokenizer import AtlasTokenizer
from atlas.model.transformer import AtlasTransformer


def main() -> None:
    print("================================================================================")
    print("PROMPT TOKENIZATION & CONVERSATION HISTORY DIAGNOSTIC TRACE")
    print("================================================================================")

    qwen_cfg = ModelConfig.from_preset("qwen3-4b")
    tok = AtlasTokenizer.from_pretrained_with_config(qwen_cfg)
    cfg = ModelConfig.from_preset("debug")
    model = AtlasTransformer.from_config(cfg)
    model.eval()

    # -----------------------------------------------------------------------
    # Part 1: Fresh-Conversation Tests (Single Turn)
    # -----------------------------------------------------------------------
    test_prompts = [
        "which company made you",
        "What is AI?",
        "Write Python code to reverse a number",
    ]

    print("\n1. FRESH CONVERSATION TESTS (No Prior History):")
    print("--------------------------------------------------------------------------------")
    for p in test_prompts:
        raw_encoded = tok.encode(p)
        raw_toks = raw_encoded if isinstance(raw_encoded, list) else raw_encoded.token_ids

        # ChatML format
        chat_msg = [{"role": "user", "content": p}]
        formatted = tok.apply_chat_template(chat_msg, add_generation_prompt=True)
        fmt_encoded = tok.encode(formatted)
        fmt_toks = fmt_encoded if isinstance(fmt_encoded, list) else fmt_encoded.token_ids

        input_ids = torch.tensor([fmt_toks], dtype=torch.long) % cfg.vocab_size

        t0 = time.perf_counter()
        with torch.no_grad():
            out = generate(model, input_ids, max_new_tokens=20, temperature=0.0, use_cache=True)
        elapsed = time.perf_counter() - t0

        gen_toks = out.shape[1] - input_ids.shape[1]
        speed = gen_toks / elapsed if elapsed > 0 else 0

        print(f"Query: {p!r}")
        print(f"  Raw User Tokens:            {len(raw_toks)} tokens")
        print(f"  ChatML Overhead Tokens:     {len(fmt_toks) - len(raw_toks)} tokens")
        print(f"  Final Formatted Prompt:     {len(fmt_toks)} tokens")
        print(f"  Generated Tokens:           {gen_toks}")
        print(f"  Generation Time:            {elapsed:.4f} s ({speed:.2f} tok/s)")

    # -----------------------------------------------------------------------
    # Part 2: Multi-Turn Conversation History Test
    # -----------------------------------------------------------------------
    print("\n2. MULTI-TURN CONVERSATION HISTORY ACCUMULATION TEST:")
    print("--------------------------------------------------------------------------------")
    history = []

    # Turn 1
    turn1_user = "What is AI?"
    history.append({"role": "user", "content": turn1_user})
    fmt1 = tok.apply_chat_template(history, add_generation_prompt=True)
    enc1 = tok.encode(fmt1)
    toks1 = enc1 if isinstance(enc1, list) else enc1.token_ids
    print(f"Turn 1 Input: User: {turn1_user!r}")
    print(f"  Prompt tokens sent to model (Turn 1): {len(toks1)} tokens")

    # Simulate assistant response generated in Turn 1
    turn1_assistant = (
        "Artificial intelligence (AI) is the intelligence of machines or software, "
        "as opposed to the intelligence of living beings, primarily of humans. "
        "It is a field of study in computer science that develops and studies intelligent machines."
    )
    history.append({"role": "assistant", "content": turn1_assistant})
    print(f"Turn 1 Output: Assistant generated {len(tok.encode(turn1_assistant))} tokens of text.")

    # Turn 2: User asks follow up
    turn2_user = "Who created you?"
    history.append({"role": "user", "content": turn2_user})
    fmt2 = tok.apply_chat_template(history, add_generation_prompt=True)
    enc2 = tok.encode(fmt2)
    toks2 = enc2 if isinstance(enc2, list) else enc2.token_ids

    raw_t2 = tok.encode(turn2_user)
    print(f"\nTurn 2 Input: User: {turn2_user!r}")
    print(f"  Raw User Tokens in Turn 2 alone:      {len(raw_t2)} tokens")
    print(f"  Cumulative Prompt Tokens sent to model: {len(toks2)} tokens")
    print(f"  Breakdown: Turn 1 History (~{len(toks1) + len(tok.encode(turn1_assistant))} tokens) + Turn 2 Query ({len(raw_t2)} tokens) + ChatML tags")

    print("\n================================================================================")
    print("DIAGNOSTIC COMPLETED")
    print("================================================================================")


if __name__ == "__main__":
    main()
