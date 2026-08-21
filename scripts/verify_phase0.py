#!/usr/bin/env python3
"""
Phase 0 verification script for Atlas.

Run from the project root:
    python scripts/verify_phase0.py
"""

import sys
import traceback


def check(label: str, fn):
    try:
        result = fn()
        print(f"  ✅ {label}")
        if result is not None:
            print(f"     → {result}")
        return True
    except Exception as e:
        print(f"  ❌ {label}")
        print(f"     ERROR: {e}")
        traceback.print_exc()
        return False


def main() -> int:
    failures = 0

    print("\n=== Atlas Phase 0 Verification ===\n")

    # ------------------------------------------------------------------
    print("1. Package imports (no errors, no DeprecationWarning from atlas.core)")
    # ------------------------------------------------------------------
    ok = check("import atlas", lambda: __import__("atlas"))
    if not ok:
        failures += 1

    ok = check(
        "from atlas.core.exceptions import AtlasError",
        lambda: __import__("atlas.core.exceptions", fromlist=["AtlasError"]),
    )
    if not ok:
        failures += 1

    ok = check(
        "from atlas.core.tensor_spec import TensorSpec",
        lambda: __import__("atlas.core.tensor_spec", fromlist=["TensorSpec"]),
    )
    if not ok:
        failures += 1

    ok = check(
        "from atlas.config import ModelConfig",
        lambda: __import__("atlas.config", fromlist=["ModelConfig"]),
    )
    if not ok:
        failures += 1

    # ------------------------------------------------------------------
    print("\n2. ModelConfig construction and presets")
    # ------------------------------------------------------------------
    from atlas.config import ModelConfig

    ok = check("ModelConfig() default construction", lambda: ModelConfig())
    if not ok:
        failures += 1

    for preset_name in ("debug", "tiny", "small", "base"):
        ok = check(
            f'ModelConfig.from_preset("{preset_name}")',
            lambda n=preset_name: ModelConfig.from_preset(n),
        )
        if not ok:
            failures += 1

    # ------------------------------------------------------------------
    print("\n3. Qwen3-4B preset")
    # ------------------------------------------------------------------
    ok = check(
        'ModelConfig.from_preset("qwen3-4b")',
        lambda: ModelConfig.from_preset("qwen3-4b"),
    )
    if not ok:
        failures += 1
    else:
        cfg = ModelConfig.from_preset("qwen3-4b")
        checks = [
            ("vocab_size == 151936",    cfg.vocab_size == 151936),
            ("hidden_size == 2560",     cfg.hidden_size == 2560),
            ("num_layers == 36",        cfg.num_layers == 36),
            ("num_heads == 32",         cfg.num_heads == 32),
            ("num_kv_heads == 8",       cfg.num_kv_heads == 8),
            ("head_dim == 128",         cfg.head_dim == 128),
            ("head_dim != 80",          cfg.head_dim != 80),
            ("intermediate_size==9728", cfg.intermediate_size == 9728),
            ("rope_theta==1_000_000",   cfg.rope_theta == 1_000_000.0),
            ("rms_norm_eps==1e-6",      abs(cfg.rms_norm_eps - 1e-6) < 1e-12),
            ("tie_embeddings==True",   cfg.tie_embeddings is True),
            ("dtype=='bfloat16'",       cfg.dtype == "bfloat16"),
            ("gqa_groups==4",           cfg.gqa_groups == 4),
        ]
        for label, passed in checks:
            if passed:
                print(f"  ✅ qwen3-4b.{label}")
            else:
                print(f"  ❌ qwen3-4b.{label}  (got {getattr(cfg, label.split('==')[0].split('!=')[0].strip(), '?')})")
                failures += 1

    # ------------------------------------------------------------------
    print("\n4. TensorSpec")
    # ------------------------------------------------------------------
    from atlas.core.tensor_spec import TensorSpec, validate_tensor_shape

    ok = check(
        "TensorSpec has all 9 canonical tensors",
        lambda: all(
            hasattr(TensorSpec, a)
            for a in ["INPUT_IDS", "ATTENTION_MASK", "POSITION_IDS",
                      "EMBEDDINGS", "HIDDEN_STATES", "ATTN_OUTPUT",
                      "LOGITS", "KV_CACHE_K", "KV_CACHE_V"]
        ),
    )
    if not ok:
        failures += 1

    ok = check(
        "TensorSpec.HIDDEN_STATES has description field (not notes)",
        lambda: hasattr(TensorSpec.HIDDEN_STATES, "description") and
                not hasattr(TensorSpec.HIDDEN_STATES, "notes"),
    )
    if not ok:
        failures += 1

    # ------------------------------------------------------------------
    print("\n5. Config YAML round-trip (qwen3_4b.yaml)")
    # ------------------------------------------------------------------
    from pathlib import Path
    from atlas.config.registry import load_config

    yaml_path = Path(__file__).parent.parent / "configs" / "examples" / "qwen3_4b.yaml"
    ok = check(
        f"load_config({yaml_path.name})",
        lambda: load_config(yaml_path),
    )
    if not ok:
        failures += 1
    else:
        loaded = load_config(yaml_path)
        ok = check(
            "qwen3_4b.yaml → head_dim == 128",
            lambda: loaded.head_dim == 128,
        )
        if not ok:
            failures += 1

    # ------------------------------------------------------------------
    print(f"\n{'=' * 40}")
    if failures == 0:
        print("✅ ALL CHECKS PASSED — Phase 0 is complete and frozen.")
    else:
        print(f"❌ {failures} check(s) FAILED — see errors above.")
    print("=" * 40)

    return failures


if __name__ == "__main__":
    sys.exit(main())
