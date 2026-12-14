"""Phase 5 smoke test — 10 steps to verify full pipeline."""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from atlas_pf.evaluation.tokenizer import SimpleTokenizer
from atlas_pf.model.transformer import TransformerLM
from atlas_pf.phase5.src.trainer import build_phase5_model_config, train_phase5_model
from atlas_pf.phase5.src.evaluator import score_response
from atlas_pf.evaluation.generation import generate_response
import json

print("=== Phase 5 Smoke Test: 10 steps ===")
sys.stdout.flush()

tokenizer = SimpleTokenizer(vocab_size=2000)
cfg = build_phase5_model_config("dense_swiglu", r=1024, dropout=0.0)
model = TransformerLM(cfg)

phase5_dir = Path(__file__).resolve().parent.parent
val_path = phase5_dir / "data" / "splits" / "val.json"
train_path = phase5_dir / "data" / "scaled" / "dataset_c_large.json"

res = train_phase5_model(
    model, train_path, val_path, tokenizer,
    max_steps=10, lr=1e-3, weight_decay=0.01, batch_size=4,
    seed=42, patience=3, eval_interval=5, device=torch.device("cpu")
)
print(f"Train result: best_val_loss={res['best_val_loss']}, steps={res['total_steps_trained']}")
sys.stdout.flush()

# Test generate
prompt = "What is 2+2?"
gen_out = generate_response(model, tokenizer, prompt, max_new_tokens=10, temperature=0.0)
print(f"Generation OK: {gen_out['generated_response'][:50]}")
sys.stdout.flush()

# Test evaluator
prompts_path = phase5_dir / "experiments" / "phase5_eval_prompts.json"
with open(prompts_path, "r") as f:
    prompts = json.load(f)
item = prompts[0]
gen_text = gen_out["generated_response"]
score = score_response(item, gen_text)
print(f"Scorer OK: overall_quality={score['overall_quality']}, passed_test={score['passed_test']}")
print("=== SMOKE TEST PASSED ===")
sys.stdout.flush()
