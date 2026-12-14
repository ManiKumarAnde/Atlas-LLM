"""Parameter count calculator for Phase 6 scaling audit."""

VOCAB = 2000
SEQ_LEN = 256
REDUCED_RATIO = 0.375
FACT_RANK_MAP = {1024: 32, 2048: 64, 3072: 96, 4096: 128}

configs = [
    ('Small(256/4)',   256,  4,  8, 4,  1024),
    ('Medium(512/8)',  512,  8,  8, 4,  2048),
    ('Large(768/12)',  768, 12, 12, 4,  3072),
    ('XL(1024/16)',   1024, 16, 16, 8,  4096),
]

def attn_params(h, q_h, kv_h):
    hd = h // q_h
    return h*q_h*hd + h*kv_h*hd + h*kv_h*hd + q_h*hd*h

def dense_mlp(h, ffn, L):    return 3 * h * ffn * L
def reduced_mlp(h, r, L):    return 3 * h * r * L
def fact_mlp(h, ffn, rank, L): return 3 * rank * (h + ffn) * L

def total_params(h, L, q_h, kv_h, ffn, mlp_count):
    emb = VOCAB*h + SEQ_LEN*h  # token + pos
    attn = attn_params(h, q_h, kv_h) * L
    norm = (2*h)*L + h          # layer norms + final norm
    lmh  = VOCAB * h            # untied LM head
    return emb + attn + mlp_count + norm + lmh, mlp_count, emb, attn, norm, lmh

print("="*130)
print("ATLAS-PF Phase 6 — Parameter Count Audit")
print(f"vocab={VOCAB}, seq_len={SEQ_LEN}, untied embeddings")
print(f"Reduced rule: R = FFN_dense x {REDUCED_RATIO} (constant 62.5% MLP compression)")
print(f"Factorized rank rule: r = FFN_dense / 32  [{FACT_RANK_MAP}]")
print("="*130)

for name, h, L, q_h, kv_h, ffn in configs:
    r_red  = round(ffn * REDUCED_RATIO)
    r_fact = FACT_RANK_MAP[ffn]
    hd     = h // q_h
    gqa    = q_h // kv_h

    d_mlp = dense_mlp(h, ffn, L)
    r_mlp = reduced_mlp(h, r_red, L)
    f_mlp = fact_mlp(h, ffn, r_fact, L)

    d_tot, _, d_emb, d_attn, d_norm, d_lmh = total_params(h, L, q_h, kv_h, ffn, d_mlp)
    r_tot, *_ = total_params(h, L, q_h, kv_h, ffn, r_mlp)
    f_tot, *_ = total_params(h, L, q_h, kv_h, ffn, f_mlp)

    print(f"\n[{name}]  hidden={h} | layers={L} | Q-heads={q_h} | KV-heads={kv_h} | head_dim={hd} | GQA_ratio={gqa}x")
    print(f"  FFN_dense={ffn} | R_reduced={r_red} | r_factorized={r_fact}")
    print(f"  Dense:      Total={d_tot:>10,}  MLP={d_mlp:>9,}  Emb={d_emb:>7,}  Attn={d_attn:>8,}  Norm={d_norm:>5,}  LMHead={d_lmh:>7,}")
    print(f"  Reduced:    Total={r_tot:>10,}  MLP={r_mlp:>9,}  MLP_red={100*(d_mlp-r_mlp)/d_mlp:.1f}%  Total_red={100*(d_tot-r_tot)/d_tot:.1f}%")
    print(f"  Factorized: Total={f_tot:>10,}  MLP={f_mlp:>9,}  MLP_red={100*(d_mlp-f_mlp)/d_mlp:.1f}%  Total_red={100*(d_tot-f_tot)/d_tot:.1f}%")

print("\n" + "="*130)
print("Scaling consistency check:")
for name, h, L, q_h, kv_h, ffn in configs:
    assert h % q_h == 0, f"hidden_size not divisible by q_heads"
    assert q_h % kv_h == 0, f"q_heads not divisible by kv_heads"
    hd = h // q_h
    print(f"  {name}: hidden={h}={q_h}x{hd} OK | GQA {q_h}/{kv_h}={q_h//kv_h}x OK")
print("All consistency checks PASSED.")
print("="*130)
