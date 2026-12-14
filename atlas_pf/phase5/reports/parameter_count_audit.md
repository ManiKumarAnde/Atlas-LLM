# ATLAS-PF Parameter Count Discrepancy Audit Report

---

## 1. Executive Summary

During Phase 1 and Phase 2, the total parameter count of the Baseline Dense SwiGLU model was reported as:
$$\text{Total Parameters} = 9,120,000 \quad (9.120\text{ M})$$

In Phase 3.1 and Phase 4, the total parameter count of the Baseline Dense SwiGLU model was reported as:
$$\text{Total Parameters} = 5,024,000 \quad (5.024\text{ M})$$

Across all phases, the Feed-Forward Network (Dense SwiGLU MLP) parameter count remained strictly invariant:
$$\text{Total Dense SwiGLU Parameters} = 3,145,728 \quad (\text{3.146 M})$$

This audit was conducted to investigate the exact mathematical, architectural, and programmatic cause of this change, verify the invariance of the non-embedding weights, and define canonical reporting guidelines for Phase 5 and beyond.

---

## 2. Parameter Breakdown by Configuration

### A. Phase 1 & Phase 2 Baseline Configuration (`vocab_size = 10,000`)
- **Hidden Size ($d_{\text{model}}$)**: $256$
- **Layers ($L$)**: $4$
- **Attention Heads ($H_Q$)**: $8$, **KV Heads ($H_{KV}$)**: $4$, **Head Dim**: $32$
- **FFN Intermediate Size ($R$)**: $1024$
- **Max Sequence Length ($T_{\text{max}}$)**: $256$
- **Vocabulary Size**: $10,000$
- **Weight Tying (`tie_word_embeddings`)**: `False`

| Component | Mathematical Formula | Parameters per Layer | Total Parameters (4 Layers) | % of Total |
| :--- | :--- | :---: | :---: | :---: |
| **Token Embeddings** | $\text{vocab\_size} \times d_{\text{model}} = 10,000 \times 256$ | N/A (Global) | $2,560,000$ | $28.07\%$ |
| **Position Embeddings** | $T_{\text{max}} \times d_{\text{model}} = 256 \times 256$ | N/A (Global) | $65,536$ | $0.72\%$ |
| **Un-tied LM Head** | $d_{\text{model}} \times \text{vocab\_size} = 256 \times 10,000$ | N/A (Global) | $2,560,000$ | $28.07\%$ |
| **GQA Attention** | $W_q (256\times 256) + W_k(256\times 128) + W_v(256\times 128) + W_o(256\times 256)$ | $196,608$ | $786,432$ | $8.62\%$ |
| **Dense SwiGLU MLP** | $W_{\text{gate}}(256\times 1024) + W_{\text{up}}(256\times 1024) + W_{\text{down}}(1024\times 256)$ | $786,432$ | **$3,145,728$** | $34.49\%$ |
| **RMSNorms** | $2 \text{ per layer} \times 256 + 1 \text{ final} \times 256$ | $512$ | $2,304$ | $0.03\%$ |
| **Total Model Parameters** | **Embeddings + Head + Attention + MLP + Norms** | — | **$9,120,000$** | **$100.00\%$** |
| **Total Non-Embedding** | **Attention + MLP + Norms** | — | **$3,934,464$** | **$43.14\%$** |

---

### B. Phase 3.1 & Phase 4 Configuration (`vocab_size = 2,000`)
In Phase 3.1 and Phase 4, the response evaluation scripts (`run_response_quality_experiment.py` and `run_phase4_quality_experiment.py`) instantiated models using `SimpleTokenizer(vocab_size=2000)` to optimize CPU autoregressive token decoding and training throughput on qualitative textual datasets.

| Component | Mathematical Formula | Parameters per Layer | Total Parameters (4 Layers) | % of Total |
| :--- | :--- | :---: | :---: | :---: |
| **Token Embeddings** | $\text{vocab\_size} \times d_{\text{model}} = 2,000 \times 256$ | N/A (Global) | $512,000$ | $10.19\%$ |
| **Position Embeddings** | $T_{\text{max}} \times d_{\text{model}} = 256 \times 256$ | N/A (Global) | $65,536$ | $1.30\%$ |
| **Un-tied LM Head** | $d_{\text{model}} \times \text{vocab\_size} = 256 \times 2,000$ | N/A (Global) | $512,000$ | $10.19\%$ |
| **GQA Attention** | $W_q (256\times 256) + W_k(256\times 128) + W_v(256\times 128) + W_o(256\times 256)$ | $196,608$ | $786,432$ | $15.65\%$ |
| **Dense SwiGLU MLP** | $W_{\text{gate}}(256\times 1024) + W_{\text{up}}(256\times 1024) + W_{\text{down}}(1024\times 256)$ | $786,432$ | **$3,145,728$** | $62.61\%$ |
| **RMSNorms** | $2 \text{ per layer} \times 256 + 1 \text{ final} \times 256$ | $512$ | $2,304$ | $0.05\%$ |
| **Total Model Parameters** | **Embeddings + Head + Attention + MLP + Norms** | — | **$5,024,000$** | **$100.00\%$** |
| **Total Non-Embedding** | **Attention + MLP + Norms** | — | **$3,934,464$** | **$78.31\%$** |

---

## 3. Exact Source of the Discrepancy

The discrepancy of **$4,096,000$ parameters** between the two reports is $100\%$ accounted for by the change in vocabulary size from $10,000$ to $2,000$ in the embedding and un-tied linear head matrices:

$$\Delta_{\text{Token Embeddings}} = (10,000 - 2,000) \times 256 = 8,000 \times 256 = 2,048,000$$
$$\Delta_{\text{LM Head}} = (10,000 - 2,000) \times 256 = 8,000 \times 256 = 2,048,000$$
$$\Delta_{\text{Total}} = \Delta_{\text{Token Embeddings}} + \Delta_{\text{LM Head}} = 2,048,000 + 2,048,000 = 4,096,000$$

$$9,120,000 - 4,096,000 = 5,024,000$$

### Critical Invariances Confirmed:
1. **FFN/MLP Parameters**: Identical ($3,145,728$ in both).
2. **Attention Parameters**: Identical ($786,432$ in both).
3. **RMSNorm Parameters**: Identical ($2,304$ in both).
4. **Position Embeddings**: Identical ($65,536$ in both).
5. **Total Non-Embedding Parameters**: Identical ($3,934,464$ in both).
6. **MLP Parameter Reductions**:
   - Reduced-Width $R=256$: Saves $2,359,296$ MLP weights ($75.00\%$) in both configurations.
   - Reduced-Width $R=384$: Saves $1,966,080$ MLP weights ($62.50\%$) in both configurations.
   - Factorized $r=32$: Saves $2,654,208$ MLP weights ($84.38\%$) in both configurations.
   - Factorized $r=64$: Saves $2,162,688$ MLP weights ($68.75\%$) in both configurations.

---

## 4. Architectural Breakdown Across All Variants

| Architecture | MLP Params | Non-Emb Params | Total Params (Vocab 10k) | Total Params (Vocab 2k) | MLP Red% | Non-Emb Red% | Total Red% (10k) | Total Red% (2k) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense SwiGLU ($R=1024$)** | $3,145,728$ | $3,934,464$ | $9,120,000$ | $5,024,000$ | $0.00\%$ | $0.00\%$ | $0.00\%$ | $0.00\%$ |
| **Reduced-Width ($R=256$)** | $786,432$ | $1,575,168$ | $6,760,704$ | $2,664,704$ | **$75.00\%$** | **$59.97\%$** | $25.87\%$ | **$46.96\%$** |
| **Reduced-Width ($R=384$)** | $1,179,648$ | $1,968,384$ | $7,153,920$ | $3,057,920$ | **$62.50\%$** | **$49.97\%$** | $21.56\%$ | **$39.13\%$** |
| **Factorized ($r=32$)** | $491,520$ | $1,280,256$ | $6,465,792$ | $2,369,792$ | **$84.38\%$** | **$67.46\%$** | $29.10\%$ | **$52.83\%$** |
| **Factorized ($r=64$)** | $983,040$ | $1,771,776$ | $6,957,312$ | $2,861,312$ | **$68.75\%$** | **$54.97\%$** | $23.71\%$ | **$43.05\%$** |

---

## 5. Standardized Canonical Guidelines for Phase 5

1. **Reporting Standards**:
   - In all Phase 5 tables, both **Total Parameters** (at active `vocab_size=2000`) and **MLP Parameters** must be explicitly displayed.
   - Percentage reductions must always report **MLP Parameter Reduction %** as the primary architectural metric, and **Non-Embedding Reduction %** as the secondary structural metric.
2. **Contextual Footnote**:
   - All reports must include explicit notation specifying that total parameter counts scale linearly with vocabulary size:
   $$\text{Total Params} = \text{Non-Embedding Params} + 65,536 + (2 \times d_{\text{model}} \times \text{vocab\_size})$$
3. **Audit Verdict**: The parameter count discrepancy is **100% resolved, mathematically verified, and fully consistent**. Large Phase 5 experiments may safely proceed.
