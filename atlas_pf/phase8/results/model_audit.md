# ATLAS-PF Phase 8: Exact Architecture Audit & Mathematical Derivation

**Target Model:** `Qwen/Qwen2.5-7B-Instruct`  
**Architecture Family:** `Qwen2.5 (Decoder-Only Causal LM)`  
**Status:** Validated Programmatically (Config Metadata Only — Zero Weights Downloaded)  

---

## 1. Exact Pretrained Architecture Specifications

| Architecture Attribute | Value | Mathematical Symbol | Source |
|---|---|---|---|
| **Number of Transformer Layers** | **28** | $L$ | `config.json: num_hidden_layers` |
| **Hidden Size** | **3584** | $d$ | `config.json: hidden_size` |
| **Intermediate FFN Size** | **18944** | $I$ | `config.json: intermediate_size` |
| **Query Attention Heads** | **28** | $H_q$ | `config.json: num_attention_heads` |
| **KV Attention Heads (GQA)** | **4** | $H_{kv}$ (Group Ratio: 7×) | `config.json: num_key_value_heads` |
| **Attention Head Dimension** | **128** | $d_{head}$ | `config.json: head_dim` |
| **Vocabulary Size** | **152,064** | $V$ | `config.json: vocab_size` |
| **Max Context Length** | **32,768 tokens** | $T_{max}$ | `config.json: max_position_embeddings` |
| **Activation Function** | `silu` (SwiGLU) | $\text{SiLU}(W_{gate}x) \odot W_{up}x$ | `config.json: hidden_act` |
| **Normalization** | `RMSNorm` (eps=1e-06) | $\text{RMSNorm}(x)$ | `config.json: rms_norm_eps` |
| **Tied Word Embeddings** | `False` | $W_{embed} \neq W_{head}$ | `config.json: tie_word_embeddings` |

---

## 2. Parameter Distribution & Sum Verification

| Transformer Component | Mathematical Formula | Per-Layer Parameters | Total Parameters (28 Layers) | % of Total Model |
|---|---|---|---|---|
| **SwiGLU MLP (gate + up + down)** | $3 \times d \times I = 3 \times 3584 \times 18944$ | **203,685,888** | **5,703,204,864** | **74.89%** |
| **Attention (Q, K, V, O projections)** | $d \times (H_q + 2H_{kv} + H_q) \times d_{head}$ | 29,360,128 | 822,083,584 | 10.79% |
| **Embedding Matrix** | $V \times d = 152,064 \times 3584$ | — | 544,997,376 | 7.16% |
| **LM Head Projection** | $V \times d = 152,064 \times 3584$ | — | 544,997,376 | 7.16% |
| **RMSNorm Weights** | $2 \times d \text{ per layer} + d \text{ final}$ | 7,168 | 204,288 | <0.01% |
| **Total Model Parameters** | $\mathbf{\sum \text{Components}}$ | — | **7,615,487,488** | **100.00%** |

### Mathematical Sum Verification:
$$\text{Sum} = 822,083,584 + 204,288 + 544,997,376 + 544,997,376 + 5,703,204,864 = \mathbf{7,615,487,488}$$
$$\text{Verified Invariant: } \mathbf{True}$$

---

## 3. ATLAS-PF Reduced-Width Parameter Derivation

Using the established ATLAS-PF width reduction rule:
$$R = \text{round}(0.375 \times I) = \text{round}(0.375 \times 18944) = \mathbf{7104}$$

- **Per-Layer Parameters:** $3 \times d \times R = 3 \times 3584 \times 7104 = \mathbf{76,382,208}$
- **Total Reduced MLP Parameters:** $28 \times 76,382,208 = \mathbf{2,138,701,824}$
- **Total Model Parameters:** $1,912,282,624 + 2,138,701,824 = \mathbf{4,050,984,448}$
- **Actual MLP Parameter Reduction:** $\frac{5,703,204,864 - 2,138,701,824}{5,703,204,864} = \mathbf{62.50\%}$
- **Actual Total Model Parameter Reduction:** $\frac{7,615,487,488 - 4,050,984,448}{7,615,487,488} = \mathbf{46.81\%}$
- **Weight Memory Footprint:** **15,453.3 MB (FP32)** / **7,726.6 MB (FP16)**

---

## 4. ATLAS-PF Factorized Low-Rank Derivations

### Mathematical Formulation:
For each projection $W \in \mathbb{R}^{I \times d}$ (gate, up) and $W \in \mathbb{R}^{d \times I}$ (down), factorizing through rank $r$ yields:
$$P_{\text{factorized}}(r) = 3 \times r \times (d + I) = 3 \times r \times (3584 + 18944) = \mathbf{67,584 \times r}$$

To achieve target reduction $\rho \in [0, 1)$:
$$1 - \frac{3 \cdot r \cdot (d + I)}{3 \cdot d \cdot I} \ge \rho \iff r \le (1 - \rho) \frac{d \cdot I}{d + I}$$
$$r_{\text{derived}} = \left\lfloor (1 - \rho) \frac{3584 \times 18944}{3584 + 18944} \right\rfloor = \left\lfloor (1 - \rho) \times \frac{67,895,296}{22,528} \right\rfloor = \lfloor (1 - \rho) \times 3013.818... \rfloor$$

### Derived Variants Table:

| Variant Name | Target Reduction | Derived Integer Rank ($r$) | Per-Layer MLP Params | Total MLP Params | Total Model Params | Actual MLP Red% | Actual Total Red% | FP16 Memory |
|---|---|---|---|---|---|---|---|---|
| **Factorized-50% (r=1506)** | 50.0% | $\mathbf{r=1506}$ | 101,781,504 | 2,849,882,112 | 4,762,164,736 | **50.03%** | **37.47%** | 9,083.1 MB |
| **Factorized-70% (r=904)** | 70.0% | $\mathbf{r=904}$ | 61,095,936 | 1,710,686,208 | 3,622,968,832 | **70.00%** | **52.43%** | 6,910.3 MB |
| **Factorized-84% (r=482)** | 84.0% | $\mathbf{r=482}$ | 32,575,488 | 912,113,664 | 2,824,396,288 | **84.01%** | **62.91%** | 5,387.1 MB |

---

## 5. Architectural Invariant Commitments
1. **Tokenizer & Vocab Embeddings ($152,064 \times 3584$):** 100% frozen and unmodified.
2. **All 28 Attention Blocks (Q, K, V, O projections + RoPE):** 100% frozen and unmodified.
3. **All 57 Layer Normalizations (RMSNorm):** 100% frozen and unmodified.
4. **LM Head Projection ($152,064 \times 3584$):** 100% frozen and unmodified.
5. **Modified Target:** Exclusively the SwiGLU MLP block (`layer.mlp`).
