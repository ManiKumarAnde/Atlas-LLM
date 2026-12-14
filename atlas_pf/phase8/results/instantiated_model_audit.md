# ATLAS-PF Phase 8: Instantiated Pretrained Model Audit

**Model ID:** `Qwen/Qwen2.5-7B-Instruct`  
**Status:** Instantiated & Verified Programmatically  

---

## 1. Instantiated vs Theoretical Parameter Accounting

| Accounting Metric | Instantiated Value | Reference / Theory | Verified Match |
|---|---|---|---|
| **Total Instantiated Parameters** | **7,615,616,512** | **7,615,616,512** (7.615B + 129K QKV biases) | **True** |
| **Trainable Parameters** | 7,615,616,512 | 7,615,616,512 | **True** |
| **Component Sum** | 7,615,616,512 | 7,615,616,512 | **True** |
| **QKV Attention Biases** | 129,024 | 28 layers × 4,608 | **Exact Match** |

---

## 2. Component Distribution

| Component | Parameters | Formula | % of Total Model |
|---|---|---|---|
| **SwiGLU MLP (All 28 Layers)** | **5,703,204,864** | $28 \times (3 \times 3584 \times 18944)$ | **74.89%** |
| **Self-Attention (All 28 Layers)** | 822,212,608 | $28 \times 29,360,128$ | 10.80% |
| **Embedding Matrix** | 544,997,376 | $152,064 \times 3584$ | 7.16% |
| **LM Head (Untied)** | 544,997,376 | $152,064 \times 3584$ | 7.16% |
| **RMSNorms** | 204,288 | $(28 \times 2 \times 3584) + 3584$ | <0.01% |
| **Total Verified** | **7,615,616,512** | — | **100.00%** |

---

## 3. Exact MLP Module Architecture (Layer 0 Representative)

- **Module Path:** `model.layers.0.mlp`
- **Module Class:** `Qwen2MLP`
- **Input Dimension:** `3584` ($d$)
- **Intermediate Dimension:** `18944` ($I$)
- **Output Dimension:** `3584` ($d$)
- **Gate Projection Shape:** `[18944, 3584]` (67,895,296 params)
- **Up Projection Shape:** `[18944, 3584]` (67,895,296 params)
- **Down Projection Shape:** `[3584, 18944]` (67,895,296 params)
- **Has Bias:** `False`
- **Activation Function:** `silu`

$$\text{Forward Computation: } y = W_{\text{down}} \cdot \left( \text{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x) \right)$$
