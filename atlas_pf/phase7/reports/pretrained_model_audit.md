# ATLAS-PF Phase 7: Pretrained Model Architecture Audit

## 1. Model Specifications
- **Model Name**: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- **Model Family**: LLaMA-based decoder-only Causal LM
- **Total Parameters**: 1,100,048,384 (1.100 Billion)
- **Total MLP Parameters**: 761,266,176 (69.20% of model)
- **Hidden Size**: 2048
- **Number of Layers**: 22
- **Attention Heads**: 32 (KV Heads: 4, Head Dim: 64, GQA 8x)
- **Intermediate Size (Dense FFN)**: 5632
- **Vocabulary Size**: 32000
- **Activation Function**: `silu`
- **Normalization**: `RMSNorm` (eps=1e-05)
- **Positional Encoding**: Rotary Position Embeddings (RoPE)
- **Bias**: False on all Linear projections

## 2. Parameter Allocation Breakdown
| Component | Per-Layer Parameters | Total Parameters (22 Layers) | % of Total Model |
|---|---|---|---|
| **MLP (gate + up + down)** | 34,603,008 | 761,266,176 | **69.20%** |
| **Attention (Q, K, V, O)** | 9,437,184 | 207,618,048 | 18.87% |
| **Embeddings (vocab * hidden)** | — | 65,536,000 | 5.96% |
| **LM Head (vocab * hidden)** | — | 65,536,000 | 5.96% |
| **RMSNorms (2 per layer + 1 final)** | 4,096 | 92,160 | 0.01% |
| **Total** | — | **1,100,048,384** | **100.00%** |
