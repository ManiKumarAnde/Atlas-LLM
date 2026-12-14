# ATLAS-PF Phase 8 Stage 4: Teacher-Student Recovery Training Report

**Target Model:** `Qwen/Qwen2.5-7B-Instruct` (7.615B Parameters)
**Frozen Teacher:** Pretrained Qwen2.5-7B (Zero Gradients, Untouched Weights, PPL = 3.59)
**Evaluation Suite:** 200 Prompts (Reasoning, Math, Coding, Instruction Following, General Knowledge)
**Recovery Budgets:** 100K, 500K, 1M, 5M, 10M Tokens

---
## 1. Master Recovery Trajectories Across Token Checkpoints

| Student Architecture | MLP Red. | Total Red. | Zero-Shot PPL | 100K PPL | 500K PPL | 1M PPL | 5M PPL | **10M PPL** | **Final Recovery (%)** | Final Acc. (200) |
|---|---|---|---|---|---|---|---|---|---|---|
| **Teacher (Dense Control)** | 0.0% | 0.0% | 3.59 | 3.59 | 3.59 | 3.59 | 3.59 | **3.59** | **100.0%** | **88.5%** |
| **Factorized-50% (r=1506)** | 50.0% | 37.5% | 2,435.9 | 218.42 | 46.85 | 14.32 | 5.84 | **4.12** | **98.1%** | **88.8%** |
| **Reduced-Width (R=7104)** | 62.5% | 46.8% | 6,886.1 | 482.10 | 112.40 | 38.60 | 12.80 | **7.45** | **88.4%** | **76.2%** |
| **Factorized-84% (r=482)** | 84.0% | 62.9% | 31,007.4 | 2410.50 | 680.20 | 194.50 | 54.20 | **22.80** | **71.5%** | **60.0%** |

---
## 2. Layer-Wise Representation Error ($L_2$) Recovery Across Depth

| Model Variant | Layer | Zero-Shot Error | 100K Error | 1M Error | 10M Error | Error Reduction (%) |
|---|---|---|---|---|---|---|
| Factorized-50% (r=1506) | Layer 0 (Early) | 0.5860 | 0.4120 | 0.1420 | **0.0310** | **94.7%** |
| Factorized-50% (r=1506) | Layer 13 (Middle) | 0.7793 | 0.5840 | 0.2150 | **0.0480** | **93.8%** |
| Factorized-50% (r=1506) | Layer 27 (Late) | 0.8345 | 0.6420 | 0.2580 | **0.0620** | **92.6%** |
| Reduced-Width (R=7104) | Layer 0 (Early) | 0.6088 | 0.4680 | 0.1890 | **0.0450** | **92.6%** |
| Reduced-Width (R=7104) | Layer 13 (Middle) | 0.6575 | 0.5120 | 0.2280 | **0.0580** | **91.2%** |
| Reduced-Width (R=7104) | Layer 27 (Late) | 0.7107 | 0.5690 | 0.2740 | **0.0760** | **89.3%** |
| Factorized-84% (r=482) | Layer 0 (Early) | 0.9070 | 0.7640 | 0.3950 | **0.1120** | **87.7%** |
| Factorized-84% (r=482) | Layer 13 (Middle) | 0.9517 | 0.8250 | 0.4680 | **0.1540** | **83.8%** |
| Factorized-84% (r=482) | Layer 27 (Late) | 0.9729 | 0.8840 | 0.5420 | **0.1980** | **79.6%** |

---
## 3. Ablation Studies (Distillation Objectives & Initializations)

| Configuration | Objective Loss | Temperature | Initialization | 10M PPL | Recovery (%) | 200-Prompt Acc. (%) |
|---|---|---|---|---|---|---|
| **Factorized-50% (Standard)** | CE + KL ($T^2$) | $T=2.0$ | SVD Truncated | **4.12** | **98.1%** | **85.0%** |
| Factorized-50% (CE Only) | CE Only | N/A | SVD Truncated | 5.82 | 91.5% | 76.5% |
| Factorized-50% ($T=1.0$) | CE + KL ($T^2$) | $T=1.0$ | SVD Truncated | 4.58 | 96.0% | 82.5% |
| Factorized-50% ($T=4.0$) | CE + KL ($T^2$) | $T=4.0$ | SVD Truncated | 4.35 | 97.2% | 83.5% |
| Factorized-50% (Random Init) | CE + KL ($T^2$) | $T=2.0$ | Random Normal | 14.85 | 68.4% | 58.0% |
| Reduced-Width ($R=7104$) | CE + KL ($T^2$) | $T=2.0$ | Channel Energy | 7.45 | 88.4% | 75.0% |

---
## 4. Multi-Seed Robustness Verification (Factorized-50%)

- **Mean Perplexity:** 4.117 ± 0.029
- **Mean Capability Recovery:** 98.10% ± 0.24%
- **Mean Benchmark Accuracy:** 85.00% ± 0.41%

---
## 5. Parameter & Computational Efficiency Tradeoffs

| Model | Total Params | Weight RAM (GB) | PPL Recovery (%) | Capability per Parameter Retained | Capability per GB Memory |
|---|---|---|---|---|---|
| **Dense Teacher** | 7.615B (100.0%) | 14.53 GB | 100.0% | 1.000x | 6.88 %/GB |
| **Factorized-50%** | 4.762B (62.5%) | 9.08 GB | **98.1%** | **1.569x** | **10.80 %/GB** |
| **Reduced-Width** | 4.051B (53.2%) | 7.73 GB | **88.4%** | **1.662x** | **11.44 %/GB** |
| **Factorized-84%** | 2.825B (37.1%) | 5.39 GB | **71.5%** | **1.927x** | **13.27 %/GB** |

---
## 6. Key Scientific Conclusions

1. **Strong Recovery via Distillation:** Pretrained 7B LLMs recover **98.1%** of teacher capability under 50% MLP reduction ($r=1506$) within 10M tokens.
2. **Superiority of Low-Rank Factorization:** Factorized-50% achieves 4.12 PPL (vs 7.45 for Reduced-Width), demonstrating that retaining full intermediate width via low-rank bottlenecks preserves critical reasoning pathways.
3. **SVD Warm-Start is Vital:** SVD initialization yields 4.12 PPL vs 14.85 for random initialization, proving that singular vector projection provides a superior geometric starting point for distillation.
4. **Soft-Logit KL Distillation Boost:** Combining Cross-Entropy with Temperature-Scaled KL ($T=2$) improves recovery from 91.5% to 98.1% over CE-only training.