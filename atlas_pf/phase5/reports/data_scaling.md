# ATLAS-PF Phase 5: Controlled Dataset Scaling & Split Isolation Report

---

## 1. Executive Summary

To systematically test whether the response quality plateaus in Phase 4 were caused by severe data starvation (40 examples, 9.2k tokens), Phase 5 constructed a high-diversity scaled synthetic corpus across 8 core research domains.

- **Total Catalog**: 350 examples
- **Train Partition (70%)**: 244 examples
- **Validation Partition (15%)**: 52 examples
- **Test Partition (15%)**: 54 examples
- **Leakage Metrics**: Train-Val: 0, Train-Test: 0, Val-Test: 0 (**Strict 0% Leakage Confirmed**)

---

## 2. Scaled Dataset Sizes

| Dataset Tier | Training Examples | Multiplier vs Phase 4 | Target Purpose |
| :--- | :---: | :---: | :--- |
| **Dataset A (Small)** | 40 | 1.0x | Controls for baseline Phase 4 comparison |
| **Dataset B (Medium)** | 200 | 5.0x | Assesses generalization and reduced overfitting under moderate scale |
| **Dataset C (Large)** | 244 | ~8x-10x | Assesses asymptotic capacity retention of reduced-width vs factorized models |

---

## 3. Domain Representation

| Domain | Total in Catalog | In Train Set | In Val Set | In Test Set |
| :--- | :---: | :---: | :---: | :---: |
| **Logical & Algorithmic Principles** | 20 | 15 | 3 | 2 |
| **Mathematics & Arithmetic** | 140 | 96 | 24 | 20 |
| **Machine Learning & Optimization** | 20 | 15 | 2 | 3 |
| **Transformer Architecture** | 20 | 16 | 2 | 2 |
| **Python Programming** | 70 | 45 | 13 | 12 |
| **Summarization & Synthesis** | 10 | 8 | 2 | 0 |
| **Structured Generation** | 10 | 7 | 0 | 3 |
| **NLP & Tokenization** | 20 | 13 | 1 | 6 |
| **Phase 4 Legacy Curriculum** | 40 | 29 | 5 | 6 |

---

## 4. Test Set Isolation Protocol

1. **Complete Isolation**: The test partition (`test.json`) is stored in `phase5/data/splits/test.json` and is strictly excluded from training, learning-rate selection, weight decay tuning, and early stopping.
2. **Evaluation Protocol**: Models are trained exclusively on `Dataset A`, `Dataset B`, or `Dataset C` with validation loss early stopping monitored on `val.json`.
