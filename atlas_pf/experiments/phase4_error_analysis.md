# ATLAS-PF Phase 4: Diagnostic Error & Failure Mode Analysis

This document analyzes the behavioral error modes, syntax structure, and reasoning accuracy across models after 5,000 steps of extended training.

---

## Dense SwiGLU (R=1024)

- **Total Prompts Evaluated**: 50
- **Sub-Optimal Responses (< 3.0 overall)**: 16
- **Programming Syntax / Logic Failures**: 8
- **Reasoning Slips**: 8

### Sample Outputs:
- **Prompt 1 (general_knowledge)**: *"Explain what a Transformer model is in simple terms."*
  - `Output`: `A Transformer is a deep neural network arctha nures thatontont...` (Score: 3.96)
- **Prompt 2 (general_knowledge)**: *"What is the purpose of attention in a Transformer?"*
  - `Output`: `Attention dynamically calculates relevance weights between an a...` (Score: 3.66)
- **Prompt 3 (general_knowledge)**: *"Explain the difference between training and inference in a language model."*
  - `Output`: `Training updates model parameterns rs rarns rns rns rns rns rs...` (Score: 3.99)

---

## Reduced-Width (R=256)

- **Total Prompts Evaluated**: 50
- **Sub-Optimal Responses (< 3.0 overall)**: 18
- **Programming Syntax / Logic Failures**: 8
- **Reasoning Slips**: 8

### Sample Outputs:
- **Prompt 1 (general_knowledge)**: *"Explain what a Transformer model is in simple terms."*
  - `Output`: `A Transformer is a deep neural network architecture that t t t...` (Score: 3.96)
- **Prompt 2 (general_knowledge)**: *"What is the purpose of attention in a Transformer?"*
  - `Output`: `Attention dynamicalllly calculates relevance weights betontwent...` (Score: 3.06)
- **Prompt 3 (general_knowledge)**: *"Explain the difference between training and inference in a language model."*
  - `Output`: `Themodeler is trateteto d model is in in in in is is pary parye...` (Score: 3.99)

---

## Reduced-Width (R=384)

- **Total Prompts Evaluated**: 50
- **Sub-Optimal Responses (< 3.0 overall)**: 21
- **Programming Syntax / Logic Failures**: 8
- **Reasoning Slips**: 8

### Sample Outputs:
- **Prompt 1 (general_knowledge)**: *"Explain what a Transformer model is in simple terms."*
  - `Output`: `A Transforans mepeurate neduces the logit distribetion ditn dis...` (Score: 2.9)
- **Prompt 2 (general_knowledge)**: *"What is the purpose of attention in a Transformer?"*
  - `Output`: `Attentention dyng amicalcalculates relevance wenthe allenelelen...` (Score: 3.06)
- **Prompt 3 (general_knowledge)**: *"Explain the difference between training and inference in a language model."*
  - `Output`: `Training updates model parameters rs rs rs rs rs rs rs lececece...` (Score: 3.99)

---

## Factorized Low-Rank (r=32)

- **Total Prompts Evaluated**: 50
- **Sub-Optimal Responses (< 3.0 overall)**: 18
- **Programming Syntax / Logic Failures**: 8
- **Reasoning Slips**: 8

### Sample Outputs:
- **Prompt 1 (general_knowledge)**: *"Explain what a Transformer model is in simple terms."*
  - `Output`: `A Transformer is a deeeeeep neural network architecturre ture t...` (Score: 3.96)
- **Prompt 2 (general_knowledge)**: *"What is the purpose of attention in a Transformer?"*
  - `Output`: `Atention dynamicallly culates relevance weights betweeeeeeeeeee...` (Score: 2.5)
- **Prompt 3 (general_knowledge)**: *"Explain the difference between training and inference in a language model."*
  - `Output`: `Traininininining updates model pararararararararametetetetetete...` (Score: 2.57)

---

## Factorized Low-Rank (r=64)

- **Total Prompts Evaluated**: 50
- **Sub-Optimal Responses (< 3.0 overall)**: 21
- **Programming Syntax / Logic Failures**: 8
- **Reasoning Slips**: 8

### Sample Outputs:
- **Prompt 1 (general_knowledge)**: *"Explain what a Transformer model is in simple terms."*
  - `Output`: `A Transformer is a deep neural network architecture that nt pro...` (Score: 3.96)
- **Prompt 2 (general_knowledge)**: *"What is the purpose of attention in a Transformer?"*
  - `Output`: `Atention dynamicallllllculates relevance weights betwen al pair...` (Score: 2.5)
- **Prompt 3 (general_knowledge)**: *"Explain the difference between training and inference in a language model."*
  - `Output`: `Traing updates model parameters by bamprampramprameramprampramp...` (Score: 3.01)

---
